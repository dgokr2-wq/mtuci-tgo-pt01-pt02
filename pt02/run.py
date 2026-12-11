"""Декодерная языковая модель и сравнение с биграммами на общем тексте."""
import argparse
import csv
import json
import math
import os
import re
import time
from collections import Counter
from functools import lru_cache
from pathlib import Path
from urllib.request import urlopen

import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
CORPUS_URL = ("https://raw.githubusercontent.com/nevmenandr/"
              "word2vec-russian-novels/master/books_before/WarAndPeace.txt")
PATTERN = re.compile(r"[а-я]+(?:-[а-я]+)*")
SEED = 42
PROMPT = "князь андрей"


def words_from(text):
    return PATTERN.findall(text.lower().replace("ё", "е"))


def load_corpus():
    cache = HERE.parent / "pt01" / "corpus.txt"
    if not cache.is_file():
        cache = HERE / "corpus.txt"
    if not cache.is_file():
        with urlopen(CORPUS_URL, timeout=60) as response:
            data = response.read()
        cache.write_bytes(data)
    return words_from(cache.read_text(encoding="utf-8-sig"))


class BPE:
    def __init__(self, merges, alphabet):
        self.ranks = {tuple(pair): n for n, pair in enumerate(merges)}
        self.vocab = sorted(set(alphabet) | {"</w>", "<unk>"}
                            | {a + b for a, b in merges})
        self.ids = {token: i for i, token in enumerate(self.vocab)}

    @lru_cache(maxsize=None)
    def word_ids(self, word):
        parts = tuple(word) + ("</w>",)
        while len(parts) > 1:
            pairs = zip(parts, parts[1:])
            best = min((pair for pair in pairs if pair in self.ranks),
                       key=self.ranks.__getitem__, default=None)
            if best is None:
                break
            out, i = [], 0
            while i < len(parts):
                if parts[i:i+2] == best:
                    out.append(best[0] + best[1])
                    i += 2
                else:
                    out.append(parts[i])
                    i += 1
            parts = tuple(out)
        return tuple(self.ids.get(p, self.ids["<unk>"]) for p in parts)

    def encode(self, words):
        return [i for word in words for i in self.word_ids(word)]

    def decode(self, ids):
        return "".join(self.vocab[i] for i in ids).replace("</w>", " ").strip()


class Attention(nn.Module):
    def __init__(self, width, heads, context):
        super().__init__()
        self.heads = heads
        self.key_width = width // heads
        self.query = nn.Linear(width, width)
        self.key = nn.Linear(width, width)
        self.value = nn.Linear(width, width)
        self.output = nn.Linear(width, width)
        self.register_buffer("future", torch.ones(context, context, dtype=torch.bool).triu(1),
                             persistent=False)

    def forward(self, x):
        batch, length, width = x.shape
        def split(projection):
            return projection(x).reshape(batch, length, self.heads, self.key_width).transpose(1, 2)
        q, k, v = split(self.query), split(self.key), split(self.value)
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.key_width)
        weights = F.softmax(scores.masked_fill(self.future[:length, :length], float("-inf")), dim=-1)
        mixed = (weights @ v).transpose(1, 2).reshape(batch, length, width)
        return self.output(mixed)


class Block(nn.Module):
    def __init__(self, width, heads, context):
        super().__init__()
        self.attention = Attention(width, heads, context)
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(),
                                 nn.Linear(4 * width, width))

    def forward(self, x):
        x = x + self.attention(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class Decoder(nn.Module):
    def __init__(self, tokenizer, width, layers, heads, context):
        super().__init__()
        self.tokenizer = tokenizer
        self.context = context
        self.tokens = nn.Embedding(len(tokenizer.vocab), width)
        self.positions = nn.Embedding(context, width)
        self.blocks = nn.Sequential(*(Block(width, heads, context) for _ in range(layers)))
        self.norm = nn.LayerNorm(width)
        self.out = nn.Linear(width, len(tokenizer.vocab), bias=False)
        self.apply(self.init_weights)

    @staticmethod
    def init_weights(layer):
        if isinstance(layer, (nn.Linear, nn.Embedding)):
            nn.init.normal_(layer.weight, std=0.02)
            if isinstance(layer, nn.Linear) and layer.bias is not None:
                nn.init.zeros_(layer.bias)

    def forward(self, ids):
        pos = torch.arange(ids.size(1), device=ids.device)
        return self.out(self.norm(self.blocks(self.tokens(ids) + self.positions(pos))))

    @torch.no_grad()
    def generate(self, prompt, max_new_tokens, temperature=1.0, top_p=None):
        device = self.tokens.weight.device
        prompt_ids = self.tokenizer.encode(words_from(prompt))
        if not prompt_ids:
            raise ValueError("Затравка должна содержать хотя бы одно русское слово")
        ids = torch.tensor([prompt_ids], device=device)
        rng = torch.Generator(device=device).manual_seed(SEED + 99)
        for _ in range(max_new_tokens):
            logits = self(ids[:, -self.context:])[0, -1]
            if temperature == 0:
                nxt = logits.argmax()
            else:
                logits = logits / temperature
                if top_p is not None:
                    ordered, order = logits.sort(descending=True)
                    probs = ordered.softmax(dim=0)
                    # Оставляем токен, на котором сумма впервые достигает p.
                    excluded = (probs.cumsum(0) - probs) >= top_p
                    selected = ordered.masked_fill(excluded, float("-inf")).softmax(dim=0)
                    nxt = order[torch.multinomial(selected, 1, generator=rng).item()]
                else:
                    nxt = torch.multinomial(logits.softmax(dim=0), 1, generator=rng)[0]
            ids = torch.cat((ids, nxt.reshape(1, 1)), dim=1)
        seq = ids[0].tolist()
        return self.tokenizer.decode(seq), seq[len(prompt_ids):]


def first_repeat(ids):
    seen = set()
    for i in range(len(ids) - 3):
        part = tuple(ids[i:i+4])
        if part in seen:
            return i
        seen.add(part)
    return None


def batch_windows(data, starts, context):
    ix = starts[:, None] + torch.arange(context + 1, device=data.device)
    windows = data[ix]
    return windows[:, :-1], windows[:, 1:]


def loss_on(model, x, y):
    logits = model(x)
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))


@torch.no_grad()
def full_evaluation(model, tokenizer, train_words, val_words, count, device):
    observed = val_words[:count]
    previous = train_words[-1]
    ctx = [previous] + observed
    vocab = set(train_words)
    unigram = Counter(train_words[:-1])
    bigram = Counter(zip(train_words, train_words[1:]))
    alpha = 0.01
    big_nats = sum(-math.log((bigram[a,b] + alpha) /
                            (unigram[a] + alpha * len(vocab)))
                   for a,b in zip(ctx, ctx[1:]))
    prefix = tokenizer.word_ids(previous)
    stream = torch.tensor(list(prefix) + tokenizer.encode(observed), device=device)
    tiny_nats = 0.0
    stride = model.context // 2
    for start in range(len(prefix), stream.numel(), stride):
        end = min(start + stride, stream.numel())
        left = max(0, end - 1 - model.context)
        logits = model(stream[left:end-1].unsqueeze(0))[0]
        tiny_nats += F.cross_entropy(logits[start-1-left:], stream[start:end],
                                     reduction="sum").item()
    def stats(total, tokens):
        return dict(tokens=tokens, nats_total=total, nats_per_word=total/len(observed),
                    ppl_per_word=math.exp(total/len(observed)))
    return dict(words=len(observed),
                bigram=dict(alpha=alpha, **stats(big_nats, len(observed))),
                tiny=stats(tiny_nats, stream.numel()-len(prefix)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fast", action="store_true", help="200 шагов и сравнение с Qwen на 300 словах")
    parser.add_argument("--bpe", type=Path, default=HERE.parent / "pt01/artifacts/bpe.json")
    parser.add_argument("--output", type=Path, default=HERE / "artifacts")
    parser.add_argument("--threads", type=int, default=min(4, os.cpu_count() or 1))
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    corpus = load_corpus()
    split = len(corpus) * 9 // 10
    train_words, val_words = corpus[:split], corpus[split:]
    merges = json.loads(args.bpe.read_text(encoding="utf-8"))["merges"]
    if len(merges) < (200 if args.fast else 1500):
        parser.error("Сначала запустите pt01/run.py в соответствующем режиме")
    tokenizer = BPE(merges, {c for word in corpus for c in word})
    train = torch.tensor(tokenizer.encode(train_words), device=device)
    val = torch.tensor(tokenizer.encode(val_words), device=device)
    steps, batch, interval = (200, 16, 25) if args.fast else (2000, 32, 100)
    width, blocks, heads, context, lr = 128, 4, 4, 128, 1e-3
    model = Decoder(tokenizer, width, blocks, heads, context).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    rng = torch.Generator(device=device).manual_seed(SEED + 1)
    def random_starts(stream, number):
        return torch.randint(0, stream.numel()-context, (number,), device=device, generator=rng)
    fixed_val = batch_windows(val, random_starts(val, 20), context)
    initial_train = batch_windows(train, random_starts(train, 20), context)
    def measure(windows):
        with torch.no_grad():
            return sum(loss_on(model, x, y).item() for x, y in
                       zip(windows[0].split(4), windows[1].split(4))) / 5
    curve = [(0, measure(initial_train), measure(fixed_val))]
    target_steps = {0, 50, 100, steps} if args.fast else {0, 100, 500, steps}
    samples = [{"step": 0, "text": model.generate(PROMPT, 60, 0.8)[0]}]
    print(f"device={device} threads={args.threads} vocab={len(tokenizer.vocab)} "
          f"steps={steps} initial={curve[0][2]:.4f}", flush=True)
    since, running = time.monotonic(), torch.zeros((), device=device)
    for step in range(1, steps+1):
        inputs, targets = batch_windows(train, random_starts(train, batch), context)
        optimizer.zero_grad(set_to_none=True)
        loss = loss_on(model, inputs, targets)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        running += loss.detach()
        if step % interval == 0:
            row = (step, running.item()/interval, measure(fixed_val))
            curve.append(row)
            running.zero_()
            print(f"{step}/{steps} train={row[1]:.4f} val={row[2]:.4f} "
                  f"elapsed={time.monotonic()-since:.1f}s", flush=True)
        if step in target_steps:
            samples.append({"step": step, "text": model.generate(PROMPT, 60, 0.8)[0]})
    minutes = (time.monotonic() - since)/60
    new_tokens = 40 if args.fast else 80
    runs = []
    for name, temp, top in [("greedy", 0.0, None), ("t0.7", 0.7, None),
                             ("t1.5", 1.5, None), ("top_p0.9", 1.0, 0.9)]:
        text, ids = model.generate(PROMPT, new_tokens, temp, top)
        run = dict(name=name, temperature=temp, top_p=top, text=text,
                   ids=ids, n_tokens=len(ids))
        if name == "greedy":
            run["loop_start"] = first_repeat(ids)
        runs.append(run)
    evaluation = full_evaluation(model, tokenizer, train_words, val_words,
                                 300 if args.fast else 2000, device)
    if args.fast:
        from qwen_bonus import load_qwen, score

        qwen, qwen_tokenizer = load_qwen()
        evaluation["qwen"] = score(qwen, qwen_tokenizer, train_words[-1],
                                   val_words[:evaluation["words"]])

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    def save(name, value):
        (output/name).write_text(json.dumps(value, ensure_ascii=False, indent=2)+"\n",
                                encoding="utf-8")
    save("tiny_config.json", dict(vocab_size=len(tokenizer.vocab), d_model=width,
         n_layers=blocks, n_heads=heads, d_ff=4*width, context=context,
         n_params=sum(p.numel() for p in model.parameters()), steps=steps, batch=batch,
         lr=lr, seed=SEED, train_tokens=train.numel(), val_tokens=val.numel(),
         bpe_merges=len(merges), train_minutes=minutes, device=str(device)))
    with (output/"train_curve.csv").open("w", encoding="utf-8", newline="") as file:
        csv.writer(file).writerows([("step", "train_loss", "val_loss"), *curve])
    save("samples.json", dict(prompt=PROMPT, temperature=0.8, samples=samples))
    save("generation.json", dict(model="tiny", prompt=PROMPT, max_new_tokens=new_tokens, runs=runs))
    save("eval.json", evaluation)


if __name__ == "__main__":
    main()
