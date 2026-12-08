"""Optional PT02 experiment on pinned CPython sources; no weights or text saved."""
import argparse
import csv
import hashlib
import importlib.util
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path
import re
import tarfile
import tempfile
import time
from urllib.request import urlretrieve

import torch
import torch.nn.functional as F

from run import Decoder, batch_windows, loss_on

HERE = Path(__file__).resolve().parent
COMMIT = "2dc476bcb9142cd25d7e1d52392b73a3dcdf1756"
URL = f"https://codeload.github.com/python/cpython/tar.gz/{COMMIT}"
SEED = 1729
# Separate indentation from the newline, while preserving each original byte.
CHUNKS = re.compile(rb"[a-zA-Z_][a-zA-Z_0-9]*|[0-9]+|[ \t]+|\r?\n|.", re.S)
PROMPTS = ("def clamp(value, lower, upper):\n",
           "def count_items(items):\n    result = {}\n    for item in items:\n",
           "class Record:\n    def __init__(self, value):\n")
# Each synthetic task chooses between one expected and one contrastive continuation.
PROBES = {
    "indent": [
        ("def normalize(value):\n", "    return", "return    "),
        ("if valid:\n", "    result", "result    "),
        ("def outer():\n    if allowed:\n", "        return", " return       "),
    ],
    "brackets": [
        ("values = [1, 2", "]\n", ")\n"),
        ("mapping = {\"key\": 1", "}\n", "]\n"),
        ("point = (1, 2", ")\n", "}\n"),
    ],
    "names": [
        ("def identity(datum):\n    return", " datum\n", " value\n"),
        ("def identity(value):\n    return", " value\n", " datum\n"),
        ("def identity(entry):\n    return", " entry\n", " value\n"),
    ],
}


def open_learner():
    path = HERE.parent / "pt01" / "run.py"
    spec = importlib.util.spec_from_file_location("pt01_learner", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_files(archive):
    candidates = []
    with tarfile.open(archive, "r:gz") as source:
        for member in source:
            name = member.name.partition("/")[2]
            if (member.isfile() and name.startswith("Lib/") and name.endswith(".py")
                    and member.size and "test" not in name.split("/")):
                candidates.append((name, source.extractfile(member).read()))
    # Hash ordering samples across modules instead of selecting the alphabetical prefix.
    files, nbytes, seen = [], 0, set()
    for name, data in sorted(candidates, key=lambda item: hashlib.sha256(
            (str(SEED) + item[0]).encode()).digest()):
        digest = hashlib.sha256(data).hexdigest()
        if digest in seen or len(data) > 250_000:
            continue
        seen.add(digest)
        files.append((name, data, digest))
        nbytes += len(data)
        if nbytes >= 3_000_000:
            break
    if not 2_000_000 <= nbytes <= 5_000_000:
        raise ValueError(f"Unexpected corpus size: {nbytes}")
    validation = files[:max(1, len(files)//10)]
    training = files[len(validation):]
    return training, validation


class CodeBPE:
    def __init__(self, learner, merges):
        self.learner = learner
        self.ranks = dict(zip(map(tuple, merges), range(len(merges))))
        self.vocab = list(dict.fromkeys([chr(i) for i in range(256)]
            + [learner.END] + [a+b for a, b in merges]))
        self.ids = {text: i for i, text in enumerate(self.vocab)}

    @lru_cache(maxsize=131072)
    def chunk(self, value):
        pieces = self.learner.apply_bpe(value.decode("latin1"), self.ranks)
        return tuple(self.ids[p] for p in pieces)

    def encode(self, value):
        return [i for match in CHUNKS.finditer(value) for i in self.chunk(match[0])]

    def decode(self, ids, errors="backslashreplace"):
        return "".join(self.vocab[i].removesuffix(self.learner.END)
                       for i in ids).encode("latin1").decode("utf-8", errors=errors)


def pack_files(files, bpe, context):
    packed, ranges = [], []
    for _, data, _ in files:
        if not data.endswith(b"\n"):
            data += b"\n"
        tokens = bpe.encode(data)
        length = len(tokens) - context
        if length > 0:
            ranges.append(torch.arange(len(packed), len(packed)+length))
            packed.extend(tokens)
    return torch.tensor(packed), torch.cat(ranges)


@torch.no_grad()
def complete(model, bpe, prompt, count):
    rng = torch.Generator().manual_seed(SEED+2)
    ids = bpe.encode(prompt.encode())
    for _ in range(count):
        result = model(torch.tensor([ids[-model.context:]]))[0, -1]
        ids.append(torch.multinomial((result/0.8).softmax(-1), 1, generator=rng).item())
    return bpe.decode(ids)


@torch.no_grad()
def continuation_loss(model, bpe, prompt, continuation):
    prefix = bpe.encode(prompt.encode())
    tail = bpe.encode(continuation.encode())
    data = torch.tensor([prefix+tail])
    logits = model(data[:, :-1])[0, len(prefix)-1:]
    return F.cross_entropy(logits, data[0, len(prefix):], reduction="sum").item()


def snapshot(model, bpe, step):
    model.eval()
    probes = {}
    for category, choices in PROBES.items():
        scores = []
        for prompt, expected, alternative in choices:
            positive = continuation_loss(model, bpe, prompt, expected)
            negative = continuation_loss(model, bpe, prompt, alternative)
            scores.append(dict(prompt=prompt, expected=expected, alternative=alternative,
                               expected_nats=positive, alternative_nats=negative,
                               expected_wins=positive < negative))
        probes[category] = scores
    return dict(step=step, samples=[dict(prompt=p, text=complete(model, bpe, p, 60))
                                    for p in PROMPTS], probes=probes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Local archive of the pinned commit")
    parser.add_argument("--output", type=Path, default=HERE / "artifacts")
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    torch.set_num_threads(args.threads)
    torch.manual_seed(SEED)
    with tempfile.TemporaryDirectory() as tmp:
        archive = args.archive
        if archive is None:
            archive = Path(tmp) / "sources.tar.gz"
            urlretrieve(URL, archive)
        training, validation = load_files(archive)
    corpus_hash = hashlib.sha256()
    for name, _, digest in training+validation:
        corpus_hash.update(f"{name}\t{digest}\n".encode())
    learner = open_learner()
    frequencies = Counter(match[0].decode("latin1") for _, data, _ in training
                          for match in CHUNKS.finditer(data))
    merges = learner.learn_bpe(frequencies, 1243)
    bpe = CodeBPE(learner, merges)
    example = "if a:\n\tvalue = 'строка'\n"
    assert bpe.decode(bpe.encode(example.encode()), errors="strict") == example

    width, layers, heads, context, batch, lr = 128, 4, 4, 128, 16, 1e-3
    train, training_starts = pack_files(training, bpe, context)
    val, validation_starts = pack_files(validation, bpe, context)
    model = Decoder(bpe, width, layers, heads, context)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    rng = torch.Generator().manual_seed(SEED+1)

    def get_windows(data, starts, n):
        return batch_windows(data, starts[torch.randint(len(starts), (n,), generator=rng)], context)

    val_windows = get_windows(val, validation_starts, 20)

    @torch.no_grad()
    def measure(windows):
        model.eval()
        return sum(loss_on(model, x, y).item() for x, y in
                   zip(windows[0].split(4), windows[1].split(4))) / 5

    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    since = time.monotonic()
    init = (0, measure(get_windows(train, training_starts, 20)), measure(val_windows))
    check = snapshot(model, bpe, 0)
    print(f"bytes={sum(len(data) for _, data, _ in training+validation)} "
          f"vocab={len(bpe.vocab)} initial_val={init[2]:.4f}", flush=True)

    def save(name, value):
        (out/name).write_text(json.dumps(value, ensure_ascii=False, indent=2)+"\n",
                              encoding="utf-8")

    checkpoints = {50, 100, 200, 300, args.steps}
    total = 0.0
    last = 0
    checks = [check]
    with (out/"python_curve.csv").open("w", newline="", encoding="utf-8") as file:
        csvw = csv.writer(file)
        csvw.writerow(("step", "train_loss", "val_loss"))
        csvw.writerow(init)
        file.flush()
        for step in range(1, args.steps+1):
            model.train()
            inputs, targets = get_windows(train, training_starts, batch)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_on(model, inputs, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item()
            if step % 50 == 0 or step == args.steps:
                row = (step, total/(step-last), measure(val_windows))
                csvw.writerow(row)
                file.flush()
                total, last = 0.0, step
                print(f"{step}/{args.steps} train={row[1]:.4f} val={row[2]:.4f}", flush=True)
            if step in checkpoints:
                checks.append(snapshot(model, bpe, step))
                save("python_samples.json", dict(temperature=0.8, new_tokens=60, checkpoints=checks))
    save("python_config.json", dict(source="CPython v3.12.8", commit=COMMIT, archive_url=URL,
         corpus_manifest_sha256=corpus_hash.hexdigest(), seed=SEED, steps=args.steps,
         batch=batch, threads=args.threads, lr=lr, d_model=width, n_layers=layers,
         n_heads=heads, d_ff=width*4, context=context, bpe_merges=len(merges),
         vocab_size=len(bpe.vocab), n_params=sum(p.numel() for p in model.parameters()),
         train_tokens=train.numel(), val_tokens=val.numel(), initial_val_loss=init[2],
         final_val_loss=row[2], val_perplexity_per_token=float(torch.exp(torch.tensor(row[2]))),
         train_minutes=(time.monotonic()-since)/60,
         train_bytes=sum(len(data) for _, data, _ in training),
         val_bytes=sum(len(data) for _, data, _ in validation),
         files=[dict(split=split, path=name, bytes=len(data), sha256=digest)
                for split, files in [("train", training), ("val", validation)]
                for name, data, digest in files]))
    save("python_bpe.json", dict(symbol_encoding="latin1 representation of UTF-8 bytes",
         end_marker=learner.END, merges=merges))


if __name__ == "__main__":
    main()
