"""Сравнить ширины 64, 128 и 256 при одинаковых данных и числе обновлений."""
import argparse
import csv
import hashlib
import json
import math
import time
from pathlib import Path

import torch

from run import BPE, Decoder, HERE, SEED, batch_windows, load_corpus, loss_on


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--bpe", type=Path, default=HERE.parent / "pt01/artifacts/bpe.json")
    parser.add_argument("--output", type=Path, default=HERE / "artifacts")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps должен быть положительным")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    device = torch.device("cpu")
    batch, context, layers, heads, lr = 16, 128, 4, 4, 1e-3
    corpus = load_corpus()
    split = len(corpus) * 9 // 10
    bpe_bytes = args.bpe.read_bytes()
    merges = json.loads(bpe_bytes)["merges"]
    if len(merges) != 1500:
        parser.error("Нужен BPE из полного прогона первой работы (1500 слияний)")
    tokenizer = BPE(merges, set("".join(corpus)))
    train = torch.tensor(tokenizer.encode(corpus[:split]), device=device)
    val = torch.tensor(tokenizer.encode(corpus[split:]), device=device)
    rng = torch.Generator(device=device).manual_seed(SEED + 1)
    val_starts = torch.randint(val.numel() - context, (20,), generator=rng)
    train_starts = torch.randint(train.numel() - context, (args.steps, batch), generator=rng)
    val_x, val_y = batch_windows(val, val_starts, context)

    def evaluate(model):
        model.eval()
        with torch.no_grad():
            result = sum(loss_on(model, x, y).item() for x, y in
                         zip(val_x.split(4), val_y.split(4))) / 5
        model.train()
        return result

    rows, models = [], []
    for width in (64, 128, 256):
        torch.manual_seed(SEED)
        model = Decoder(tokenizer, width, layers, heads, context).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
        start = time.monotonic()
        initial = evaluate(model)
        rows.append((width, 0, None, initial))
        block_loss, n = 0.0, 0
        for step, starts in enumerate(train_starts, 1):
            x, y = batch_windows(train, starts, context)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_on(model, x, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            block_loss += loss.item()
            n += 1
            if step % 50 == 0 or step == args.steps:
                final = evaluate(model)
                rows.append((width, step, block_loss / n, final))
                block_loss, n = 0.0, 0
                print(f"width={width} step={step}/{args.steps} val={final:.5f} "
                      f"elapsed={time.monotonic()-start:.1f}s", flush=True)
        models.append(dict(width=width, n_params=sum(p.numel() for p in model.parameters()),
                           initial_val_loss=initial, final_val_loss=final,
                           final_val_perplexity=math.exp(final),
                           elapsed_seconds=time.monotonic() - start))

    with (args.output / "scaling_curve.csv").open("w", encoding="utf-8", newline="") as file:
        csv.writer(file).writerows([("width", "step", "train_loss", "val_loss"), *rows])
    evidence = dict(steps=args.steps, batch=batch, context=context, n_layers=layers,
                    n_heads=heads, learning_rate=lr, init_seed=SEED, windows_seed=SEED + 1,
                    train_tokens=train.numel(), val_tokens=val.numel(), val_windows=20,
                    target_tokens_per_model=args.steps * batch * context,
                    bpe_merges=len(merges), bpe_sha256=hashlib.sha256(bpe_bytes).hexdigest(),
                    device=str(device), threads=args.threads, torch_version=str(torch.__version__),
                    models=models)
    (args.output / "scaling_summary.json").write_text(
        json.dumps(evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4.7), layout="constrained")
    for color, entry in zip(("#3063AC", "#C64F36", "#268262"), models):
        width = entry["width"]
        points = [(row[1], row[3]) for row in rows if row[0] == width]
        xs, ys = zip(*points)
        ax.plot(xs, ys, label=f"d_model = {width}", color=color, marker="o",
                markersize=4, linewidth=2)
    ax.set(title="Влияние ширины декодера на ошибку валидации",
           xlabel="Шаг оптимизации", ylabel="Средняя кросс-энтропия, нат/токен")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.savefig(args.output / "scaling_val_loss.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
