"""Дополнительные эксперименты с Qwen3-0.6B-Base.

Пример: python pt02/qwen_bonus.py --output /tmp/qwen_results
Скрипт загружает модель отдельно и не меняет обязательные артефакты.
"""
import argparse
import csv
import json
import math
import statistics
import time
from pathlib import Path

import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from run import load_corpus

MODEL = "Qwen/Qwen3-0.6B-Base"
PROMPT = "Князь Андрей вошел в комнату и"


@torch.inference_mode()
def score(model, tokenizer, prefix_word, words, chunk_length=256):
    content = prefix_word + " " + " ".join(words)
    encoded = tokenizer(content, add_special_tokens=False, return_offsets_mapping=True,
                        return_tensors="pt")
    ids = encoded.input_ids
    offsets = encoded.offset_mapping[0].tolist()
    # Отложенный текст начинается с границы после последнего слова train.
    # Начальный пробел относится к отложенной части, а не к префиксу.
    prefix_length = next(i for i, (_, end) in enumerate(offsets) if end > len(prefix_word))
    if prefix_length < 1 or offsets[prefix_length][0] < len(prefix_word):
        raise ValueError("Токенизация пересекла границу обучающего префикса")
    total, cache = 0.0, None
    # В каждом блоке предсказываем следующие токены, включая первый токен
    # следующего блока. Префикс даёт контекст, но не оценивается.
    for start in range(0, ids.size(1) - 1, chunk_length):
        end = min(start + chunk_length, ids.size(1) - 1)
        out = model(ids[:, start:end], past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        target_start = max(start + 1, prefix_length)
        if target_start <= end:
            total += F.cross_entropy(out.logits[0, target_start-start-1:],
                                     ids[0, target_start:end+1], reduction="sum").item()
    nats_per_word = total / len(words)
    return dict(model=MODEL, tokens=ids.numel() - prefix_length, nats_total=total,
                nats_per_word=nats_per_word, ppl_per_word=math.exp(nats_per_word))


@torch.inference_mode()
def greedy(model, prompt_ids, max_new_tokens, eos_ids, use_cache):
    seq = prompt_ids
    step_ids = prompt_ids
    past = None
    new_ids = []
    for _ in range(max_new_tokens):
        if use_cache:
            out = model(step_ids, use_cache=True, past_key_values=past, logits_to_keep=1)
            past = out.past_key_values
        else:
            out = model(seq, use_cache=False, logits_to_keep=1)
        step_ids = out.logits[:, -1:].argmax(dim=-1)
        nxt = step_ids.item()
        new_ids.append(nxt)
        if nxt in eos_ids:
            break
        if not use_cache:
            seq = torch.cat((seq, step_ids), dim=1)
    return new_ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default=MODEL, help="HF id или локальная папка весов")
    parser.add_argument("--output", type=Path, default=Path("qwen_results"))
    parser.add_argument("--words", type=int, default=2000)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--score-only", action="store_true", help="пропустить генерацию и замеры")
    parser.add_argument("--merge-eval", type=Path, help="явно добавить точку Qwen в готовый eval.json")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    corpus = load_corpus()
    split = len(corpus) * 9 // 10
    validation = corpus[split:]
    if not 1 <= args.words <= len(validation):
        parser.error("--words выходит за размер отложенной выборки")
    if args.merge_eval:
        evaluation = json.loads(args.merge_eval.read_text(encoding="utf-8"))
        if evaluation.get("words") != args.words:
            parser.error("--words должно совпадать с полем words готового eval.json")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    model = AutoModelForCausalLM.from_pretrained(args.model_path, dtype=torch.float32).eval()
    args.output.mkdir(parents=True, exist_ok=True)

    def save(name, value):
        (args.output / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n",
                                       encoding="utf-8")

    if not args.score_only:
        prompt_ids = tokenizer(PROMPT, return_tensors="pt").input_ids
        eos = model.generation_config.eos_token_id
        eos = set(eos if isinstance(eos, list) else ([] if eos is None else [eos]))
        with torch.inference_mode():
            reference = model.generate(prompt_ids, do_sample=False, max_new_tokens=30,
                                       pad_token_id=tokenizer.eos_token_id)
        ref_ids = reference[0, prompt_ids.size(1):].tolist()
        ours_ids = greedy(model, prompt_ids, 30, eos, use_cache=True)
        save("greedy_check.json", dict(model=MODEL, prompt=PROMPT, prompt_ids=prompt_ids[0].tolist(),
                                      ours_ids=ours_ids, hf_ids=ref_ids, match=ours_ids == ref_ids))
        print("Parity:", ours_ids == ref_ids, "tokens:", len(ours_ids), flush=True)
        if ours_ids != ref_ids:
            raise RuntimeError("Ручная генерация не совпала с эталоном")

        # Прогрев без кэша. Медиана трех измерений каждого режима на одних токенах.
        greedy(model, prompt_ids, 5, eos, use_cache=False)
        times = {True: [], False: []}
        for _ in range(3):
            for cached in (True, False):
                start = time.perf_counter()
                ids = greedy(model, prompt_ids, 30, eos, use_cache=cached)
                times[cached].append(time.perf_counter() - start)
                if ids != ref_ids:
                    raise RuntimeError("При измерении получилась другая последовательность")
        with (args.output / "speed.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(("mode", "new_tokens", "seconds", "tokens_per_second"))
            for cached, mode in [(True, "cache"), (False, "no_cache")]:
                seconds = statistics.median(times[cached])
                writer.writerow((mode, len(ours_ids), seconds, len(ours_ids) / seconds))
        print("Timing complete", flush=True)

    observed = validation[:args.words]
    qwen = score(model, tokenizer, corpus[split - 1], observed)
    save("qwen_eval.json", dict(words=len(observed), qwen=qwen))
    if args.merge_eval:
        evaluation["qwen"] = qwen
        args.merge_eval.write_text(json.dumps(evaluation, ensure_ascii=False, indent=2) + "\n",
                                   encoding="utf-8")
    print(qwen, flush=True)


if __name__ == "__main__":
    main()
