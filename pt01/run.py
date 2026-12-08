"""Биграммная модель и частотный BPE на корпусе «Война и мир»."""

import argparse
from collections import Counter, defaultdict
from heapq import heappop, heappush
from itertools import pairwise
import json
import math
from pathlib import Path
import random
import re
from urllib.request import urlopen


HERE = Path(__file__).resolve().parent
URL = ("https://raw.githubusercontent.com/nevmenandr/"
       "word2vec-russian-novels/master/books_before/WarAndPeace.txt")
END = "</w>"
SEED = 42
SECOND_URL = URL.replace("WarAndPeace.txt", "CrimeAndPunishment.txt")


def read_source(url, path):
    if not path.exists():
        with urlopen(url, timeout=60) as response:
            content = response.read()
        content.decode("utf-8-sig")
        path.write_bytes(content)
    return path.read_text(encoding="utf-8-sig").lower().replace("ё", "е")


def tokenize(text):
    return re.findall(r"[а-я]+(?:-[а-я]+)*", text)


def load_corpus():
    return tokenize(read_source(URL, HERE / "corpus.txt"))


class BigramLM:
    def fit(self, words):
        self.words = Counter(words)
        self.vocab = sorted(self.words)
        self.rows = defaultdict(Counter)
        self.contexts = Counter()
        for v, w in pairwise(words):
            self.rows[v][w] += 1
            self.contexts[v] += 1
        return self

    def prob(self, v, w, alpha=0.01):
        count = self.rows.get(v, {}).get(w, 0)
        return (count + alpha) / (self.contexts[v] + alpha * len(self.vocab))

    def logprob(self, words, alpha=0.01):
        return math.fsum(math.log(self.prob(v, w, alpha)) for v, w in pairwise(words))

    def generate(self, start, length=30, temperature=1.0, seed=SEED, alpha=0.01):
        if temperature <= 0:
            raise ValueError("Температура должна быть положительной")
        generator = random.Random(seed)
        words = [start]
        power = 1.0 / temperature
        while len(words) < length:
            row = self.rows.get(words[-1], {})
            # Общий знаменатель сглаживания сокращается при перенормировке.
            weights = [(row.get(w, 0) + alpha) ** power for w in self.vocab]
            words.append(generator.choices(self.vocab, weights=weights, k=1)[0])
        return words


def merge_pair(symbols, pair):
    result = []
    i = 0
    while i < len(symbols):
        if i + 1 < len(symbols) and (symbols[i], symbols[i + 1]) == pair:
            result.append(pair[0] + pair[1])
            i += 2
        else:
            result.append(symbols[i])
            i += 1
    return tuple(result)


def learn_bpe(frequencies, num_merges, min_frequency=2):
    weights = {word: count for word, count in frequencies.items() if count >= min_frequency}
    representations = {word: (*word, END) for word in weights}
    pair_words = defaultdict(set)
    totals = Counter()
    for word, symbols in representations.items():
        local = Counter(pairwise(symbols))
        for pair, count in local.items():
            totals[pair] += count * weights[word]
            pair_words[pair].add(word)

    # Куча может хранить устаревшие частоты.
    heap = []
    for pair, count in totals.items():
        heappush(heap, (-count, pair))
    merges = []
    for _ in range(num_merges):
        while heap:
            score, pair = heappop(heap)
            if totals[pair] > 0 and totals[pair] == -score:
                break
        else:
            raise RuntimeError("В корпусе закончились пары для BPE")
        merges.append(pair)
        changed = set()
        for word in tuple(pair_words[pair]):
            old = representations[word]
            new = merge_pair(old, pair)
            before = Counter(pairwise(old))
            after = Counter(pairwise(new))
            representations[word] = new
            freq = weights[word]
            for p in before.keys() | after.keys():
                delta = after[p] - before[p]
                if not delta:
                    continue
                totals[p] += freq * delta
                changed.add(p)
                if not after[p]:
                    pair_words[p].remove(word)
                elif not before[p]:
                    pair_words[p].add(word)
        for p in changed:
            if totals[p] > 0:
                heappush(heap, (-totals[p], p))
    return merges


def apply_bpe(word, ranks):
    symbols = list(word) + [END]
    while len(symbols) > 1:
        choices = [(ranks[p], i) for i, p in enumerate(pairwise(symbols)) if p in ranks]
        if not choices:
            break
        _, i = min(choices)
        symbols[i:i+2] = [symbols[i] + symbols[i+1]]
    return symbols


def bpe_artifact(frequencies, merges):
    ranks = {p: i for i, p in enumerate(merges)}
    examples = {word: apply_bpe(word, ranks)
                for word in ("наполеон", "сказала", "неудовольствие")}
    chars = sum(len(word) * n for word, n in frequencies.items())
    words = sum(frequencies.values())
    token_count = sum(len(apply_bpe(word, ranks)) * n for word, n in frequencies.items())
    alphabet = set("".join(frequencies))
    vocabulary = alphabet | {END} | {a + b for a, b in merges}
    return dict(vocab_size=len(vocabulary), num_merges=len(merges), merges=merges,
                stats=dict(chars=chars, words=words, tokens_bpe=token_count,
                           tokens_per_word=token_count / words,
                           compression_vs_chars=chars / token_count),
                examples=examples)


def trigram_bonus(train, validation, bigram):
    rows = defaultdict(Counter)
    contexts = Counter()
    for a, b, c in zip(train, train[1:], train[2:]):
        rows[a, b][c] += 1
        contexts[a, b] += 1

    discount = 0.75
    backoff = {}

    def prob(a, b, c):
        context = (a, b)
        row = rows.get(context)
        if not row:
            return bigram.prob(b, c)
        if len(row) == len(bigram.vocab):
            return row[c] / contexts[context]
        if c in row:
            return (row[c] - discount) / contexts[context]
        if context not in backoff:
            # Освобождённая скидкой масса распределяется только между невстречавшимися тройками.
            remaining = 1 - math.fsum(bigram.prob(b, w) for w in row)
            backoff[context] = discount * len(row) / (contexts[context] * remaining)
        return backoff[context] * bigram.prob(b, c)

    n = len(validation) - 2
    loss = -math.fsum(math.log(prob(a, b, c))
                      for a, b, c in zip(validation, validation[1:], validation[2:])) / n
    baseline = math.exp(-bigram.logprob(validation[1:]) / n)
    rng = random.Random(SEED)
    text = ["князь", "андрей"]
    while len(text) < 30:
        a, b = text[-2:]
        weights = [prob(a, b, c) for c in bigram.vocab]
        text.append(rng.choices(bigram.vocab, weights=weights, k=1)[0])
    return dict(discount=discount, trigram_perplexity=math.exp(loss), bigram_perplexity=baseline,
                trigram_sample=" ".join(text),
                bigram_sample=" ".join(["князь", *bigram.generate("андрей", length=29)]))


def author_bonus():
    texts = {
        "толстой": read_source(URL, HERE / "corpus.txt"),
        "достоевский": read_source(SECOND_URL, HERE / "corpus_bonus.txt"),
    }
    models, validation = {}, {}
    for author, text in texts.items():
        sentences = [words for part in re.split(r"[.!?]+", text)
                     if len(words := tokenize(part)) >= 8]
        cutoff = int(0.9 * len(sentences))
        models[author] = Counter(w for sent in sentences[:cutoff] for w in sent)
        validation[author] = sentences[cutoff:]
    vocabulary = set().union(*(set(model) for model in models.values()))
    den = {a: sum(model.values()) + len(vocabulary) + 1 for a, model in models.items()}
    confusion = {actual: {predicted: 0 for predicted in models} for actual in models}
    for actual, sentences in validation.items():
        for words in sentences:
            predicted = max(models, key=lambda a: math.fsum(
                math.log((models[a][w] + 1) / den[a]) for w in words))
            confusion[actual][predicted] += 1
    accuracy = sum(row[author] for author, row in confusion.items()) / sum(
        len(sentences) for sentences in validation.values())
    return dict(corpora={"толстой": URL, "достоевский": SECOND_URL},
                min_sentence_words=8, validation_fraction=0.1, alpha=1,
                confusion=confusion, accuracy=accuracy)


def save(name, value):
    path = HERE / "artifacts" / name
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fast", action="store_true", help="200 слияний BPE вместо 1500")
    parser.add_argument("--bonus", action="store_true", help="дополнительные эксперименты")
    args = parser.parse_args()
    words = load_corpus()
    split = int(len(words) * 0.9)
    train, validation = words[:split], words[split:]
    model = BigramLM().fit(train)
    (HERE / "artifacts").mkdir(exist_ok=True)
    observed = validation[:12]
    shuffled = observed.copy()
    random.Random(SEED).shuffle(shuffled)
    save("bigram.json", dict(
        corpus=URL, words=len(words), train_words=len(train), val_words=len(validation),
        vocab_size=len(model.vocab), top20=model.words.most_common(20),
        perplexity={str(a): math.exp(-model.logprob(validation, a) / (len(validation)-1))
                    for a in (1, 0.1, 0.01)},
        likelihood=dict(sentence=" ".join(observed), shuffled=" ".join(shuffled),
                        alpha=0.01, logprob_sentence=model.logprob(observed),
                        logprob_shuffled=model.logprob(shuffled),
                        unseen_pairs_in_sentence=sum(not model.rows.get(v, {}).get(w)
                                                     for v, w in pairwise(observed))),
        generation=[dict(temperature=t, start=s, text=" ".join(model.generate(s, temperature=t, seed=SEED + (s == "она"))))
                    for t in (0.5, 1.0, 2.0) for s in ("князь", "она")],
    ))
    frequencies = Counter(words)
    count = 200 if args.fast else 1500
    merges = learn_bpe(frequencies, count)
    save("bpe.json", bpe_artifact(frequencies, merges))
    print(f"Готово: {len(words)} слов, {count} слияний BPE", flush=True)
    if args.bonus:
        large = learn_bpe(frequencies, 5000)
        sizes = {}
        for n in (300, 1500, 5000):
            data = bpe_artifact(frequencies, large[:n])
            sizes[str(n)] = dict(vocab_size=data["vocab_size"], stats=data["stats"],
                                 examples=data["examples"])
        save("bonus.json", dict(bpe_sizes=sizes, trigram=trigram_bonus(train, validation, model),
                                author_classification=author_bonus()))
        print("Бонусы: триграммы, размеры BPE и классификация авторов", flush=True)


if __name__ == "__main__":
    main()
