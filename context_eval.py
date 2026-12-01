#!/usr/bin/env python3
"""Measure how much preceding text (前文) helps abbreviated Zhuyin input.

Same input model as collision_stats.py: for every word of a real sentence the
user types the first Zhuyin symbol of each character, then adds symbols of the
last character until the word is the top candidate, else picks it from a list.

Candidates are ranked three ways and compared:
  unigram  : corpus frequency only (what collision_stats.py measured)
  lm       : log P(candidate | preceding text) from a small causal LM
  lm+λ·uni : the two combined; λ is chosen on the dev split, reported on test

Only the top-K candidates (by frequency) of each refinement step are scored by
the LM, as a real IME would have to; the rest stay behind them in frequency
order. Context is the previous sentence plus the current sentence so far.

Eval text: UD_Chinese-GSD (Traditional Chinese Wikipedia, word-segmented).

Usage:
  .venv/bin/python context_eval.py --mappings .../BPMFMappings.txt \
      --base .../BPMFBase.txt --occ .../phrase.occ \
      --dev .../zh_gsd-ud-dev.conllu --test .../zh_gsd-ud-test.conllu
"""

import argparse
import collections
import math
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import collision_stats as cs  # noqa: E402
from progress import ProgressFile  # noqa: E402

LAMBDAS = [0.0, 0.25, 0.5, 1.0]
MAX_CACHED_ENTRIES = 50_000
GROUPS = ["1", "2", "3", "4+"]


def read_conllu(path):
    """List of sentences; each sentence is a list of (form, space_after)."""
    sents, words = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                if words:
                    sents.append(words)
                    words = []
                continue
            if line.startswith("#"):
                continue
            cols = line.split("\t")
            if "-" in cols[0] or "." in cols[0]:  # multiword / empty nodes
                continue
            words.append((cols[1], "SpaceAfter=No" not in cols[9]))
    if words:
        sents.append(words)
    return sents


def make_segmenter(readings, occ, max_len=8):
    """Max-probability word segmentation over the lexicon (unigram), as an IME would."""
    total = sum(c for c in occ.values() if c > 0)
    oov_cost = math.log(0.5 / total)

    def segment(run):
        n = len(run)
        best = [0.0] + [-math.inf] * n
        back = [0] * (n + 1)
        for i in range(1, n + 1):
            for j in range(max(0, i - max_len), i):
                word = run[j:i]
                count = occ.get(word, 0)
                if count > 0 and word in readings:
                    s = math.log(count / total)
                elif i - j == 1:
                    s = oov_cost
                else:
                    continue
                if best[j] + s > best[i]:
                    best[i], back[i] = best[j] + s, j
        words, i = [], n
        while i > 0:
            words.append(run[back[i] : i])
            i = back[i]
        return words[::-1]

    return segment


def read_messages(path, segment):
    """Time-ordered JSONL messages -> (older half, newer half) of sentences."""
    import json
    import re

    runs = re.compile(r"[㐀-鿿豈-﫿]+|[^㐀-鿿豈-﫿]+")
    with open(path, encoding="utf-8") as f:
        rows = sorted((json.loads(line) for line in f), key=lambda r: r["ts"])
    sents = []
    for row in rows:
        sent = []
        for run in runs.findall(row["text"]):
            if cs.is_cjk(run[0]):
                sent.extend((w, False) for w in segment(run))
            else:
                sent.append((run, False))
        sents.append(sent)
    half = len(sents) // 2
    return sents[:half], sents[half:]


def sentence_text(sent):
    return "".join(form + (" " if space else "") for form, space in sent).strip()


class ContextLM:
    """Causal LM holding a KV cache of the context; scores many candidates at once."""

    def __init__(self, model_id, chunk, cache_limit_mb):
        import resource

        import mlx.core as mx

        # mlx_lm raises the open-file limit to (2048, 4096) on import, which
        # fails in a shell whose hard limit is lower; clamp it to that limit.
        hard = resource.getrlimit(resource.RLIMIT_NOFILE)[1]
        set_limit = resource.setrlimit

        def clamped(which, limits):
            if which == resource.RLIMIT_NOFILE and hard != resource.RLIM_INFINITY:
                limits = tuple(min(x, hard) for x in limits)
            return set_limit(which, limits)

        resource.setrlimit = clamped
        try:
            from mlx_lm import load
        finally:
            resource.setrlimit = set_limit

        # MLX keeps freed GPU buffers for reuse; uncapped, that pool grows with
        # every new batch shape and pushes the machine into swap.
        mx.set_cache_limit(cache_limit_mb * 1024 * 1024)
        self.mx = mx
        self.model, self.tokenizer = load(model_id)
        self.chunk = chunk
        self.cache = None
        self.last_logprobs = None
        self._ids = {}

    def encode(self, text):
        ids = self._ids.get(text)
        if ids is None:
            ids = self.tokenizer.encode(text, add_special_tokens=False)
            self._ids[text] = ids
        return ids

    def _head(self, h):
        m = self.model
        if m.args.tie_word_embeddings:
            return m.model.embed_tokens.as_linear(h)
        return m.lm_head(h)

    def _log_softmax(self, logits):
        logits = logits.astype(self.mx.float32)
        return logits - self.mx.logsumexp(logits, axis=-1, keepdims=True)

    def reset(self, text):
        from mlx_lm.models.cache import make_prompt_cache

        self.cache = make_prompt_cache(self.model)
        self.feed(text or "\n")  # the base model needs at least one token

    def feed(self, text):
        ids = self.encode(text)
        if not ids:
            return
        h = self.model.model(self.mx.array([ids]), cache=self.cache)
        self.last_logprobs = self._log_softmax(self._head(h[0, -1]))
        self.mx.eval(self.last_logprobs)

    def _expanded_cache(self, batch):
        from mlx_lm.models.cache import KVCache

        mx = self.mx
        out = []
        for c in self.cache:
            keys, values, offset = c.state
            kc = KVCache()
            kc.state = (
                mx.repeat(keys[..., :offset, :], batch, axis=0),
                mx.repeat(values[..., :offset, :], batch, axis=0),
                offset,
            )
            out.append(kc)
        return out

    def _select_rows(self, cache, rows):
        """A batch cache holding, in order, the given rows of `cache`."""
        from mlx_lm.models.cache import KVCache

        mx = self.mx
        out = []
        for c in cache:
            keys, values, offset = c.state
            kc = KVCache()
            kc.state = (
                mx.take(keys[..., :offset, :], rows, axis=0),
                mx.take(values[..., :offset, :], rows, axis=0),
                offset,
            )
            out.append(kc)
        return out

    def score_tree(self, phrases):
        """score(), computed over a trie of the phrases' tokens.

        Phrases sharing a token prefix (可能, 可逆) share its forward pass: each
        level feeds one token per distinct prefix, so the context is copied
        once per prefix instead of once per phrase, and nothing is padded.
        """
        mx = self.mx
        seqs = [self.encode(p) for p in phrases]
        scores = self.last_logprobs[mx.array([s[0] for s in seqs])].tolist()
        prefixes = sorted({tuple(s[:1]) for s in seqs if len(s) > 1})
        cache = self._expanded_cache(len(prefixes)) if prefixes else None
        depth = 1
        while prefixes:
            row = {p: i for i, p in enumerate(prefixes)}
            h = self.model.model(mx.array([[p[-1]] for p in prefixes]), cache=cache)
            lp = self._log_softmax(self._head(h[:, 0, :]))  # one row per prefix
            need = [(i, row[tuple(s[:depth])], s[depth]) for i, s in enumerate(seqs) if len(s) > depth]
            got = lp[mx.array([r for _, r, _ in need]), mx.array([t for _, _, t in need])].tolist()
            for (i, _, _), value in zip(need, got):
                scores[i] += value
            longer = sorted({tuple(s[: depth + 1]) for s in seqs if len(s) > depth + 1})
            if longer:
                cache = self._select_rows(cache, mx.array([row[p[:-1]] for p in longer]))
            prefixes = longer
            depth += 1
        return scores

    def first_token(self, phrases):
        """(log P(first token | context), token count) for each phrase.

        Free once the context is fed: the first token's log-probability is
        exact for a one-token phrase and an upper bound of score() for longer
        ones, since each further token only lowers it.
        """
        seqs = [self.encode(p) for p in phrases]
        firsts = self.last_logprobs[self.mx.array([s[0] for s in seqs])].tolist()
        return firsts, [len(s) for s in seqs]

    def score(self, phrases):
        """log P(phrase | context) for each phrase (sum over its tokens)."""
        mx = self.mx
        seqs = [self.encode(p) for p in phrases]
        scores = self.last_logprobs[mx.array([s[0] for s in seqs])].tolist()
        multi = [i for i, s in enumerate(seqs) if len(s) > 1]
        for start in range(0, len(multi), self.chunk):
            rows = multi[start : start + self.chunk]
            width = max(len(seqs[i]) for i in rows) - 1
            inputs, targets, mask = [], [], []
            for i in rows:
                s = seqs[i]
                pad = width - (len(s) - 1)
                inputs.append(s[:-1] + [0] * pad)  # right padding: causal, harmless
                targets.append(s[1:] + [0] * pad)
                mask.append([1.0] * (len(s) - 1) + [0.0] * pad)
            h = self.model.model(
                mx.array(inputs), cache=self._expanded_cache(len(rows))
            )
            lp = self._log_softmax(self._head(h))
            picked = mx.take_along_axis(lp, mx.array(targets)[..., None], axis=-1)
            extra = (picked[..., 0] * mx.array(mask)).sum(axis=1).tolist()
            for i, e in zip(rows, extra):
                scores[i] += e
        return scores


def group_of(n):
    return str(n) if n < 4 else "4+"


def unigram_score(count):
    return math.log(count) if count > 0 else -1e9


def count_targets(sents, readings):
    return sum(
        1
        for sent in sents
        for form, _ in sent
        if all(map(cs.is_cjk, form)) and form in readings
    )


def evaluate(sents, lm, sim, readings, top_k, page, log_every, label, progress=None, offset=0):
    """Per evaluated word: ranks at each refinement step for every method."""
    methods = ["unigram"] + [f"lm+{lam}" for lam in LAMBDAS]
    records = []
    oov = 0
    prev_text = ""
    t0 = time.time()
    for si, sent in enumerate(sents):
        lm.reset(prev_text)
        context = prev_text
        for form, space in sent:
            text = form + (" " if space else "")
            if all(map(cs.is_cjk, form)):
                if form in readings:
                    records.append(
                        score_word(form, readings[form], context, lm, sim, top_k, methods)
                    )
                    if progress:
                        progress.update(offset + len(records), detail=label)
                else:
                    oov += 1
            lm.feed(text)
            context += text
        prev_text = sentence_text(sent)
        # Bound the Python-side caches; they only save recomputation.
        if len(sim._cache) > MAX_CACHED_ENTRIES:
            sim._cache.clear()
        if len(lm._ids) > MAX_CACHED_ENTRIES:
            lm._ids.clear()
        if log_every and (si + 1) % log_every == 0:
            mx = lm.mx
            print(
                f"[{label}] {si + 1}/{len(sents)} sentences, {len(records)} words, "
                f"{time.time() - t0:.0f}s, MLX active {mx.get_active_memory() >> 20} MB, "
                f"cache {mx.get_cache_memory() >> 20} MB, peak {mx.get_peak_memory() >> 20} MB",
                file=sys.stderr,
            )
    return records, oov, methods


def score_word(form, reading_list, context, lm, sim, top_k, methods):
    reading = reading_list[0]  # assume the first-listed reading is typed
    key0 = tuple(s[0] for s in reading)
    steps = cs.Simulator.prefix_steps(reading[-1])

    cand_sets = []
    for typed in steps:
        cands = dict(sim.candidates(key0, typed))
        cands.setdefault(form, sim.occ.get(form, 0))
        cand_sets.append(cands)

    # Pessimistic: the target sorts last among equal counts.
    to_score = set()
    for cands in cand_sets:
        order = sorted(cands, key=lambda p: (-cands[p], p == form))
        to_score.update(order[:top_k])
    names = sorted(to_score)
    lm_scores = dict(zip(names, lm.score(names)))

    def make_key(method):
        if method == "unigram":
            return lambda p: (unigram_score(sim.occ.get(p, 0)),)
        lam = float(method.split("+")[1])

        def key(p):
            u = unigram_score(sim.occ.get(p, 0))
            if p in lm_scores:
                return (1, lm_scores[p] + lam * max(u, -50.0))
            return (0, u)

        return key

    ranks = {}
    top_pick = {}
    for method in methods:
        key = make_key(method)
        cache = {p: key(p) for p in cand_sets[0]}
        mine = cache[form]
        rs = []
        for cands in cand_sets:  # each step's set is a subset of the previous
            r = 1 + sum(1 for p in cands if p != form and cache[p] >= mine)
            rs.append(r)
            if r == 1:
                break  # ranks never get worse as the set shrinks
        ranks[method] = rs
        top_pick[method] = max(cand_sets[0], key=lambda p: (cache[p], p != form))

    return {
        "form": form,
        "group": group_of(len(form)),
        "steps": len(steps),
        "context": context[-24:],
        "ranks": ranks,
        "top": top_pick,
    }


def metrics(records, method, page):
    select = lambda r: 0 if r == 1 else 1 + (r - 1) // page  # noqa: E731
    out = {g: collections.Counter() for g in GROUPS + ["2+", "全部"]}
    for rec in records:
        rs = rec["ranks"][method]
        r0, rlast = rs[0], rs[-1]
        resolved = rlast == 1
        greedy = len(rs) - 1 if resolved else rec["steps"] - 1 + select(rlast)
        oracle = min(i + select(r) for i, r in enumerate(rs))
        if not resolved:  # unresolved: refining all the way is also an option
            oracle = min(oracle, rec["steps"] - 1 + select(rlast))
        groups = [rec["group"], "全部"] + (["2+"] if rec["group"] != "1" else [])
        for g in groups:
            st = out[g]
            st["n"] += 1
            st["top1"] += r0 == 1
            st["topP"] += r0 <= page
            st["top1_1"] += (rs[1] if len(rs) > 1 else r0) == 1
            st["unresolved"] += not resolved
            st["greedy"] += greedy
            st["oracle"] += oracle
    return out


def pct(a, b):
    return f"{100 * a / b:5.1f}%" if b else "  —  "


def avg(a, b):
    return f"{a / b:5.2f}" if b else "  — "


def print_table(title, rows_by_method, page):
    cols = GROUPS + ["2+", "全部"]
    print(title)
    print(f"{'':<30}" + "".join(f"{c + ('字' if c[0].isdigit() else ''):>9}" for c in cols))
    first = next(iter(rows_by_method.values()))
    print(f"{'評測詞數':<30}" + "".join(f"{first[c]['n']:>9}" for c in cols))
    lines = [
        ("只打首注音：首選命中", lambda s: pct(s["top1"], s["n"])),
        (f"只打首注音：前 {page} 名", lambda s: pct(s["topP"], s["n"])),
        ("補 1 個注音後首選命中", lambda s: pct(s["top1_1"], s["n"])),
        ("補完整個字仍非首選", lambda s: pct(s["unresolved"], s["n"])),
        ("平均額外按鍵：依序補注音", lambda s: avg(s["greedy"], s["n"])),
        ("平均額外按鍵：最佳策略", lambda s: avg(s["oracle"], s["n"])),
    ]
    for label, fn in lines:
        print(label)
        for method, st in rows_by_method.items():
            print(f"  {method:<28}" + "".join(f"{fn(st[c]):>9}" for c in cols))
    print()


def print_examples(records, base, best, n, seed=0):
    rng = random.Random(seed)
    two = [r for r in records if r["group"] == "2"]
    fixed = [r for r in two if r["ranks"][base][0] > 1 and r["ranks"][best][0] == 1]
    broke = [r for r in two if r["ranks"][base][0] == 1 and r["ranks"][best][0] > 1]
    missed = [r for r in two if r["ranks"][best][0] > 1]
    for title, pool, shown in [
        (f"前文修正的例子（{base} 錯、{best} 對）", fixed, base),
        (f"前文弄錯的例子（{base} 對、{best} 錯）", broke, best),
        (f"{best} 仍然猜錯的例子", missed, best),
    ]:
        print(f"{title}：共 {len(pool)} 個二字詞")
        for r in rng.sample(pool, min(n, len(pool))):
            ctx = r["context"].replace("\n", " ")
            print(f"  …{ctx}【{r['form']}】  {shown} 首選：{r['top'][shown]}")
        print()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mappings", required=True)
    ap.add_argument("--base")
    ap.add_argument("--occ", required=True)
    ap.add_argument("--dev", help="conllu used to choose λ")
    ap.add_argument("--test", help="conllu used for the report")
    ap.add_argument(
        "--messages",
        help="JSONL {ts, text} instead of conllu: segmented with the lexicon, "
        "older half = dev, newer half = test",
    )
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B-Base")
    ap.add_argument("--top-k", type=int, default=50, help="LM-scored candidates per step")
    ap.add_argument("--page", type=int, default=9)
    ap.add_argument("--chunk", type=int, default=64, help="LM batch size")
    ap.add_argument(
        "--mlx-cache-mb", type=int, default=512, help="cap on MLX's freed-buffer pool"
    )
    ap.add_argument("--limit", type=int, default=0, help="sentences per split (0 = all)")
    ap.add_argument("--examples", type=int, default=8)
    args = ap.parse_args()

    occ = cs.load_occ(args.occ)
    readings = cs.load_readings(args.mappings, args.base)
    sim = cs.Simulator(readings, occ, args.page)
    lm = ContextLM(args.model, args.chunk, args.mlx_cache_mb)

    if args.messages:
        splits = dict(zip(["dev", "test"], read_messages(args.messages, make_segmenter(readings, occ))))
    elif args.dev and args.test:
        splits = {"dev": read_conllu(args.dev), "test": read_conllu(args.test)}
    else:
        ap.error("give --messages, or both --dev and --test")

    if args.limit:
        splits = {label: sents[: args.limit] for label, sents in splits.items()}
    total = sum(count_targets(sents, readings) for sents in splits.values())
    source = "personal" if args.messages else "ud-gsd"

    results = {}
    with ProgressFile(f"context_eval-{source}", f"context_eval ({source})", total, "詞") as progress:
        done = 0
        for label, sents in splits.items():
            records, oov, methods = evaluate(
                sents, lm, sim, readings, args.top_k, args.page, 50, label, progress, done
            )
            done += len(records)
            results[label] = (records, oov, methods)
            print(f"[{label}] {len(records)} 個詞納入評測，{oov} 個中文詞不在詞庫（略過）", file=sys.stderr)

    dev_records, _, methods = results["dev"]
    lm_methods = [m for m in methods if m != "unigram"]
    dev_cost = {
        m: metrics(dev_records, m, args.page)["全部"]["greedy"] for m in lm_methods
    }
    best = min(lm_methods, key=lambda m: dev_cost[m])
    print("dev 上各 λ 的平均額外按鍵（依序補注音，全部詞）：")
    n = len(dev_records)
    for m in lm_methods:
        print(f"  {m:<10} {dev_cost[m] / n:.3f}" + ("  ← 選用" if m == best else ""))
    print()

    test_records, oov, _ = results["test"]
    shown = ["unigram", "lm+0.0"] + ([best] if best != "lm+0.0" else [])
    rows = {m: metrics(test_records, m, args.page) for m in shown}
    print_table(
        f"test 結果（{len(test_records)} 詞，另有 {oov} 個中文詞不在詞庫）", rows, args.page
    )
    print_examples(test_records, "unigram", best, args.examples)


if __name__ == "__main__":
    main()
