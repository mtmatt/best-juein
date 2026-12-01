#!/usr/bin/env python3
"""Does the user's own typing history (個人詞頻) improve abbreviated Zhuyin input?

Two steps, so the slow LM pass runs once and every weighting is tried offline:

  dump     For every word of the user's messages (time order), record the
           candidates of each refinement step and their LM scores given the
           preceding text. Slow: runs the LM.
  analyze  Replay the messages in order. A personal unigram and bigram count is
           learned online, from every word committed before the current one, as
           an IME would. Weights are tuned on the older half and reported on the
           newer half. Fast: no LM.

A candidate's score, higher first (ties go against the target):
  lm-scored : lm + λ·log(occ) + μ·log(1 + personal count) + ν·log(1 + bigram count)
  otherwise : below every LM-scored one, by λ'·log(occ) + μ·... + ν·...
A word in the lexicon but with no corpus frequency is a candidate only once the
user has typed it before. The LM scores the top-K by corpus frequency of each
step plus every word the user has typed before.

Usage:
  .venv/bin/python personal_eval.py dump --messages data/personal/messages.jsonl \
      --out results/personal_dump.jsonl.gz [lexicon flags]
  .venv/bin/python personal_eval.py analyze --dump results/personal_dump.jsonl.gz \
      [lexicon flags]
"""

import argparse
import collections
import gzip
import itertools
import json
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import collision_stats as cs  # noqa: E402
import context_eval as ce  # noqa: E402
from progress import ProgressFile  # noqa: E402

DATA = "data/mcbopomofo"
SCORED_BONUS = 1e6  # puts every LM-scored candidate above every unscored one


def load_lexicon(args):
    occ = cs.load_occ(args.occ)
    readings = cs.load_readings(args.mappings, args.base)
    return occ, readings


# ---------------------------------------------------------------- dump


def dump(args):
    occ, readings = load_lexicon(args)
    sim = cs.Simulator(readings, occ, args.page)
    older, newer = ce.read_messages(args.messages, ce.make_segmenter(readings, occ))
    if args.limit:  # a quick trial: that many messages from each half
        older, newer = older[: args.limit], newer[: args.limit]
    sents = older + newer

    # Words of the corpus with no corpus frequency: the index leaves them out,
    # but they become candidates once the user has typed them.
    vocab = {f for s in sents for f, _ in s if f in readings}
    extra_index = collections.defaultdict(list)
    for word in vocab:
        if occ.get(word, 0) <= 0:
            for r in readings[word]:
                extra_index[tuple(s[0] for s in r)].append((word, r))

    lm = ce.ContextLM(args.model, args.chunk, args.mlx_cache_mb)
    total = ce.count_targets(sents, readings)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with ProgressFile("personal_eval", "personal_eval dump", total, "詞") as progress, gzip.open(
        args.out, "wt", encoding="utf-8"
    ) as out:
        out.write(json.dumps({"meta": {"half": len(older), "messages": len(sents)}}) + "\n")
        done = 0
        prev_text = ""
        for mi, sent in enumerate(sents):
            lm.reset(prev_text)
            prev_word = None
            for form, space in sent:
                if all(map(cs.is_cjk, form)) and form in readings:
                    rec = dump_word(form, readings[form], lm, sim, extra_index, vocab, args.top_k)
                    rec.update(msg=mi, prev=prev_word)
                    out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    done += 1
                    progress.update(done, detail=f"訊息 {mi + 1}/{len(sents)}")
                    prev_word = form
                else:
                    prev_word = None
                lm.feed(form + (" " if space else ""))
            prev_text = ce.sentence_text(sent)
            if len(sim._cache) > ce.MAX_CACHED_ENTRIES:
                sim._cache.clear()
    print(f"{done} 個詞 → {args.out}", file=sys.stderr)


def dump_word(form, reading_list, lm, sim, extra_index, vocab, top_k):
    reading = reading_list[0]
    key0 = tuple(s[0] for s in reading)
    steps = cs.Simulator.prefix_steps(reading[-1])

    last = {}  # phrase -> last step it is still a candidate at
    step_sets = []
    for k, typed in enumerate(steps):
        cands = set(sim.candidates(key0, typed))
        cands.update(
            p for p, r in extra_index.get(key0, ()) if cs.is_subsequence(typed, r[-1])
        )
        cands.add(form)
        for p in cands:
            last[p] = k
        step_sets.append(cands)

    topk = set()
    for cands in step_sets:
        order = sorted(cands, key=lambda p: (-sim.occ.get(p, 0), p == form))
        topk.update(order[:top_k])
    names = sorted(topk | (step_sets[0] & vocab))
    scores = lm.score(names)
    return {
        "form": form,
        "steps": len(steps),
        "last": last,
        "lm": {p: round(s, 3) for p, s in zip(names, scores)},
        "topk": sorted(topk),
    }


# ---------------------------------------------------------------- analyze


def configs():
    out = [("uni", None, 1.0, 0.0, 0.0)]
    for mu, nu in itertools.product([1, 2, 4], [0, 1, 2]):
        out.append((f"uni+個人 μ={mu} ν={nu}", None, 1.0, mu, nu))
    for lam, mu, nu in itertools.product([0, 0.5], [0, 1, 2, 4], [0, 1, 2]):
        out.append((f"lm λ={lam} μ={mu} ν={nu}", "lm", lam, mu, nu))
    # Cache LM: mix probabilities instead of adding log scores, so a confident
    # LM is not overridden by a word merely typed before.
    #   P = (1-α-β)·P_lm(w | context) + α·P_personal(w) + β·P_personal(w | prev)
    for lam, alpha, beta in itertools.product(
        [0, 0.5], [0.02, 0.05, 0.1, 0.2, 0.3, 0.5], [0, 0.05, 0.1, 0.2]
    ):
        out.append((f"mix λ={lam} α={alpha} β={beta}", "mix", lam, alpha, beta))
    return out


def analyze(args):
    import numpy as np

    occ, _ = load_lexicon(args)
    with gzip.open(args.dump, "rt", encoding="utf-8") as f:
        meta = json.loads(f.readline())["meta"]
        records = [json.loads(line) for line in f]
    cfgs = configs()
    counts = collections.Counter()
    bigrams = collections.Counter()
    committed = 0
    results = {"dev": [], "test": []}

    for rec in records:
        target, prev = rec["form"], rec["prev"]
        topk = set(rec["topk"])
        active = [
            p for p in rec["last"] if p == target or occ.get(p, 0) > 0 or counts[p] > 0
        ]
        ti = active.index(target)
        last = np.array([rec["last"][p] for p in active])
        u = np.array([math.log(occ[p]) if occ.get(p, 0) > 0 else math.log(0.5) for p in active])
        pers = np.array([math.log1p(counts[p]) for p in active])
        bi = np.array([math.log1p(bigrams[(prev, p)]) if prev else 0.0 for p in active])
        lm_ok = np.array([p in rec["lm"] and (p in topk or counts[p] > 0) for p in active])
        lm = np.array([rec["lm"].get(p, 0.0) for p in active])
        p_lm = np.exp(lm)
        p_uni = np.array([counts[p] / committed if committed else 0.0 for p in active])
        prev_n = counts[prev] if prev else 0
        p_bi = np.array([bigrams[(prev, p)] / prev_n if prev_n else 0.0 for p in active])

        ranks = {}
        for name, kind, lam, mu, nu in cfgs:
            if kind == "mix":
                alpha, beta = mu, nu
                mixed = (1 - alpha - beta) * p_lm + alpha * p_uni + beta * p_bi
                score = np.where(lm_ok, SCORED_BONUS + np.log(mixed) + lam * u, u)
            elif kind == "lm":
                base = mu * pers + nu * bi
                score = np.where(lm_ok, SCORED_BONUS + lm + lam * u + base, u + base)
            else:
                score = lam * u + mu * pers + nu * bi
            beats = score >= score[ti]
            beats[ti] = False
            rs = []
            for k in range(rec["steps"]):
                r = 1 + int(np.count_nonzero(beats & (last >= k)))
                rs.append(r)
                if r == 1:
                    break
            ranks[name] = rs

        split = "dev" if rec["msg"] < meta["half"] else "test"
        results[split].append(
            {
                "form": target,
                "group": ce.group_of(len(target)),
                "steps": rec["steps"],
                "ranks": ranks,
                "seen": counts[target],
            }
        )
        counts[target] += 1
        committed += 1
        if prev:
            bigrams[(prev, target)] += 1

    report(results, cfgs, args.page, args.examples)


def report(results, cfgs, page, n_examples):
    dev, test = results["dev"], results["test"]

    def cost(recs, name):
        return ce.metrics(recs, name, page)["全部"]["greedy"] / max(1, len(recs))

    names = [c[0] for c in cfgs]
    dev_cost = {n: cost(dev, n) for n in names}
    best_uni = min((n for n in names if n.startswith("uni+")), key=dev_cost.get)
    best_lm = min((n for n in names if n.startswith("lm") and "μ=0 ν=0" in n), key=dev_cost.get)
    best_add = min((n for n in names if n.startswith("lm")), key=dev_cost.get)
    best_mix = min((n for n in names if n.startswith("mix")), key=dev_cost.get)

    print(f"dev（較舊 {len(dev)} 詞）平均額外按鍵，前 10 名：")
    for n in sorted(names, key=dev_cost.get)[:10]:
        print(f"  {n:<24} {dev_cost[n]:.3f}")
    for n in (best_lm, best_add, best_mix):
        print(f"  {n:<24} {dev_cost[n]:.3f}（該類最佳）")
    print(f"  {'uni':<24} {dev_cost['uni']:.3f}（只看詞頻）")
    print()

    shown = ["uni", best_uni, best_lm, best_add, best_mix]
    rows = {n: ce.metrics(test, n, page) for n in dict.fromkeys(shown)}
    ce.print_table(f"test 結果（較新 {len(test)} 詞；個人詞頻從所有更早的訊息線上累積）", rows, page)

    seen = [r for r in test if r["seen"] > 0]
    unseen = [r for r in test if r["seen"] == 0]
    print("依「這個詞之前打過沒」拆開（全部詞，只打首注音的首選命中）：")
    for label, recs in [("打過", seen), ("沒打過", unseen)]:
        line = "  ".join(
            f"{n}: {ce.pct(ce.metrics(recs, n, page)['全部']['top1'], len(recs))}"
            for n in dict.fromkeys(shown)
        )
        print(f"  {label}（{len(recs)} 詞）  {line}")
    print()

    rng = random.Random(0)
    for personal in (best_add, best_mix):
        fixed = [r for r in test if r["ranks"][best_lm][0] > 1 and r["ranks"][personal][0] == 1]
        broke = [r for r in test if r["ranks"][best_lm][0] == 1 and r["ranks"][personal][0] > 1]
        print(f"{personal} 相對 {best_lm}：修正 {len(fixed)} 詞，弄錯 {len(broke)} 詞")
        for title, pool in [("修正", fixed), ("弄錯", broke)]:
            sample = rng.sample(pool, min(n_examples, len(pool)))
            print(f"  {title}：" + "、".join(f"{r['form']}（之前打過 {r['seen']} 次）" for r in sample))
        print()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("dump", "analyze"):
        p = sub.add_parser(name)
        p.add_argument("--mappings", default=f"{DATA}/BPMFMappings.txt")
        p.add_argument("--base", default=f"{DATA}/BPMFBase.txt")
        p.add_argument("--occ", default=f"{DATA}/phrase.occ")
        p.add_argument("--page", type=int, default=9)
    d = sub.choices["dump"]
    d.add_argument("--messages", required=True)
    d.add_argument("--out", required=True)
    d.add_argument("--model", default="Qwen/Qwen3-0.6B-Base")
    d.add_argument("--top-k", type=int, default=50)
    d.add_argument("--chunk", type=int, default=64)
    d.add_argument("--mlx-cache-mb", type=int, default=512)
    d.add_argument("--limit", type=int, default=0, help="messages per half (0 = all)")
    a = sub.choices["analyze"]
    a.add_argument("--dump", required=True)
    a.add_argument("--examples", type=int, default=12)
    args = ap.parse_args()
    dump(args) if args.cmd == "dump" else analyze(args)


if __name__ == "__main__":
    main()
