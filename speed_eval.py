#!/usr/bin/env python3
"""Checks the engine's speed-ups and swapped-key tolerance on the user's messages.

The older half of the messages seeds the personal counts; the newer half is
typed word by word with its real preceding text.

1. Branch and bound: every keystroke is ranked twice from fresh LM scores,
   once scoring only what can reach the first page (exact_top=9) and once
   scoring every candidate exactly; the first pages must match. Reports both
   latencies.
2. Swapped keys: each word is typed (in full, and as first symbols) with one
   random adjacent pair of keys swapped; reports where the word ranks with
   swap tolerance on and off, and checks that correctly typed words rank the
   same either way.

Usage: .venv/bin/python speed_eval.py [--words N]
"""

import argparse
import os
import random
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import collision_stats as cs  # noqa: E402
import context_eval as ce  # noqa: E402
import engine as eg  # noqa: E402
from progress import ProgressFile  # noqa: E402


def stats(xs):
    q = statistics.quantiles(xs, n=20)
    return f"median {statistics.median(xs):6.1f}  p95 {q[-1]:6.1f}  max {max(xs):6.1f}"


def rank_of(word, ranked):
    return ranked.index(word) + 1 if word in ranked else None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--words", type=int, default=300)
    args = ap.parse_args()
    rng = random.Random(0)

    personal = eg.PersonalModel(os.devnull + ".none")  # never saved
    engine = eg.Engine(personal)
    older, newer = ce.read_messages(eg.MESSAGES, ce.make_segmenter(engine.readings, engine.occ))
    for sent in older:
        prev = None
        for form, _ in sent:
            if form in engine.readings:
                personal.learn(form, prev)
                prev = form
            else:
                prev = None

    pruned_ms, exact_ms, mismatches, keystrokes, top1_diff = [], [], [], 0, 0
    gaps = []  # score gap between the words a mismatch swapped
    swap = {"full": [], "first": []}  # (rank with swaps, rank without)
    correct = {"same": 0, "top1": 0, "n": 0}
    done = 0
    progress = ProgressFile("speed_eval", "speed_eval", args.words, "詞")
    for sent in newer:
        engine.set_context("")
        for form, _ in sent:
            if done >= args.words:
                break
            if not (all(map(cs.is_cjk, form)) and form in engine.readings):
                engine.commit_text(form)
                continue
            reading = engine.readings[form][0]
            first = [s[0] for s in reading]
            for i in range(1, len(first) + 1):  # 1. as typed, key by key
                keystrokes += 1
                engine._forget_scores()
                engine.exact_top = eg.EXACT_TOP
                t = time.perf_counter()
                pruned, _ = engine.rank(first[:i])
                pruned_ms.append(1000 * (time.perf_counter() - t))
                engine._forget_scores()
                engine.exact_top = None
                t = time.perf_counter()
                exact, _ = engine.rank(first[:i])
                exact_ms.append(1000 * (time.perf_counter() - t))
                if pruned[: eg.EXACT_TOP] != exact[: eg.EXACT_TOP]:
                    mismatches.append((form, "".join(first[:i]), pruned[:9], exact[:9]))
                    top1_diff += pruned[0] != exact[0]
            engine.exact_top = eg.EXACT_TOP

            on, _ = engine.rank(first)  # 2. correct typing, swaps on vs off
            engine.swaps = False
            off, _ = engine.rank(first)
            engine.swaps = True
            correct["n"] += 1
            correct["same"] += on[: eg.EXACT_TOP] == off[: eg.EXACT_TOP]
            correct["top1"] += on[:1] == off[:1]

            for style, keys in (("full", list("".join(reading))), ("first", first)):
                pairs = [j for j in range(len(keys) - 1) if keys[j] != keys[j + 1]]
                if not pairs:
                    continue
                j = rng.choice(pairs)
                typo = keys[:j] + [keys[j + 1], keys[j]] + keys[j + 2:]
                with_swaps, _ = engine.rank(typo)
                engine.swaps = False
                without, _ = engine.rank(typo)
                engine.swaps = True
                swap[style].append((rank_of(form, with_swaps), rank_of(form, without)))
            engine.commit(form)
            done += 1
            progress.update(done)
    progress.finish()

    print(f"1. {done} 詞、{keystrokes} 次按鍵")
    print(f"   只算第一頁：{stats(pruned_ms)} ms")
    print(f"   全部精算：  {stats(exact_ms)} ms")
    print(f"   第一頁不一致：{len(mismatches)} 次，其中首選不同 {top1_diff} 次")
    for m in mismatches[:5]:
        print("     ", m)
    print(f"2. 打對時，開啟換位容錯後：第一頁不變 {correct['same']}/{correct['n']}，"
          f"首選不變 {correct['top1']}/{correct['n']}")
    for style, label in (("full", "全部打完整"), ("first", "只打首注音")):
        rows = swap[style]
        if not rows:
            continue
        def share(pred, k):
            return f"{100 * sum(1 for r in rows if pred(r[k])) / len(rows):5.1f}%"
        print(f"   {label}、換錯一對（{len(rows)} 詞）：")
        for k, name in ((0, "有容錯"), (1, "無容錯")):
            print(f"     {name}：首選 {share(lambda r: r == 1, k)}，第一頁 {share(lambda r: r is not None and r <= 9, k)}，"
                  f"找不到 {share(lambda r: r is None, k)}")


if __name__ == "__main__":
    main()
