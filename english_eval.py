#!/usr/bin/env python3
"""How well does the engine turn letters into English words, and at what cost to Chinese?

The older half of the user's messages seeds the personal counts and the
personal English word list; the newer half is then typed word by word with
its real preceding text:
  - each English word as its letters (Dachen keys read as letters);
  - each Chinese word as first Zhuyin symbols only.
Reported: how often the English word is first / on the first page / not in
the list at all, and how often an English word takes first place from a
Chinese word (a false alarm), with examples.

Usage: .venv/bin/python english_eval.py [--limit N]
"""

import argparse
import json
import os
import random
import re
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import collision_stats as cs  # noqa: E402
import context_eval as ce  # noqa: E402
import engine as eg  # noqa: E402
from progress import ProgressFile  # noqa: E402

TOKEN = re.compile(r"[㐀-鿿豈-﫿]+|[A-Za-z][A-Za-z0-9]*|.", re.S)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--limit", type=int, default=1500, help="Chinese words to type")
    args = ap.parse_args()

    personal = eg.PersonalModel(os.devnull + ".none")  # never saved
    engine = eg.Engine(personal)
    with open(eg.MESSAGES, encoding="utf-8") as f:
        rows = sorted((json.loads(line) for line in f), key=lambda r: r["ts"])
    older, newer = rows[: len(rows) // 2], rows[len(rows) // 2:]
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8") as tmp:
        for r in older:
            tmp.write(json.dumps(r, ensure_ascii=False) + "\n")
    engine.english = eg.load_english(tmp.name)
    os.unlink(tmp.name)
    segment = ce.make_segmenter(engine.readings, engine.occ)

    def tokens(text):
        for run in TOKEN.findall(text):
            if cs.is_cjk(run[0]):
                yield from segment(run)
            else:
                yield run

    for r in older:  # personal counts from the older half
        prev = None
        for t in tokens(r["text"]):
            if t in engine.readings:
                personal.learn(t, prev)
                prev = t
            else:
                prev = None

    progress = ProgressFile("english_eval", "english_eval", args.limit, "中文詞")
    en = {"n": 0, "top1": 0, "page": 0, "missing": 0}
    zh = {"n": 0, "stolen": 0}
    en_miss, en_low, stolen = [], [], []
    for r in newer:
        engine.set_context("")
        for t in tokens(r["text"]):
            if zh["n"] >= args.limit:
                break
            if eg.ENGLISH_WORD.fullmatch(t):
                if len(t) >= 2:
                    en["n"] += 1
                    if t.lower() not in engine.english:
                        en["missing"] += 1
                        en_miss.append(t)
                    else:
                        ranked, _ = engine.rank([eg.DACHEN[c] for c in t.lower()])
                        low = [w.lower() for w in ranked]
                        rank = low.index(t.lower()) + 1 if t.lower() in low else 0
                        en["top1"] += rank == 1
                        en["page"] += 1 <= rank <= 9
                        if rank != 1:
                            en_low.append(f"{t}（第 {rank or '—'} 名，首選 {ranked[0] if ranked else '—'}）")
                engine.commit_text(t)
            elif t in engine.readings:
                zh["n"] += 1
                symbols = [s[0] for s in engine.readings[t][0]]
                ranked, _ = engine.rank(symbols)
                if ranked and ranked[0] in engine.english.values():
                    zh["stolen"] += 1
                    stolen.append(f"{t}（{''.join(eg.KEY_OF[s] for s in symbols)} → {ranked[0]}）")
                engine.commit(t)
                progress.update(zh["n"], detail=f"英文 {en['n']} 個")
            else:
                engine.commit_text(t)
    progress.finish()

    pct = lambda a, b: f"{100 * a / b:.1f}%" if b else "—"  # noqa: E731
    print(f"英文字 {en['n']} 個：首選 {pct(en['top1'], en['n'])}，第一頁 {pct(en['page'], en['n'])}，"
          f"不在英文字表 {pct(en['missing'], en['n'])}")
    print(f"中文詞 {zh['n']} 個（只打首注音）：被英文字搶走首選 {zh['stolen']} 次（{pct(zh['stolen'], zh['n'])}）")
    rng = random.Random(0)
    for title, pool in [("不在字表", en_miss), ("英文沒排第一", en_low), ("搶走中文首選", stolen)]:
        print(f"\n{title}（{len(pool)}）：" + "、".join(rng.sample(pool, min(15, len(pool)))))


if __name__ == "__main__":
    main()
