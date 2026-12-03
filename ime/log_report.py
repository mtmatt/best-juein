#!/usr/bin/env python3
"""Summarise the input method's typing log (data/personal/ime_log.jsonl).

Prints a Markdown report on the commits of the last N whole days (ending at
local midnight, so a daily run reports yesterday; --now ends at this moment),
next to the N days before them: how often the first candidate was the word,
how much of each word was typed (first symbol per character, mixed, or spelled
out), keys per character, how words were picked, Backspace use, latency, the
words that ranked worst, the commits redone (another word typed the same right
after: a wrong pick taken back), the commits deleted in the app right before
new input (which the daemon unlearns), and the words given up before commit
(Esc, or every symbol deleted), each with its retry (the next commit within a
minute, if it starts with the same Zhuyin symbol) and the abandon rate of each
way of typing, counting only abandons retried so. The report quotes typed
words, so keep its output private (results/ is not tracked).

With --replay, the commits and abandoned words logged with their context
(the text they were ranked after) are ranked again by the engine as it is
now, to show what a change to the ranking would have done to real typing.
It loads the LM (a few seconds) and takes about a tenth of a second a word.
The personal counts it uses already include the words being replayed, which
flatters the result a little, and the logged rank came from a ranking with
its own per-key caches and budgets: to judge a change, compare two replays,
before and after it, over the same days (consecutive contexts overlap, so a
word's replay also depends on which ones came before it).

Usage: .venv/bin/python ime/log_report.py [--days N] [--now] [--replay] [--log PATH] [--worst K]
"""

import argparse
import bisect
import collections
import functools
import glob
import json
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import engine as eg  # noqa: E402

LOG = os.path.join(eg.HERE, "data", "personal", "ime_log.jsonl")
PAGE = 4  # candidates per page (pageSize in ime/macos/InputController.swift)
PICK_KEYS = set("!@#$%^&*(")
MOVE_KEYS = {"⇥", "⇤", "↓", "↑"}
PAGE_KEYS = {"→", "←"}
RETRY_MS = 60_000  # an abandoned word's retry: the next commit within a minute
# A commit counts as redone when the next one, within this time, has the same
# Zhuyin but another word.
REDO_MS = 30_000
HOW = {"esc": "Esc", "backspace": "退格刪光", "clear": "Shift+⌫"}
SHOWN_ABANDONS = 20  # latest abandoned words listed


def lines(paths):
    for path in paths:
        try:
            with open(path, encoding="utf-8", errors="replace") as f:
                yield from f
        except FileNotFoundError:  # moved aside by a rotation meanwhile
            continue


def log_files(path, since_ms):
    """The log and those of its monthly archives (<name>-2026-11.jsonl, made
    by ime/server.py) that may hold lines from `since_ms` on, oldest first:
    from that month on, and the one before it too (in another time zone, a
    month's last hours may be later than `since_ms` here)."""
    stem, ext = os.path.splitext(path)
    since = time.strftime("%Y-%m", time.localtime(since_ms / 1000))
    months = {}
    for p in glob.glob(f"{glob.escape(stem)}-[0-9][0-9][0-9][0-9]-[0-9][0-9]{glob.escape(ext)}"):
        months[p[len(stem) + 1 : len(stem) + 8]] = p
    later = [m for m in sorted(months) if m >= since]
    earlier = [m for m in sorted(months) if m < since][-1:]
    return [months[m] for m in earlier + later] + ([path] if os.path.exists(path) else [])


def load(paths):
    """Commits (entries with a word), abandoned words, and commits taken
    back (deleted right before new input; see engine.Engine.set_context),
    each oldest first, from the log files `paths`."""
    entries, abandons, taken_back = [], [], []
    for line in lines(paths):
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(entry, dict) or not isinstance(entry.get("ts"), (int, float)):
            continue
        # The daemon logs what the front end sent: fields of the wrong
        # type are dropped rather than trusted.
        for field, kind in (("symbols", str), ("how", str), ("context", str), ("prev", str)):
            if field in entry and not isinstance(entry[field], kind):
                del entry[field]
        keys = entry.get("keys")
        if not (isinstance(keys, list) and all(isinstance(k, str) for k in keys)):
            entry["keys"] = []
        if entry.get("event") == "taken_back":
            words = entry.get("words")
            if isinstance(words, list) and words and all(isinstance(w, str) for w in words):
                taken_back.append(entry)
        elif entry.get("event") == "abandon":
            if isinstance(entry.get("symbols"), str) and entry["symbols"]:
                shown = entry.get("shown")
                if not (isinstance(shown, list) and all(isinstance(w, str) for w in shown)):
                    entry["shown"] = []
                abandons.append(entry)
        elif (
            isinstance(entry.get("word"), str)
            and entry["word"]
            and isinstance(entry.get("rank") or 0, int)
        ):
            entries.append(entry)
    entries.sort(key=lambda e: e["ts"])
    abandons.sort(key=lambda e: e["ts"])
    taken_back.sort(key=lambda e: e["ts"])
    return entries, abandons, taken_back


@functools.cache
def character_initials():
    """Character -> the first Zhuyin symbols of its readings (the lexicon's)."""
    readings = eg.cs.load_readings(
        os.path.join(eg.LEXICON, "BPMFMappings.txt"), os.path.join(eg.LEXICON, "BPMFBase.txt")
    )
    out = collections.defaultdict(set)
    for word, rs in readings.items():
        if len(word) == 1:
            out[word].update(r[0][0] for r in rs)
    return out


def first_symbols(char):
    return character_initials().get(char, set())


def retries(abandons, commits):
    """[(abandon, its retry or None)]: the commit after it within RETRY_MS,
    if that word starts with the Zhuyin the abandoned one started with (else
    the user moved on to something else, and the abandon says nothing about
    the ranking)."""
    times = [c["ts"] for c in commits]
    out = []
    for a in abandons:
        i = bisect.bisect_right(times, a["ts"])
        nxt = commits[i] if i < len(commits) and times[i] - a["ts"] <= RETRY_MS else None
        if nxt is not None and a["symbols"][0] not in first_symbols(nxt["word"][0]):
            nxt = None
        out.append((a, nxt))
    return out


def abandon_report(pairs, commits):
    print("## 放棄的輸入\n")
    if not pairs:
        print("沒有。\n")
        return
    how = collections.Counter(HOW.get(a.get("how"), "其他") for a, _ in pairs)
    print(f"共 {len(pairs)} 次（" + "、".join(f"{h} {n}" for h, n in how.most_common()) + "）。")
    retried = [(a, c) for a, c in pairs if c is not None]
    print(
        f"其中 {len(retried)} 次在一分鐘內改送出同一個注音開頭的詞，算進放棄率；"
        f"其餘 {len(pairs) - len(retried)} 次之後改打別的或沒再打，不算。\n"
    )
    given_up = collections.Counter(attempt_style(a["symbols"], c) for a, c in retried)
    done = collections.Counter(style(c) for c in commits)
    print("| 打法 | 送出 | 放棄 | 放棄率 |")
    print("| --- | --- | --- | --- |")
    for name in ("首碼", "混打", "全打"):
        n = given_up[name]
        print(f"| {name} | {done[name]} | {n} | {pct(n, done[name] + n)} |")
    if given_up[None]:
        print(f"| 無法判斷（英文等） | – | {given_up[None]} | – |")
    print()
    print(f"最近 {min(len(pairs), SHOWN_ABANDONS)} 次：\n")
    print("| 放棄的注音 | 當時第一頁 | 一分鐘內送出 | 打法 | 方式 |")
    print("| --- | --- | --- | --- | --- |")
    for a, c in pairs[-SHOWN_ABANDONS:]:
        shown = "、".join(a["shown"]) or "–"
        print(
            f"| {a['symbols']} | {shown} | {c['word'] if c else '–'} "
            f"| {attempt_style(a['symbols'], c) or '–'} | {HOW.get(a.get('how'), '其他')} |"
        )
    print()


def style(entry):
    """首碼 (one symbol per character), 全打 (every character ends in a tone),
    混打 (anything between), or None for an English term or symbols that do
    not split into one group per character."""
    if entry["word"].isascii():
        return None
    n = len(entry["word"])
    for groups, _ in eg.segmentations(list(entry.get("symbols") or ""), limit=4096):
        if len(groups) == n:
            return groups_style(groups)
    return None


def attempt_style(symbols, retry):
    """The way an abandoned word was typed. It may stop short of the word
    retyped after it, so the lowest-cost split with at most the retry's
    characters decides, the one with more characters among equals (a split
    costs more where a symbol could have joined a spelled-out syllable)."""
    if retry is not None and retry["word"].isascii():
        return None
    limit = len(retry["word"]) if retry is not None else len(symbols)
    splits = [s for s in eg.segmentations(list(symbols), limit=4096) if len(s[0]) <= limit]
    if not splits:
        return None
    groups, _ = min(splits, key=lambda s: (s[1], -len(s[0])))
    return groups_style(groups)


def groups_style(groups):
    if all(len(g) == 1 for g in groups):
        return "首碼"
    if all(eg.category(g[-1]) == 3 for g in groups):
        return "全打"
    return "混打"


def pct(part, whole):
    return f"{100 * part / whole:.1f}%" if whole else "–"


def keys_of(entry):
    return entry.get("keys") or []


def moved_highlight(keys):
    """Whether the highlight was moved or the page turned after the last
    symbol typed or deleted (either resets the highlight to the first)."""
    for key in reversed(keys):
        if key in MOVE_KEYS or key in PAGE_KEYS:
            return True
        if key == "⌫" or key in eg.DACHEN:
            return False
    return False


def redone(entries):
    """[(commit, the commit that replaced it)]: the next commit came within
    REDO_MS with the same Zhuyin but another word, so the first was a wrong
    pick taken back in the app (entries oldest first)."""
    return [
        (a, b) for a, b in zip(entries, entries[1:])
        if b["ts"] - a["ts"] <= REDO_MS and a.get("symbols") and a["symbols"] == b.get("symbols")
        and a["word"] != b["word"]
    ]


def summary(entries, wrong):
    """Display rows {metric: value}, and a Counter of how words were picked.
    `wrong`: ids of the commits redone (see redone), over the whole log."""
    n = len(entries)
    ranks = [e.get("rank") or 0 for e in entries]
    styles = collections.Counter(style(e) for e in entries)
    chars = sum(len(e["word"]) for e in entries)
    symbols = sum(len(e.get("symbols") or "") for e in entries)
    keys = sum(len(keys_of(e)) for e in entries)
    backspaces = sum(keys_of(e).count("⌫") for e in entries)
    ms = sorted(e["ms"] for e in entries if isinstance(e.get("ms"), (int, float)))
    picks = collections.Counter()
    for e in entries:
        k = keys_of(e)
        last = k[-1] if k else ""
        if last in PICK_KEYS:
            picks["Shift+數字"] += 1
        elif last == "⏎":
            picks["移動後 Enter" if moved_highlight(k) else "直接 Enter"] += 1
        else:
            picks["其他（標點或英文送出）"] += 1
    kept = [r for e, r in zip(entries, ranks) if id(e) not in wrong]
    rows = {
        "送出次數": n,
        "首選命中": pct(sum(r == 1 for r in ranks), n),
        # A redone commit is left out: the retyped word is the one that counts.
        "首選命中（扣掉誤送出）": pct(sum(r == 1 for r in kept), len(kept)),
        "誤送出後重打": n - len(kept),
        "前三名": pct(sum(1 <= r <= 3 for r in ranks), n),
        "第一頁外": pct(sum(r > PAGE for r in ranks), n),
        "首碼": pct(styles["首碼"], n),
        "混打": pct(styles["混打"], n),
        "全打": pct(styles["全打"], n),
        "無法分段（英文等）": pct(styles[None], n),
        "注音鍵／字": f"{symbols / chars:.2f}" if chars else "–",
        "總按鍵／字": f"{keys / chars:.2f}" if chars else "–",
        "退格／送出": f"{backspaces / n:.2f}" if n else "–",
        "延遲中位數 ms": f"{statistics.median(ms):.0f}" if ms else "–",
        "延遲 p95 ms": f"{p95(ms):.0f}" if ms else "–",
    }
    return rows, picks


def p95(values):
    if len(values) < 2:
        return values[0]
    return statistics.quantiles(values, n=20, method="inclusive")[-1]


def table(now, before):
    rows = ["| 指標 | 這段期間 | 前一段 |", "| --- | --- | --- |"]
    for key in now:
        rows.append(f"| {key} | {now[key]} | {before[key]} |")
    return "\n".join(rows)


def replay_report(commits, pairs, shown):
    """Ranks logged words again (see the module docstring); prints a section."""
    commits = [
        c for c in commits
        if isinstance(c.get("context"), str) and c.get("symbols") and isinstance(c.get("rank"), int)
    ]
    pairs = [(a, c) for a, c in pairs if c and isinstance(a.get("context"), str)]
    print("## 重播：用目前的排序重跑\n")
    if not commits and not pairs:
        print("沒有記下前文的紀錄可以重播。\n")
        return
    engine = eg.Engine(eg.load_personal(messages=None), use_lm=True)

    def rank_now(entry, word):
        engine.set_context(entry["context"])
        engine.prev = entry.get("prev")  # after set_context, which may clear it
        ranked, _ = engine.rank(list(entry["symbols"]))
        return ranked.index(word) + 1 if word in ranked else None

    then, now_ = [], []
    changed = []
    for c in commits:
        r = rank_now(c, c["word"])
        then.append(c["rank"])
        now_.append(r)
        if r != c["rank"]:
            changed.append((c, r))
    n = len(commits)
    if n:
        print(f"{n} 次送出（記錄時 → 現在）：\n")
        print("| 指標 | 記錄時 | 現在 |")
        print("| --- | --- | --- |")
        for label, test in (
            ("首選命中", lambda r: r == 1),
            ("第一頁", lambda r: r is not None and r <= PAGE),
            ("不在候選", lambda r: r is None),
        ):
            print(f"| {label} | {pct(sum(map(test, then)), n)} | {pct(sum(map(test, now_)), n)} |")
        print()
        worse = [(c, r) for c, r in changed if r is None or r > c["rank"]]
        better = [(c, r) for c, r in changed if r is not None and r < c["rank"]]
        for title, rows in (("變差", worse), ("變好", better)):
            print(f"{title} {len(rows)} 次" + ("：\n" if rows else "。\n"))
            if rows:
                print("| 詞 | 注音 | 記錄時 | 現在 |")
                print("| --- | --- | --- | --- |")
                for c, r in rows[:shown]:
                    print(f"| {c['word']} | {c['symbols']} | {c['rank']} | {r or '不在'} |")
                print()
    if pairs:
        then_hits = sum(c["word"] in (a.get("shown") or []) for a, c in pairs)
        now_hits = 0
        for a, c in pairs:
            r = rank_now(a, c["word"])
            now_hits += r is not None and r <= PAGE
        print(
            f"放棄後一分鐘內改送出的 {len(pairs)} 個詞，用當初放棄的注音重排："
            f"在第一頁的，當時 {then_hits} 個，現在 {now_hits} 個。\n"
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--days", type=int, default=1, help="window length in days (default 1)")
    ap.add_argument("--now", action="store_true", help="end the window now, not at midnight")
    ap.add_argument("--log", default=LOG)
    ap.add_argument("--worst", type=int, default=15, help="worst-ranked commits to list")
    ap.add_argument("--replay", action="store_true", help="rank the logged words again with the engine as it is now")
    args = ap.parse_args()
    if args.days <= 0:
        ap.error("--days must be positive")
    if args.worst < 0:
        ap.error("--worst must not be negative")

    if args.now:
        end = time.time() * 1000
        start = end - args.days * 86400 * 1000
        earlier = start - args.days * 86400 * 1000
    else:  # local midnights, so a day across a DST change stays a whole day
        y, m, d = time.localtime()[:3]

        def midnight(days_back):
            return time.mktime((y, m, d - days_back, 0, 0, 0, 0, 0, -1)) * 1000

        end, start, earlier = midnight(0), midnight(args.days), midnight(2 * args.days)
    entries, abandons, taken_back = load(log_files(args.log, earlier))
    now = [e for e in entries if start <= e["ts"] < end]
    before = [e for e in entries if earlier <= e["ts"] < start]
    gave_up = [a for a in abandons if start <= a["ts"] < end]

    def day(ms):
        return time.strftime("%Y-%m-%d %H:%M", time.localtime(ms / 1000))

    print(f"# 打字紀錄報告（{day(start)} → {day(end)}）\n")
    print(f"讀了 {len(entries)} 筆送出紀錄；這段期間 {len(now)} 筆，前一段 {len(before)} 筆。\n")
    if not now:
        print("這段期間沒有送出紀錄。\n")
        abandon_report(retries(gave_up, entries), now)
        return
    # Paired over the whole log, so a pair across a window's edge counts in
    # the window of its wrong commit.
    all_redos = redone(entries)
    wrong = {id(a) for a, _ in all_redos}
    (rows_now, picks), (rows_before, _) = summary(now, wrong), summary(before, wrong)
    print(table(rows_now, rows_before) + "\n")

    print("## 選字方式\n")
    for how, count in picks.most_common():
        print(f"- {how}：{count}（{pct(count, len(now))}）")
    print()

    in_now = {id(e) for e in now}
    redos = [(a, b) for a, b in all_redos if id(a) in in_now]
    deleted = [t for t in taken_back if start <= t["ts"] < end]
    print("## 誤送出後重打\n")
    if redos:
        print(f"{REDO_MS // 1000} 秒內用同一串注音改送出別的詞，前一次當作選錯（不算進「扣掉誤送出」的首選命中）：\n")
        print("| 注音 | 先送出 | 名次 | 改送出 | 名次 | 間隔 |")
        print("| --- | --- | --- | --- | --- | --- |")
        for a, b in redos:
            gap = round((b["ts"] - a["ts"]) / 1000)
            print(
                f"| {a['symbols']} | {a['word']} | {a.get('rank') or '–'} "
                f"| {b['word']} | {b.get('rank') or '–'} | {gap} 秒 |"
            )
    else:
        print("沒有。")
    print()
    print("## 送出後刪掉、接著又打字（已取消學習）\n")
    if deleted:
        words = collections.Counter(w for t in deleted for w in t["words"])
        listed = "、".join(w + (f" ×{n}" if n > 1 else "") for w, n in words.most_common())
        print(f"{len(deleted)} 次，共 {sum(words.values())} 個詞：{listed}\n")
    else:
        print("沒有。\n")
    abandon_report(retries(gave_up, entries), now)
    if args.replay:
        replay_report(now, retries(gave_up, entries), args.worst)

    misses = [e for e in now if (e.get("rank") or 0) > 1]
    worst = sorted(misses, key=lambda e: -e["rank"])[: args.worst]
    print(f"## 排名最差的 {len(worst)} 次送出\n")
    if not misses:
        print("沒有：每個詞都排第一。")
    elif worst:
        print("| 詞 | 注音 | 名次 | 候選數 | 方式 |")
        print("| --- | --- | --- | --- | --- |")
    for e in worst:
        print(
            f"| {e['word']} | {e.get('symbols') or ''} | {e['rank']} "
            f"| {e.get('candidates', '')} | {style(e) or '–'} |"
        )
    print()

    missed = collections.Counter(e["word"] for e in misses)
    repeated = [(w, c) for w, c in missed.most_common() if c >= 2]
    print("## 重複沒排第一的詞\n")
    if repeated:
        for word, count in repeated[:20]:
            print(f"- {word}：{count} 次")
    else:
        print("沒有。")


if __name__ == "__main__":
    main()
