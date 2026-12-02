#!/usr/bin/env python3
"""Summarise the input method's typing log (data/personal/ime_log.jsonl).

Prints a Markdown report on the commits of the last N whole days (ending at
local midnight, so a daily run reports yesterday; --now ends at this moment),
next to the N days before them: how often the first candidate was the word,
how much of each word was typed (first symbol per character, mixed, or spelled
out), keys per character, how words were picked, Backspace use, latency, and
the words that ranked worst. The report quotes typed words, so keep its output
private (results/ is not tracked).

Usage: .venv/bin/python ime/log_report.py [--days N] [--now] [--log PATH] [--worst K]
"""

import argparse
import collections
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


def load(path):
    entries = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            if (
                isinstance(entry, dict)
                and isinstance(entry.get("ts"), (int, float))
                and isinstance(entry.get("word"), str)
                and entry["word"]
                and isinstance(entry.get("rank") or 0, int)
            ):
                entries.append(entry)
    return entries


def style(entry):
    """首碼 (one symbol per character), 全打 (every character ends in a tone),
    混打 (anything between), or None for an English term or symbols that do
    not split into one group per character."""
    if entry["word"].isascii():
        return None
    symbols = entry.get("symbols") or ""
    n = len(entry["word"])
    for groups, _ in eg.segmentations(list(symbols), limit=4096):
        if len(groups) == n:
            break
    else:
        return None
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


def summary(entries):
    """Display rows {metric: value}, and a Counter of how words were picked."""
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
    rows = {
        "送出次數": n,
        "首選命中": pct(sum(r == 1 for r in ranks), n),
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


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--days", type=int, default=1, help="window length in days (default 1)")
    ap.add_argument("--now", action="store_true", help="end the window now, not at midnight")
    ap.add_argument("--log", default=LOG)
    ap.add_argument("--worst", type=int, default=15, help="worst-ranked commits to list")
    args = ap.parse_args()
    if args.days <= 0:
        ap.error("--days must be positive")
    if args.worst < 0:
        ap.error("--worst must not be negative")

    entries = load(args.log)
    if args.now:
        end = time.time() * 1000
        start = end - args.days * 86400 * 1000
        earlier = start - args.days * 86400 * 1000
    else:  # local midnights, so a day across a DST change stays a whole day
        y, m, d = time.localtime()[:3]

        def midnight(days_back):
            return time.mktime((y, m, d - days_back, 0, 0, 0, 0, 0, -1)) * 1000

        end, start, earlier = midnight(0), midnight(args.days), midnight(2 * args.days)
    now = [e for e in entries if start <= e["ts"] < end]
    before = [e for e in entries if earlier <= e["ts"] < start]

    def day(ms):
        return time.strftime("%Y-%m-%d %H:%M", time.localtime(ms / 1000))

    print(f"# 打字紀錄報告（{day(start)} → {day(end)}）\n")
    print(f"紀錄共 {len(entries)} 筆；這段期間 {len(now)} 筆，前一段 {len(before)} 筆。\n")
    if not now:
        print("這段期間沒有送出紀錄。")
        return
    (rows_now, picks), (rows_before, _) = summary(now), summary(before)
    print(table(rows_now, rows_before) + "\n")

    print("## 選字方式\n")
    for how, count in picks.most_common():
        print(f"- {how}：{count}（{pct(count, len(now))}）")
    print()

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
