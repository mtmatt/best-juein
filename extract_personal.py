#!/usr/bin/env python3
"""Collect the user's own typed messages from local Claude transcripts.

Sources (all local, nothing leaves the machine):
  ~/.claude/history.jsonl                    prompt history ("display" field)
  ~/.claude/projects/*/*.jsonl               Claude Code / desktop Code sessions
  ~/Library/Application Support/Claude/local-agent-mode-sessions/**/*.jsonl

Only text the user typed is kept: tool results, system reminders, pasted
blocks, slash-command wrappers, meta and sidechain (subagent) messages are
dropped, as are messages over MAX_CHARS (pasted material). Messages with fewer than two CJK characters are skipped and exact
duplicates are removed. Output: JSONL with {"ts": epoch_ms, "text": ...},
sorted by time.

Usage: python3 -I extract_personal.py --out data/personal/messages.jsonl
"""

import argparse
import glob
import json
import os
import re
import sys
from datetime import datetime

HOME = os.path.expanduser("~")
TAG_BLOCK = re.compile(r"<([A-Za-z][\w-]*)(\s[^>]*)?>.*?</\1(\s[^>]*)?>", re.S)
MAX_CHARS = 800  # longer messages are almost always pasted material
PLACEHOLDER = re.compile(r"\[(Pasted text|Image|Pasted image)[^\]]*\]")
CJK = re.compile(r"[㐀-鿿豈-﫿]")
AUTOMATED_PREFIXES = (
    "This session is being continued",
    "Caveat:",
    "[Request interrupted",
)


def clean(text):
    text = TAG_BLOCK.sub("", text)
    text = PLACEHOLDER.sub("", text)
    return text.strip()


def parse_ts(value):
    if isinstance(value, (int, float)):
        return int(value)
    if isinstance(value, str):
        try:
            return int(datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp() * 1000)
        except ValueError:
            return 0
    return 0


def from_history(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            text = d.get("display")
            if isinstance(text, str) and not text.startswith("/"):
                yield parse_ts(d.get("timestamp")), text


def from_transcript(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            if d.get("type") != "user" or d.get("isMeta") or d.get("isSidechain"):
                continue
            msg = d.get("message")
            if not isinstance(msg, dict) or msg.get("role") != "user":
                continue
            content = msg.get("content")
            if isinstance(content, str):
                parts = [content]
            elif isinstance(content, list):
                # Any tool_result means this record is tool output, not typing.
                if any(isinstance(b, dict) and b.get("type") == "tool_result" for b in content):
                    continue
                parts = [
                    b.get("text", "")
                    for b in content
                    if isinstance(b, dict) and b.get("type") == "text"
                ]
            else:
                continue
            for text in parts:
                yield parse_ts(d.get("timestamp")), text


def transcript_paths():
    roots = [
        os.path.join(HOME, ".claude", "projects"),
        os.path.join(HOME, "Library", "Application Support", "Claude", "local-agent-mode-sessions"),
    ]
    for root in roots:
        for path in glob.glob(os.path.join(root, "**", "*.jsonl"), recursive=True):
            if "/subagents/" in path or os.path.basename(path) == "audit.jsonl":
                continue
            yield path


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.umask(0o077)  # the output holds the user's own messages: owner-only

    seen = {}
    counts = {"history": 0, "transcripts": 0}
    sources = [("history", p) for p in [os.path.join(HOME, ".claude", "history.jsonl")] if os.path.exists(p)]
    sources += [("transcripts", p) for p in transcript_paths()]
    for kind, path in sources:
        reader = from_history if kind == "history" else from_transcript
        for ts, raw in reader(path):
            if raw.lstrip().startswith(AUTOMATED_PREFIXES):
                continue
            text = clean(raw)
            if len(CJK.findall(text)) < 2 or len(text) > MAX_CHARS:
                continue
            if text not in seen or (ts and ts < seen[text]):
                if text not in seen:
                    counts[kind] += 1
                seen[text] = ts

    rows = sorted(seen.items(), key=lambda kv: kv[1])
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), mode=0o700, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for text, ts in rows:
            f.write(json.dumps({"ts": ts, "text": text}, ensure_ascii=False) + "\n")
    chars = sum(len(CJK.findall(t)) for t, _ in rows)
    print(
        f"{len(rows)} 則訊息（history {counts['history']}、transcripts 新增 {counts['transcripts']}），"
        f"共 {chars} 個中文字 → {args.out}",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
