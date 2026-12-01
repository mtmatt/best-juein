#!/usr/bin/env python3
"""Terminal prototype of abbreviated Zhuyin input, with three candidate-selection schemes.

Type (Dachen keyboard) the first Zhuyin symbol of each character of one word,
add more symbols of the last character if the word is not first, and press
Enter. Ctrl-T switches between the selection schemes:

  AB both A and B at once (the default)
  A  Shift+1..9 (!@#$%^&*() picks the Nth candidate of the page at once
  B  Tab/↓ and Shift-Tab/↑ move the highlight, →/← turn the page, Enter commits it
  C  = opens selection, then 1..9 pick; = again turns the page, Esc leaves it

Common keys: Enter commits the highlighted (by default the first) candidate;
Backspace deletes a symbol, or with nothing typed takes back the last word;
Esc clears; < > ? : " give ，。？：、; \\ types a line of raw text (English);
PageDown/PageUp turn the page; Ctrl-Q quits (the personal counts are saved).

Every commit is logged to data/personal/proto_log.jsonl (keys pressed, the
rank picked, latency) so the three schemes can be compared afterwards.

Usage: .venv/bin/python proto.py [--mode AB|A|B|C] [--no-lm]
"""

import argparse
import curses
import json
import locale
import os
import sys
import time
import unicodedata

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import engine as eg  # noqa: E402

MODES = ["AB", "A", "B", "C"]
MODE_NAMES = {
    "AB": "AB Shift+數字＋Tab／方向鍵",
    "A": "A Shift+數字",
    "B": "B Tab／方向鍵",
    "C": "C ＝ 進選字",
}
HELP = {
    "AB": "Shift+1..9（!@#$%^&*(）直接選第 N 個；或 Tab／↓、Shift-Tab／↑ 移動反白，→／← 翻頁，Enter 送出反白",
    "A": "Shift+1..9（!@#$%^&*(）直接選第 N 個；PageDown／PageUp 翻頁",
    "B": "Tab／↓ 下一個，Shift-Tab／↑ 上一個，→／← 翻頁；Enter 送出反白的詞",
    "C": "＝ 進入選字，再按 1..9 選；選字中再按 ＝ 翻頁，Esc 離開選字",
}
COMMON_HELP = (
    "Enter 送出｜Backspace 刪符號／收回上一詞｜Esc 清除｜< > ? : \" → ，。？：、"
    "｜\\ 輸入英文｜Ctrl-T 換模式｜Ctrl-Q 離開"
)
SHIFT_DIGITS = "!@#$%^&*("
PUNCT = {"<": "，", ">": "。", "?": "？", ":": "：", '"': "、"}
PAGE = 9
LOG = os.path.join(eg.HERE, "data", "personal", "proto_log.jsonl")
ENTER = ("\n", "\r", curses.KEY_ENTER)
BACKSPACE = ("\x7f", "\x08", curses.KEY_BACKSPACE)
CTRL_Q, CTRL_C, CTRL_T, ESC = "\x11", "\x03", "\x14", "\x1b"
KEY_NAMES = {getattr(curses, n): n for n in dir(curses) if n.startswith("KEY_")}


def width(text):
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in text)


def head_to_width(text, limit):
    out, used = [], 0
    for c in text:
        w = width(c)
        if used + w > limit:
            break
        out.append(c)
        used += w
    return "".join(out)


def tail_to_width(text, limit):
    out, used = [], 0
    for c in reversed(text):
        w = width(c)
        if used + w > limit:
            break
        out.append(c)
        used += w
    return "".join(reversed(out))


class App:
    def __init__(self, engine, mode):
        self.e = engine
        self.mode = mode
        self.syms = []
        self.key_trace = []  # keys pressed for the word being typed
        self.ranked = []
        self.timing = {}
        self.sel = 0
        self.choosing = False
        self.message = ""
        self.stats = {m: {"words": 0, "chars": 0, "keys": 0} for m in MODES}
        self.since_save = 0

    # ------------------------------------------------------------ state

    @property
    def page(self):
        return self.sel // PAGE

    def rerank(self):
        self.ranked, self.timing = self.e.rank(self.syms) if self.syms else ([], {})
        self.sel = 0
        self.choosing = False

    def clear(self):
        self.syms, self.key_trace = [], []
        self.rerank()

    def turn_page(self, step):
        if self.ranked:
            pages = (len(self.ranked) - 1) // PAGE + 1
            self.sel = ((self.page + step) % pages) * PAGE

    def commit_index(self, index):
        if not (0 <= index < len(self.ranked)):
            return
        word = self.ranked[index]
        self.e.commit(word)
        st = self.stats[self.mode]
        st["words"] += 1
        st["chars"] += len(word)
        st["keys"] += len(self.key_trace)
        entry = {
            "ts": int(time.time() * 1000),
            "mode": self.mode,
            "keys": self.key_trace,
            "symbols": "".join(self.syms),
            "word": word,
            "rank": index + 1,
            "candidates": len(self.ranked),
            "ms": round(self.timing.get("total", 0.0), 1),
        }
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        self.since_save += 1
        if self.since_save >= 20:
            self.e.personal.save()
            self.since_save = 0
        self.message = f"送出「{word}」（第 {index + 1} 名，{len(self.key_trace)} 鍵）"
        self.clear()

    def commit_text(self, text):
        if self.syms and self.ranked:
            self.commit_index(self.sel)
        self.e.commit_text(text)

    # ------------------------------------------------------------ keys

    def handle(self, ch, read_line):
        """Returns False to quit."""
        if ch in (CTRL_Q, CTRL_C):
            return False
        if ch == CTRL_T:
            self.mode = MODES[(MODES.index(self.mode) + 1) % len(MODES)]
            self.choosing = False
            self.message = f"切換到模式 {MODE_NAMES[self.mode]}"
            return True
        if self.syms or self.ranked:
            self.key_trace.append(ch if isinstance(ch, str) else KEY_NAMES.get(ch, str(ch)))

        if ch in ENTER:
            if self.ranked:
                self.commit_index(self.sel)
            elif not self.syms:
                self.e.commit_text("\n")
            return True
        if ch in BACKSPACE:
            if self.syms:
                self.syms.pop()
                if not self.syms:
                    self.key_trace = []
                self.rerank()
            else:
                undone = self.e.undo()
                self.message = f"收回「{undone}」" if undone else ""
            return True
        if ch == ESC:
            if self.choosing:
                self.choosing = False
            else:
                self.clear()
            return True
        if ch in (curses.KEY_NPAGE, curses.KEY_PPAGE):
            self.turn_page(1 if ch == curses.KEY_NPAGE else -1)
            return True
        if ch in PUNCT:
            self.commit_text(PUNCT[ch])
            return True
        if ch == "\\":
            text = read_line("英文：")
            if text:
                self.commit_text(text)
            return True

        if "A" in self.mode and isinstance(ch, str) and ch in SHIFT_DIGITS:
            self.commit_index(self.page * PAGE + SHIFT_DIGITS.index(ch))
            return True
        if "B" in self.mode and self.ranked:
            if ch in ("\t", curses.KEY_DOWN):
                self.sel = (self.sel + 1) % len(self.ranked)
                return True
            if ch in (curses.KEY_BTAB, curses.KEY_UP):
                self.sel = (self.sel - 1) % len(self.ranked)
                return True
            if ch in (curses.KEY_RIGHT, curses.KEY_LEFT):
                self.turn_page(1 if ch == curses.KEY_RIGHT else -1)
                return True
        if self.mode == "C":
            if ch == "=" and self.ranked:
                if self.choosing:
                    self.turn_page(1)
                self.choosing = True
                return True
            if self.choosing and isinstance(ch, str) and ch in "123456789":
                self.commit_index(self.page * PAGE + int(ch) - 1)
                return True

        if isinstance(ch, str) and ch in eg.DACHEN:
            if ch == " " and not self.syms:
                self.e.commit_text(" ")
                return True
            if not self.syms:
                self.key_trace = [ch]
            self.syms.append(eg.DACHEN[ch])
            self.rerank()
            self.message = ""
        return True

    # ------------------------------------------------------------ drawing

    def draw(self, scr):
        scr.erase()
        rows, cols = scr.getmaxyx()

        def put(y, x, text, attr=0):
            if 0 <= y < rows:
                try:
                    scr.addstr(y, x, head_to_width(text, max(0, cols - x - 1)), attr)
                except curses.error:
                    pass

        put(0, 0, f" 注音首碼原型 ── 模式 {MODE_NAMES[self.mode]}", curses.A_BOLD)
        doc = self.e.context.replace("\n", "⏎")
        put(2, 0, "文件：")
        put(2, 6, tail_to_width(doc, cols - 8))
        typed = "".join(self.syms) or "（空）"
        keys = "".join(k for k in self.key_trace if len(k) == 1)
        put(4, 0, f"輸入：{typed}   按鍵 {keys!r}" + ("   【選字中】" if self.choosing else ""))

        y, x = 5, 0
        start = self.page * PAGE
        for i, word in enumerate(self.ranked[start:start + PAGE]):
            if "A" in self.mode:
                label = f"⇧{i + 1}"
            elif self.mode == "C":
                label = str(i + 1) if self.choosing else "·"
            else:
                label = str(i + 1)
            cell = f"{label} {word}"
            if x + width(cell) + 2 > cols - 1:
                y, x = y + 1, 0
            attr = curses.A_REVERSE if start + i == self.sel else 0
            put(y, x, cell, attr)
            x += width(cell) + 2
        if self.ranked:
            pages = (len(self.ranked) - 1) // PAGE + 1
            put(y + 1, 0, f"（第 {self.page + 1}/{pages} 頁，共 {len(self.ranked)} 個候選）", curses.A_DIM)
        elif self.syms:
            put(5, 0, "沒有符合的詞", curses.A_DIM)

        t = self.timing
        if t:
            put(8, 0, f"排序 {t['total']:.0f} ms（LM {t['lm']:.0f} ms，{t['scored']} 個詞進 LM）", curses.A_DIM)
        used = [
            f"{MODE_NAMES[m]}：{s['words']} 詞，每字 {s['keys'] / s['chars']:.2f} 鍵"
            for m, s in self.stats.items() if s["chars"]
        ]
        put(9, 0, "　".join(used), curses.A_DIM)
        put(11, 0, HELP[self.mode])
        put(12, 0, COMMON_HELP, curses.A_DIM)
        put(14, 0, self.message)
        scr.refresh()


def read_line_factory(scr):
    def read_line(prompt):
        text = ""
        rows, _ = scr.getmaxyx()
        while True:
            scr.move(rows - 1, 0)
            scr.clrtoeol()
            try:
                scr.addstr(rows - 1, 0, prompt + text)
            except curses.error:
                pass
            scr.refresh()
            ch = scr.get_wch()
            if ch in ENTER:
                return text
            if ch == ESC:
                return ""
            if ch in BACKSPACE:
                text = text[:-1]
            elif isinstance(ch, str) and ch.isprintable():
                text += ch

    return read_line


def run(scr, app):
    curses.raw()  # Ctrl-Q / Ctrl-C / Ctrl-T reach us instead of the tty
    scr.keypad(True)
    curses.curs_set(0)
    read_line = read_line_factory(scr)
    while True:
        app.draw(scr)
        ch = scr.get_wch()
        if not app.handle(ch, read_line):
            break


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mode", choices=MODES, default="AB")
    ap.add_argument("--no-lm", action="store_true", help="rank by frequency only (fast start)")
    args = ap.parse_args()

    os.umask(0o077)  # personal counts and the key log are owner-only
    locale.setlocale(locale.LC_ALL, "")
    os.environ.setdefault("ESCDELAY", "25")
    print("載入詞庫、個人詞頻與語言模型…", flush=True)
    personal = eg.load_personal()
    engine = eg.Engine(personal, use_lm=not args.no_lm)
    app = App(engine, args.mode)
    try:
        curses.wrapper(run, app)
    finally:
        personal.save()
        print(f"個人詞頻已存到 {personal.path}；按鍵紀錄在 {LOG}")


if __name__ == "__main__":
    main()
