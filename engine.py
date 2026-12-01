#!/usr/bin/env python3
"""Candidate engine for abbreviated Zhuyin input, as measured in personal_eval.py.

The user types (Dachen keyboard) each character as its first Zhuyin symbol
followed by any of its remaining symbols in order: the first symbol only, the
whole syllable, or anything between, character by character. Candidates are
every lexicon word consistent with some split of the typed symbols into
characters, plus joins of several words when the text is no single word,
ranked by

    P = 0.7·P_lm(w | text so far) + 0.1·P_personal(w) + 0.2·P_personal(w | previous word)

(the cache-LM mixture that won in personal_eval.py). Only the top-K by
personal/corpus frequency plus every word the user has typed before are scored
by the LM; the rest follow by corpus frequency. Every commit updates the
personal counts, which are saved as JSON.

Self-test (correctness and latency, no UI):
  .venv/bin/python engine.py --selftest 200
"""

import argparse
import collections
import json
import math
import os
import re
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import collision_stats as cs  # noqa: E402
import context_eval as ce  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
LEXICON = os.path.join(HERE, "data", "mcbopomofo")
PERSONAL = os.path.join(HERE, "data", "personal", "model.json")
MESSAGES = os.path.join(HERE, "data", "personal", "messages.jsonl")

# Standard Dachen (大千) layout. Space is the first tone.
DACHEN = {
    "1": "ㄅ", "q": "ㄆ", "a": "ㄇ", "z": "ㄈ",
    "2": "ㄉ", "w": "ㄊ", "s": "ㄋ", "x": "ㄌ",
    "3": "ˇ", "e": "ㄍ", "d": "ㄎ", "c": "ㄏ",
    "4": "ˋ", "r": "ㄐ", "f": "ㄑ", "v": "ㄒ",
    "5": "ㄓ", "t": "ㄔ", "g": "ㄕ", "b": "ㄖ",
    "6": "ˊ", "y": "ㄗ", "h": "ㄘ", "n": "ㄙ",
    "7": "˙", "u": "ㄧ", "j": "ㄨ", "m": "ㄩ",
    "8": "ㄚ", "i": "ㄛ", "k": "ㄜ", ",": "ㄝ",
    "9": "ㄞ", "o": "ㄟ", "l": "ㄠ", ".": "ㄡ",
    "0": "ㄢ", "p": "ㄣ", ";": "ㄤ", "/": "ㄥ",
    "-": "ㄦ", " ": cs.TONE1,
}
KEY_OF = {sym: key for key, sym in DACHEN.items()}
TONE_SYMBOLS = set(cs.TONE_MARKS + cs.TONE1)
MAX_CONTEXT_CHARS = 400  # the LM is re-primed with the tail past this
ENGLISH_WORD = re.compile(r"[A-Za-z][A-Za-z0-9]*")


def load_english(messages_path):
    """The user's own English terms: {lowercase: form to insert}.

    Only words of 2+ characters the user wrote at least twice (rust, kernel,
    DMA), in the casing they used most: names and technical terms that sit
    inside Chinese sentences, not general English, which this input method
    is not for.
    """
    words = {}
    if messages_path and os.path.exists(messages_path):
        forms = collections.defaultdict(collections.Counter)
        with open(messages_path, encoding="utf-8") as f:
            for line in f:
                for w in ENGLISH_WORD.findall(json.loads(line)["text"]):
                    forms[w.lower()][w] += 1
        for low, counts in forms.items():
            if len(low) >= 2 and sum(counts.values()) >= 2:
                words[low] = counts.most_common(1)[0][0]
    return words


INITIALS = set("ㄅㄆㄇㄈㄉㄊㄋㄌㄍㄎㄏㄐㄑㄒㄓㄔㄕㄖㄗㄘㄙ")
MEDIALS = set("ㄧㄨㄩ")


def category(sym):
    """Position class inside a syllable: initial < medial < final < tone."""
    if sym in INITIALS:
        return 0
    if sym in MEDIALS:
        return 1
    return 3 if sym in TONE_SYMBOLS else 2


def segmentations(symbols, limit=256):
    """Ways to split typed symbols into per-character groups, with their cost.

    A symbol joins the current group only if it comes later in a syllable than
    the group's last symbol (initial < medial < final < tone); a tone mark
    never starts a group. ㄨㄛˇㄇ → (ㄨㄛˇ, ㄇ) or (ㄨ, ㄛˇ, ㄇ).

    The cost counts the symbols that could have joined the previous group but
    start a new one instead: extra symbols are read first as more of the
    character before (ㄍㄣˉ is 跟 before 感恩). Returns [(groups, cost)].
    """
    out = []

    def walk(i, groups, cost):
        if len(out) >= limit:
            return
        if i == len(symbols):
            out.append((tuple(groups), cost))
            return
        sym = symbols[i]
        can_join = bool(groups) and category(sym) > category(groups[-1][-1])
        if can_join:
            walk(i + 1, groups[:-1] + [groups[-1] + sym], cost)
        if category(sym) != 3:
            walk(i + 1, groups + [sym], cost + can_join)

    walk(0, [], 0)
    return sorted(out, key=lambda x: x[1])


class PersonalModel:
    """Unigram and bigram counts of the words the user committed."""

    def __init__(self, path):
        self.path = path
        self.uni = collections.Counter()
        self.bi = collections.Counter()
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            self.uni.update(data.get("unigram", {}))
            for key, count in data.get("bigram", {}).items():
                prev, word = key.split("\t")
                self.bi[(prev, word)] = count

    @property
    def total(self):
        return sum(self.uni.values())

    def learn(self, word, prev, sign=1):
        self.uni[word] += sign
        if prev:
            self.bi[(prev, word)] += sign
        if self.uni[word] <= 0:
            del self.uni[word]
        if prev and self.bi[(prev, word)] <= 0:
            del self.bi[(prev, word)]

    def save(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        data = {
            "unigram": dict(self.uni),
            "bigram": {f"{p}\t{w}": c for (p, w), c in self.bi.items()},
        }
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
        os.replace(tmp, self.path)

    def bootstrap(self, messages_path, readings, occ):
        """Seed the counts from the user's past messages (segmented by the lexicon)."""
        older, newer = ce.read_messages(messages_path, ce.make_segmenter(readings, occ))
        for sent in older + newer:
            prev = None
            for form, _ in sent:
                if all(map(cs.is_cjk, form)) and form in readings:
                    self.learn(form, prev)
                    prev = form
                else:
                    prev = None


class Engine:
    def __init__(self, personal, model_id="Qwen/Qwen3-0.6B-Base", use_lm=True,
                 top_k=50, weights=(0.7, 0.1, 0.2), mlx_cache_mb=512):
        self.occ = cs.load_occ(os.path.join(LEXICON, "phrase.occ"))
        self.readings = cs.load_readings(
            os.path.join(LEXICON, "BPMFMappings.txt"), os.path.join(LEXICON, "BPMFBase.txt")
        )
        self.personal = personal
        self.top_k = top_k
        self.weights = weights
        # key0 (first symbol of each char) -> [(word, reading)], every lexicon
        # word: a word with no corpus frequency still shows, ranked low.
        self.index = collections.defaultdict(list)
        for word, rs in self.readings.items():
            for r in rs:
                self.index[tuple(s[0] for s in r)].append((word, r))
        self.lm = ce.ContextLM(model_id, 64, mlx_cache_mb) if use_lm else None
        self.context = ""
        self.prev = None
        # (text, prev_before, [(word, prev) learned]) per commit, for undo;
        # bounded, as the daemon runs for days.
        self.history = collections.deque(maxlen=50)
        self.pieces = {}  # composed candidate -> the lexicon words it joins
        self._lm_scores = {}
        self._matches = {}
        self._log_total = math.log(sum(c for c in self.occ.values() if c > 0))
        self.english = load_english(MESSAGES)
        if self.lm:
            self.lm.reset("")

    # ------------------------------------------------------------ candidates

    def _match(self, groups):
        """Words whose i-th syllable matches groups[i], best first.

        A group matches a syllable when it starts with the syllable's first
        symbol and the rest is an ordered subsequence of it. Quality 0: every
        group is a prefix of its syllable (typed in order, maybe cut short);
        1: some group skips a symbol (e.g. ㄇ˙ for ㄇㄣ˙). Returns
        [(word, quality, frequency score)] sorted by quality, then frequency.
        """
        groups = tuple(groups)
        hit = self._matches.get(groups)
        if hit is not None:
            return hit
        best = {}
        for word, reading in self.index.get(tuple(g[0] for g in groups), ()):
            quality = 0
            for g, syl in zip(groups, reading):
                if syl.startswith(g):
                    continue
                if not cs.is_subsequence(g, syl):
                    break
                quality = 1
            else:
                best[word] = min(best.get(word, 1), quality)
        uni = self.personal.uni
        # A log-probability (negative), so joining more pieces costs more.
        hit = sorted(
            (
                (w, q, math.log((self.occ.get(w, 0) or 0.5) + 100 * uni[w]) - self._log_total)
                for w, q in best.items()
            ),
            key=lambda x: (x[1], -x[2]),
        )
        if len(self._matches) > 20000:
            self._matches.clear()
        self._matches[groups] = hit
        return hit

    def _compose(self, groups, beam=4, max_piece=4, keep=6):
        """Join lexicon words to cover all groups, for text that is no single word."""
        n = len(groups)
        paths = [[] for _ in range(n + 1)]  # paths[i]: (score, pieces, quality) for groups[:i]
        paths[0] = [(0.0, (), 0)]
        for i in range(n):
            paths[i] = sorted(paths[i], key=lambda x: (x[2], -x[0]))[:beam]
            for j in range(i + 1, min(n, i + max_piece) + 1):
                for word, q, freq in self._match(groups[i:j])[:beam]:
                    for score, pieces, quality in paths[i]:
                        paths[j].append((score + freq, pieces + (word,), max(q, quality)))
        done = sorted((p for p in paths[n] if len(p[1]) > 1), key=lambda x: (x[2], -x[0]))
        return [("".join(pieces), pieces, quality) for _, pieces, quality in done[:keep]]

    def candidates(self, symbols):
        """{candidate: cost} over every way to split the symbols into characters.

        Cost = the split's cost (see segmentations) + 1 if a symbol had to be
        skipped to match; lower cost ranks first, the LM orders within a cost.
        """
        found = {}
        self.pieces = {}  # only the latest ranking's joins can be committed
        segs = segmentations(symbols)
        for groups, split_cost in segs:
            for word, q, _ in self._match(groups):
                found[word] = min(found.get(word, 99), split_cost + q)
        for groups, split_cost in segs[:16]:
            if len(groups) < 2:
                continue
            for text, pieces, q in self._compose(groups):
                if split_cost + q < found.get(text, 99):
                    found[text] = split_cost + q
                    self.pieces[text] = pieces
        # The same keys read as letters: one of the user's English terms
        # competes at the best cost, and the LM decides.
        letters = "".join(KEY_OF[s] for s in symbols)
        word = self.english.get(letters) if letters.isascii() and letters.isalnum() else None
        if word:
            found[word] = 0
        return found

    def rank(self, symbols):
        """Ranked candidates and timings in ms: {'total', 'lm', 'scored'}."""
        t0 = time.perf_counter()
        cands = self.candidates(symbols)
        if not cands:
            return [], {"total": 0.0, "lm": 0.0, "scored": 0}
        uni = self.personal.uni
        composed = [w for w in cands if w not in self.readings]
        order = sorted(
            (w for w in cands if w in self.readings),
            key=lambda w: (cands[w], -uni[w], -self.occ.get(w, 0), w),
        )
        scored = order[: self.top_k] + [w for w in order[self.top_k:] if uni[w] > 0] + composed
        t1 = time.perf_counter()
        need = [w for w in scored if w not in self._lm_scores]
        if need and self.lm:
            self._lm_scores.update(zip(need, self.lm.score(need)))
        t2 = time.perf_counter()

        a, b, c = self.weights
        total = self.personal.total
        prev_n = uni[self.prev] if self.prev else 0
        scored_set = set(scored)

        def key(w):
            # Typed-in-order matches first; within them the LM mixture, then
            # the rest by frequency.
            freq = math.log(self.occ.get(w, 0) or 0.5)
            if not self.lm or w not in scored_set:
                return (-cands[w], 0, uni[w], freq)
            p = a * math.exp(self._lm_scores[w])
            if total:
                p += b * uni[w] / total
            if prev_n:
                p += c * self.personal.bi[(self.prev, w)] / prev_n
            return (-cands[w], 1, math.log(p), freq)

        ranked = sorted(cands, key=key, reverse=True)
        t3 = time.perf_counter()
        ms = lambda x: 1000 * x  # noqa: E731
        return ranked, {"total": ms(t3 - t0), "lm": ms(t2 - t1), "scored": len(scored)}

    # ------------------------------------------------------------ commits

    def _append_context(self, text):
        self.context += text
        self._lm_scores.clear()
        if not self.lm:
            return
        if len(self.context) > MAX_CONTEXT_CHARS:
            self.context = self.context[-MAX_CONTEXT_CHARS // 2:]
            self.lm.reset(self.context)
        else:
            self.lm.feed(text)

    def commit(self, word):
        """Commit a candidate: it becomes context, and its words are learned."""
        learned = []
        for piece in self.pieces.get(word, (word,)) if word not in self.readings else (word,):
            self.personal.learn(piece, self.prev)
            learned.append((piece, self.prev))
            self.prev = piece
        self.history.append((word, learned[0][1], learned))
        self._matches.clear()  # frequency order within matches changed
        self._append_context(word)

    def set_context(self, text):
        """Align the LM's context with the text before the cursor in the app.

        No-op when it already ends that way (our own commits); otherwise the
        LM is re-primed. The previous word is kept only if the text still ends
        with it.
        """
        text = text[-MAX_CONTEXT_CHARS // 2:]
        if self.context.endswith(text) and (text or not self.context):
            return
        self.context = text
        self._lm_scores.clear()
        if self.prev and not text.endswith(self.prev):
            self.prev = None
        if self.lm:
            self.lm.reset(text)

    def commit_text(self, text):
        """Commit raw text (punctuation, English): context only, not learned."""
        self.history.append((text, self.prev, []))
        self.prev = None
        self._append_context(text)

    def undo(self):
        """Take back the last commit, and what it taught."""
        if not self.history:
            return None
        text, prev, learned = self.history.pop()
        for piece, piece_prev in reversed(learned):
            self.personal.learn(piece, piece_prev, sign=-1)
        self.prev = prev
        self.context = self.context[: len(self.context) - len(text)]
        self._lm_scores.clear()
        self._matches.clear()
        if self.lm:
            self.lm.reset(self.context[-MAX_CONTEXT_CHARS // 2:])
        return text


def load_personal(path=PERSONAL, messages=MESSAGES, readings=None, occ=None):
    """The saved personal model, or one seeded from past messages on first run."""
    personal = PersonalModel(path)
    if not personal.uni and messages and os.path.exists(messages):
        if readings is None:
            occ = cs.load_occ(os.path.join(LEXICON, "phrase.occ"))
            readings = cs.load_readings(
                os.path.join(LEXICON, "BPMFMappings.txt"), os.path.join(LEXICON, "BPMFBase.txt")
            )
        personal.bootstrap(messages, readings, occ)
        personal.save()
    return personal


def abbreviation(reading):
    """Symbols a user types for a reading with only first symbols."""
    return [s[0] for s in reading]


def selftest(n_words, use_lm):
    """Type the newest messages word by word; report top-1 rate and latency."""
    personal = PersonalModel(os.devnull + ".none")  # start empty: no leakage
    engine = Engine(personal, use_lm=use_lm)
    older, newer = ce.read_messages(MESSAGES, ce.make_segmenter(engine.readings, engine.occ))
    for sent in older:  # learn the older half, then type the newer half
        prev = None
        for form, _ in sent:
            if all(map(cs.is_cjk, form)) and form in engine.readings:
                personal.learn(form, prev)
                prev = form
            else:
                prev = None

    latencies, lm_ms, top1, tried = [], [], 0, 0
    for sent in newer:
        for form, _ in sent:
            if tried >= n_words:
                break
            if not (all(map(cs.is_cjk, form)) and form in engine.readings):
                engine.commit_text(form)
                continue
            symbols = []
            for sym in abbreviation(engine.readings[form][0]):
                symbols.append(sym)
                ranked, t = engine.rank(symbols)  # per keystroke, as typed
                latencies.append(t["total"])
                lm_ms.append(t["lm"])
            tried += 1
            top1 += bool(ranked) and ranked[0] == form
            if tried <= 15:
                keys = "".join(KEY_OF[s] for s in symbols)
                print(f"  {keys!r:>8} {''.join(symbols):<6} → {' '.join(ranked[:5])}   目標：{form}")
            engine.commit(form)
    q = statistics.quantiles(latencies, n=20)
    print(f"\n{tried} 詞，只打首注音的首選命中 {100 * top1 / tried:.1f}%")
    print(f"每次按鍵排序延遲：中位數 {statistics.median(latencies):.0f} ms，"
          f"p95 {q[-1]:.0f} ms，最大 {max(latencies):.0f} ms；"
          f"其中 LM 中位數 {statistics.median(lm_ms):.0f} ms")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--selftest", type=int, metavar="N", help="type N words of the newest messages")
    ap.add_argument("--no-lm", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest(args.selftest, not args.no_lm)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
