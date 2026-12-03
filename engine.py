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
import hashlib
import itertools
import json
import math
import os
import re
import socket
import statistics
import subprocess
import sys
import time
import uuid

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import collision_stats as cs  # noqa: E402
import context_eval as ce  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
LEXICON = os.path.join(HERE, "data", "mcbopomofo")
PERSONAL = os.path.join(HERE, "data", "personal", "model.json")
SUPPORT = os.path.expanduser("~/Library/Application Support/BestJuein")
CONFIG = os.path.join(SUPPORT, "config.json")  # {"sync_dir": "..."} when syncing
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
MAX_CONTEXT_CHARS = 400  # past this, the LM is re-primed with the last CLIENT_CONTEXT_CHARS
# How much text before the cursor the input method sends; must match the 200
# in textBeforeCursor (ime/macos/InputController.swift).
CLIENT_CONTEXT_CHARS = 200
ENGLISH_WORD = re.compile(r"[A-Za-z][A-Za-z0-9]*")
ENGLISH_MAX_LEN = 20  # longer tokens are hashes, base64, paths: never terms
# Common English function words: never terms, even beside Chinese text.
ENGLISH_STOPWORDS = frozenset(
    "a an and are as at be but by can do for from had has have he her his i if in "
    "into is it its me my no not of on or our she so than that the their them then "
    "there these they this to too us was we were what when which who will with you your"
    .split()
)
_SPACES = " \t\u3000"


def english_terms(text):
    """English words in text that read as terms inside Chinese, as regex matches.

    A term sits right next to a Chinese character (spaces between allowed) on
    at least one side, like Rust in 「我用 Rust 寫」; words inside an English
    sentence are not terms. Stopwords and over-long tokens are left out.
    """
    for m in ENGLISH_WORD.finditer(text):
        word = m.group()
        if not 2 <= len(word) <= ENGLISH_MAX_LEN or word.lower() in ENGLISH_STOPWORDS:
            continue
        before = text[: m.start()].rstrip(_SPACES)[-1:]
        after = text[m.end():].lstrip(_SPACES)[:1]
        if (before and cs.is_cjk(before)) or (after and cs.is_cjk(after)):
            yield m


def load_english(messages_path):
    """The user's own English terms: {lowercase: form to insert}.

    Terms (see english_terms) the user wrote at least twice (rust, kernel,
    DMA), in the casing they used most; not general English, which this
    input method is not for.
    """
    words = {}
    if messages_path and os.path.exists(messages_path):
        forms = collections.defaultdict(collections.Counter)
        with open(messages_path, encoding="utf-8") as f:
            for line in f:
                for m in english_terms(json.loads(line)["text"]):
                    forms[m.group().lower()][m.group()] += 1
        for low, counts in forms.items():
            if sum(counts.values()) >= 2:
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

    When a tone was typed (the user is spelling syllables out), the cost
    counts the symbols that could have joined the previous group but start a
    new one instead, so extra symbols read first as more of the character
    before (ㄍㄣˉ is 跟 before 感恩). Without a tone the splits cost the same
    and the ranking decides: ㄇㄧ must find 沒有 as readily as 米 (measured
    from the IME log: with the cost, abbreviations like ㄇㄧ, ㄌㄨ, ㄊㄢ put
    沒有, 另外, 圖案 past the first page). Returns [(groups, cost)].
    """
    out = []
    spelled_out = any(category(sym) == 3 for sym in symbols)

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
            walk(i + 1, groups + [sym], cost + (can_join and spelled_out))

    walk(0, [], 0)
    # Fewer characters first among equal costs: the first few splits (word
    # joins use 16) stay the plausible ones when typing without tones.
    return sorted(out, key=lambda x: (x[1], len(x[0])))


ENGLISH_MIN_COUNT = 2  # sightings before a learned English term becomes a candidate
SEEN_LIMIT = 5000  # remembered English occurrences in context, for dedup
ENGLISH_LIMIT = 3000  # learned terms kept; past it, ones seen only once are dropped
OCCURRENCE_PREFIX = 16  # characters before a term that identify its occurrence
EXACT_TOP = 9  # candidates ranked exactly (one page); the rest by an upper bound
PREFIX_BUDGET = 12  # max unique trie prefixes scored per keystroke in fast mode
PRECOMPUTE_PREFIXES = 16  # top 1st-token prefixes speculatively precomputed after key 1
LM_BEAM = 8  # partial texts kept per position when the LM joins words (_lm_compose)
LM_KEEP = 8  # joined texts it offers per split
LM_SPLITS = 2  # splits of the typed symbols it joins words for
# Characters it joins for: from 3 (for two, a join such as 剪面 can outscore
# the lexicon's 見面 at the same cost). Past 6, only words spelled out in
# whole syllables join: longer input is rarely abbreviated, and abbreviated
# characters each let in dozens of words to estimate.
LM_MIN_GROUPS = 3
LM_MAX_ABBREVIATED_GROUPS = 6
LM_CHAR_SHARE = 0.02  # a character it joins: this share of its commonest homophone's frequency
LM_READING_SHARE = 0.005  # and a reading it joins it with: this share of the character's use in words
# A word chosen before for the same Zhuyin: its score gains PICK_BONUS *
# log(1 + times chosen) nats (one pick ~2, three ~4), for input of at least
# PICK_MIN_SYMBOLS symbols; shorter abbreviations (ㄓㄉ) mean too many things.
PICK_BONUS = 3.0
PICK_MIN_SYMBOLS = 3
# Committed words deleted in the app are taken back (unlearned) when it looks
# like a correction: at most CORRECTION_MAX_WORDS of them, the newest
# committed at most CORRECTION_SECONDS before new input starts. Deleting a
# longer stretch, or a while later (typing words only to choose them, then
# clearing them), keeps what they taught.
CORRECTION_MAX_WORDS = 2
CORRECTION_SECONDS = 30
PHRASE_READINGS = 16  # readings indexed per learned phrase (its pieces' combined, commonest first)
QUANTIZE_BITS = 4  # default MLX weight quantization for ContextLM (None = full precision)
# Each scoring round covers this many pages of bounded words: a forward pass
# costs about the same for 1 word or 40, so fewer, larger rounds are faster.
LOOKAHEAD = 2
SWAP_COST = 1  # extra cost of a candidate found by swapping two adjacent keys
CONTEXT_OVERLAP_MIN = 8  # shared characters needed to extend the LM context instead of re-priming
TYPED_MEMORY = 20  # commits a typed term waits to be seen in context before it is forgotten


def is_traditional(word):
    """True if every character is in Big5 as used on Taiwanese systems (cp950).

    It leaves out simplified forms (会 没 个 们) and rare extension
    characters (䂺) while keeping characters Traditional text also uses (后
    台 里 干, and cp950's 裏 恒 碁); a few Traditional variants outside it
    (峯 堃) are lost too.
    """
    try:
        word.encode("cp950")
    except UnicodeEncodeError:
        return False
    return True


def deleted_to(rest, text):
    """Whether the app's text before the cursor, `text`, is our context with
    its end deleted, leaving `rest`. An empty field is more likely a new one
    (a message sent) than all text deleted, and a short text must match
    exactly; `text` may run further back than `rest` when our context was
    cut to the app's window."""
    if not text:
        return False
    if len(text) < CONTEXT_OVERLAP_MIN:
        return rest == text
    return rest.endswith(text) or (len(rest) >= CONTEXT_OVERLAP_MIN and text.endswith(rest))


OCCURRENCE_HASH = re.compile(r"[0-9a-f]{16}")


def occurrence_key(text):
    """What an English term's occurrence is remembered by: a hash of it and
    the characters before it, so the synced counts file holds no text."""
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def looks_like_term(word):
    """A word that reads as a name inside English text: a capital or digit
    past its first letter (PyTorch, MLX, Qwen3), not just a sentence's
    capital (Use)."""
    return any(c.isupper() or c.isdigit() for c in word[1:])


def overlap(old, new):
    """Length of the longest end of `old` that `new` starts with."""
    for n in range(min(len(old), len(new)), 0, -1):
        if old.endswith(new[:n]):
            return n
    return 0


class HistoryEntry(
    collections.namedtuple(
        "HistoryEntry", "text prev learned english pick committed_at", defaults=(None, None)
    )
):
    """One piece of the context: its text, the previous word before it, the
    (word, prev) pairs it taught, the English terms it counted (a tuple), the
    (symbols, word) pick it recorded, if any, and when it was committed
    (time.monotonic(); None for text the input method did not commit)."""


class Counts:
    """One machine's learned counts: unigram, bigram, English term forms, and
    picks (the Zhuyin typed -> the words chosen for it)."""

    def __init__(self):
        self.uni = collections.Counter()
        self.bi = collections.Counter()
        self.english = collections.defaultdict(collections.Counter)
        self.picks = collections.defaultdict(collections.Counter)

    @classmethod
    def from_json(cls, data):
        counts = cls()
        counts.uni.update(data.get("unigram", {}))
        for key, count in data.get("bigram", {}).items():
            prev, word = key.split("\t")
            counts.bi[(prev, word)] = count
        for low, forms in data.get("english", {}).items():
            counts.english[low].update(forms)
        for symbols, words in data.get("picks", {}).items():
            counts.picks[symbols].update(words)
        return counts

    def to_json(self):
        return {
            "unigram": dict(self.uni),
            "bigram": {f"{p}\t{w}": c for (p, w), c in self.bi.items()},
            "english": {low: dict(forms) for low, forms in self.english.items()},
            "picks": {symbols: dict(words) for symbols, words in self.picks.items()},
        }

    def add(self, other):
        self.uni.update(other.uni)
        self.bi.update(other.bi)
        for low, forms in other.english.items():
            self.english[low].update(forms)
        for symbols, words in other.picks.items():
            self.picks[symbols].update(words)


SHARED_FILE = re.compile(r"model-[A-Za-z0-9-]+\.json")  # not "model-x 2.json" (sync conflicts)


SHARED_MARK = os.path.join(SUPPORT, "shared-counts")  # the shared counts file this machine wrote


def remember_shared_file(path):
    """Note that this machine's counts file exists in the shared folder."""
    if saved_shared_file(path):
        return
    os.makedirs(SUPPORT, mode=0o700, exist_ok=True)
    with open(SHARED_MARK, "w", encoding="utf-8") as f:
        f.write(path)


def forget_shared_file():
    """Forget which shared counts file this machine wrote (sync turned off,
    or its file is gone for good)."""
    try:
        os.remove(SHARED_MARK)
    except FileNotFoundError:
        pass


def saved_shared_file(path):
    """Whether this machine saved its counts at `path` before."""
    try:
        with open(SHARED_MARK, encoding="utf-8") as f:
            return f.read() == path
    except OSError:
        return False


def evicted_name(name):
    """The file an iCloud placeholder (.<name>.icloud) stands for, else None."""
    if name.startswith(".") and name.endswith(".icloud"):
        return name[1 : -len(".icloud")]
    return None


def fetch_from_icloud(path, wait=True):
    """If iCloud evicted `path` (leaving .<name>.icloud), ask for it back.

    Returns False only if it is still just a placeholder (after waiting up to
    10 seconds, or at once with wait=False); True otherwise (present, or
    simply not there yet).
    """
    folder, name = os.path.split(path)
    placeholder = os.path.join(folder, f".{name}.icloud")
    if os.path.exists(path) or not os.path.exists(placeholder):
        return True
    subprocess.Popen(["brctl", "download", path],
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if not wait:
        return False
    for _ in range(100):
        if os.path.exists(path):
            return True
        time.sleep(0.1)
    return False


class PersonalModel:
    """Counts of what the user wrote: Chinese words (unigram, bigram) and English terms.

    `english` maps a lowercased term to the forms it was written in, with how
    often (DMA: {"DMA": 3}). `seen` remembers which occurrences in the text
    before the cursor were already counted, so rereading a document does not
    count its words again.

    Several machines can share their learning through `shared_dir` (a synced
    folder): each writes only its own file there, `path`, and reads every
    other model-<machine>.json in it, so no file is ever written from two
    places. `summed` adds all of them up and is what ranking reads (`uni`,
    `bi`, `english`); learning changes this machine's `own` counts and
    `summed` alike.
    """

    def __init__(self, path, shared_dir=None):
        self.path = path
        self.shared_dir = shared_dir
        self.own = Counts()
        self.seen = collections.OrderedDict()
        if shared_dir and not fetch_from_icloud(path):
            # Starting empty would overwrite this machine's history at the next save.
            raise RuntimeError(f"{path} is still in iCloud; keep the folder downloaded")
        if shared_dir and not os.path.exists(path) and saved_shared_file(path):
            # It was there before: the folder is not synced yet (iCloud signed
            # out, still downloading). Starting empty would write a file that
            # then fights the real one.
            raise RuntimeError(
                f"{path} is missing though counts were saved there; is iCloud Drive ready? "
                "If the file is really gone, run ime/sync.py disable, then enable."
            )
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            self.own = Counts.from_json(data)
            # Older files kept the text itself; it is hashed from now on.
            self.seen.update(
                (key if OCCURRENCE_HASH.fullmatch(key) else occurrence_key(key), None)
                for key in data.get("english_seen", []) if isinstance(key, str)
            )
        self.summed = Counts()
        self._others = {}  # path -> (mtime, Counts) of the other machines' files
        # At start-up, wait for evicted files: summing without them could make
        # a new machine re-seed from messages another machine already counted.
        self.refresh_others(force=True, wait=True)

    @property
    def uni(self):
        return self.summed.uni

    @property
    def bi(self):
        return self.summed.bi

    @property
    def english(self):
        return self.summed.english

    @property
    def picks(self):
        return self.summed.picks

    def learn_pick(self, symbols, word, sign=1):
        """Count `word` chosen for the Zhuyin `symbols` (sign -1 to undo)."""
        for counts in (self.own, self.summed):
            words = counts.picks[symbols]
            words[word] += sign
            if words[word] <= 0:
                del words[word]
            if not words:
                del counts.picks[symbols]

    def _sum(self):
        summed = Counts()
        summed.add(self.own)
        for _, counts in self._others.values():
            summed.add(counts)
        self.summed = summed

    def refresh_others(self, force=False, wait=False):
        """Reload the other machines' files that changed; re-sum if any did.

        An evicted file is requested from iCloud; with `wait` it is read once
        it arrives, otherwise (while typing) it joins at a later refresh.
        """
        changed = force
        if self.shared_dir and os.path.isdir(self.shared_dir):
            mine = os.path.basename(self.path)
            current = {}
            names = set(os.listdir(self.shared_dir))
            for name in list(names):
                real = evicted_name(name)
                if real and real != mine and SHARED_FILE.fullmatch(real):
                    path = os.path.join(self.shared_dir, real)
                    if fetch_from_icloud(path, wait=wait) and os.path.exists(path):
                        names.add(real)
            for name in names:
                other = os.path.join(self.shared_dir, name)
                if name == mine or not SHARED_FILE.fullmatch(name):
                    continue
                try:
                    mtime = os.path.getmtime(other)
                    if other in self._others and self._others[other][0] == mtime:
                        current[other] = self._others[other]
                        continue
                    with open(other, encoding="utf-8") as f:
                        current[other] = (mtime, Counts.from_json(json.load(f)))
                    changed = True
                except (OSError, ValueError, AttributeError, TypeError):
                    continue  # mid-sync or not a counts file: try again next time
            if set(current) != set(self._others):
                changed = True
            self._others = current
        if changed:
            self._sum()

    def learn_english(self, word, sign=1):
        """Count one sighting of an English term, in the form it was written.

        Returns False, counting nothing, for what is never a term: a stopword,
        or a token too short, too long or not a word. Undoing (sign -1) always
        applies.
        """
        is_term = 2 <= len(word) <= ENGLISH_MAX_LEN and ENGLISH_WORD.fullmatch(word)
        if not is_term or (sign > 0 and word.lower() in ENGLISH_STOPWORDS):
            return False
        for counts in (self.own, self.summed):
            forms = counts.english[word.lower()]
            forms[word] += sign
            if forms[word] <= 0:
                del forms[word]
            if not forms:
                del counts.english[word.lower()]
        return True

    def english_form(self, low):
        """The usual form of a learned term once it has enough sightings, else None."""
        forms = self.english.get(low)
        if forms and sum(forms.values()) >= ENGLISH_MIN_COUNT:
            return forms.most_common(1)[0][0]
        return None

    def first_sighting(self, key):
        """True once per occurrence key; remembers the last SEEN_LIMIT keys."""
        if key in self.seen:
            return False
        self.seen[key] = None
        while len(self.seen) > SEEN_LIMIT:
            self.seen.popitem(last=False)
        return True

    @property
    def total(self):
        return sum(self.uni.values())

    def learn(self, word, prev, sign=1):
        for counts in (self.own, self.summed):
            counts.uni[word] += sign
            if prev:
                counts.bi[(prev, word)] += sign
            if counts.uni[word] <= 0:
                del counts.uni[word]
            if prev and counts.bi[(prev, word)] <= 0:
                del counts.bi[(prev, word)]

    def snapshot_for_save(self):
        """Prepare a self-contained snapshot of this machine's counts and known
        peer mtimes so disk/iCloud I/O can run off the main engine lock."""
        pruned = False
        if len(self.own.english) > ENGLISH_LIMIT:
            for low in [k for k, forms in self.own.english.items() if sum(forms.values()) < 2]:
                del self.own.english[low]
                pruned = True
        data = self.own.to_json()
        data["english_seen"] = list(self.seen)
        known_mtimes = {p: m for p, (m, _) in self._others.items()}
        return (self.path, data, self.shared_dir, known_mtimes, pruned)

    @staticmethod
    def write_and_scan(snapshot, wait=False):
        """Perform the blocking write and peer scan for a snapshot (no lock needed)."""
        path, data, shared_dir, known_mtimes, pruned = snapshot
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        if shared_dir:
            remember_shared_file(path)

        updates = {}
        present = set()
        if shared_dir and os.path.isdir(shared_dir):
            mine = os.path.basename(path)
            names = set(os.listdir(shared_dir))
            for name in list(names):
                real = evicted_name(name)
                if real and real != mine and SHARED_FILE.fullmatch(real):
                    other = os.path.join(shared_dir, real)
                    if fetch_from_icloud(other, wait=wait) and os.path.exists(other):
                        names.add(real)
            for name in names:
                other = os.path.join(shared_dir, name)
                if name == mine or not SHARED_FILE.fullmatch(name):
                    continue
                try:
                    mtime = os.path.getmtime(other)
                    present.add(other)
                    if known_mtimes.get(other) == mtime:
                        continue
                    with open(other, encoding="utf-8") as f:
                        updates[other] = (mtime, Counts.from_json(json.load(f)))
                except (OSError, ValueError, AttributeError, TypeError):
                    continue
        removed = set(known_mtimes) - present
        return (updates, removed, pruned)

    def apply_others(self, scan_result):
        """Merge peer updates from `write_and_scan` back under lock; returns
        whether summed counts changed."""
        updates, removed, pruned = scan_result
        changed = pruned or bool(updates) or bool(removed)
        for p in removed:
            self._others.pop(p, None)
        self._others.update(updates)
        if changed:
            self._sum()
        return changed

    def save(self):
        """Write this machine's counts, then pick up the other machines'."""
        snapshot = self.snapshot_for_save()
        result = self.write_and_scan(snapshot, wait=False)
        self.apply_others(result)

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


def load_lm(model_id="Qwen/Qwen3-0.6B-Base", mlx_cache_mb=512, quantize_bits=QUANTIZE_BITS):
    """The context LM, from the local Hugging Face cache without asking the
    network whether it changed (about 1 s faster, and works offline); online
    only when it is not cached yet."""
    import huggingface_hub.constants as hub
    from huggingface_hub.errors import LocalEntryNotFoundError

    os.environ["HF_HUB_OFFLINE"] = "1"
    hub.HF_HUB_OFFLINE = True  # read at import time; set it for this process too
    try:
        return ce.ContextLM(model_id, 64, mlx_cache_mb, quantize_bits=quantize_bits)
    except LocalEntryNotFoundError:  # not in the cache: fetch it once
        os.environ.pop("HF_HUB_OFFLINE", None)
        hub.HF_HUB_OFFLINE = False
        return ce.ContextLM(model_id, 64, mlx_cache_mb, quantize_bits=quantize_bits)


class Engine:
    def __init__(self, personal, model_id="Qwen/Qwen3-0.6B-Base", use_lm=True,
                 top_k=50, weights=(0.7, 0.1, 0.2), mlx_cache_mb=512,
                 exact_top=EXACT_TOP, swaps=True, quantize_bits=QUANTIZE_BITS,
                 prefix_budget=PREFIX_BUDGET):
        """exact_top: how many leading candidates get exact LM scores (None:
        all); swaps: also offer words found by swapping two adjacent keys;
        quantize_bits: MLX weight quantization (default 4, None for full precision);
        prefix_budget: cap on unique trie prefixes per keystroke (None: exhaustive)."""
        self.occ = cs.load_occ(os.path.join(LEXICON, "phrase.occ"))
        self.readings = cs.load_readings(
            os.path.join(LEXICON, "BPMFMappings.txt"), os.path.join(LEXICON, "BPMFBase.txt")
        )
        self.personal = personal
        self.top_k = top_k
        self.weights = weights
        self.exact_top = exact_top
        self.swaps = swaps
        self.prefix_budget = prefix_budget
        # key0 (first symbol of each char) -> [(word, reading)], every lexicon
        # word in Traditional characters: a word with no corpus frequency still
        # shows, ranked low; simplified and rare forms never do.
        self.index = collections.defaultdict(list)
        # First Zhuyin symbol -> {lead char of 2+ char words: max corpus occ},
        # used to pick which 1st-token prefixes to precompute after key 1.
        self._sym_lead_occ = collections.defaultdict(dict)
        for word, rs in self.readings.items():
            if not is_traditional(word):
                continue
            occ_w = self.occ.get(word, 0)
            for r in rs:
                self.index[tuple(s[0] for s in r)].append((word, r))
                if len(word) >= 2:
                    leads = self._sym_lead_occ[r[0][0]]
                    ch0 = word[0]
                    if occ_w > leads.get(ch0, -1):
                        leads[ch0] = occ_w
        # (character, syllable) pairs _lm_compose may join. The character
        # must be at least LM_CHAR_SHARE as frequent as the commonest one read
        # so: the LM, trained mostly on Simplified text, would otherwise pick
        # 气 for 氣 and 后 for 後 (Big5 has both; Taiwanese text uses the
        # second). And the reading must be one the character is used with,
        # judged by the lexicon's words containing it (at least
        # LM_READING_SHARE of their frequency, when it is in any): not 兒 read
        # ㄋㄧˊ or 會 read ㄎㄨㄞˋ, which the LM takes for 兒 and 會.
        commonest = collections.Counter()
        used = collections.defaultdict(collections.Counter)  # char -> syllable -> occ
        for word, rs in self.readings.items():
            if len(word) == 1:
                for r in rs:
                    commonest[r[0]] = max(commonest[r[0]], self.occ.get(word, 0))
            elif self.occ.get(word, 0) > 0:
                for r in rs:
                    for ch, syl in zip(word, r):
                        used[ch][syl] += self.occ[word]
        self._reading_use = used
        self._joinable = set()
        for word, rs in self.readings.items():
            if len(word) != 1:
                continue
            in_words = sum(used[word].values())
            for (syl,) in rs:
                if self.occ.get(word, 0) >= LM_CHAR_SHARE * commonest[syl] > 0 and (
                    not in_words or used[word][syl] >= LM_READING_SHARE * in_words
                ):
                    self._joinable.add((word, syl))
        self.lm = (
            load_lm(model_id, mlx_cache_mb, quantize_bits=quantize_bits)
            if use_lm
            else None
        )
        self.context = ""
        self.prev = None
        # One HistoryEntry per piece of context since the last re-prime (older
        # ones may already have scrolled out of a context cut to the window), for
        # undo; bounded, as the daemon runs for days.
        self.history = collections.deque(maxlen=50)
        self.pieces = {}  # composed candidate -> the lexicon words it joins
        self._lm_scores = {}  # word -> exact log P(word | context)
        self._lm_bounds = {}  # word -> upper bound of it, until scored exactly
        # Structural match cache (groups -> [(word, quality)]) is static and
        # never cleared; _matches holds frequency-sorted tuples and is
        # invalidated only for key0 buckets touched by a commit/undo.
        self._raw_matches = {}
        self._matches = {}
        self._matches_by_key0 = collections.defaultdict(set)
        self._sym_lead_toks = {}  # lazy sym -> [(tok_id, ch0, max_occ)]
        self._first_tok = {}  # word -> (its first LM token, whether it has more)
        self._beam_states = {}  # (whole, groups[:i]) -> _lm_compose's states at i, this context
        self._beam_steps = {}  # (whole, text, groups) -> _steps after text, this context
        # Phrases the user committed that the lexicon lacks (站起來了, 好喔),
        # learned whole and indexed like lexicon words: phrase -> (pieces,
        # readings). Seeded from the personal counts.
        self._phrases = {}
        self._segment = ce.make_segmenter(self.readings, self.occ)
        self.index_learned_phrases()
        # Terms counted when typed, with the commit number they were typed at,
        # whose occurrence the text before the cursor has not shown yet: that
        # sighting must not count again. Forgotten after TYPED_MEMORY commits.
        self._typed_unseen = collections.defaultdict(collections.deque)
        self._commits = 0
        self._log_total = math.log(sum(c for c in self.occ.values() if c > 0))
        self.english = load_english(MESSAGES)
        if self.lm:
            self.lm.reset("")
            self.lm.warmup_tree()

    def attach_lm(self, lm):
        """Start ranking with `lm` (loaded after the engine started serving)."""
        self.lm = lm
        self._sym_lead_toks.clear()
        self._first_tok.clear()
        self._forget_scores()
        lm.reset(self.context[-CLIENT_CONTEXT_CHARS:])

    # ------------------------------------------------------------ candidates

    def _readings_of(self, word):
        """A lexicon word's readings, or a learned phrase's."""
        hit = self.readings.get(word)
        if hit is not None:
            return hit
        return self._phrases[word][1] if word in self._phrases else ()

    def index_learned_phrases(self):
        """Index every phrase in the personal counts not indexed yet: at start,
        and when another machine's counts arrive (ime/server.py)."""
        for word in list(self.personal.uni):
            if word not in self.readings and word not in self._phrases:
                self._add_phrase(word)

    def _add_phrase(self, text, pieces=None):
        """Index a learned phrase made of lexicon words, so typing it finds it
        and its personal count ranks it (`pieces`: how it was joined, maybe
        from learned phrases; else the lexicon's segmentation)."""
        if (
            text in self.readings or text in self._phrases or len(text) < 2
            or not all(map(cs.is_cjk, text)) or not is_traditional(text)
        ):
            return
        pieces = tuple(
            q for p in (pieces or self._segment(text))
            for q in (self._phrases[p][0] if p in self._phrases else (p,))
        )
        if not all(p in self.readings for p in pieces):
            return
        # Commonest readings first, so the cap keeps those (行 is ㄒㄧㄥˊ far
        # more often than the lexicon's first, ㄏㄤˋ).
        combos = itertools.islice(
            itertools.product(*(self._readings_by_use(p) for p in pieces)), PHRASE_READINGS
        )
        readings = [tuple(syl for r in combo for syl in r) for combo in combos]
        self._phrases[text] = (pieces, readings)
        key0s = set()
        for r in readings:
            key0 = tuple(s[0] for s in r)
            self.index[key0].append((text, r))
            key0s.add(key0)
        for groups in [g for g in self._raw_matches if tuple(x[0] for x in g) in key0s]:
            del self._raw_matches[groups]
        self._invalidate_matches((text,))

    def _remove_phrase(self, text):
        """Stop offering a learned phrase (its count went back to nothing)."""
        _, readings = self._phrases.pop(text)
        key0s = {tuple(s[0] for s in r) for r in readings}
        for key0 in key0s:
            self.index[key0] = [(w, r) for w, r in self.index[key0] if w != text]
            for groups in self._matches_by_key0.pop(key0, ()):
                self._matches.pop(groups, None)
        for groups in [g for g in self._raw_matches if tuple(x[0] for x in g) in key0s]:
            del self._raw_matches[groups]
        self._beam_states.clear()
        self._beam_steps.clear()

    def _readings_by_use(self, word):
        """A lexicon word's readings; a character's commonest in words first."""
        rs = self.readings[word]
        if len(word) != 1:
            return rs
        return sorted(rs, key=lambda r: -self._reading_use[word][r[0]])

    def _invalidate_matches(self, pieces=None):
        """Drop frequency-sorted `_matches` entries affected by `pieces`
        (or all entries when `pieces is None`), keeping static `_raw_matches`."""
        if pieces is None:
            self._matches.clear()
            self._matches_by_key0.clear()
            self._beam_states.clear()  # built from _match's order
            self._beam_steps.clear()
            return
        key0s = {
            tuple(s[0] for s in r)
            for piece in pieces
            for r in self._readings_of(piece)
        }
        for key0 in key0s:
            for groups in self._matches_by_key0.pop(key0, ()):
                self._matches.pop(groups, None)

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
        key0 = tuple(g[0] for g in groups)
        raw = self._raw_matches.get(groups)
        if raw is None:
            best = {}
            for word, reading in self.index.get(key0, ()):
                quality = 0
                for g, syl in zip(groups, reading):
                    if syl.startswith(g):
                        continue
                    if not cs.is_subsequence(g, syl):
                        break
                    quality = 1
                else:
                    best[word] = min(best.get(word, 1), quality)
            raw = list(best.items())
            if len(self._raw_matches) > 20000:
                self._raw_matches.clear()
            self._raw_matches[groups] = raw
        uni = self.personal.uni
        # A log-probability (negative), so joining more pieces costs more.
        hit = sorted(
            (
                (w, q, math.log((self.occ.get(w, 0) or 0.5) + 100 * uni[w]) - self._log_total)
                for w, q in raw
            ),
            key=lambda x: (x[1], -x[2]),
        )
        if len(self._matches) > 20000:
            self._matches.clear()
            self._matches_by_key0.clear()
        self._matches[groups] = hit
        self._matches_by_key0[key0].add(groups)
        return hit

    def _spells(self, groups, word):
        """Whether the groups spell out one of the word's readings, every
        syllable whole (its tone may be left out)."""

        # Every lexicon syllable ends in exactly one tone mark (see
        # collision_stats.normalize_syllable), and a group never starts with one.
        return any(
            len(r) == len(groups) and all(g in (syl, syl[:-1]) for g, syl in zip(groups, r))
            for r in self._readings_of(word)
        )

    def _reads_as(self, groups, word):
        """Whether the groups match one of the word's readings, tones aside."""

        def toneless(s):
            return "".join(c for c in s if c not in TONE_SYMBOLS)

        for reading in self.readings.get(word, ()):
            if len(reading) == len(groups) and all(
                toneless(g)[0] == syl[0] and cs.is_subsequence(toneless(g), toneless(syl))
                for g, syl in zip(groups, reading)
            ):
                return True
        return False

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

    def _lm_compose(self, groups, max_piece=4, whole=False):
        """_compose led by the LM instead of frequency: a beam search over
        the groups in which each step may extend a partial text with any
        lexicon word matching the next groups, ranked by the LM's next-token
        distribution after that text, so a rarer character the context calls
        for (逼 in 你最牛逼, ㄋㄧㄗㄨㄟㄋㄧㄡㄅㄧ) is not cut by frequency.

        A partial text's exact score plus the next word's first-token log-
        probability estimates the longer text's (only an estimate: tokens can
        merge across the join, as 想象 does); the best 2*beam estimates at
        each position get exact scores (one tree pass) and the best `beam` of
        those go on. Returns [(text, pieces, 0)], joins of two or more words
        typed in order (_compose still offers the rest). `whole`: only words
        whose every character is spelled out (a whole syllable, tone optional).
        """
        lm = self.lm
        beam, keep = LM_BEAM, LM_KEEP
        n = len(groups)
        # ends[i]: (estimated score, text, pieces) of partial texts covering groups[:i]
        ends = [[] for _ in range(n + 1)]
        ends[0] = [(0.0, "", ())]
        # The states at position i depend only on groups[:i], and a word's
        # estimate after a text only on the text and the word's groups; the
        # next key changes only the last group or adds one, so both are kept
        # (until the context changes) and a key costs a pass or two, not two
        # per character.
        for i in range(n):
            if not ends[i]:
                continue
            if i:
                key = (whole, groups[:i])
                states = self._beam_states.get(key)
                if states is None:
                    states = self._beam_states[key] = self._exact_best(ends[i], beam)
            else:
                states = ends[0]
            spans = [groups[i:j] for j in range(i + 1, min(n, i + max_piece) + 1)]
            todo = [
                t for _, t, _ in states
                if t and any((whole, t, span) not in self._beam_steps for span in spans)
            ]
            if todo:
                lm._eval_prefixes([tuple(lm.encode(t)) for t in todo])
            for score, text, pieces in states:
                for span in spans:
                    steps = self._beam_steps.get((whole, text, span))
                    if steps is None:
                        if len(self._beam_steps) > 20000:
                            self._beam_steps.clear()
                        dist = lm._prefix_lp[tuple(lm.encode(text))] if text else lm._last_lp_np
                        steps = self._beam_steps[(whole, text, span)] = self._steps(span, dist, whole)
                    for delta, word in steps:
                        ends[i + len(span)].append((score + delta, text + word, pieces + (word,)))
        joins = [s for s in ends[n] if len(s[2]) > 1]  # single words: _match has them
        return [(text, pieces, 0) for _, text, pieces in self._exact_best(joins, keep)]

    def _steps(self, span, dist, whole):
        """[(estimated log-probability, word)] of the words that may extend a
        text over the groups `span`, from the LM's next-token distribution
        `dist` after that text (see _lm_compose)."""
        out = []
        # Words of several tokens share their first token's estimate: a rare
        # character's first byte token is shared by dozens. The commonest two
        # per first token go on.
        sharing = collections.Counter()
        for word, q, _ in self._match(span):
            if q:
                break  # _match sorts quality 0 first, then by frequency
            # A character only in a reading it is joinable in, among those
            # its group matched at quality 0 (the group starts the syllable).
            if len(word) == 1 and not any(
                (word, syl) in self._joinable for (syl,) in self.readings[word] if syl.startswith(span[0])
            ):
                continue
            if whole and not self._spells(span, word):
                continue
            tok, multi = self._first_token(word)
            if multi:
                sharing[tok] += 1
                if sharing[tok] > 2:
                    continue
            out.append((float(dist[tok]), word))
        return out

    def _exact_best(self, states, k):
        """The best k (score, text, pieces) by exact LM score, taken from the
        best 2k by the given (estimated) score; one tree pass."""
        best = {}
        for state in sorted(states, key=lambda s: -s[0]):
            if state[1] not in best:
                best[state[1]] = state
                if len(best) == 2 * k:
                    break
        texts = list(best)
        exact = self.lm.score_tree(texts)
        ranked = sorted(zip(exact, texts), key=lambda x: -x[0])[:k]
        return [(score, text, best[text][2]) for score, text in ranked]

    @staticmethod
    def _likely_split(groups, fewest):
        """Whether the LM should join words for this split: one with the
        fewest characters, or one more where a character is a lone medial
        right after a lone initial (ㄨㄛ|ㄇ|ㄧ|ㄑ, 我們以前). Without tones
        every split costs the same, and joins on the others (ㄐㄧ|ㄢ|ㄇㄧㄢ or
        ㄐ|ㄧㄢ|ㄇㄧㄢ for 見面) only cost time and push real words down."""
        if len(groups) == fewest:
            return True
        return len(groups) == fewest + 1 and any(
            len(prev) == 1 and category(prev) == 0 and len(g) == 1 and category(g) == 1
            for prev, g in zip(groups, groups[1:])
        )

    def _first_token(self, word):
        """(the word's first LM token, whether it has more than one)."""
        hit = self._first_tok.get(word)
        if hit is None:
            ids = self.lm.encode(word)
            hit = self._first_tok[word] = (ids[0], len(ids) > 1)
        return hit

    def candidates(self, symbols):
        """{candidate: cost} over every way to split the symbols into characters.

        Cost = the split's cost (see segmentations) + 1 if a symbol had to be
        skipped to match, + SWAP_COST if two adjacent keys had to be swapped;
        lower cost ranks first, the LM orders within a cost.
        """
        found = {}
        self.pieces = {}  # only the latest ranking's joins can be committed
        segs = segmentations(symbols)
        for groups, split_cost in segs:
            for word, q, _ in self._match(groups):
                found[word] = min(found.get(word, 99), split_cost + q)
        lm_splits = LM_SPLITS if self.lm is not None and self.lm.has_tree_kernel() else 0
        fewest = min(len(g) for g, _ in segs) if segs else 0
        for groups, split_cost in segs[:16]:
            if len(groups) < 2:
                continue
            joined = self._compose(groups)
            if lm_splits and len(groups) >= LM_MIN_GROUPS and self._likely_split(groups, fewest):
                lm_splits -= 1
                whole = len(groups) > LM_MAX_ABBREVIATED_GROUPS
                joined = self._lm_compose(groups, whole=whole) + joined
            for text, pieces, q in joined:
                # A lexicon word joined from pieces read some other way (不 +
                # 會 read ㄎㄨㄞˋ, for ㄅㄨㄎ) is not that word as typed: one
                # tier down. Unless only the tones differ (這個 is ㄓㄜˋ ㄍㄜ˙
                # in the lexicon; ㄓㄍㄜˋ means it all the same).
                if text in self.readings and not self._reads_as(groups, text):
                    q += 1
                if split_cost + q < found.get(text, 99):
                    found[text] = split_cost + q
                    self.pieces[text] = pieces
        # Two adjacent keys typed in the wrong order (ㄧㄐ for ㄐㄧ, ㄇ˙ㄣ for
        # ㄇㄣ˙, ㄇㄨ for ㄨㄇ): words matching the swapped keys, one tier down.
        if self.swaps:
            for i in range(len(symbols) - 1):
                if symbols[i] == symbols[i + 1]:
                    continue
                swapped = symbols[:i] + [symbols[i + 1], symbols[i]] + symbols[i + 2:]
                for groups, split_cost in segmentations(swapped):
                    for word, q, _ in self._match(groups):
                        cost = split_cost + q + SWAP_COST
                        if cost < found.get(word, 99):
                            found[word] = cost
        # The same keys read as letters: one of the user's English terms. A
        # term of 3+ letters goes first (a Chinese abbreviation rarely spells
        # one); a 2-letter one (md) competes at the best cost and the LM decides.
        letters = "".join(KEY_OF[s] for s in symbols)
        word = None
        if letters.isascii() and letters.isalnum():
            word = self.english.get(letters) or self.personal.english_form(letters)
        if word:
            found[word] = -1 if len(letters) >= 3 else 0
        return found

    def precompute_for_symbol(self, sym, k=PRECOMPUTE_PREFIXES):
        """Speculatively evaluate the top-k 1st-token prefixes for a single
        leading Zhuyin symbol during idle time between key 1 and key 2."""
        if not self.lm or self.lm._last_lp_np is None or k <= 0:
            return 0
        toks = self._sym_lead_toks.get(sym)
        if toks is None:
            best = {}  # tok_id -> (max_occ, ch0)
            for ch0, occ_w in self._sym_lead_occ.get(sym, {}).items():
                ids = self.lm.encode(ch0)
                if not ids:
                    continue
                t0 = ids[0]
                prev = best.get(t0)
                if prev is None or occ_w > prev[0]:
                    best[t0] = (occ_w, ch0)
            toks = [(t0, ch0, occ_w) for t0, (occ_w, ch0) in best.items()]
            self._sym_lead_toks[sym] = toks
        if not toks:
            return 0
        lp0 = self.lm._last_lp_np
        uni = self.personal.uni
        ranked = sorted(
            toks,
            key=lambda item: float(lp0[item[0]]) + 0.30 * math.log((item[2] or 0.5) + 100 * uni[item[1]]),
            reverse=True,
        )
        return self.lm.precompute_tokens([item[0] for item in ranked[:k]])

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
        scored_set = set(scored)
        lm_ms = 0.0
        if self.lm:
            t = time.perf_counter()
            fresh = [w for w in scored if w not in self._lm_scores and w not in self._lm_bounds]
            if fresh:
                firsts, lengths = self.lm.first_token(fresh)
                for w, lp, n in zip(fresh, firsts, lengths):
                    (self._lm_scores if n == 1 else self._lm_bounds)[w] = lp
            # Resolve any bounded words whose prefixes are already cached (0 GPU work).
            free = [w for w in scored if w in self._lm_bounds and self.lm.has_all_prefixes(w)]
            if free:
                for w, lp in zip(free, self.lm.score_cached(free)):
                    self._lm_scores[w] = lp
                    del self._lm_bounds[w]
            lm_ms += time.perf_counter() - t

        a, b, c = self.weights
        total = self.personal.total
        prev_n = uni[self.prev] if self.prev else 0
        typed = "".join(symbols)
        picked = self.personal.picks.get(typed, {}) if len(symbols) >= PICK_MIN_SYMBOLS else {}

        def key(w, allow_bounds=True):
            # Typed-in-order matches first; within them the LM mixture, then
            # the rest by frequency. Before scoring, bounded words use their
            # first-token upper bound; after a budgeted pass, remaining
            # unscored words fall back to the frequency tier so loose upper
            # bounds never outrank exact LM scores.
            freq = math.log(self.occ.get(w, 0) or 0.5)
            if not self.lm or w not in scored_set:
                return (-cands[w], 0, uni[w], freq)
            lp = self._lm_scores.get(w)
            if lp is None:
                if not allow_bounds:
                    return (-cands[w], 0, uni[w], freq)
                lp = self._lm_bounds[w]
            p = a * math.exp(lp)
            if total:
                p += b * uni[w] / total
            if prev_n:
                p += c * self.personal.bi[(self.prev, w)] / prev_n
            bonus = PICK_BONUS * math.log1p(picked[w]) if w in picked else 0.0
            return (-cands[w], 1, math.log(max(p, 1e-300)) + bonus, freq)

        def score_now(words):
            nonlocal lm_ms
            if not words:
                return
            t = time.perf_counter()
            for w, lp in zip(words, self.lm.score_tree(words)):
                self._lm_scores[w] = lp
                del self._lm_bounds[w]
            lm_ms += time.perf_counter() - t

        ranked = sorted(cands, key=key, reverse=True)
        top = len(ranked) if self.exact_top is None else min(self.exact_top, len(ranked))

        def bounded_reaching_page(cut_cost):
            """Still-bounded words (within cut_cost) whose upper bound reaches
            the top-th settled key (exact LM or unscored): the only ones that
            can still change page one, since an exact score never exceeds its
            bound."""
            ordered = sorted(cands, key=key, reverse=True)
            settled = [key(w) for w in ordered if w not in self._lm_bounds]
            floor = settled[top - 1] if len(settled) >= top else None
            return [
                w for w in ordered
                if w in self._lm_bounds
                and cands[w] <= cut_cost
                and (floor is None or key(w) >= floor)
            ]

        if self.lm and any(w in self._lm_bounds for w in ranked[:top]):
            cut_cost = cands[ranked[top - 1]] if self.exact_top is not None and top > 0 else 99
            eligible = bounded_reaching_page(cut_cost)
            if self.exact_top is not None and self.prefix_budget is not None and eligible:
                # Budgeted tree scoring, then a second pass for whatever page-one
                # contenders the budget missed. The budget allocates up to `prefix_budget`
                # unique trie prefixes across BOTH cached and uncached multi-token
                # candidates (ordered by first-token LM + frequency prior). When
                # post-key-1 precompute already covered the top prefixes, zero GPU
                # passes are needed.
                lp0 = self.lm._last_lp_np
                pfx_cache = self.lm._prefix_lp
                pool = [
                    w for w in scored
                    if cands[w] <= cut_cost
                    and (w in self._lm_bounds or (w in self._lm_scores and len(self.lm.encode(w)) > 1))
                ]

                def prio(w):
                    s = self.lm.encode(w)
                    flp = float(lp0[s[0]]) if lp0 is not None else self._lm_bounds.get(w, self._lm_scores[w])
                    bi_w = self.personal.bi[(self.prev, w)] if prev_n else 0
                    return (
                        cands[w],
                        -(flp + 0.30 * math.log((self.occ.get(w, 0) or 0.5) + 100 * uni[w] + 500 * bi_w)),
                    )

                pool.sort(key=prio)
                budget_prefixes = set()
                to_score = []
                for w in pool:
                    s = self.lm.encode(w)
                    w_pfxs = {tuple(s[:d]) for d in range(1, len(s))}
                    if len(budget_prefixes | w_pfxs) <= self.prefix_budget or not budget_prefixes:
                        budget_prefixes |= w_pfxs
                        if w in self._lm_bounds:
                            to_score.append(w)
                avail = budget_prefixes | set(pfx_cache)
                to_score_set = set(to_score)
                for w in eligible:
                    if w not in to_score_set:
                        s = self.lm.encode(w)
                        if all(tuple(s[:d]) in avail for d in range(1, len(s))):
                            to_score.append(w)
                score_now(to_score)
                # Second pass, only when needed: a word the budget left out
                # still belongs on page one if its bound reaches the page.
                # Scoring those keeps page one's words exact (their order up
                # to batch noise); without it they fell to the frequency tier
                # (進度 for ㄐㄉ went from 3rd to 33rd).
                score_now(bounded_reaching_page(cut_cost))
                ranked = sorted(cands, key=lambda w: key(w, allow_bounds=False), reverse=True)
            else:
                score_now(eligible)
                ranked = sorted(cands, key=key, reverse=True)
        t3 = time.perf_counter()
        ms = lambda x: 1000 * x  # noqa: E731
        return ranked, {"total": ms(t3 - t0), "lm": ms(lm_ms), "scored": len(scored)}

    # ------------------------------------------------------------ commits

    def _forget_scores(self):
        """The context changed: every LM score and bound is stale."""
        self._lm_scores.clear()
        self._lm_bounds.clear()
        self._beam_states.clear()
        self._beam_steps.clear()
        if self.lm:
            self.lm.clear_prefix_cache()

    def _append_context(self, text):
        """A commit's text joins the context (and counts as a commit)."""
        self._commits += 1
        self._extend_context(text)

    def _extend_context(self, text):
        """Text joins the context: the LM is fed it, or re-primed past the cap."""
        self.context += text
        self._forget_scores()
        if len(self.context) > MAX_CONTEXT_CHARS:
            self.context = self.context[-CLIENT_CONTEXT_CHARS:]
            if self.lm:
                self.lm.reset(self.context)
        elif self.lm:
            self.lm.feed(text)

    def observe_english(self, word):
        """The user typed an English term (Shift+letter, or picked a candidate).
        Returns whether it counted (stopwords and non-words do not)."""
        if not self.personal.learn_english(word):
            return False
        self._typed_unseen[word].append(self._commits)
        return True

    def _take_typed(self, word):
        """True if `word` was typed recently and not yet seen in context; consumes it."""
        typed = self._typed_unseen.get(word)
        while typed and typed[0] < self._commits - TYPED_MEMORY:
            typed.popleft()  # the app never showed it: forget
        if not typed:
            self._typed_unseen.pop(word, None)
            return False
        typed.popleft()
        if not typed:
            del self._typed_unseen[word]
        return True

    def observe_context(self, text, cut=None):
        """Learn English terms from the text before the cursor, each occurrence once.

        An occurrence is identified by the term and the OCCURRENCE_PREFIX
        characters before it, which stay the same as the user keeps typing
        after it. In a full window, terms too close to its start are skipped
        (their prefix shifts as the window slides), as is a term ending at the
        cursor (it may be half typed). The first sighting of a term just typed
        is that same occurrence, already counted. `cut`: whether the front
        end cut the text at its window; None (unknown) judges by length, which
        an emoji (two UTF-16 units there, one character here) can fool.
        """
        full = cut if cut is not None else len(text) >= CLIENT_CONTEXT_CHARS
        for m in english_terms(text):
            if (full and m.start() < OCCURRENCE_PREFIX) or m.end() == len(text):
                continue
            word = m.group()
            key = occurrence_key(text[max(0, m.start() - OCCURRENCE_PREFIX): m.start()] + word)
            if not self.personal.first_sighting(key):
                continue
            if not self._take_typed(word):
                self.personal.learn_english(word)

    # self.history holds one HistoryEntry per piece of context since the last
    # re-prime, newest last, so undo() can take back the latest commit.

    def _pieces_of(self, word):
        """The lexicon words a committed candidate is learned as."""
        if word in self.readings:
            return (word,)
        if word in self.pieces:  # joined in the latest ranking
            return self.pieces[word]
        if word in self._phrases:  # a learned phrase, found as a whole
            return self._phrases[word][0]
        return (word,)  # an English term, or a word no ranking joined

    def commit(self, word, symbols=None):
        """Commit a candidate: it becomes context, and its words are learned.
        With `symbols`, the Zhuyin it was typed as, that choice is recorded
        too, so it ranks first for them next time (the daemon passes them
        only for a word that was not ranked first: the picks stay few)."""
        learned = []
        pieces = self._pieces_of(word)
        english = (word,) if ENGLISH_WORD.fullmatch(word) and self.observe_english(word) else ()
        for piece in pieces:
            self.personal.learn(piece, self.prev)
            learned.append((piece, self.prev))
            self.prev = piece
        if len(pieces) > 1:
            # The phrase itself too, so the next time it is typed it ranks
            # by how often it was chosen, not only its pieces.
            self.personal.learn(word, None)
            learned.append((word, None))
            self._add_phrase(word, pieces)
        pick = None
        if symbols and len(symbols) >= PICK_MIN_SYMBOLS:
            pick = (symbols, word)
            self.personal.learn_pick(symbols, word)
        self.history.append(HistoryEntry(word, learned[0][1], learned, english, pick, time.monotonic()))
        self._invalidate_matches(pieces + (word,))
        self._append_context(word)

    def commit_english(self, text):
        """Commit English typed outside the candidates (Shift+letter): a word,
        counted as a term, or with the front end's "English until Enter" a
        phrase, of which only the words that look like names count (see
        looks_like_term): the rest is ordinary English, not the user's terms."""
        words = [m.group() for m in ENGLISH_WORD.finditer(text)]
        if len(words) > 1:
            words = [w for w in words if looks_like_term(w)]
        english = tuple(w for w in words if self.observe_english(w))
        self.history.append(HistoryEntry(text, self.prev, [], english, None, time.monotonic()))
        self.prev = None
        self._append_context(text)

    def commit_text(self, text):
        """Commit raw text (punctuation): context only, not learned."""
        self.history.append(HistoryEntry(text, self.prev, [], ()))
        self.prev = None
        self._append_context(text)

    def set_context(self, text, after=None, deleted=None):
        """Align the LM's context with the text before the cursor in the app.

        No-op when it already ends that way (our own commits). When it lacks
        our last commits: if a deleting key reached the app (`deleted`, how
        many since our last commit, counted by the front end; None if
        unknown), they were deleted there and may be taken back (see
        _take_back); if not, the app has not shown them yet, and our context
        stays. When it is our context plus more (a space or English typed
        past the input method), only the addition is fed; otherwise the LM is
        re-primed. The previous word is kept only if the text still ends with
        it. `after`: the first few characters after the cursor, if the app
        says; when it starts with our missing entries, the cursor was moved
        back over them, and the LM is re-primed. Returns the words taken back.
        """
        text = text[-CLIENT_CONTEXT_CHARS:]
        if self.context.endswith(text) and (text or not self.context):
            return []
        taken_back = []
        trailing = self._trailing_entries(text)
        if trailing is not None:
            k, commits = trailing
            gone = "".join(e.text for e in list(self.history)[-k:])
            if after and gone[: len(after)] == after[: len(gone)]:
                pass  # the cursor was moved back over them: re-primed below
            elif not (deleted and deleted > 0):
                return []  # the app has not shown our last commits yet: keep our context
            else:
                taken_back = self._take_back(k, commits)
        if self.context.endswith(text) and (text or not self.context):
            return taken_back
        shared = overlap(self.context, text)
        if text and shared >= min(len(text), CONTEXT_OVERLAP_MIN):
            self.prev = None  # something now sits between the last word and the next
            self.history.append(HistoryEntry(text[shared:], None, [], ()))
            self._extend_context(text[shared:])
            return taken_back
        self.context = text
        self.history.clear()  # it no longer lines up with the context
        self._forget_scores()
        if self.prev and not text.endswith(self.prev):
            self.prev = None
        if self.lm:
            self.lm.reset(text)
        return taken_back

    def _trailing_entries(self, text):
        """If the app's text `text` is our context without its last few
        history entries (at most CORRECTION_MAX_WORDS of them commits), the
        app does not show those: (how many, the commits among them, newest
        first); else None. Deleted there, or not shown yet."""
        removed = 0
        commits = []
        for k, entry in enumerate(reversed(self.history), 1):
            removed += len(entry.text)
            if entry.committed_at is not None:
                commits.append(entry)
            if len(commits) > CORRECTION_MAX_WORDS or removed > len(self.context):
                return None
            if deleted_to(self.context[: len(self.context) - removed], text):
                return k, commits
        return None

    def _take_back(self, k, commits):
        """The last k history entries were deleted in the app (the caller saw
        a deleting key, and they are not right after the cursor). Their
        commits are unlearned when it looks like a correction: the newest at
        most CORRECTION_SECONDS old now that new input starts. Returns the
        words taken back, oldest first."""
        if not commits or time.monotonic() - commits[0].committed_at > CORRECTION_SECONDS:
            return []
        for _ in range(k):
            self._pop_entry()
        self._forget_scores()
        if self.lm:
            self.lm.reset(self.context[-CLIENT_CONTEXT_CHARS:])
        return [c.text for c in reversed(commits)]

    def _unlearn(self, entry):
        for piece, piece_prev in reversed(entry.learned):
            self.personal.learn(piece, piece_prev, sign=-1)
            if piece in self._phrases and self.personal.uni[piece] <= 0:
                self._remove_phrase(piece)
        if entry.pick:
            self.personal.learn_pick(*entry.pick, sign=-1)
        for term in entry.english:
            self.personal.learn_english(term, sign=-1)
            typed = self._typed_unseen.get(term)
            if typed:
                typed.pop()
                if not typed:
                    del self._typed_unseen[term]

    def undo(self):
        """Take back the last commit, and what it taught."""
        if not self.history:
            return None
        entry = self._pop_entry()
        self._forget_scores()
        if self.lm:
            self.lm.reset(self.context[-CLIENT_CONTEXT_CHARS:])
        return entry.text

    def _pop_entry(self):
        """Drop the last history entry from the context and unlearn what it
        taught (the caller forgets the LM scores and re-primes the LM)."""
        entry = self.history.pop()
        self._unlearn(entry)
        self.prev = entry.prev
        self.context = self.context[: max(0, len(self.context) - len(entry.text))]
        self._invalidate_matches([p for p, _ in entry.learned])
        return entry


class Storage(collections.namedtuple("Storage", "path shared_dir machine")):
    """Where this machine's counts live: its file, the shared folder (None
    when sync is off) and this machine's id (None when sync is off)."""


def storage():
    """The configured Storage: data/personal/model.json, or with sync on (see
    ime/sync.py) this machine's model-<machine>.json in the shared folder."""
    shared = None
    if os.path.exists(CONFIG):
        with open(CONFIG, encoding="utf-8") as f:
            shared = json.load(f).get("sync_dir")
    if not shared:
        return Storage(PERSONAL, None, None)
    ident = machine_id()
    return Storage(os.path.join(shared, f"model-{ident}.json"), shared, ident)


def hardware_uuid():
    out = subprocess.run(
        ["ioreg", "-rd1", "-c", "IOPlatformExpertDevice"], capture_output=True, text=True
    ).stdout
    m = re.search(r'"IOPlatformUUID" = "([^"]+)"', out)
    return m.group(1) if m else ""


def machine_id():
    """A stable name for this machine: host name plus a random tag, made once.

    It is remade if the hardware changed (a Mac restored from another's
    backup must not share that one's file).
    """
    path = os.path.join(SUPPORT, "machine-id")
    hw = hardware_uuid()
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            lines = f.read().split()
        if lines and (len(lines) < 2 or not hw or lines[1] == hw):
            return lines[0]  # (an ioreg failure is no reason to change ids)
    host = re.sub(r"[^A-Za-z0-9-]", "", socket.gethostname().split(".")[0]) or "mac"
    ident = f"{host}-{uuid.uuid4().hex[:6]}"
    os.makedirs(SUPPORT, mode=0o700, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"{ident}\n{hw}\n")
    return ident


def load_personal(path=None, messages=MESSAGES, readings=None, occ=None):
    """The saved personal model, or one seeded from past messages on first run.

    With sync on (see ime/sync.py) the counts live in the shared folder, one
    file per machine; with no `path` given, the configured place is used.
    """
    shared = None
    if path is None:
        path, shared, _ = storage()
    personal = PersonalModel(path, shared_dir=shared)
    # Only when no machine has counts yet: another one's file may already hold
    # the same messages.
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
