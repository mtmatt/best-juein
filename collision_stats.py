#!/usr/bin/env python3
"""Simulate abbreviated Zhuyin input and measure how often words collide.

Input model: the user types only the first Zhuyin symbol of every character
(我不知道 -> ㄨㄅㄓㄉ). When the wanted word is not the top candidate they add
more symbols of the LAST character only; the typed symbols must be a
subsequence of that syllable (so ㄇ˙ matches ㄇㄣ˙ but not ㄇㄚ). If the word is
still not first after the full syllable, they pick it from a numbered list.

Candidates are ranked by corpus frequency. Ties are resolved against the
target (pessimistic). All headline numbers are weighted by frequency, i.e.
they describe "what fraction of the words you actually type".

Data: McBopomofo (MIT) Source/Data/BPMFMappings.txt, BPMFBase.txt, phrase.occ.
Any file with "<phrase> <count>" lines can replace phrase.occ, e.g. counts
built from your own writing.

Usage:
  python3 -I collision_stats.py --mappings BPMFMappings.txt \
      --base BPMFBase.txt --occ phrase.occ [--worst 20] [--page 9]
"""

import argparse
import collections

TONE_MARKS = "ˊˇˋ˙"
TONE1 = "ˉ"  # first tone has no mark in the data; typed as space in Dachen.
ZHUYIN = {chr(c) for c in range(0x3105, 0x312A)}  # ㄅ .. ㄩ
LENGTH_GROUPS = ["1", "2", "3", "4", "5+"]


def is_cjk(ch):
    cp = ord(ch)
    return (
        0x3400 <= cp <= 0x9FFF
        or 0xF900 <= cp <= 0xFAFF
        or 0x20000 <= cp <= 0x3FFFF
    )


def normalize_syllable(token):
    """Return the syllable as typed: symbols followed by exactly one tone mark."""
    if token.startswith("˙"):  # neutral tone is sometimes written first
        token = token[1:] + "˙"
    body = token.rstrip(TONE_MARKS)
    tone = token[len(body):]
    if not body or len(tone) > 1 or any(c not in ZHUYIN for c in body):
        return None
    return body + (tone or TONE1)


def load_occ(path):
    occ = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 2:
                try:
                    occ[parts[0]] = int(parts[1])
                except ValueError:
                    pass
    return occ


def load_readings(mappings_path, base_path):
    """phrase -> list of readings (tuple of syllables), in file order."""
    readings = collections.defaultdict(list)

    def add(phrase, tokens):
        if len(tokens) != len(phrase) or not all(map(is_cjk, phrase)):
            return
        reading = tuple(normalize_syllable(t) for t in tokens)
        if None not in reading and reading not in readings[phrase]:
            readings[phrase].append(reading)

    with open(mappings_path, encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 2:
                add(parts[0], parts[1:])
    if base_path:
        # Format: <char> <reading> <pinyin> ... ; only the first two columns.
        with open(base_path, encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 2 and len(parts[0]) == 1:
                    add(parts[0], parts[1:2])
    return readings


def is_subsequence(typed, syllable):
    """typed[0] must equal the first symbol; the rest is an ordered subsequence."""
    if typed[0] != syllable[0]:
        return False
    rest = iter(syllable[1:])
    return all(c in rest for c in typed[1:])


def length_group(n):
    return str(n) if n < 5 else "5+"


class Simulator:
    def __init__(self, readings, occ, page):
        self.occ = occ
        self.page = page
        # Level-0 key (first symbol of each char) -> [(phrase, reading)].
        # Zero-count phrases are dropped: with pessimistic tie-breaking they can
        # never outrank a target that has a positive count.
        self.index = collections.defaultdict(list)
        for phrase, rs in readings.items():
            if occ.get(phrase, 0) <= 0:
                continue
            for r in rs:
                self.index[tuple(s[0] for s in r)].append((phrase, r))
        self._cache = {}

    def candidates(self, key0, typed_last):
        """phrase -> count for every phrase matching key0 and the last-char typing."""
        cache_key = (key0, typed_last)
        found = self._cache.get(cache_key)
        if found is None:
            found = {}
            for phrase, r in self.index.get(key0, ()):
                if phrase not in found and is_subsequence(typed_last, r[-1]):
                    found[phrase] = self.occ[phrase]
            self._cache[cache_key] = found
        return found

    def rank(self, target, key0, typed_last):
        cands = self.candidates(key0, typed_last)
        mine = cands[target]
        return 1 + sum(1 for p, c in cands.items() if p != target and c >= mine)

    def select_cost(self, rank):
        """Keys to pick a non-first candidate: one number key plus page flips."""
        return 0 if rank == 1 else 1 + (rank - 1) // self.page

    @staticmethod
    def prefix_steps(syl):
        return [syl[:k] for k in range(1, len(syl) + 1)]

    @staticmethod
    def tone_first_steps(syl):
        steps = [syl[0]]
        for k in range(1, len(syl)):
            steps.append(syl[0] + syl[1:k] + syl[-1])
        return steps

    def greedy(self, target, key0, steps):
        """Refine until the target is first; else pick from the list.

        Returns (cost, final_rank, typed_last_at_stop).
        """
        for extra, typed in enumerate(steps):
            r = self.rank(target, key0, typed)
            if r == 1:
                return extra, 1, typed
        return len(steps) - 1 + self.select_cost(r), r, steps[-1]

    def oracle(self, target, key0, steps):
        return min(
            extra + self.select_cost(self.rank(target, key0, typed))
            for extra, typed in enumerate(steps)
        )


def run(sim, readings, page, worst):
    stats = {g: collections.Counter() for g in LENGTH_GROUPS}
    for phrase, rs in readings.items():
        weight = sim.occ.get(phrase, 0)
        if weight <= 0:
            continue
        reading = rs[0]  # assume the user types the first-listed reading
        key0 = tuple(s[0] for s in reading)
        syl = reading[-1]
        st = stats[length_group(len(phrase))]
        st["phrases"] += 1
        st["mass"] += weight

        r0 = sim.rank(phrase, key0, syl[0])
        st["top1"] += weight * (r0 == 1)
        st["top3"] += weight * (r0 <= 3)
        st["topP"] += weight * (r0 <= page)
        st["cost_pick"] += weight * sim.select_cost(r0)

        prefix = sim.prefix_steps(syl)
        tone = sim.tone_first_steps(syl)
        if len(prefix) > 1:
            st["top1_prefix1"] += weight * (sim.rank(phrase, key0, prefix[1]) == 1)
            st["top1_tone1"] += weight * (sim.rank(phrase, key0, tone[1]) == 1)
        else:
            st["top1_prefix1"] += weight * (r0 == 1)
            st["top1_tone1"] += weight * (r0 == 1)

        cost_p, final_r, typed_p = sim.greedy(phrase, key0, prefix)
        cost_t, _, _ = sim.greedy(phrase, key0, tone)
        st["cost_prefix"] += weight * cost_p
        st["cost_tone"] += weight * cost_t
        st["cost_oracle"] += weight * sim.oracle(phrase, key0, prefix + tone[1:])
        st["unresolved"] += weight * (final_r > 1)

        # Segmentation ambiguity: a refinement without a tone mark is also a
        # valid level-0 key of a longer word (every Zhuyin letter can start a
        # syllable; tone marks cannot).
        if r0 > 1:
            st["refined_prefix"] += weight
            if typed_p[-1] not in TONE_MARKS + TONE1:
                longer = key0[:-1] + tuple(typed_p)
                rivals = [sim.occ[p] for p, _ in sim.index.get(longer, ())]
                if rivals:
                    st["seg_collide"] += weight
                    if max(rivals) >= weight:
                        st["seg_outrank"] += weight

    print_report(stats, page)
    print_worst(sim, worst)


def pct(num, den):
    return f"{100 * num / den:5.1f}%" if den else "   — "


def avg(num, den):
    return f"{num / den:5.2f}" if den else "  — "


def print_report(stats, page):
    rows = [
        ("詞數（頻率 > 0）", lambda s: f"{s['phrases']:>6}"),
        ("出現次數占比", None),
        ("只打首注音：首選命中", lambda s: pct(s["top1"], s["mass"])),
        ("只打首注音：前 3 名", lambda s: pct(s["top3"], s["mass"])),
        (f"只打首注音：前 {page} 名（第一頁）", lambda s: pct(s["topP"], s["mass"])),
        ("補 1 個注音後首選命中", lambda s: pct(s["top1_prefix1"], s["mass"])),
        ("補聲調後首選命中", lambda s: pct(s["top1_tone1"], s["mass"])),
        ("補完整個字仍非首選", lambda s: pct(s["unresolved"], s["mass"])),
        ("平均額外按鍵：只選字", lambda s: avg(s["cost_pick"], s["mass"])),
        ("平均額外按鍵：依序補注音", lambda s: avg(s["cost_prefix"], s["mass"])),
        ("平均額外按鍵：先補聲調", lambda s: avg(s["cost_tone"], s["mass"])),
        ("平均額外按鍵：最佳策略", lambda s: avg(s["cost_oracle"], s["mass"])),
        ("補注音時撞到較長詞的首注音", lambda s: pct(s["seg_collide"], s["refined_prefix"])),
        ("　其中較長詞頻率更高", lambda s: pct(s["seg_outrank"], s["refined_prefix"])),
    ]
    total = sum(s["mass"] for s in stats.values())
    header = f"{'指標':<24}" + "".join(f"{g + '字':>9}" for g in LENGTH_GROUPS)
    print(header)
    print("-" * 70)
    for label, fn in rows:
        if fn is None:
            cells = [pct(stats[g]["mass"], total) for g in LENGTH_GROUPS]
        else:
            cells = [fn(stats[g]) for g in LENGTH_GROUPS]
        print(f"{label:<24}" + "".join(f"{c:>9}" for c in cells))
    print()
    print("說明：百分比以詞頻加權；按鍵數不含 Enter；選字 = 1 個數字鍵（每翻一頁 +1）。")
    print("「撞到較長詞」的分母是需要補注音的情況；補聲調永遠不會撞到。")
    print()


def print_worst(sim, n):
    if n <= 0:
        return
    for length in (2, 3):
        buckets = []
        for key0, entries in sim.index.items():
            if len(key0) != length:
                continue
            counts = {p: sim.occ[p] for p, _ in entries}
            total = sum(counts.values())
            lost = total - max(counts.values())
            buckets.append((lost, total, key0, counts))
        buckets.sort(reverse=True)
        grand = sum(b[1] for b in buckets)
        print(f"最常打不中首選的 {length} 字組合（損失 = 該組總次數 − 首選次數）")
        for lost, total, key0, counts in buckets[:n]:
            top = sorted(counts.items(), key=lambda kv: -kv[1])[:8]
            words = " ".join(f"{p}({c})" for p, c in top)
            print(
                f"  {''.join(key0)}  候選 {len(counts):>4}  "
                f"損失占全部 {pct(lost, grand)}  {words}"
            )
        print()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mappings", required=True, help="BPMFMappings.txt")
    ap.add_argument("--base", help="BPMFBase.txt (single characters)")
    ap.add_argument("--occ", required=True, help="phrase.occ or '<phrase> <count>' file")
    ap.add_argument("--page", type=int, default=9, help="candidates per page")
    ap.add_argument("--worst", type=int, default=15, help="worst buckets to list")
    args = ap.parse_args()

    occ = load_occ(args.occ)
    readings = load_readings(args.mappings, args.base)
    sim = Simulator(readings, occ, args.page)
    run(sim, readings, args.page, args.worst)


if __name__ == "__main__":
    main()
