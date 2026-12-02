#!/usr/bin/env python3
"""Learn from text the user wrote elsewhere (a blog, notes): Markdown or text
files are added to this machine's personal counts, as if typed.

Front matter, code, HTML tags, Hugo shortcodes, images, link targets and URLs
are dropped; the rest is segmented by the lexicon like
data/personal/messages.jsonl and counted (words and word pairs), and English
terms next to Chinese text are learned as candidates.

Each paragraph is recorded by hash in imported-<machine>.json beside the
counts, so a paragraph is counted once however often this runs, in however
many files it appears, and on whichever machine sharing the counts (ime/sync.py)
runs it once the records have synced: an edited post adds only its changed
paragraphs. (Should the save fail after the counts were written but before
the record, the next run counts that text again.)

The ranking daemon is stopped while the counts are written (it saves first)
and started again afterwards through launchd if the agent is installed
(ime/agent.sh), else by the input method's next keystroke. Nothing is stopped
when there is nothing new.

Usage: .venv/bin/python ime/import_text.py [--dry-run] PATH...
       (a PATH that is a folder means every .md and .txt file under it)
"""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import collision_stats as cs  # noqa: E402
import context_eval as ce  # noqa: E402
import engine as eg  # noqa: E402
import sync  # noqa: E402

FRONT_MATTER = re.compile(r"\A(---|\+\+\+)\n.*?\n\1\n", re.S)
CODE = re.compile(r"```.*?```|`[^`\n]*`", re.S)
SHORTCODE = re.compile(r"\{\{[<%].*?[%>]\}\}", re.S)
TAG = re.compile(r"<[^>\n]+>")
IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
URL = re.compile(r"https?://[!-~]+")  # ASCII only: never the Chinese right after it
PARAGRAPH = re.compile(r"\n\s*\n")
RUNS = re.compile(r"[㐀-鿿豈-﫿]+|[^㐀-鿿豈-﫿]+")  # as in context_eval.read_messages
AGENT = "org.bestjuein.engine"


def plain(text):
    """The prose of a Markdown file."""
    text = FRONT_MATTER.sub("", text)
    for pattern in (CODE, SHORTCODE, TAG, IMAGE):
        text = pattern.sub(" ", text)
    return URL.sub(" ", LINK.sub(r"\1", text))


def files(paths):
    for path in paths:
        if os.path.isdir(path):
            for root, _, names in os.walk(path):
                for name in sorted(names):
                    if name.endswith((".md", ".txt")):
                        yield os.path.join(root, name)
        else:
            yield path


def digest(paragraph):
    return hashlib.sha256(paragraph.encode()).hexdigest()[:32]


def record_folders():
    """Where this machine's import record goes (beside its counts), and the
    folders to read every record from: that one and data/personal. ime/sync.py
    carries the record along when sync is turned on or off."""
    path, shared, _ = eg.storage()
    local = os.path.dirname(eg.PERSONAL)
    return (shared or os.path.dirname(path)), [f for f in {local, shared} if f]


def imported_paragraphs(folders):
    """Hashes of paragraphs any machine imported. Exits if a record iCloud
    evicted cannot be fetched: counting its paragraphs again would double them."""
    done = set()
    for folder in folders:
        if not os.path.isdir(folder):
            continue
        for name in os.listdir(folder):
            name = eg.evicted_name(name) or name
            if not (name.startswith("imported-") and name.endswith(".json")):
                continue
            path = os.path.join(folder, name)
            if not eg.fetch_from_icloud(path, wait=True):
                sys.exit(f"{path} is still in iCloud only; nothing imported")
            with open(path, encoding="utf-8") as f:
                done.update(json.load(f))
    return done


def new_paragraphs(paths, done):
    """[(path, [paragraph])] of paragraphs with Chinese not imported yet,
    each once."""
    out = []
    taken = set(done)
    for path in files(paths):
        with open(path, encoding="utf-8") as f:
            text = plain(f.read())
        fresh = []
        for paragraph in PARAGRAPH.split(text):
            paragraph = paragraph.strip()
            key = digest(paragraph)
            if key in taken or not any(map(cs.is_cjk, paragraph)):
                continue
            taken.add(key)
            fresh.append(paragraph)
        out.append((path, fresh))
    return out


def learn(personal, paragraph, segment, readings):
    """Counts a paragraph's words and word pairs; returns how many words."""
    words = 0
    for line in paragraph.split("\n"):
        prev = None
        for run in RUNS.findall(line):
            if not cs.is_cjk(run[0]):
                prev = None
                continue
            for form in segment(run):
                if form in readings:
                    personal.learn(form, prev)
                    prev = form
                    words += 1
                else:
                    prev = None
        for m in eg.english_terms(line):
            personal.learn_english(m.group())
    return words


def main():
    os.umask(0o077)  # counts and records hold what the user wrote
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--dry-run", action="store_true", help="count, but change nothing")
    args = ap.parse_args()

    home, folders = record_folders()
    record = os.path.join(home, f"imported-{eg.machine_id()}.json")
    if not eg.fetch_from_icloud(record, wait=True):
        sys.exit(f"{record} is still in iCloud only; nothing imported")
    found = new_paragraphs(args.paths, imported_paragraphs(folders))
    if not any(paragraphs for _, paragraphs in found):
        print("nothing new to import")
        return

    occ = cs.load_occ(os.path.join(eg.LEXICON, "phrase.occ"))
    readings = cs.load_readings(
        os.path.join(eg.LEXICON, "BPMFMappings.txt"), os.path.join(eg.LEXICON, "BPMFBase.txt")
    )
    segment = ce.make_segmenter(readings, occ)
    if args.dry_run:
        personal = eg.load_personal(messages=None)  # no seeding, no saving
        total = sum(learn(personal, p, segment, readings) for _, ps in found for p in ps)
        for path, paragraphs in found:
            print(f"{len(paragraphs):4d} new paragraphs  {path}")
        print(f"{total} words in all (dry run: nothing saved)")
        return

    lock = sync.hold_daemon_lock()
    try:
        # Seeds from messages.jsonl first if the counts are still empty, as
        # the daemon would: once they are not, it never will.
        personal = eg.load_personal()
        total = 0
        own = []
        if os.path.exists(record):
            with open(record, encoding="utf-8") as f:
                own = json.load(f)
        for path, paragraphs in found:
            words = sum(learn(personal, p, segment, readings) for p in paragraphs)
            own.extend(digest(p) for p in paragraphs)
            print(f"{words:6d} words  {path}")
            total += words
        personal.save()
        tmp = record + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(own, f)
        os.replace(tmp, record)
        print(f"{total} words in all")
    finally:
        lock.close()
        # -k: the daemon we stopped frees the lock once it has saved, but its
        # process may still be exiting. A plain kickstart of a job launchd sees
        # running does nothing, and that clean exit is then not restarted.
        # Killing that instance loses nothing.
        job = f"gui/{os.getuid()}/{AGENT}"
        subprocess.run(["launchctl", "kickstart", "-k", job], capture_output=True)


if __name__ == "__main__":
    main()
