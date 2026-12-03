#!/usr/bin/env python3
"""Share the personal counts between machines through a synced folder.

  enable DIR   use DIR (e.g. a folder in iCloud Drive) for this machine's counts
  disable      go back to data/personal/model.json on this machine
  status       show the setting and the machines' files in the folder

Each machine writes only its own model-<machine>.json in DIR and reads all the
others, so two machines never write one file; the input method adds them up.
Enabling copies this machine's current counts into its file there (merging,
by the larger count, with a file left from an earlier enable); disabling copies
them back, keeping the old local file as a timestamped backup. Both stop the
ranking daemon first, so it saves, and hold its lock until done so none can
start meanwhile; the input method starts it again on the next keystroke.

In iCloud Drive, keep the folder downloaded (Finder: Keep Downloaded). A
file iCloud has not delivered (evicted, or missing after this machine saved
it there) stops the daemon rather than let it start from nothing.

Usage: .venv/bin/python ime/sync.py enable|disable|status [DIR]
"""

import argparse
import fcntl
import json
import os
import shutil
import signal
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import engine as eg  # noqa: E402

LOCK = os.path.join(eg.SUPPORT, "engine.sock.lock")  # held by ime/server.py, with its pid


def daemon_pids():
    """Running ime/server.py processes, found by their command line (for a
    daemon too old to record its pid in the lock file)."""
    out = subprocess.run(["ps", "-axo", "pid=,command="], capture_output=True, text=True).stdout
    pids = []
    for line in out.splitlines():
        pid, _, command = line.strip().partition(" ")
        words = command.split()
        if len(words) >= 2 and "python" in os.path.basename(words[0]).lower() \
                and words[1].endswith("ime/server.py"):
            pids.append(int(pid))
    return pids


def hold_daemon_lock():
    """Stop the ranking daemon (it saves on SIGTERM) and keep it from starting.

    The daemon holds an exclusive lock on LOCK while it runs; once we hold it,
    a daemon the input method starts meanwhile exits at once. Returns the
    open lock file: keep it until done.
    """
    os.makedirs(eg.SUPPORT, mode=0o700, exist_ok=True)
    lock = open(LOCK, "a+")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return lock  # no daemon running
    except BlockingIOError:
        pass
    lock.seek(0)
    text = lock.read().strip()
    # The pid in the lock file is the last daemon's; another tool holding the
    # lock writes none, and the pid may since belong to something else.
    running = daemon_pids()
    pids = [int(text)] if text.isdigit() and int(text) in running else running
    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    for _ in range(100):
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return lock
        except BlockingIOError:
            time.sleep(0.1)
    sys.exit("the ranking daemon did not stop; nothing changed")


def write_config(sync_dir):
    os.makedirs(eg.SUPPORT, mode=0o700, exist_ok=True)
    tmp = eg.CONFIG + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"sync_dir": sync_dir} if sync_dir else {}, f)
    os.replace(tmp, eg.CONFIG)


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def merge_max(a, b):
    """Counts files a and b combined by the larger value of each count, so the
    learning both share is not doubled and neither side's newer learning is lost."""
    out = {}
    for key in ("unigram", "bigram"):
        merged = dict(a.get(key, {}))
        for k, v in b.get(key, {}).items():
            merged[k] = max(merged.get(k, 0), v)
        out[key] = merged
    english = {low: dict(forms) for low, forms in a.get("english", {}).items()}
    for low, forms in b.get("english", {}).items():
        mine = english.setdefault(low, {})
        for form, v in forms.items():
            mine[form] = max(mine.get(form, 0), v)
    out["english"] = english
    picks = {symbols: dict(words) for symbols, words in a.get("picks", {}).items()}
    for symbols, words in b.get("picks", {}).items():
        mine = picks.setdefault(symbols, {})
        for word, v in words.items():
            mine[word] = max(mine.get(word, 0), v)
    out["picks"] = picks
    out["english_seen"] = list(dict.fromkeys(a.get("english_seen", []) + b.get("english_seen", [])))
    return out


def put_counts(src, dst):
    """Make dst hold src's counts: a copy, or a merge if dst already exists."""
    if not os.path.exists(src):
        return
    if os.path.exists(dst):
        data = merge_max(read_json(dst), read_json(src))
        tmp = dst + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
        os.replace(tmp, dst)
        print(f"merged {src} into the existing {dst}")
    else:
        shutil.copyfile(src, dst)
        print(f"copied {src} -> {dst}")
    os.chmod(dst, 0o600)


def put_record(src_dir, dst_dir):
    """Carry this machine's import record (ime/import_text.py) along with its
    counts: the union of both lists of paragraphs, so none is imported twice."""
    name = f"imported-{eg.machine_id()}.json"
    src, dst = os.path.join(src_dir, name), os.path.join(dst_dir, name)
    if not os.path.exists(src) or os.path.abspath(src) == os.path.abspath(dst):
        return
    hashes = read_json(src) + (read_json(dst) if os.path.exists(dst) else [])
    tmp = dst + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(list(dict.fromkeys(hashes)), f)
    os.replace(tmp, dst)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=["enable", "disable", "status"])
    ap.add_argument("dir", nargs="?", help="the shared folder (enable)")
    args = ap.parse_args()
    os.umask(0o077)
    now = eg.storage()

    if args.command == "status":
        print(f"counts file: {now.path}")
        if not now.shared_dir:
            print("sync: off")
            return
        print(f"this machine: {now.machine}")
        print(f"shared folder: {now.shared_dir}")
        for name in sorted(os.listdir(now.shared_dir)):
            if eg.SHARED_FILE.fullmatch(name):
                path = os.path.join(now.shared_dir, name)
                when = time.strftime("%Y-%m-%d %H:%M", time.localtime(os.path.getmtime(path)))
                mine = "  (this machine)" if path == now.path else ""
                print(f"  {name}  {os.path.getsize(path) // 1024} KB  {when}{mine}")
            elif name.endswith(".icloud"):
                print(f"  {name}  (in iCloud only, not downloaded)")
        return

    if args.command == "enable" and not args.dir:
        ap.error("enable needs the shared folder")
    if args.command == "disable" and not now.shared_dir:
        print("sync is already off")
        return
    lock = hold_daemon_lock()  # held until we exit: no daemon can save meanwhile
    record = f"imported-{eg.machine_id()}.json"  # ime/import_text.py's, carried by put_record
    for path in (now.path, os.path.join(os.path.dirname(now.path), record)):
        if not eg.fetch_from_icloud(path):
            sys.exit(f"{path} is in iCloud only; download it first. Nothing changed")
    if args.command == "enable":
        target_dir = os.path.abspath(os.path.expanduser(args.dir))
        os.makedirs(target_dir, mode=0o700, exist_ok=True)
        target = os.path.join(target_dir, f"model-{eg.machine_id()}.json")
        for path in (target, os.path.join(target_dir, record)):
            if not eg.fetch_from_icloud(path):
                sys.exit(f"{path} is in iCloud only; download it first. Nothing changed")
        put_counts(now.path, target)
        if os.path.exists(target):
            eg.remember_shared_file(target)  # from now on its absence means iCloud is not ready
        else:
            eg.forget_shared_file()
        put_record(os.path.dirname(now.path), target_dir)
        write_config(target_dir)
        print(f"sync on: {target_dir}")
    else:
        if os.path.exists(eg.PERSONAL):
            backup = f"{eg.PERSONAL}.{time.strftime('%Y%m%d-%H%M%S')}"
            os.replace(eg.PERSONAL, backup)
            print(f"moved the old local counts to {backup}")
        put_counts(now.path, eg.PERSONAL)
        put_record(now.shared_dir, os.path.dirname(eg.PERSONAL))
        write_config(None)
        eg.forget_shared_file()
        print("sync off: counts are local again (the shared folder is left as it is)")
    lock.close()


if __name__ == "__main__":
    main()
