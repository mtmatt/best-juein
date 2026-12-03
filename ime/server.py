#!/usr/bin/env python3
"""Ranking daemon for the 首碼注音 input method.

Serves engine.Engine over a Unix socket that only this user can reach
(~/Library/Application Support/BestJuein/engine.sock, directory mode 0700).
One JSON object per line in each direction:

  {"op": "rank", "symbols": "ㄨㄇ", "context": "text before cursor" | null}
      -> {"ok": true, "candidates": [...], "total": N, "ms": 12.3}
  {"op": "commit", "word": "我們", "context": ... | null, "log": {...}}
      -> {"ok": true}            learns the word (and, if log.rank is over 1,
                                 that it was chosen for log.symbols); appends
                                 "log" to ime_log.jsonl,
                                 with the last LOG_CONTEXT_CHARS of the text it
                                 was ranked after and the previous word
  {"op": "commit_text", "text": "，"}  -> {"ok": true}   context only
  {"op": "commit_english", "word": "Rust", "context": ...} -> {"ok": true}
      an English word typed outside the candidates; learned as a term
      once seen twice (also from English found in "context")
  {"op": "abandon", "log": {...}} -> {"ok": true}
      a word given up before commit: appends "log" to ime_log.jsonl
      with "event": "abandon" and the context; nothing is learned
  A request's "context" may come with "cut" (the front end cut it at its
  window), "after" (the text after the cursor) and "deleted" (deleting keys
  sent to the app since the last commit). One that shows the last commits
  deleted (with "deleted" over 0, "after" not starting with them), new input
  starting within CORRECTION_SECONDS of the commit, takes them back
  (engine.Engine.set_context) and logs {"event": "taken_back", "words": [...]}.
  {"op": "ping"} -> {"ok": true}
  {"op": "save"} -> {"ok": true}

A null context means the app would not say what precedes the cursor; the
engine then keeps its own record of what was committed. The input method
starts this daemon itself when it cannot connect.

Usage: .venv/bin/python ime/server.py [--socket PATH] [--personal PATH] [--no-lm] [--no-log]
"""

import argparse
import fcntl
import json
import os
import shutil
import signal
import socket
import socketserver
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import engine as eg  # noqa: E402

SUPPORT = os.path.expanduser("~/Library/Application Support/BestJuein")
SOCKET = os.path.join(SUPPORT, "engine.sock")
LOG = os.path.join(eg.HERE, "data", "personal", "ime_log.jsonl")
# Every character of the most crowded syllable (ㄧˋ: 132, rare ones past
# the 130th) must be reachable once its Zhuyin is typed in full.
MAX_CANDIDATES = 400
SAVE_EVERY = 20
# Characters before the cursor logged with each commit and abandoned word, so
# the typing report can rank them again as they were typed (ime/log_report.py
# --replay). Enough for the LM's view of the sentence, not whole messages.
LOG_CONTEXT_CHARS = 50


def log_month(path, tries=10):
    """The month ("2026-12") of the first of a log file's first lines that
    parses (read as bytes: a line cut short must not stop it), or None."""
    try:
        with open(path, "rb") as f:
            for _ in range(tries):
                line = f.readline()
                if not line:
                    return None
                try:
                    return time.strftime("%Y-%m", time.localtime(json.loads(line)["ts"] / 1000))
                except (ValueError, KeyError, TypeError, OverflowError):
                    continue
    except OSError:
        return None
    return None


def rotate_log(path, month):
    """If the log at `path` holds another month than `month`, move it to
    <name>-<its month>.jsonl beside it (appending, if that exists), so each
    file holds one month and the current one stays small."""
    held = log_month(path)
    if held is None or held == month:
        return
    stem, ext = os.path.splitext(path)
    archive = f"{stem}-{held}{ext}"
    if not os.path.exists(archive):
        os.replace(path, archive)
        return
    with open(path, "rb") as src, open(archive, "rb+") as dst:
        dst.seek(0, os.SEEK_END)
        if dst.tell():
            dst.seek(-1, os.SEEK_END)
            if dst.read(1) != b"\n":
                dst.write(b"\n")  # or its last line and our first would run together
        shutil.copyfileobj(src, dst)
    os.remove(path)


def valid_word(word):
    """A word that can be learned: text without control characters (a tab
    would break the counts file's bigram keys)."""
    return isinstance(word, str) and word != "" and all(c.isprintable() for c in word)


class Service:
    def __init__(self, engine, log_path, precompute=True):
        self.engine = engine
        self.log_path = log_path
        self.precompute_enabled = precompute
        self.lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._save_lock = threading.Lock()
        self._log_lock = threading.Lock()  # one writer of ime_log.jsonl at a time
        self._log_month = None  # the month of the last line written (rotation checked for it)
        self.unsaved = 0
        self._last_ctx = None
        self._ctx_gen = 0
        self._pending = 0
        self._stopping = False

        # Background save worker (keeps disk / iCloud I/O off the keystroke path).
        self._save_event = threading.Event()
        self._pending_snapshot = None
        self._save_thread = threading.Thread(target=self._save_loop, daemon=True)
        self._save_thread.start()

        # Background idle precompute worker (pre-scores top 1st-token prefixes
        # between key 1 and key 2).
        self._precompute_event = threading.Event()
        self._precompute_task = None  # (ctx_gen, symbol)
        self._precompute_thread = None
        if self.precompute_enabled:
            self._precompute_thread = threading.Thread(
                target=self._precompute_loop, daemon=True
            )
            self._precompute_thread.start()

    def begin_request(self):
        with self._state_lock:
            self._pending += 1

    def end_request(self):
        with self._state_lock:
            self._pending = max(0, self._pending - 1)

    def _save_loop(self):
        while True:
            self._save_event.wait()
            self._save_event.clear()
            while True:
                with self._state_lock:
                    snapshot = self._pending_snapshot
                    self._pending_snapshot = None
                if snapshot is None:
                    break
                with self._save_lock:
                    try:
                        result = eg.PersonalModel.write_and_scan(snapshot, wait=False)
                    except Exception as exc:  # the save thread must outlive any one save
                        print(f"async save failed: {exc!r}", flush=True)
                        continue
                    with self.lock:
                        if self.engine.personal.apply_others(result):
                            self.engine.index_learned_phrases()
                            self.engine._invalidate_matches(None)

    def flush_save(self):
        """Synchronously save counts after waiting for any background write."""
        with self._save_lock:
            with self._state_lock:
                self._pending_snapshot = None
            with self.lock:
                snapshot = self.engine.personal.snapshot_for_save()
                self.unsaved = 0
            result = eg.PersonalModel.write_and_scan(snapshot, wait=False)
            with self.lock:
                if self.engine.personal.apply_others(result):
                    self.engine.index_learned_phrases()
                    self.engine._invalidate_matches(None)

    def stop_background(self):
        with self._state_lock:
            self._stopping = True
            self._precompute_task = None
        self._precompute_event.set()

    def _precompute_loop(self):
        while True:
            self._precompute_event.wait()
            self._precompute_event.clear()
            with self._state_lock:
                if self._stopping:
                    return
                task = self._precompute_task
                self._precompute_task = None
                if task is None or self._pending > 0:
                    continue
                gen, sym = task
                if gen != self._ctx_gen:
                    continue
            if not self.lock.acquire(blocking=False):
                continue
            try:
                with self._state_lock:
                    if self._stopping or self._pending > 0 or gen != self._ctx_gen:
                        continue
                self.engine.precompute_for_symbol(sym)
            except Exception as exc:  # precompute must never crash the daemon
                print(f"precompute failed: {exc}", flush=True)
            finally:
                self.lock.release()

    def maybe_precompute(self, req):
        """Schedule idle key-1 prefix precomputation right after replying."""
        if not self.precompute_enabled or self.engine.lm is None or req.get("op") != "rank":
            return
        symbols = req.get("symbols", "")
        if len(symbols) != 1:
            return
        with self._state_lock:
            if self._stopping or self._pending > 0:
                return
            self._precompute_task = (self._ctx_gen, symbols)
        self._precompute_event.set()

    def write_log(self, entry):
        """Appends one JSON line to ime_log.jsonl: nothing without a log,
        and an I/O error is only reported (logging must not stop learning).
        The first line of a new month moves the last month's lines aside
        (see rotate_log)."""
        if not self.log_path:
            return
        with self._log_lock:
            # The line's own time decides its month, so it lands in that file.
            month = time.strftime("%Y-%m", time.localtime(entry["ts"] / 1000))
            if self._log_month != month:
                self._log_month = month  # once, even if it fails: never retried line after line
                try:
                    rotate_log(self.log_path, month)
                except Exception as exc:  # a failed rotation must not stop logging
                    print(f"log rotation failed: {exc!r}", flush=True)
            try:
                with open(self.log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            except OSError as exc:
                print(f"log write failed: {exc}", flush=True)

    def handle(self, req):
        if not isinstance(req, dict):
            return {"ok": False, "error": "a request is a JSON object"}
        op = req.get("op")
        if op == "save":
            self.flush_save()
            return {"ok": True}
        if op == "abandon":
            if isinstance(req.get("log"), dict):
                with self.lock:
                    context = self.engine.context[-LOG_CONTEXT_CHARS:]
                    prev = self.engine.prev
                self.write_log({
                    "event": "abandon", **req["log"],
                    "ts": int(time.time() * 1000), "context": context, "prev": prev,
                })
            return {"ok": True}
        with self.lock:
            if op == "ping":
                return {"ok": True}
            ctx = req.get("context")
            if ctx is not None and ctx != self._last_ctx:
                prev_ctx = self.engine.context
                cut = req.get("cut") if isinstance(req.get("cut"), bool) else None
                self.engine.observe_context(ctx, cut=cut)
                after = req.get("after") if isinstance(req.get("after"), str) else None
                deleted = req.get("deleted") if isinstance(req.get("deleted"), int) else None
                taken_back = self.engine.set_context(ctx, after=after, deleted=deleted)
                self._last_ctx = ctx
                if taken_back:  # deleted in the app right before new input
                    self.write_log({"ts": int(time.time() * 1000), "event": "taken_back", "words": taken_back})
                if self.engine.context != prev_ctx:
                    with self._state_lock:
                        self._ctx_gen += 1
            if op == "rank":
                symbols = list(req.get("symbols", ""))
                ranked, timing = self.engine.rank(symbols) if symbols else ([], {"total": 0.0})
                return {
                    "ok": True,
                    "candidates": ranked[:MAX_CANDIDATES],
                    "total": len(ranked),
                    "ms": round(timing["total"], 1),
                }
            if op == "commit":
                if not valid_word(req.get("word")):
                    return {"ok": False, "error": "bad word"}
                # What it was ranked after: the text, and the word for the bigram.
                context, prev = self.engine.context[-LOG_CONTEXT_CHARS:], self.engine.prev
                # A word chosen below the first is remembered for its Zhuyin.
                log = req.get("log") if isinstance(req.get("log"), dict) else {}
                symbols = log.get("symbols") if isinstance(log.get("symbols"), str) else None
                rank = log.get("rank")
                chosen_below = isinstance(rank, int) and rank > 1
                self.engine.commit(req["word"], symbols=symbols if chosen_below else None)
                self._last_ctx = None
                with self._state_lock:
                    self._ctx_gen += 1
                self.unsaved += 1
                if isinstance(req.get("log"), dict):
                    self.write_log({
                        "word": req["word"], **req["log"],
                        # Ours after the front end's fields: the line's month comes from ts.
                        "ts": int(time.time() * 1000), "context": context, "prev": prev,
                    })
                if self.unsaved >= SAVE_EVERY:
                    snapshot = self.engine.personal.snapshot_for_save()
                    self.unsaved = 0
                    with self._state_lock:
                        self._pending_snapshot = snapshot
                    self._save_event.set()
                return {"ok": True}
            if op == "commit_text":
                if not valid_word(req.get("text")):
                    return {"ok": False, "error": "bad text"}
                self.engine.commit_text(req["text"])
                self._last_ctx = None
                with self._state_lock:
                    self._ctx_gen += 1
                return {"ok": True}
            if op == "commit_english":
                if not valid_word(req.get("word")):
                    return {"ok": False, "error": "bad word"}
                self.engine.commit_english(req["word"])
                self._last_ctx = None
                with self._state_lock:
                    self._ctx_gen += 1
                return {"ok": True}
        return {"ok": False, "error": f"unknown op {op!r}"}


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        service = self.server.service
        for line in self.rfile:
            req = None
            service.begin_request()
            try:
                req = json.loads(line)
                reply = service.handle(req)
            except Exception as exc:  # one bad request must not kill the daemon
                reply = {"ok": False, "error": repr(exc)}
            finally:
                service.end_request()
            self.wfile.write((json.dumps(reply, ensure_ascii=False) + "\n").encode())
            self.wfile.flush()
            if isinstance(req, dict):
                service.maybe_precompute(req)


class Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--socket", default=SOCKET)
    ap.add_argument("--no-lm", action="store_true")
    ap.add_argument("--no-log", action="store_true", help="do not record commits")
    ap.add_argument("--bf16", action="store_true", help="keep LM weights in full precision (no 4-bit)")
    ap.add_argument("--exact", action="store_true", help="disable prefix budget (score all page-1 candidates)")
    ap.add_argument("--no-precompute", action="store_true", help="disable idle key-1 prefix precomputation")
    ap.add_argument(
        "--personal", help="personal counts JSON (default: as configured, see ime/sync.py)"
    )
    args = ap.parse_args()
    started = time.monotonic()

    def log(message):
        print(f"[{time.strftime('%H:%M:%S')} +{time.monotonic() - started:4.1f}s] {message}", flush=True)

    # Everything this daemon writes (personal counts, log, socket) holds what
    # the user typed: readable by this user only.
    os.umask(0o077)
    for path in (args.personal or eg.storage().path, LOG):
        if os.path.exists(path):
            os.chmod(path, 0o600)

    folder = os.path.dirname(args.socket)
    os.makedirs(folder, mode=0o700, exist_ok=True)
    os.chmod(folder, 0o700)

    # One daemon at a time: a second would steal the socket and overwrite the
    # first one's personal counts. The lock is held until this process exits.
    lock = open(args.socket + ".lock", "a+")  # not "w": that would wipe a running daemon's pid
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        log("another daemon is running; exiting")
        return
    lock.seek(0)
    lock.truncate()
    lock.write(str(os.getpid()))  # ime/sync.py stops exactly this process
    lock.flush()
    if os.path.exists(args.socket):
        probe = socket.socket(socket.AF_UNIX)
        try:
            probe.connect(args.socket)
            log("socket already served; exiting")
            return
        except OSError:
            os.unlink(args.socket)  # stale, from a previous run
        finally:
            probe.close()

    log("loading personal counts…")
    personal = eg.load_personal(path=args.personal)
    log(f"personal counts: {personal.path}; loading the lexicon…")
    # Serve as soon as the lexicon is in: frequency ranking first, the LM's
    # once it has loaded (in the background, a second or two later).
    engine = eg.Engine(
        personal,
        use_lm=False,
        prefix_budget=None if args.exact else eg.PREFIX_BUDGET,
    )
    service = Service(
        engine,
        None if args.no_log else LOG,
        precompute=not args.no_precompute and not args.no_lm,
    )

    server = Server(args.socket, Handler)
    server.service = service

    def shutdown(*_):
        service._stopping = True
        threading.Thread(target=server.shutdown, daemon=True).start()

    def load_and_attach_lm():
        try:
            lm = eg.load_lm(quantize_bits=None if args.bf16 else eg.QUANTIZE_BITS)
            lm.reset("")
            lm.warmup_tree()
        except Exception as exc:  # keep serving with frequency ranking
            log(f"the LM did not load ({exc!r}); ranking by frequency only")
            return
        with service.lock:
            engine.attach_lm(lm)
            with service._state_lock:
                service._ctx_gen += 1
        log("LM loaded: full ranking")

    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)
    log(f"listening on {args.socket}")
    if not args.no_lm:
        threading.Thread(target=load_and_attach_lm, daemon=True).start()
    try:
        server.serve_forever()
    finally:
        service.stop_background()
        service.flush_save()
        server.server_close()
        if os.path.exists(args.socket):
            os.unlink(args.socket)
        log("stopped; personal counts saved")


if __name__ == "__main__":
    main()
