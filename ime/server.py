#!/usr/bin/env python3
"""Ranking daemon for the 首碼注音 input method.

Serves engine.Engine over a Unix socket that only this user can reach
(~/Library/Application Support/BestJuein/engine.sock, directory mode 0700).
One JSON object per line in each direction:

  {"op": "rank", "symbols": "ㄨㄇ", "context": "text before cursor" | null}
      -> {"ok": true, "candidates": [...], "total": N, "ms": 12.3}
  {"op": "commit", "word": "我們", "context": ... | null, "log": {...}}
      -> {"ok": true}            learns the word; appends "log" to ime_log.jsonl
  {"op": "commit_text", "text": "，"}  -> {"ok": true}   context only
  {"op": "commit_english", "word": "Rust", "context": ...} -> {"ok": true}
      an English word typed outside the candidates; learned as a term
      once seen twice (also from English found in "context")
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
MAX_CANDIDATES = 90  # ten pages of nine
SAVE_EVERY = 20


class Service:
    def __init__(self, engine, log_path):
        self.engine = engine
        self.log_path = log_path
        self.lock = threading.Lock()
        self.unsaved = 0

    def handle(self, req):
        op = req.get("op")
        with self.lock:
            if op == "ping":
                return {"ok": True}
            if op == "save":
                self.engine.personal.save()
                self.unsaved = 0
                return {"ok": True}
            if req.get("context") is not None:
                self.engine.observe_context(req["context"])
                self.engine.set_context(req["context"])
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
                self.engine.commit(req["word"])
                self.unsaved += 1
                if self.log_path and isinstance(req.get("log"), dict):
                    entry = {"ts": int(time.time() * 1000), "word": req["word"], **req["log"]}
                    try:
                        with open(self.log_path, "a", encoding="utf-8") as f:
                            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
                    except OSError as exc:  # logging must not stop learning
                        print(f"log write failed: {exc}", flush=True)
                if self.unsaved >= SAVE_EVERY:
                    self.engine.personal.save()
                    self.unsaved = 0
                return {"ok": True}
            if op == "commit_text":
                self.engine.commit_text(req.get("text", ""))
                return {"ok": True}
            if op == "commit_english":
                self.engine.commit_english(req.get("word", ""))
                return {"ok": True}
        return {"ok": False, "error": f"unknown op {op!r}"}


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        for line in self.rfile:
            try:
                reply = self.server.service.handle(json.loads(line))
            except Exception as exc:  # one bad request must not kill the daemon
                reply = {"ok": False, "error": repr(exc)}
            self.wfile.write((json.dumps(reply, ensure_ascii=False) + "\n").encode())
            self.wfile.flush()


class Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--socket", default=SOCKET)
    ap.add_argument("--no-lm", action="store_true")
    ap.add_argument("--no-log", action="store_true", help="do not record commits")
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
    engine = eg.Engine(personal, use_lm=False)
    service = Service(engine, None if args.no_log else LOG)

    server = Server(args.socket, Handler)
    server.service = service

    def shutdown(*_):
        with service.lock:
            personal.save()
        threading.Thread(target=server.shutdown, daemon=True).start()

    def load_and_attach_lm():
        try:
            lm = eg.load_lm()
        except Exception as exc:  # keep serving with frequency ranking
            log(f"the LM did not load ({exc!r}); ranking by frequency only")
            return
        with service.lock:
            engine.attach_lm(lm)
        log("LM loaded: full ranking")

    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)
    log(f"listening on {args.socket}")
    if not args.no_lm:
        threading.Thread(target=load_and_attach_lm, daemon=True).start()
    try:
        server.serve_forever()
    finally:
        personal.save()
        server.server_close()
        if os.path.exists(args.socket):
            os.unlink(args.socket)
        log("stopped; personal counts saved")


if __name__ == "__main__":
    main()
