# 首碼注音 (macOS input method)

Two parts:

- `server.py` — the ranking daemon (Python, MLX). Wraps `engine.Engine`
  behind a Unix socket at `~/Library/Application Support/BestJuein/engine.sock`
  (folder mode 0700, so only this user can connect). Logs to `server.log` in
  that folder. Personal counts: `data/personal/model.json`, or with sync on
  this machine's file in the shared folder (see below); each commit is
  logged to `data/personal/ime_log.jsonl` (keys, rank, latency, the word; the
  first line of a month moves the file holding the previous one to
  `ime_log-YYYY-MM.jsonl`), and
  so is each word given up before commit (Esc, or every symbol deleted: the
  Zhuyin typed and the first page it showed), which is never learned. Both
  record the last 50 characters of the text they were ranked after. When
  the last one or two committed words are deleted in the app (with Delete
  or Backspace) and new input starts within 30 seconds, the daemon takes
  back what they taught (logged as `taken_back`); deleting a longer stretch,
  or later, keeps it, and so does moving the cursor back over them.
- `macos/` — the input method itself (Swift, InputMethodKit). It starts the
  daemon when it cannot connect, so there is nothing else to launch.

Do not run `proto.py` while the input method is in use: both write the
personal counts.

## Build

```bash
ime/macos/build.sh
```

The app lands in `ime/macos/build/Shouma.app`, ad-hoc signed. The daemon
command (this checkout's `.venv` Python and `ime/server.py`) is written into
its Info.plist at build time, so rebuild after moving the checkout.

## Install

```bash
cp -R ime/macos/build/Shouma.app ~/Library/Input\ Methods/
```

Then System Settings → Keyboard → Text Input → Input Sources → Edit → `+` →
Chinese, Traditional → 首碼注音. If it does not appear, log out and back in.

After a rebuild, replace the copy and restart the input method:

```bash
pkill -x Shouma; rm -rf ~/Library/Input\ Methods/Shouma.app && cp -R ime/macos/build/Shouma.app ~/Library/Input\ Methods/
```

## Start the daemon at login (optional)

```bash
ime/agent.sh install
```

installs a launchd agent (`~/Library/LaunchAgents/org.bestjuein.engine.plist`)
that starts the ranking daemon at login and again if it crashes, so it is
ready before the first keystroke; `ime/agent.sh uninstall` removes it. Without
it the input method starts the daemon on first use. Either way the daemon
answers about half a second after starting, ranking by frequency until the
LM has loaded (about a second more); `server.log` records each step's time.

## Keys

| Key                      | Composing                                                                                                                                          | Not composing                                                                                               |
| ------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------- |
| Dachen Zhuyin keys       | add a symbol                                                                                                                                       | start a word                                                                                                |
| Enter                    | commit the highlighted candidate                                                                                                                   | passes through                                                                                              |
| Shift+1..4 (`!@#$`)      | commit the Nth of the page                                                                                                                         | passes through                                                                                              |
| Tab / ↓, Shift-Tab / ↑   | move the highlight                                                                                                                                 | passes through                                                                                              |
| → / ←, PageDown / PageUp | turn the page                                                                                                                                      | passes through                                                                                              |
| Esc                      | cancel                                                                                                                                             | passes through                                                                                              |
| Backspace                | delete a symbol                                                                                                                                    | passes through                                                                                              |
| Shift+Backspace          | delete every symbol                                                                                                                                | passes through                                                                                              |
| `<` `>` `?` `:` `"` `!`  | commit, then ，。？：、 (`!` is Shift+1)                                                                                                           | ，。？：、！                                                                                                |
| `[` `]` `{` `}`          | commit, then 「」『』                                                                                                                              | 「」『』                                                                                                    |
| `\`                      | commit, then 、                                                                                                                                    | 、                                                                                                          |
| Shift+letter             | commit, then start an English word                                                                                                                 | start an English word (Rust, DMA, Qwen3); letters and digits stay English until space, punctuation or Enter |
| Tab in an English word   | as typed → lowercase → uppercase (Shift-Tab: back); Enter, space or punctuation commits that form. Tab no longer reaches the app here: Enter first |                                                                                                             |
| Caps Lock on             | English: keys pass through                                                                                                                         |                                                                                                             |

## Settings

In the input menu (the menu bar's input source icon), both off by default:

- **英文直到按 Enter 才結束** — an English word started with Shift goes on
  through spaces and punctuation until Enter, so a whole English phrase can
  be typed (Tab still cycles its case). Of a phrase, only words that look
  like names (PyTorch, MLX, Qwen3) are learned as terms.
- **單按 Shift 切換中英** — pressing and releasing Shift alone switches
  between Zhuyin and English (keys go straight to the app, as under Caps
  Lock); 中 or 英 shows by the cursor for a moment.

## English terms

English terms are candidates when the Dachen keys typed spell one (`rust`
→ rust). The list is the user's own terms, never a general dictionary: words
written at least twice in `data/personal/messages.jsonl`, plus words learned
while typing — each English word typed after Shift, each one picked from the
candidates, and each one found in the text before the cursor (every
occurrence counted once). In messages and in the text before the cursor only
words next to Chinese text count; common words (the, this, and, …) never
count, however they were typed. A
learned term becomes a candidate on its second sighting; one of 3+ letters is
then ranked first.

## Sharing counts between machines

With the input method on two Macs, put the personal counts in a folder both
sync (iCloud Drive, for example):

```bash
.venv/bin/python ime/sync.py enable ~/Library/Mobile\ Documents/com~apple~CloudDocs/BestJuein
```

Each machine then writes only its own `model-<machine>.json` there and adds
up all the others', so nothing is overwritten; another machine's learning
shows within about 20 commits. `ime/sync.py status` lists the machines' files,
`ime/sync.py disable` brings this machine's counts back to
`data/personal/model.json`. The folder holds what you typed: choose one only
you can read. In iCloud Drive, set the folder to Keep Downloaded. If this
machine's file is missing after it was saved there (iCloud Drive signed out
or still downloading) or cannot be read, the daemon stops instead of starting
empty; if that file is really gone, `ime/sync.py disable` then `enable`
starts over. The file holds no text you typed beyond words and their counts:
English terms' occurrences are kept as hashes.
If both Macs already learned from the same `data/personal/messages.jsonl`,
enable sync on one with its counts and start the other from an empty
`model.json` (move it away first), or those messages count twice.

## Typing report

```bash
.venv/bin/python ime/log_report.py [--days N] [--now] [--replay]
```

summarises `data/personal/ime_log.jsonl` for the last N whole days (yesterday
by default; `--now` ends the window at this moment) next to the N days
before: first-candidate hits, how much of each word was typed (first symbol
per character, mixed, spelled out), keys per character, how words were
picked, Backspace use, latency, the worst-ranked words, and the words given up
before commit, each with the word committed next and each way of typing's
abandon rate. `--replay` ranks the logged words again, after the text they
were typed after, with the engine as it is now: what a ranking change would
have done to real typing. It quotes what you typed, so keep its output out of
the repository (`results/` is ignored).

## Learning from your own writing

```bash
.venv/bin/python ime/import_text.py [--dry-run] ~/path/to/blog/content
```

adds Markdown or text files you wrote to the personal counts, as if typed
(front matter, code, shortcodes, tags and URLs left out). Each paragraph is
recorded by hash, so running it again after editing a post counts only the
changed paragraphs, and with sync on, another machine never counts it again.
It stops the ranking daemon while saving.

## Uninstall

Remove it from Input Sources, then:

```bash
ime/agent.sh uninstall
```

if you installed the launchd agent (or it starts the daemon again at login), and

```bash
pkill -x Shouma; pkill -f ime/server.py; rm -rf ~/Library/Input\ Methods/Shouma.app
```
