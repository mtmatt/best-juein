# 首碼注音 (macOS input method)

Two parts:

- `server.py` — the ranking daemon (Python, MLX). Wraps `engine.Engine`
  behind a Unix socket at `~/Library/Application Support/BestJuein/engine.sock`
  (folder mode 0700, so only this user can connect). Logs to `server.log` in
  that folder. Personal counts: `data/personal/model.json`; each commit is
  logged to `data/personal/ime_log.jsonl` (keys, rank, latency, the word).
- `macos/` — the input method itself (Swift, InputMethodKit). It starts the
  daemon when it cannot connect, so there is nothing else to launch.

Do not run `proto.py` while the input method is in use: both write
`data/personal/model.json`.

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

## Keys

| Key                      | Composing                        | Not composing  |
| ------------------------ | -------------------------------- | -------------- |
| Dachen Zhuyin keys       | add a symbol                     | start a word   |
| Enter                    | commit the highlighted candidate | passes through |
| Shift+1..9 (`!@#$%^&*(`) | commit the Nth of the page       | passes through |
| Tab / ↓, Shift-Tab / ↑   | move the highlight               | passes through |
| → / ←, PageDown / PageUp | turn the page                    | passes through |
| Esc                      | cancel                           | passes through |
| Backspace                | delete a symbol                  | passes through |
| `<` `>` `?` `:` `"` `!`  | commit, then ，。？：、！        | ，。？：、！   |
| Caps Lock on             | English: keys pass through       |                |

## Uninstall

Remove it from Input Sources, then:

```bash
pkill -x Shouma; pkill -f ime/server.py; rm -rf ~/Library/Input\ Methods/Shouma.app
```
