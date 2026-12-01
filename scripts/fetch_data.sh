#!/bin/bash
# Downloads the third-party data the scripts read into data/ (not in the repo):
#   data/mcbopomofo/  McBopomofo lexicon: readings and phrase frequencies (MIT)
#   data/ud_gsd/      UD_Chinese-GSD dev/test, Traditional Chinese, word-segmented (CC BY-SA 4.0)
# The LM (Qwen/Qwen3-0.6B-Base, Apache-2.0) is fetched by mlx-lm on first use.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MC=https://raw.githubusercontent.com/openvanilla/McBopomofo/master/Source/Data
UD=https://raw.githubusercontent.com/UniversalDependencies/UD_Chinese-GSD/master

mkdir -p "$ROOT/data/mcbopomofo" "$ROOT/data/ud_gsd"
for f in BPMFMappings.txt BPMFBase.txt phrase.occ; do
  curl -fsSL -o "$ROOT/data/mcbopomofo/$f" "$MC/$f"
done
for f in zh_gsd-ud-dev.conllu zh_gsd-ud-test.conllu LICENSE.txt; do
  curl -fsSL -o "$ROOT/data/ud_gsd/$f" "$UD/$f"
done
echo "data ready in $ROOT/data"
