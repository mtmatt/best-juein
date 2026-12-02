# 首碼注音 (best-juein)

一個 macOS 注音輸入法：每個字可以只打第一個注音，例如 `ㄨㄅㄓㄉ` → 我不知道，再由小型語言模型依前文和個人用詞排序。

- 每個字可以只打首個注音、打完整，或混著打。例如 `ㄌㄧㄠˇㄐ`、`ㄌㄐ`、`ㄌㄧㄠˇㄐㄧㄝˇ` 都會得到「了解」。
- 首選不對時，補最後一個字的注音，或用 Shift＋1..4、Tab／方向鍵選字（每頁四個）。
- 詞庫沒有的詞（例如「這個字」）會自動用多個詞組合。
- 相鄰兩個鍵按反了（例如把 ㄐㄧ 打成 ㄧㄐ、把 ㄇㄣ˙ 打成 ㄇ˙ㄣ）也找得到，排在完全符合的候選之後。
- 鍵盤是大千配置的字母鍵。按鍵剛好拼出你常用的英文術語（例如 `rust`、`kernel`）時，那個英文字也會出現在候選裡。術語清單只來自你自己寫過、夾在中文裡的英文：個人語料，以及邊用邊學（Shift 開頭打的英文、選過的英文候選、游標前文字裡出現的英文）；the、this 這類常用字不算。
- Shift＋字母會開始一個英文字（例如 `Rust`、`DMA`），直到空白、標點或 Enter 為止。
- 排序：0.7 × 語言模型 P(詞 | 前文) + 0.1 × 個人詞頻 + 0.2 × 個人「上一個詞 → 這個詞」。全部在本機執行（MLX、Qwen3-0.6B-Base）。

## 結構

| 檔案                                                     | 作用                                                                    |
| -------------------------------------------------------- | ----------------------------------------------------------------------- |
| `engine.py`                                              | 候選產生、排序、學習（輸入法和原型共用）                                |
| `ime/server.py`                                          | 排序服務：透過只有本人可存取的 Unix socket 提供 `engine.py`             |
| `ime/macos/`                                             | InputMethodKit 前端（Swift）；安裝方式見 [ime/README.md](ime/README.md) |
| `proto.py`                                               | 終端機原型，可比較不同選字鍵                                            |
| `collision_stats.py`                                     | 只打首注音時的碰撞統計                                                  |
| `context_eval.py`、`personal_eval.py`、`english_eval.py` | 前文、個人詞頻、英文術語的評測                                          |
| `speed_eval.py`                                          | 排序延遲、第一頁是否與全部精算一致、按反兩鍵的容錯                      |
| `extract_personal.py`                                    | 從本機 Claude 對話紀錄抽出自己打的中文訊息，作為個人語料                |
| `progress.py`                                            | 長時間工作的進度檔（`.progress/*.json`）                                |

## 開始使用

需要 Apple Silicon Mac 和 Xcode。

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
scripts/fetch_data.sh
ime/macos/build.sh
```

接著照 [ime/README.md](ime/README.md) 安裝輸入法。個人語料（`data/personal/`）是選用的：沒有時就只用前文和公開詞頻排序，送出的詞會邊用邊學。

## 評測結果（作者本人的資料）

只打首注音時，以「平均每個詞要多按幾鍵」來比較：

| 排序方式                     | 首選命中 | 平均額外按鍵 |
| ---------------------------- | -------- | ------------ |
| 只看公開詞頻                 | 47.1%    | 1.14         |
| ＋前文（語言模型）           | 68.0%    | 0.63         |
| ＋前文＋個人詞頻（機率混合） | 71.9%    | 0.53         |

評測文字是作者自己的 4,235 個詞（較舊的一半訊息用來學個人詞頻，較新的一半用來評測）。在繁中維基（UD Chinese GSD）上，加入前文後，二字詞的首選命中從 26% 提高到 74%。

## 資料與授權

- 詞庫：[McBopomofo](https://github.com/openvanilla/McBopomofo)（MIT）
- 評測語料：[UD Chinese GSD](https://github.com/UniversalDependencies/UD_Chinese-GSD)（CC BY-SA 4.0）
- 語言模型：[Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base)（Apache-2.0）

這些資料都不在 repo 裡，由 `scripts/fetch_data.sh` 和 mlx-lm 下載。個人資料（`data/personal/`）與評測輸出（`results/`）由 `.gitignore` 排除。
