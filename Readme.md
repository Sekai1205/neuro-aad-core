# 🧠 neuro-aad-core

![Python](https://img.shields.io/badge/Python-3.13-black?style=flat-square&logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-MPS_Enabled-black?style=flat-square&logo=pytorch)
![License](https://img.shields.io/badge/License-MIT-black?style=flat-square)

> **Auditory Attention Decoding (AAD) System**  
> 人工内耳（CI）ユーザーの複数話者環境での聴取支援を目指し、脳波（EEG）から注意を向けている話者を推定する AAD（Auditory Attention Decoding）実験リポジトリ

## 研究の目的と背景

人工内耳や補聴器ユーザーが複数人が同時に話す環境で特定の話者に集中しやすくするには、「ユーザーが誰に注意を向けているか」を脳波からリアルタイムに推定し、対象話者の音声を選択的に強調する制御が有効とされています。本研究では、実用的なウェアラブル計測を見据えて**少チャンネル（4ch）脳波**および**短い校正時間（10〜120秒）**での適応性能を検証しました。

## データセット

- **KU Leuven Auditory Attention Detection Dataset**（公開データセット）
  - 被験者数：16名（S1〜S16）
  - 試行数：各被験者20試行（合計 4,624秒／人、100 Hz ダウンサンプリング後）
  - 原信号：Biosemi ActiveTwo 64チャンネル脳波（128 Hz）＋ 2話者音声刺激（`.wav`）

## 実施内容（時系列）

1. **mTRF 後ろ向きデコーダの再現実装**
   - EEG から注意話者の音声エンベロープを再構成し、両話者との相関係数を比較する後ろ向き mTRF（リッジ回帰）を実装しました（64ch・10秒評価窓でグループ平均 **68.90%**）。
2. **4ch への電極削減と陰性対照の検証**
   - 聴覚関連4電極（`TP7, TP8, Fz, Cz`）に削減した条件を評価し、10秒窓で平均 **59.75%**（64ch比で約9ポイント低下）を確認しました。陰性対照として視覚野4電極（`O1, Oz, O2, POz`）も評価しました（**55.24%**）。
3. **FOMAML による少量校正データ適応の検証**
   - 他被験者データでメタ学習（FOMAML）した線形モデルを10〜120秒の校正データで適応しましたが、120秒校正で **55.38%** となり、同一データで直接リッジ回帰を解くベースライン（**56.46%**）を上回りませんでした。
4. **閉形式ベイズ線形回帰による事前分布転移**
   - 他被験者（15名）のデコーダ重みの平均・分散を対角ガウス事前分布として組み込む閉形式ベイズ線形回帰を実装しました。**10秒校正で 56.51%** に到達し、直接リッジ回帰の **120秒校正（56.46%）と同等の水準**を少ない校正データで得ました（一方で4chの個人別上限は約60%であり、被験者間のばらつきや負の転移も確認されました）。
5. **研究テーマの変更**
   - 4ch・線形デコーダの精度上限（約60%）に加え、人工内耳は少数の企業が占める高度医療機器で外部から実機に介入しにくいことなどから、研究の新規性と発展性を見直し、研究テーマを「人工内耳の模擬」へ移行しました。

## 主要結果の要約（16名平均 ± 標準偏差、10秒評価窓）

詳細な実験設定・条件別結果・出典・限界は [RESULTS.md](RESULTS.md) を参照してください。

| 条件・手法 | 校正時間 | 精度（平均 ± SD） | 備考 |
| :--- | :---: | :---: | :--- |
| mTRF（64ch・個人別19試行LOOCV） | 全学習試行 | 68.90 ± 5.74% | 64ch ベースライン |
| mTRF（4ch 聴覚・個人別19試行LOOCV） | 全学習試行 | 59.75 ± 3.86% | 4ch 個人別上限 |
| mTRF（4ch 視覚・陰性対照） | 全学習試行 | 55.24 ± 3.98% | 視覚野コントロール |
| 一般モデル (`generic_torch`, 4ch) | 0秒（適応なし） | 48.42 ± 3.50% | 他15名プール学習 |
| 直接リッジ回帰 (`direct_ridge_calib`, 4ch) | 10秒 / 120秒 | 51.48 ± 4.30% / 56.46 ± 4.17% | ターゲット被験者のみで学習 |
| FOMAML (`FOMAML_adapted`, 4ch) | 10秒 / 120秒 | 51.25 ± 3.81% / 55.38 ± 3.28% | 直接リッジを下回る |
| **ベイズ線形回帰（初期版 `edd47db`, 4ch）** | **10秒 / 120秒** | **56.51 ± 3.23% / 56.44 ± 3.34%** | **10秒で直接リッジ120秒と同等** |

※ その後 `archive/legacy_v1/pipelines/run_bayesian.py` にて差動合成・SPRT時間平滑化を追加した版（`bayesian_sprt` 10秒 `56.93 ± 9.01%`）も検証しています（詳細は [RESULTS.md](RESULTS.md)）。また `pipelines/run_aad.py` は2026年10月に再構成された別ベンチマーク用コードです。

## 実行方法

### 1. 環境構築とデータの配置

```bash
uv venv
source .venv/bin/activate
# 必要パッケージ: numpy, scipy, pandas, matplotlib, librosa, torch
```

KU Leuven データセットを以下のパスに配置します：

```text
data/KULeuven data set/
├── S1.mat ... S16.mat
└── stimuli/
    └── *.wav
```

### 2. パイプラインの実行コマンド

`run_4ch_experiment.py`・`run_fomaml.py`・`run_bayesian.py` はリポジトリ整理（コミット `862fe25`）により `archive/legacy_v1/pipelines/` へ移動しています。現在の作業ディレクトリから直接実行すると `archive/legacy_v1/config.py` が自身の親ディレクトリ配下の `data/` を参照するため、再現実験時は `data/KULeuven data set` を参照させるか（または整理前コミット `e18c834` / `edd47db` を参照して）実行してください。

```bash
# 現在のパイプライン（2026-10 再構成版 CCA+LDA / CNN / HMM）
.venv/bin/python3 pipelines/run_aad.py --quick

# レガシーパイプライン（archive/legacy_v1 移動前の構成を前提とした実行コマンド）
.venv/bin/python3 archive/legacy_v1/pipelines/run_4ch_experiment.py
.venv/bin/python3 archive/legacy_v1/pipelines/run_fomaml.py
.venv/bin/python3 archive/legacy_v1/pipelines/run_bayesian.py
```

## ディレクトリ構成（主要ファイル）

```text
neuro-aad-core/
├── Readme.md
├── RESULTS.md                          # 全実験の詳細設定・結果表・出典・限界
├── pipelines/
│   └── run_aad.py                      # 2026-10 再構成後の4chベンチマーク
├── aad/                                # 2026-10 再構成後のモジュール群
├── data/                               # Git管理外（データセットは各自で取得）
│   ├── KULeuven data set/              # S1.mat〜S16.mat, stimuli/*.wav
│   ├── kuleuven_loader.py              # .mat ローダ
│   └── cache/, cache_v2_nocca/         # 前処理済みキャッシュ
├── results/                            # 実験結果CSV・チェックポイント（Git管理外）
│   ├── 4ch_comparison.csv
│   ├── fomaml_results.csv
│   ├── fomaml_comparison_report.csv
│   ├── bayesian_results.csv
│   └── hybrid_comparison_report.csv
├── figures/                            # 学習曲線・比較グラフ
└── archive/legacy_v1/                  # 本READMEで扱う旧実験群の格納先
    ├── config.py
    ├── mtrf/                           # MTRFDecoder, AADmTRF, 音声エンベロープ抽出
    ├── models/                         # LinearmTRF (PyTorch)
    └── pipelines/
        ├── channel_selector.py
        ├── run_4ch_experiment.py
        ├── run_fomaml.py
        └── run_bayesian.py
```

## 進捗ステータス

- [x] Phase 0: 後ろ向き mTRF デコーダの実装とチャンスレベル超えの確認（64ch・10秒窓 `68.90%`）
- [x] Phase 1: 4ch 電極削減（`TP7, TP8, Fz, Cz`）および陰性対照（視覚野4ch）の検証（`59.75%` vs `55.24%`）
- [x] Phase 2: FOMAML メタ学習の 4ch・16被験者 LOOCV 検証（直接リッジを下回ることを確認）
- [x] Phase 3: 閉形式ベイズ線形回帰による10秒校正適応の検証（10秒で直接リッジ120秒と同水準を確認）
- [x] テーマ移行: 上記結果と新規性・発展性の見直しを踏まえ、人工内耳模擬研究へ移行
