# ms408-lab

某制作会社のサラリーマン（30代）が、システム構築・検証自動化（テストハーネス設計・ゼロリーク監査）のアプローチから、趣味でヴォイニッチ手稿（イェール大学バイネッキ図書館蔵 Beinecke MS 408）を調査・検証するプロジェクトです（v4.3〜v8.8-r）。

## ディレクトリ構成

```text
ms408-lab/
├── README.md                   # プロジェクト概要・実行ガイド
├── AGENTS.md                   # 運用ルール（再現性・無リーク・原本保護）
├── LICENSE                     # MIT（コード）+ CC BY 4.0（文書・図解）
├── requirements.txt            # Python 依存ライブラリ
├── ZL3b-n.txt                  # 主コーパス EVA 翻字原本（完全読み取り専用）
├── run.py                      # 統一スクリプト実行ランナー
├── scripts/
│   ├── core/                   # 共通パーサー・統一生成採点器・初期検証（6本）
│   ├── analysis/               # Phase v4.x〜v8.8 本解析スクリプト（37本）
│   ├── audit/                  # Carbon 敵対的第三者査読スクリプト（15本）
│   └── newspaper/              # 旧検証新聞 HTML アーカイブ（9本・現在は廃止）
├── docs/
│   ├── index.html              # ヴォイニッチ部品組み立て・逆引き体験ページ（GitHub Pages）
│   ├── data.json               # ZL3b-n 単語・部品インデックスデータ
│   ├── reports/                # 各フェーズ学術査読用レポート（31本）
│   ├── reviews/                # Carbon 敵対的査読報告書（14本）
│   └── planning/               # 事前登録実験計画・ロードマップ・引き継ぎ（8本）
├── data/                       # 外部対照コーパス（Dante / Pliny / Naibbe / Timm-Schinner）
├── logs/                       # 単一スクリプト実行ログ（レポート数値と1対1一致）
└── reports/                    # 旧インタラクティブ検証新聞 HTML アーカイブ
```

## 検証方針
- **意味や発音の先入観を排した構造検証**: EVA翻字コーパス（`ZL3b-n.txt`）を用い、紙面位置・行境界・段落境界・挿絵割り込み（`<->`）・折丁（Quire）および二つ折りシート（Bifolio）構造を定量検証します。
- **ゼロリーク交差検証**: 奇数葉／偶数葉分割（v4.3〜v4.6）および折丁単位の5分割交差検証 `Quire-Disjoint GKF(5)`＋外側・内側 `KFold(2)` 能動毒入れカナリア監査 `100.000%` 一致（v6.0〜v8.8-r）により、過学習とデータリークを遮断して各モデルを比較します。

## 主な検証内容（v4.3〜v8.8-r）
1. **紙面位置・隣接・段落境界の解剖（v4.3〜v4.6）**:
   - 本文204葉・31,893語（`P_body`）を対象に、段落1行目（`P1`: 92.50%）および先頭語（`P1_Start`: `p/f` 51.34%）への背高飾り文字集中、行内の語末→次語頭連動と改行リセット、段落間希少語断絶（0.000%）、近傍1文字変奏（`Lev==1`: 1.34倍）と垂直ドリフトを計測。
   - 自然言語（プリニウス散文・ダンテ韻文）、換字暗号、マルコフ連鎖、局所自己引用など11モデルを同一ゼロリーク基準で比較。
2. **図版ラベル参照検定と再分割暗号の棄却（v6.0〜v7.1）**:
   - `scripts/core/voynich_parser_v6.py` により全227葉・35,996語（本文 `@P`、植物ラベル `@Lf`、容器ラベル `@Lc`、折り込み葉）へ拡張。
   - 図版ラベルと同一ページ本文との参照関係が偶然水準（`p = 0.2103`、セクション横断一致 `0 / 186`）であることを確認。
   - Naibbe 単語再分割・同音暗号（Greshko 2025）および無限表上限モデル `Cipher-Opt1` を逆復号遷移（`P(u|q) = 4.62%`）と構造AI識別器（判別精度 98.3%〜100.0%）により検証・棄却。
3. **挿絵先行の衝突回避と二つ折り4ページ執筆順の特定（v7.2〜v7.3-r）**:
   - 挿絵割り込み（`<->`）直前での短縮語化（33.01%）と再開直後の裸の飾り文字抑制（0.19%）・`o-` クッション接頭（19.11%）からイラスト先行作画を確認。
   - 二つ折りシート（Bifolio 4面単位）におけるフレーム癖距離（`1.811 vs 2.448`, `Z = -4.69, p = 0.0001`）を特定し、敵対的査読（v7.3-r）で全手稿AI判別精度 52.4%（本文3シード平均 54.58% ± 2.32%）を確認。
4. **コンパクト部品組立・頁単位過分散・統一 `sample == score` モデル（v8.0〜v8.5-r）**:
   - 鎖つなぎ部品文法（`P + M* + S`）により約65〜73部品＋定番200語規模で本文語彙の 98.85%〜99.9% を被覆しつつ、同一上限でダンテ伊語（`97.0%〜98.9%`）・プリニウス羅語（`98.1%`）を棄却。
   - 書き手1残差の主要因であった頁単位の部品・単語バースト性（`K=6` フォリオトピック混合＋単語 Polya 壺 `alpha_w=200`）を Kraft 正規化・`sample == score` 統一モデル `Compact-DM-Smooth`（`scripts/core/compact_dm_smooth.py`）に統合し、全体 `60.8%〜61.4%`・書き手2 `52.6%` を達成。
5. **ステガノグラフィー容量対15世紀手作業制約・EVA翻字感度＆2次元背高文字監査・工房共有ルールとオラクル天井（v8.6〜v8.8-r）**:
   - 構成的ステガノグラフィーの理論容量フロンティアと1語欠落・誤記に対する同期崩壊および15世紀静的紙表の制約を定量評価（v8.6 / v8.6-r）。
   - EVA翻字の分割基準を5通り（`T0` 標準EVA、`T0c` カンマ分割、`T1` 合字統合、`T2` v101相当、`T3` 重字圧縮）に変えても高 Hapax 率・低文字エントロピー $H_2$・`<->` 直後裸背高文字抑制・モデル識別精度（`60.8%〜62.3%`）が不変であることを実証。また全 `8,510` 物理行（`5,385` ローカス）から2次元またがり背高文字を全数特定（全 `18` 件：本文 `15/15 = 100.0%` が `<%>` 段落1行目、非本文 `3/3` が図版開放余白ラベル）し、原本スキャンで装飾イニシャルであることを確認（v8.7 / v8.7-r）。
   - 5人の書き手全員が共通部品骨格を共有し、Currier A/B レジスタ間で `-edy / -eedy` 運用が急峻に切り替わること（同一混合植物折丁内で `0.13% vs 14.16%`、同一書き手3内部で `0.87% -> 15.15%`）、同語数（`3,726` 語）統制下での書き手2固有の定番語集約性を実証。さらに `fast_bi_w` 枝刈り修正（`BiKL`、符号付き KL と `100.000%` ビット完全一致）および閉形式隣接同語減衰 `C2d` により、層別厳密 `<= 2,186` パラメータ・`sample == score` のまま `ALL_cb = 60.5%`・`wbi = 59.1%`・Dante `98.9%` に到達し、未知折丁に対する全語彙丸暗記オラクルの汎化天井に並んでいることを確認（v8.8 / v8.8-r）。

## 実行方法

```bash
pip install -r requirements.txt

# 統一ランナー経由（一覧表示・任意スクリプト実行）
python3 run.py --list
python3 run.py analyze_v8_8_workshop_origin_and_oracle_ceiling
python3 run.py audit_v8_8_carbon_review

# もしくは高速スモークテスト／本番再現実行
PYTHONHASHSEED=42 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 scripts/analysis/analyze_v8_8_workshop_origin_and_oracle_ceiling.py --smoke
PYTHONHASHSEED=42 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 scripts/audit/audit_v8_8_carbon_review.py --smoke
```

## ライセンスとデータ出典
- **自作検証コード（`*.py`）**: MIT License
- **自作レポート・解説記事・図解（`*.md`, `*.html` 等）**: Creative Commons Attribution 4.0 International ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/))
- **外部データ・参照実装**:
  - `ZL3b-n.txt`: EVA transliteration by René Zandbergen & Gabriel Landini (`https://www.voynich.nu/transcr.html`)
  - `data/external/naibbe/`, `data/external/timm_schinner/`: 各ディレクトリ内の `LICENSE` に準拠
  - 手稿実物スキャン出典: Beinecke Rare Book and Manuscript Library, Yale University (MS 408, Public Domain)
