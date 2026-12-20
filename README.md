# ms408-lab

某制作会社のサラリーマン（30代）が、システム構築・検証自動化（テストハーネス設計・ゼロリーク監査）のアプローチから、趣味でヴォイニッチ手稿（イェール大学バイネッキ図書館蔵 Beinecke MS 408）を調査・検証するプロジェクトです（v4.3〜v8.4-r）。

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
│   ├── core/                   # 共通パーサー・基準ベンチマーク・初期検証（5本）
│   ├── analysis/               # Phase v4.x〜v8.4 本解析スクリプト（31本）
│   ├── audit/                  # Carbon 敵対的第三者査読スクリプト（11本）
│   └── newspaper/              # 検証新聞 HTML 生成・合本ビルダー（9本）
├── docs/
│   ├── reports/                # 各フェーズ学術査読用レポート（27本）
│   ├── reviews/                # Carbon 敵対的査読報告書（10本）
│   └── planning/               # 事前登録実験計画・ロードマップ・引き継ぎ（4本）
├── data/                       # 外部対照コーパス（Dante / Pliny / Naibbe / Timm-Schinner）
├── logs/                       # 単一スクリプト実行ログ（レポート数値と1対1一致）
└── reports/                    # インタラクティブ検証新聞 HTML（第1〜25号＆全号合本）
```

## 検証方針
- **意味や発音の先入観を排した構造検証**: EVA翻字コーパス（`ZL3b-n.txt`）を用い、紙面位置・行境界・段落境界・挿絵割り込み（`<->`）・折丁（Quire）および二つ折りシート（Bifolio）構造を定量検証します。
- **ゼロリーク交差検証**: 奇数葉／偶数葉分割（v4.3〜v4.6）および折丁単位の5分割交差検証 `Quire-Disjoint GKF(5)`＋能動毒入れカナリア監査 100.000% 一致（v6.0〜v8.4-r）により、過学習とデータリークを遮断して各モデルを比較します。

## 主な検証内容（v4.3〜v8.4-r）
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
4. **圧縮フロンティア・自然言語対照・足し算反証・統一 MDL 決着（v8.0〜v8.4-r）**:
   - `Compact-lambda` は厳密に `<= 4,493` パラメータで自然言語対照（ダンテ伊語 `97.0 ± 0.3%`、プリニウス羅語1対1 `98.1%`）を完全に見破りつつ、ヴォイニッチでは連続非ゼロ `2,186` パラメータ（全表ゼロ印マスク込み S2 `4,484` / S1 `4,527`）まで `62.7 ± 1.9%` を維持し、その直下（`2,186 -> 1,500`）で `+8.9pp` の明確な崖を確認（v8.3 / v8.3-r）。
   - 書き手1（言語A・112葉）残差の解剖（v8.4 / v8.4-r）により、語彙・ラベル説（H1）と折丁間ドリフト説（H3：純粋クロスエントロピー差 `-0.134 b/t = -1.04%`）を棄却し、残差の `98.7%`（`Binary AUC = 0.822`）が頁レベルの定番3文字組の過分散不足（`21/22` 特徴で `+12.6` 頁過剰拡散）に起因することを特定。
   - 統一2部 MDL 比較（v8.4-r）では、1パラメータ滑らか階層バックオフを加えた `Compact-Smooth @ 2,186` が多層（`18.42 b/t`）で `AddLogLin`（`19.06 b/t`）・`C-S2`（`21.69 b/t`）を、1層統一（`13.49 b/t`）でダンテ（`14.77 b/t`）・プリニウス（`23.70 b/t`）・文字4-gram（`14.36 b/t`）をすべて上回ることを確認。

## 実行方法

```bash
pip install -r requirements.txt

# 統一ランナー経由（一覧表示・任意スクリプト実行）
python3 run.py --list
python3 run.py analyze_v8_4a_s1_residual
python3 run.py audit_v8_4_carbon_review
python3 run.py build_newspaper_reports

# もしくは各スクリプトを直接実行（PYTHONPATH 不要）
python3 scripts/analysis/analyze_v8_4a_s1_residual.py
python3 scripts/audit/audit_v8_4_h3_pure_ce.py
python3 scripts/newspaper/build_newspaper_reports.py
```

## ライセンスとデータ出典
- **自作検証コード（`*.py`）**: MIT License
- **自作レポート・解説記事・図解（`*.md`, `*.html` 等）**: Creative Commons Attribution 4.0 International ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/))
- **外部データ・参照実装**:
  - `ZL3b-n.txt`: EVA transliteration by René Zandbergen & Gabriel Landini (`https://www.voynich.nu/transcr.html`)
  - `data/external/naibbe/`, `data/external/timm_schinner/`: 各ディレクトリ内の `LICENSE` に準拠
  - 手稿実物スキャン出典: Beinecke Rare Book and Manuscript Library, Yale University (MS 408, Public Domain)
