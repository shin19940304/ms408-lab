# Phase v8.6 事前登録実験計画書：構成的ステガノグラフィー容量フロンティアと15世紀手作業妥当性の検証（`C12v4-Stego` & `v8.5-Unified-Stego`）

- **対象 Issue**: GitHub Issue #15（`C12v4-Stego` 構成的ステガノグラフィー検証：Phase v8.6）
- **作業ブランチ**: `feat/v8-6-stego-capacity-and-historical-feasibility`（Phase v8.5-r マージ済み `dev` `031408f` から分岐）
- **単一再現スクリプト**: `scripts/analysis/analyze_v8_6_stego_frontier.py`
- **1対1実行ログ**: `logs/run_v8_6_stego_frontier.log`（レポートの全数値と1対1対応）
- **検証レポート**: `docs/reports/voynich_v8_6_stego_capacity_and_feasibility_report.md`
- **決定論的再現性・元データ保護**: `SEED = 42`, `PYTHONHASHSEED = 42`, `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `max_workers=2`, 実行時間上限 `< 600s`, `ZL3b-n.txt` 読み取り専用（実行前後 SHA-256 `bf5b6d4ac1e3a51b1847a9c388318d609020441ccd56984c901c32b09beccafc` 完全一致）。

---

## 1. 検証の問いと反証可能な事前仮説

これまでの検証フェーズにより、以下の2つの事実が確立されている：
1. 既存の古典的換字・同音異字暗号（`Naibbe-Pub`, `Naibbe-v2`, `Naibbe-Ultimate`、Phase v7.1）は、折丁分離交差検証（Quire-Disjoint `GKF(5)`）の分類器によって **98.3%〜100.0%** の精度で識別される。
2. 意味を持たない手続き的生成モデル（v8.2/v8.3 の `C12v4-Compact-4k5`、および v8.5 の `<= 2,186` パラメータ統一コア `Compact-DM-Smooth` `K6+w200+l02`）は、折丁分離識別精度を Scribe 2 / Currier B で偶然水準近傍（約 `50%〜56%`）、全 204 フォリオ（`P_body`）でも約 `60%〜65%` 水準まで低下させる。

Issue #15 では、単一シード試作版（`C12v4-Stego`、上位 `R=16` Canonical Huffman 符号）において、`3.84 bits/word` の埋め込み容量で `100.000%` 可逆復号を達成しつつ、`ALL comb = 61.03%`, `char3 = 67.89%`, `Scribe 2 = 50.00%`、一方で `Strict 7-Frame Bifolio Z = -0.95` への弱化が報告された。

Phase v8.6 では、3シード折丁分離 `GKF(5)` および毒入れ無リーク監査（Active Poison-Canary）の正式基準下で、以下の4つの事前登録仮説を検証する：

- **仮説 H1（上位打ち切り `R=16` と2進丸め歪みの原因特定）**: 無暗号ベースラインに対する検出率悪化や `Bifolio Z` の弱化は、(a) 上位 `R=16` 候補打ち切りによる中・低頻度語彙の切断、および (b) ハフマン符号の2のべき乗確率丸め（$2^{-\ell_i}$）に起因する。打ち切りなしの **厳密整数算術／レンジ符号化ステガノグラフィー（`Range_Exact`）** に置き換えることで、**埋め込み容量（`bits/word`）の増加と統計的劣化の解消を同時に達成**し、無暗号生成モデルと統計的に識別不能（`dALL_cb ≈ 0%`）になる。
- **仮説 H2（`v8.5` 統一モデルにおける圧縮 MDL と埋め込み容量の対応）**: `sample == score` を満たす v8.5 統一コア（`K6+w200+l02` / `l05` @ `<= 2,186`）において、`Range_Exact` の実測埋め込み容量（`bits/word`）はペイロード対象選択ステップの条件付き生成エントロピー（`StepH`）とほぼ一致し、同時に未符号化の構造分岐ゲートエントロピーおよびモデル・実データ間 KL 乖離の分だけホールドアウト MDL（`bits/token`）より厳密に小さくなる。
- **仮説 H3（15世紀の手作業・紙表ルールにおける「隠蔽性 vs 誤り耐性」トレードオフ）**: 15世紀の筆記者が紙の対応表で運用可能な低複雑度静的ルール（6〜96項目、動的状態追跡なし）には鋭いジレンマが存在する。固定ビット長の静的置換（2択スイッチや4単語同音異字表）は1語の書き間違いに対して自己同期性を持つが、本来の統計分布を歪めて分類器に検出される。逆に静的可変長符号で検出率を下げようとすると、ビット境界の自己同期性が失われる。
- **仮説 H4（状態依存型ステガノグラフィーの1語誤記による壊滅的崩壊）**: 現代的な動的状態依存ステガノグラフィー（ハフマン符号・算術／レンジ符号）は、フォリオ中盤で**たった1語の書き間違い（置換）または書き飛ばし（脱落）**が生じただけで、以降の復号ビット精度が偶然水準（約 `50%`、自己同期率 `0%` 近傍）へ壊滅的に崩壊する。これにより「統計識別限界」と「15世紀の手作業としての歴史的・運用的妥当性」が明確に分離される。

---

## 2. 比較対象の2基準モデルと 100.000% Bit-Exact 可逆アーキテクチャ

### 2.1 基準モデル A（速報再現系）：`Clean Compact-4k5`
- パラメータ構築：`analyze_v8_2_compact_additive_and_s1.build_c12v4_params(mode="compact_4k5", fix_p1_bal=True)`（`k_lex=200, b_parts=75, n_templates=80`、Scribe 2 自由パラメータ数 `4,470`）、7フレーム折丁／二つ折り AR(1) 波（`use_waves=True`）、および `Strict 7-Frame Bifolio Z`（`v80.eval_strict7_bifolio_z`、実コーパス `n_perms=2000`、合成系列 `n_perms=1000`）。
- 無暗号ベースライン（`A_Plain`）とステゴ各方式は、同一の折丁分離分割（`GroupKFold(5)`）および同一の3シード（`THREE_SEEDS_GKF = [(1442, 5042, 520), (1942, 5242, 820), (2442, 5442, 520)]`）を共有する。

### 2.2 基準モデル B（`v8.5` 統一コア）：`Compact-DM-Smooth`
- 統一コア：`scripts/core/compact_dm_smooth.py`（`K6+w200+l02` および `K6+w200+l05`、`budget <= 2,186`、`use_waves=False`, `use_echo_brake=False`, `sample == score`）。
- ホールドアウト MDL（`bits/token`）：同一の5分割折丁分離上で `cdm.score_folio_mixture_bits` と `b84.CharUnigramCode`（`eps=1e-3`）により算出する。

### 2.3 100.000% Bit-Exact 可逆符号化・復号の保証設計
- **共有鍵同期ルーティング**: 符号器・復号器は学習済みモデル `sg`、公開フォリオレイアウト（行数・語数 `L`、段落先頭 `is_para_start`、挿絵前後 `after_fig_idx` / `before_fig_idx`）、および同期疑似乱数 `rng(seed)` を共有する。2値構造分岐ゲート（Polya 再利用 vs 内部抽選、bigram/echo ゲート、定番語 vs 部品組立ゲート、テンプレート vs 自由連鎖ゲート）は両者で同一の `rng` 乱数を消費し、潜在経路の曖昧性をゼロにする。
- **部品組立語の正規往復（Canonical Round-Trip）ガード**: `P + M* + S` 組立経路では、`decompose_chain(w_final) == (p, ms, s)` を満たす候補のみに符号器・復号器双方で同一フィルタを適用し（`after_fig` 変形衝突も統合・除外）、表層単語 `w` のみから部品列を一意に復元可能にする。
- **非観測棄却サンプリングの排除**: 直前語反復抑制（`w == prev_w`）は非観測な引き直しではなく、候補分布上の明示的な事前重み係数（`rep_brake = 0.35`）として適用し、1パス完全可逆性を保証する。
- **2種類のペイロード符号器**（実行時に `gcc -O3 -shared -fPIC` による自己完結 ANSI C 共有ライブラリ高速化を自動適用し、非対応環境では純 Python 実装へ自動フォールバック）：
  1. **Canonical Huffman 符号（`R ∈ {2, 4, 8, 16, 32, Full}`）**: 上位 `R` 候補の決定論的タイブレークと正規符号長割り当て。
  2. **32ビット厳密整数算術／レンジ符号（`Range_Exact`）**: 全候補分布を最小床 `1` 付きで `SCALE = 1 << 24` に整数化し、区間 `[low, high]` の E1/E2/E3 再正規化により一様ペイロードビット列を 100.000% Bit-Exact に埋め込み・復元する。

---

## 3. 実験マトリクス

### Part 0：整合性・正規化・毒入れ無リーク監査
1. 実行前後の `ZL3b-n.txt` SHA-256 完全一致確認。
2. 基準モデル B の Kraft 正規化条件および `sample == score` モンテカルロ一致検定（`cdm.verify_kraft_and_identity`）。
3. Fold 0 における能動的毒入れ監査（Active Poison-Canary：テスト側の全単語を `qokedy`/`daiin` 交互列に置換しても、基準A `Range_Exact`・基準B `Range_l02`・手作業 `H2a_4Way` の出力が `12,550/12,550` 語 `100.000%` 一致することを確認）。
4. 生成される全ステゴフォリオに対する `100.000%` Bit-Exact 復号アサーション。

### Part 1：基準モデル A（`Clean Compact-4k5`）— 3シード検証と容量・検出率フロンティア
- **3シード `GKF(5)` 主要比較表**（`A_Plain`, `A_Huff_R16`, `A_Range_Exact`）：
  - 指標：`Bits/w`, `DecOK`, `ALL_cb`, `ALL_AUC`, `ALL_c3`, `word`, `wbi`, `CB_cb`, `S1_cb`, `S2_cb`, `S3_cb`, `Hapax%`, `Strict 7-Frame Bifolio Z`、および `A_Plain` との対応差分。
- **Seed-0 フロンティア・スイープ**：
  - 打ち切り数スイープ（`scope="all"`）：`A_Huff_R2`, `A_Huff_R4`, `A_Huff_R8`, `A_Huff_R16`, `A_Huff_R32`, `A_Huff_Full`, `A_Range_Exact`。
  - 埋め込み対象スコープ分解：`A_Huff_R16_lex`, `A_Huff_R16_atom`（全分類器＋`Bifolio Z`）、および `A_Range_lex`, `A_Range_atom`（OOF 容量・`Hapax%`・`Bifolio Z` 分解）。

### Part 2：基準モデル B（`v8.5` 統一コア @ `<= 2,186`）— 3シード検証と MDL・容量対応
- **3シード `GKF(5)` 主要比較表**（`K6+w200+l02`）：`B_Plain_l02`, `B_Huff_R16_l02`, `B_Range_Exact_l02`。
- **全204 OOF フォリオ補足容量監査 & `l05` 感度確認**：`B_Huff_Full_l02`, `B_Huff_R16_l05`, `B_Range_Exact_l05`。
- **ホールドアウト MDL vs 実測埋め込み容量の照合**：`l02` / `l05` 双方で実コーパス MDL（`bits/tok`）と `StepH`・`Exact-Range` 容量・`Huff-R16` 容量を比較する。

### Part 3：15世紀の手作業妥当性と1語誤記エラー伝播監査
- **手動・紙表4方式の3シード `GKF(5)` 評価**（基準Aの平文出力に対する静的変換；動的状態なしで表面単語のみから 100% 可逆復号）：
  1. `H1_Manual_2Choice`：3種の2択スイッチ（`ch↔sh`, `-dy↔-ey`, `o-↔qo-`）、**表サイズ 6項目**、対象語あたり固定 1ビット。
  2. `H2a_Manual_4Way_Fixed2b`：頻度近接4単語組×24セット（**表サイズ 96項目**＝羊皮紙見開き1枚規模）、対象語あたり固定 2ビット。
  3. `H2b_Manual_4Way_VarLen`：同じく96項目の4単語組に頻度順の静的可変長符号（1〜3ビット）を割り当て、隠蔽性改善と自己同期性喪失を検証。
  4. `H3_Manual_Static_Parts`：上位4接頭辞（2ビット）＋上位4接尾辞（2ビット）の静的部品表（**表サイズ 8項目**）。
- **1語誤記エラー伝播監査（全 `N_f = 204` OOF フォリオ網羅）**：
  - 各フォリオ中盤のペイロード担持語1箇所に対し、(1) **1語置換（書き間違い）** および (2) **1語脱落（書き飛ばし）** を注入。
  - 対象：`A_Huff_R16`, `A_Huff_Full`, `A_Range_Exact`, `B_Range_l02`, `H1_Manual_2Ch`, `H2a_Manual_4F2`, `H2b_Manual_4VL`, `H3_Manual_Parts`。
  - 指標：エラー以降のビット一致率（`PostAcc`）、平均破損ビット数（`BadB`）、自己同期回復率（`Sync%`）、表サイズ・運用要件。

---

## 4. 高速スモークテスト仕様（`--smoke`）

`PYTHONHASHSEED=42 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 scripts/analysis/analyze_v8_6_stego_frontier.py --smoke` により `15秒以内` で以下を検証する：
- `ZL3b-n.txt` 実行前後 SHA-256 チェック
- Fold-0 能動的毒入れ（Poison-Canary）無リーク検査（基準A・基準B）
- 全11符号化スキームの 100.000% Bit-Exact 可逆復号確認
- Fold-0 における1語置換エラー伝播の動作確認
