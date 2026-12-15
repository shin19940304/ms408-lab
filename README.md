# ms408-lab

某制作会社のサラリーマン（30代）が、システム構築・検証自動化（テストハーネス設計・ゼロリーク監査）のアプローチから、趣味でヴォイニッチ手稿（イェール大学バイネッキ図書館蔵 Beinecke MS 408）を調査・検証するプロジェクトです（v4.3〜v7.3r）。

## 検証方針
- **意味や発音の先入観を排した構造検証**: EVA翻字コーパス（`ZL3b-n.txt`）を用い、紙面位置・行境界・段落境界・挿絵割り込み（`<->`）・折丁（Quire）および二つ折りシート（Bifolio）構造を定量検証します。
- **ゼロリーク交差検証**: 奇数葉／偶数葉分割（v4.3〜v4.6）および折丁単位の5分割交差検証 `Quire-Disjoint GKF(5)`＋毒餌カナリア監査 `zzzzz` リーク 0.00%（v6.0〜v7.3r）により、過学習とデータリークを遮断して各モデルを比較します。

## 主な検証内容（v4.3〜v7.3r）
1. **紙面位置・隣接・段落境界の解剖（v4.3〜v4.6）**:
   - 本文204葉・31,893語（`P_body`）を対象に、段落1行目（`P1`: 92.50%）および先頭語（`P1_Start`: `p/f` 51.34%）への背高飾り文字集中、行内の語末→次語頭連動と改行リセット、段落間希少語断絶（0.000%）、近傍1文字変奏（`Lev==1`: 1.34倍）と垂直ドリフトを計測。
   - 自然言語（プリニウス散文・ダンテ韻文）、単表換字暗号、同音換字暗号、マルコフ連鎖、局所自己引用など11モデルを同一ゼロリーク基準で比較。
2. **図版ラベル参照検定と再分割暗号の棄却（v6.0〜v7.1）**:
   - `voynich_parser_v6.py` により全227葉・35,996語（本文 `@P`、植物ラベル `@Lf`、容器ラベル `@Lc`、折り込み葉）へ拡張。
   - 図版ラベルと同一ページ本文との参照関係が偶然水準（`p = 0.2103`、セクション横断一致 `0 / 186`）であることを確認。
   - Naibbe 単語再分割・同音暗号（Greshko 2025）および無限表上限モデル `Cipher-Opt1` を逆復号遷移（`P(u|q) = 4.62%`）と構造AI識別器（判別精度 98.3%〜100.0%）により検証・棄却。
3. **挿絵先行の衝突回避と二つ折り4ページ執筆順の特定（v7.2〜v7.3r）**:
   - 挿絵割り込み（`<->`）直前での短縮語化（33.01%）と再開直後の裸の飾り文字抑制（0.19%）・`o-` クッション接頭（19.11%）からイラスト先行作画を確認。
   - 製本前の開いた二つ折り羊皮紙シート（Bifolio 4面単位）におけるフレーム癖距離（`1.811 vs 2.448`, `Z = -4.69, p = 0.0001`）を特定し、敵対的査読（v7.3r Carbon Audit）において全手稿AI判別精度 52.4%（本文3シード平均 54.58% ± 2.32%）のコイン投げ水準到達を確認。

## 実行方法
```bash
pip install -r requirements.txt
python3 analyze_core_mi_anatomy.py
python3 analyze_line_wrap_and_decay.py
python3 benchmark_route_b_v2.py
python3 analyze_v7_3_codicology_and_production_order.py
```

## ライセンスとデータ出典
- **自作検証コード（`*.py`）**: MIT License
- **自作レポート・解説記事・図解（`*.md`, `*.html` 等）**: Creative Commons Attribution 4.0 International ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/))
- **外部データ・参照実装**:
  - `ZL3b-n.txt`: EVA transliteration by René Zandbergen & Gabriel Landini (`https://www.voynich.nu/transcr.html`)
  - `data/external/naibbe/`, `data/external/timm_schinner/`: 各ディレクトリ内の `LICENSE` に準拠
  - 手稿実物スキャン出典: Beinecke Rare Book and Manuscript Library, Yale University (MS 408, Public Domain)
