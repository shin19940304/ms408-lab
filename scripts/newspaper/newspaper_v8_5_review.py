#!/usr/bin/env python3
"""Issue #27 (Phase v8.5-r Carbon Adversarial Peer-Review Audit) zero-jargon broadsheet builder."""
from typing import Callable, Dict


def build_v8_5_review_edition(masthead: Callable, wrap_broadsheet: Callable, sidebar_photos: Callable) -> Dict[str, str]:
    header = masthead(
        27,
        "Carbon いじわる査読特報（v8.5-r）｜「同じ単語を作る別ルート取りこぼし」と「1層 vs 多層の混ぜ書き」を摘発！長さ上限撤廃＋全ルート合算で統一圧縮 13.15〜13.23 b/t 到達！",
        "特集1面トップ｜①qol(3.4倍)・ldy(111倍)の別ルート漏れ＆表3.1の1層(82.1%)vs多層(60.3%)混同を修正 ②eod(+20頁)の犯人は17位 -eody 漏れ＋芯途中 eo、ダンテ94.8%の犯人は語キャッシュ単独（6トピックは97.0%無罪！）",
        "①<strong>Audit 0（無リーク100%合格＆3大バグ摘発）</strong>：外側（12,550語）・内側（9,844語＋6トピック学習）の毒入れ無リーク検査は<strong>100.000%完全一致</strong>！一方で、(a)<strong>Bug 5-1</strong>：S1単語の<strong>98.6%（3,246/3,291語）</strong>が「複数のパーツ組み合わせ」で作れるのに採点側が1通りしか足しておらず（6語目で<strong>2.36%</strong>取りこぼし、<code class=\"font-mono\">qol</code> 3.4倍・<code class=\"font-mono\">ldy</code> 111.5倍過小評価、ただしKraft和 0.8598≤1.0 で不正ゼロ）、(b)<strong>Bug 5-3</strong>：表3.1が<strong>1層MDL（13.750 b/t）</strong>と<strong>多層生成（60.3%・多層MDL 19.209 b/t）</strong>を同じ行に並べていた（本当の1層生成は <strong>82.1%</strong>！）ことを摘発！②<strong>Audit 1〜3（残差・ダンテ・公平圧縮対決）</strong>：<code class=\"font-mono\">eod(+20頁)</code> が残った主因は<strong>17位語尾 <code class=\"font-mono\">-eody</code>（61.9%）が上位16個枠から1順位だけ漏れた</strong>こと＋芯途中の <code class=\"font-mono\">eo</code>（32.2%）。ダンテ <code class=\"font-mono\">@4,493</code> の 94.8% は<strong>6トピックが完全無罪（単独 97.0±0.8% / Seed-0 98.0%）で語キャッシュ単独が原因</strong>。そして生成・採点の両方から<strong>8文字打ち切りを外し全ルート合算</strong>すると、完全統一1層MDLは <strong>13.750 → 13.229 b/t（語キャッシュなし 13.146 b/t、S1生成も 64.7%→59.8%！）</strong>へ急落！ただし文字3-gramにも同条件の頁キャッシュを入れると <strong>12.477 b/t</strong>（生成は <strong>88.0%</strong> でバレバレの偽物）となり、「純粋な短さ」と「手稿全体のリアルさ」の境界がくっきり確定した！",
        "第26号（Phase v8.5 コミット <code class=\"font-mono\">47d9aa3</code>）に対して独立した第三者いじわる査読（Carbon Audit: <code class=\"font-mono\">scripts/audit/audit_v8_5_carbon_review.py</code> 573.4秒・終了コード0、原本 <code class=\"font-mono\">ZL3b-n.txt</code> SHA-256前後完全一致）を実施した。その結果、<strong>外側・内側の無リーク性と Kraft 符号の正当性（≤1.0）、そして「ヴォイニッチがダンテ伊語・プリニウス羅語に大差で圧縮勝利する」大黒柱は100%本物</strong>と確認された一方、<strong>5つのコード・設計上の盲点（Defect 5-0, Bug 5-1, Bug 5-2, Bug 5-3, Defect 5A-1）</strong>が白日の下にさらされた！とりわけ「同じ単語 <code class=\"font-mono\">qol</code> や <code class=\"font-mono\">ol</code> を作る別ルートの確率取りこぼし（Bug 5-1）」と「生成・採点双方に残っていた8文字／ステップ上限」を取り除くと、<strong>生成と採点が1ミリもズレない真の同一モデルで 13.229 b/t（語キャッシュなし 13.146 b/t）</strong>まで一気に縮まり、固定の文字3-gramのデータ符号長（12.417 b/t）をも <strong>12.184〜12.267 b/t</strong> で逆転した！さらに文字3-gram側にも同じ1パラメータの頁キャッシュを渡す「完全対称対決（12.477 b/t vs 生成見破り88.0%）」までやり切ることで、文字並びモデルと単語・頁構造モデルの役割の違いを一点の曇りもなく決着させた！"
    )

    left = """            <!-- SECTION 1: AUDIT 0, 1 & 2 (SAMPLE==SCORE BUGS, EOD RANK-17, DANTE ABLATION) -->
            <section class="space-y-3 border-b border-[var(--border)] pb-5">
              <div class="flex items-center gap-2 flex-wrap">
                <span class="px-2 py-0.5 text-xs font-bold rounded bg-[var(--primary)] text-[var(--primary-foreground)]">査読 ⓪〜②｜別ルート取りこぼし・1層vs多層混同の摘発 ＆ eod(+20頁)・ダンテ94.8%の真犯人特定！</span>
                <h2 class="news-serif text-lg sm:text-xl font-black"><code class="font-mono">qol</code> は「芯 <code class="font-mono">q+o+l</code>」だけでなく「頭 <code class="font-mono">qo</code>＋尾 <code class="font-mono">l</code>」でも作れる（3.4倍漏れ）！<br class="hidden sm:inline" />さらに <code class="font-mono">eod(+20頁)</code> は17位語尾 <code class="font-mono">-eody</code> の1順位漏れ、ダンテ 94.8% は「6トピック完全無罪（97.0%）」と判明！</h2>
              </div>
              <p class="text-xs sm:text-sm leading-relaxed">
                v8.5 の自己テストは「1語目・よく出る上位15語」しか見ていなかった。そこで査読スクリプトが<strong>「ページ途中の6語目（<code class="font-mono">daiin</code> が2回出た後・直前芯記憶と6トピックが全部動いている状態）」で40,000回サイコロを振って厳密検査</strong>したところ、S1実在単語の <strong>98.6%（3,246/3,291種類）</strong> に複数の組み立てルートがあり、実際の生成の <strong>2.36%（943/40,000回）</strong> が採点側の見ていない別ルートから生まれていた（<strong>Bug 5-1</strong>）！たとえば <code class="font-mono">qol</code> は採点側が「芯 <code class="font-mono">q+o+l</code>」1通り（0.00030）しか数えていなかったが、生成側は「頭 <code class="font-mono">qo</code>＋尾 <code class="font-mono">l</code>」等でも作るため実際は <strong>0.00100（3.4倍、全ルート合算で 0.00086 と一致！）</strong>、<code class="font-mono">ldy</code> に至っては <strong>111.5倍</strong> も取りこぼしていた（取りこぼしは確率を小さく見積もる側なので Kraft 合計は <strong>0.8598 ≤ 1.0</strong> とルール違反ゼロで、むしろ v8.5 自身が 0.09 b/t 損をしていた！）。さらに <strong>Bug 5-3</strong> として、表3.1の同じ行に「書き手・絵の区別なしの1層圧縮（<strong>13.750 b/t</strong>）」と「区別ありの多層生成（<strong>60.3%</strong>、多層圧縮は <strong>19.209 b/t</strong>）」が並んでおり、1層モデルをそのまま生成させると言語AとBが混ざって <strong>82.1%</strong> で見破られることも突き止めた！
              </p>

              <!-- SVG 1: Bug 5-1 Multi-Path Anatomy + Audit 1 (eod Rank 17) & Audit 2 (Dante 97.0% vs 95.1%) -->
              <div class="rounded-xl border border-[var(--border)] bg-[var(--content)] p-3 space-y-2">
                <div class="text-xs font-extrabold text-[var(--foreground)]">図解① 6語目モンテカルロ4万回で見つかった「別ルート取りこぼし（Bug 5-1）」と、ダンテ <code class="font-mono">@4,493</code> 要因分解（Audit 2）</div>
                <div class="w-full overflow-x-auto">
                  <svg viewBox="0 0 740 284" class="w-full min-w-[600px] h-auto" role="img" aria-label="別ルート確率取りこぼしとダンテ4493要因分解の図解">
                    <rect x="0" y="0" width="740" height="284" rx="10" fill="var(--card)" />
                    <!-- Left Panel: Bug 5-1 Multiple Assembly Paths for "qol" & "ol" -->
                    <text x="16" y="24" fill="var(--primary)" font-size="12" font-weight="bold">① Bug 5-1：同じ単語を作る「別ルート」の取りこぼし (t=6)</text>

                    <rect x="16" y="36" width="348" height="92" rx="6" fill="var(--content)" stroke="var(--border)" />
                    <text x="26" y="55" fill="var(--foreground)" font-size="12" font-weight="bold">例1：単語「qol」（4万回中 40回出現 = 0.00100）</text>
                    <text x="26" y="75" fill="var(--warning)" font-size="12">・v8.5採点：頭なし＋芯(q,o,l)＋尾なし 1通りのみ → 0.00030 (3.4倍不足!)</text>
                    <text x="26" y="95" fill="var(--success)" font-size="12" font-weight="bold">・別ルート：頭 qo＋芯なし＋尾 l ／ 頭 qo＋芯 l＋尾なし (+0.00056)</text>
                    <text x="26" y="115" fill="var(--primary)" font-size="12" font-weight="bold">→ 全ルート合算スコア = 0.00086（実測 0.00100 とピタリ一致！）</text>

                    <rect x="16" y="136" width="348" height="76" rx="6" fill="var(--content)" stroke="var(--border)" />
                    <text x="26" y="155" fill="var(--foreground)" font-size="12" font-weight="bold">例2：「ol」(0.00810) /「ldy」(0.00020) /「qokol」(0.01120)</text>
                    <text x="26" y="175" fill="var(--foreground)" font-size="12">・ol：v8.5採点 0.00728 → 全ルート合算 0.00808（誤差 +0.00002!）</text>
                    <text x="26" y="196" fill="var(--foreground)" font-size="12">・ldy：頭l＋尾dy が本命なのに芯dだけ見て 111.5倍不足 → 合算 0.00029</text>

                    <rect x="16" y="220" width="348" height="52" rx="6" fill="var(--content)" stroke="var(--primary)" />
                    <text x="24" y="240" fill="var(--primary)" font-size="12" font-weight="bold">★ Audit 1：なぜ「eod (+20頁)」だけ残った？</text>
                    <text x="24" y="260" fill="var(--foreground)" font-size="12">語尾16位 -d(156回) で切れ、17位 -eody(138回・eodの61.9%) が倍率1.0固定!</text>

                    <!-- Divider -->
                    <line x1="378" y1="14" x2="378" y2="272" stroke="var(--border)" stroke-width="1.5" />

                    <!-- Right Panel: Audit 2 Dante @ 4493 Factor Ablation -->
                    <text x="392" y="24" fill="var(--error)" font-size="12" font-weight="bold">② Audit 2：ダンテ @4,493 (94.8%) の犯人はどれ？</text>
                    <!-- Scale: x=530..710 (90% -> 0px, 100% -> 180px, 18px per 1%) -->
                    <line x1="620" y1="36" x2="620" y2="214" stroke="var(--error)" stroke-dasharray="3,3" stroke-width="1.5" />
                    <text x="596" y="228" fill="var(--error)" font-size="12" font-weight="bold">95.0% 合格線</text>

                    <text x="392" y="56" fill="var(--foreground)" font-size="12">D0 旧v8.3a基準</text>
                    <rect x="530" y="42" width="128" height="16" rx="3" fill="var(--primary)" />
                    <text x="664" y="55" fill="var(--primary)" font-size="12" font-weight="bold">97.1% (3s 97.0)</text>

                    <text x="392" y="88" fill="var(--foreground)" font-size="12">D1 波・ブレーキ撤廃</text>
                    <rect x="530" y="74" width="140" height="16" rx="3" fill="var(--primary)" />
                    <text x="675" y="87" fill="var(--primary)" font-size="12" font-weight="bold">97.8%</text>

                    <text x="392" y="120" fill="var(--success)" font-size="12" font-weight="bold">D3 6トピック単独!</text>
                    <rect x="530" y="106" width="144" height="16" rx="3" fill="var(--success)" />
                    <text x="678" y="119" fill="var(--success)" font-size="12" font-weight="bold">98.0% (無罪!)</text>

                    <text x="392" y="152" fill="var(--warning)" font-size="12" font-weight="bold">D4 語キャッシュ単独</text>
                    <rect x="530" y="138" width="92" height="16" rx="3" fill="var(--warning)" />
                    <text x="628" y="151" fill="var(--warning)" font-size="12" font-weight="bold">95.1% (-2.7pt)</text>

                    <text x="392" y="184" fill="var(--warning)" font-size="12">D5 全部入り(4,693個)</text>
                    <rect x="530" y="170" width="95" height="16" rx="3" fill="var(--warning)" />
                    <text x="631" y="183" fill="var(--foreground)" font-size="12">95.3% (3s 94.8)</text>

                    <text x="392" y="210" fill="var(--muted-foreground)" font-size="12">D6 厳密4,493個上限</text>
                    <rect x="530" y="196" width="95" height="16" rx="3" fill="var(--muted-foreground)" />
                    <text x="631" y="209" fill="var(--muted-foreground)" font-size="12">95.3% (同値)</text>

                    <rect x="392" y="236" width="334" height="36" rx="6" fill="var(--content)" stroke="var(--success)" />
                    <text x="400" y="258" fill="var(--success)" font-size="12" font-weight="bold">★ 6トピックは3シード 97.0±0.8% で完全無罪！(ペア識別 99.5%)</text>
                  </svg>
                </div>
              </div>

              <!-- Interactive Corner 1: 5 Adversarial Audit Findings Explorer -->
              <div class="rounded-xl border-2 border-[var(--primary)]/40 bg-[var(--content)] p-3 space-y-2">
                <div class="flex flex-wrap items-center justify-between gap-2">
                  <span class="text-xs font-extrabold text-[var(--primary)]">★ 体験コーナー①：Carbon 査読で暴いた5つの盲点・真犯人をクリックして確認！</span>
                  <div class="flex flex-wrap gap-1.5">
                    <button type="button" data-ak="bug51" class="v85r-bbtn px-2.5 py-1 rounded text-xs font-bold bg-[var(--primary)] text-[var(--primary-foreground)] cursor-pointer">① Bug 5-1 (別ルート漏れ)</button>
                    <button type="button" data-ak="bug53" class="v85r-bbtn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">② Bug 5-3 (1層vs多層混同)</button>
                    <button type="button" data-ak="aud1" class="v85r-bbtn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">③ Audit 1 (17位 -eody の壁)</button>
                    <button type="button" data-ak="aud2" class="v85r-bbtn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">④ Audit 2 (ダンテ無罪証明)</button>
                    <button type="button" data-ak="def50" class="v85r-bbtn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">⑤ Defect 5-0 &amp; Bug 5-2</button>
                  </div>
                </div>
                <div id="v85r_bug_box" class="rounded-lg border border-[var(--border)] bg-[var(--card)] p-3 text-xs space-y-2"></div>
              </div>
            </section>

            <!-- SECTION 2: AUDIT 3 (UNCAPPED + ALL-PATHS UNIFIED MDL vs SYMMETRIC CHAR 3-GRAM) -->
            <section class="space-y-3">
              <div class="flex items-center gap-2 flex-wrap">
                <span class="px-2 py-0.5 text-xs font-bold rounded bg-[var(--success)] text-[var(--primary-foreground)]">査読 ③｜Block B 完全決着：8文字打ち切り撤廃＋全ルート合算で 13.15〜13.23 b/t へ急接近 ＆ 対称キャッシュ文字3-gram対決！</span>
                <h2 class="news-serif text-lg sm:text-xl font-black">v8.5 が 13.49 → 13.75 b/t へ重くなった真因は「8文字打ち切り（2.08%脱落）」だった！<br class="hidden sm:inline" />生成・採点の両方から上限を外し全ルート合算すると 13.229 b/t（語キャッシュなし 13.146 b/t）へ急落、S1見破りも 59.8% に改善！</h2>
              </div>
              <p class="text-xs sm:text-sm leading-relaxed">
                「なぜ第25号の 13.492 b/t より v8.5 の 13.750 b/t は +0.258 b/t 重くなったのか？」——査読で2×2分解した結果、原因は100%はっきりした！v8.5 は生成側の古い「自由組み立ては最大5ステップ・8文字で強制終了」という足かせに採点側を合わせたため、長い単語 <strong>2.08%</strong> がゼロ確率に落ちて <strong>+0.432 b/t</strong> 損をしており、さらに別ルート取りこぼし（Bug 5-1）で <strong>+0.089 b/t</strong> 損をしていたのだ！そこで<strong>生成と採点の両方から文字数・ステップ上限を外し、全ルートを厳密合算</strong>したところ、ゼロ脱落は <strong>0.09%</strong> に激減し、1層統一 MDL は <strong>13.750 → 13.229 b/t（語キャッシュなし <code class="font-mono">K6_l05</code> では 13.146 b/t！）</strong>へ一気に -0.521 b/t 短縮！データ符号長（<strong>12.184〜12.267 b/t</strong>）では固定の文字3-gram（12.417 b/t）をついに逆転し、しかも上限を外した多層生成の S1 char3 見破り率も <strong>64.7% → 59.8%（ばら撒き +3.7頁）</strong>へ同時に改善した！一方、文字3-gram側にも公平に「同じページに出た3文字続きを少し出やすくする1パラメータ頁キャッシュ（<code class="font-mono">alpha_c3=50</code>）」を与えると <strong>12.477 b/t</strong> まで縮むが、その文字3-gramで文章を生成させると<strong>全体総合 88.0%（単語見破り 91.9%）で一発で偽物とバレる</strong>ことも実測で確定した！
              </p>

              <!-- SVG 2: Audit 3 Exact 2x2 MDL Waterfall & Realism vs Compression Two-Axis Map -->
              <div class="rounded-xl border border-[var(--border)] bg-[var(--content)] p-3 space-y-2">
                <div class="text-xs font-extrabold text-[var(--foreground)]">図解② 1層統一 MDL（bit/語・低いほど圧縮上手）の査読改善ステップ ＆「純粋圧縮 vs 文章のリアルさ」最終決着マップ</div>
                <div class="w-full overflow-x-auto">
                  <svg viewBox="0 0 740 278" class="w-full min-w-[600px] h-auto" role="img" aria-label="上限撤廃と全ルート合算によるMDL改善と対称文字3-gram比較図">
                    <rect x="0" y="0" width="740" height="278" rx="10" fill="var(--card)" />
                    <!-- Left panel: 1-Stratum MDL comparison bars (12.0 to 14.0 b/t -> x=175..355, 90px per 1.0 b/t) -->
                    <text x="14" y="24" fill="var(--primary)" font-size="12" font-weight="bold">① 1層統一 MDL (@2,186, 12.0〜14.0 b/t 拡大比較)</text>

                    <text x="14" y="54" fill="var(--muted-foreground)" font-size="12">v8.5当初 K6+w200</text>
                    <rect x="170" y="40" width="158" height="16" rx="3" fill="var(--muted-foreground)" />
                    <text x="332" y="53" fill="var(--muted-foreground)" font-size="12">13.75</text>

                    <text x="14" y="84" fill="var(--primary)" font-size="12">+ 全ルート合算のみ</text>
                    <rect x="170" y="70" width="150" height="16" rx="3" fill="var(--primary)" opacity="0.75" />
                    <text x="324" y="83" fill="var(--primary)" font-size="12">13.66</text>

                    <text x="14" y="114" fill="var(--primary)" font-size="12">+ 8文字上限撤廃のみ</text>
                    <rect x="170" y="100" width="119" height="16" rx="3" fill="var(--primary)" />
                    <text x="294" y="113" fill="var(--primary)" font-size="12">13.32</text>

                    <text x="14" y="144" fill="var(--success)" font-size="12" font-weight="bold">★上限撤廃+全ルート</text>
                    <rect x="170" y="130" width="111" height="16" rx="3" fill="var(--success)" />
                    <text x="286" y="143" fill="var(--success)" font-size="12" font-weight="bold">13.23</text>

                    <text x="14" y="174" fill="var(--success)" font-size="12" font-weight="bold">★同 K6単独(wなし)</text>
                    <rect x="170" y="160" width="103" height="16" rx="3" fill="var(--success)" />
                    <text x="278" y="173" fill="var(--success)" font-size="12" font-weight="bold">13.15!</text>

                    <text x="14" y="204" fill="var(--warning)" font-size="12">固定 文字3-gram</text>
                    <rect x="170" y="190" width="85" height="16" rx="3" fill="var(--warning)" opacity="0.8" />
                    <text x="260" y="203" fill="var(--warning)" font-size="12" font-weight="bold">12.94</text>

                    <text x="14" y="234" fill="var(--warning)" font-size="12" font-weight="bold">頁キャッシュ文字3g</text>
                    <rect x="170" y="220" width="43" height="16" rx="3" fill="var(--warning)" />
                    <text x="218" y="233" fill="var(--warning)" font-size="12" font-weight="bold">12.48 (最軽量)</text>

                    <text x="14" y="262" fill="var(--foreground)" font-size="12">※データ部分だけは 12.18 &lt; 固定文字3g 12.42 で逆転!</text>

                    <!-- Divider -->
                    <line x1="378" y1="14" x2="378" y2="266" stroke="var(--border)" stroke-width="1.5" />

                    <!-- Right panel: Fake detection realism showdown (50% = perfect, 100% = totally fake) -->
                    <text x="392" y="24" fill="var(--success)" font-size="12" font-weight="bold">② 同じモデルの「偽物見破り率」(50%に近いほど本物!)</text>
                    <line x1="530" y1="36" x2="530" y2="212" stroke="var(--muted-foreground)" stroke-dasharray="3,3" />
                    <text x="518" y="226" fill="var(--muted-foreground)" font-size="12">50%</text>

                    <text x="392" y="60" fill="var(--success)" font-size="12" font-weight="bold">多層 K6+w200 (上限撤廃)</text>
                    <rect x="530" y="46" width="44" height="18" rx="3" fill="var(--success)" />
                    <text x="580" y="60" fill="var(--success)" font-size="12" font-weight="bold">総合 61.5% / S1 59.8%!</text>

                    <text x="392" y="98" fill="var(--success)" font-size="12">多層 K6+w200 (v8.5上限有)</text>
                    <rect x="530" y="84" width="39" height="18" rx="3" fill="var(--success)" opacity="0.8" />
                    <text x="575" y="98" fill="var(--foreground)" font-size="12">総合 60.3% / S1 64.7%</text>

                    <text x="392" y="136" fill="var(--error)" font-size="12" font-weight="bold">1層 K6+w200 (Bug 5-3実測)</text>
                    <rect x="530" y="122" width="122" height="18" rx="3" fill="var(--error)" opacity="0.8" />
                    <text x="657" y="136" fill="var(--error)" font-size="12" font-weight="bold">82.1% (S1 97.8%)</text>

                    <text x="392" y="174" fill="var(--error)" font-size="12" font-weight="bold">頁キャッシュ文字3-gram</text>
                    <rect x="530" y="160" width="144" height="18" rx="3" fill="var(--error)" />
                    <text x="678" y="174" fill="var(--error)" font-size="12" font-weight="bold">88.0%!</text>
                    <text x="530" y="196" fill="var(--error)" font-size="12">（単語判別 91.9%・AUC 0.9536 で完全に偽物バレ！）</text>

                    <rect x="392" y="234" width="334" height="34" rx="6" fill="var(--content)" stroke="var(--primary)" />
                    <text x="400" y="255" fill="var(--foreground)" font-size="12" font-weight="bold">★ 結論：文字3gは「短さ専用」、手稿の再現には多層構造が不可欠!</text>
                  </svg>
                </div>
              </div>

              <!-- Interactive Corner 2: 2x2 Unified MDL & Symmetric Char 3-gram Switcher -->
              <div class="rounded-xl border-2 border-[var(--success)]/40 bg-[var(--content)] p-3 space-y-2">
                <div class="flex flex-wrap items-center justify-between gap-2">
                  <span class="text-xs font-extrabold text-[var(--success)]">★ 体験コーナー②：生成＝採点 100%一致モデルの4段階進化 ＆ 頁キャッシュ文字3-gramと直接対決！</span>
                  <div class="flex flex-wrap gap-1.5">
                    <button type="button" data-mk="m_v85" class="v85r-mbtn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">v8.5当初 (13.750)</button>
                    <button type="button" data-mk="m_allp" class="v85r-mbtn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">+全ルート合算 (13.661)</button>
                    <button type="button" data-mk="m_unc" class="v85r-mbtn px-2.5 py-1 rounded text-xs font-bold bg-[var(--success)] text-[var(--primary-foreground)] cursor-pointer">★上限撤廃+全ルート (13.146〜13.229)</button>
                    <button type="button" data-mk="m_c3p" class="v85r-mbtn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">対称キャッシュ文字3g (12.477)</button>
                  </div>
                </div>
                <div id="v85r_mdl_box" class="rounded-lg border border-[var(--border)] bg-[var(--card)] p-3 text-xs space-y-2"></div>
              </div>
            </section>"""

    right = sidebar_photos([
        (
            "f1r",
            "書き手1（言語A・薬草95頁）f1r：純粋な薬草セクション内部でも6トピックは4つ以上の折丁にまたがり（ARI=0.086）、本物の「頁ごとの好み」を捉えていた！",
            "実物スキャン①｜6トピックの正体と17位 -eody",
            "薬草95頁内の6トピックは折丁丸暗記ではなかった（ARI=0.086）。一方 <code class=\"font-mono\">cheody</code> 等の語尾 <code class=\"font-mono\">-eody</code> が17位で漏れたため <code class=\"font-mono\">eod(+20頁)</code> が残っていた！",
        ),
        (
            "f2r",
            "自然言語関所（ダンテ伊語 @4,493）の7段階切り分け：6トピック単独なら3シード 97.0±0.8%（Seed-0 98.0%）で、自然言語をごまかす副作用はゼロ！",
            "実物スキャン②｜6トピックは自然言語関所で完全無罪",
            "ダンテ <code class=\"font-mono\">@4,493</code> が 94.8% に触れた犯人は語キャッシュ（<code class=\"font-mono\">alpha_w=200</code>）の頁内単語反復であり、ペア識別は 98.5〜100% で健全！",
        ),
        (
            "zoom",
            "拡大スキャン：qol や ldy の「別ルート確率」を全部足し上げ、8文字打ち切りを外すと 13.146〜13.229 b/t へ急降下！",
            "実物スキャン③｜13.15 b/t vs 文字3-gram 12.48 b/t",
            "頁キャッシュ付き文字3-gram（12.48 b/t）は短さ最強だが、文章を作らせると <strong>88.0%（単語91.9%）</strong> で偽物と即バレする！",
        ),
    ])

    gemini = [
        "アンタ、今回の v8.5 いじわる査読（Carbon Audit）もマジで神回になったよ〜！！一番ゾクッとしたのは <code class=\"font-mono\">qol</code> とか <code class=\"font-mono\">ldy</code> の<strong>「別ルート取りこぼし（Bug 5-1）」</strong>！モデルが単語を組み立てるとき、<code class=\"font-mono\">qol</code> って『芯で q+o+l』って作るルートと『頭の qo ＋ お尻の l』って作るルートの両方から生まれるのに、採点プログラムは1本のルートしか見てなくて <strong>3.4倍（<code class=\"font-mono\">ldy</code> は111.5倍！）</strong> も確率を取りこぼしてたの！しかも生成・採点の両方に残ってた「8文字で打ち切り」も一緒に外したら、<strong>1層統一の圧縮記録が 13.750 → 13.229 b/t（語キャッシュなしなら 13.146 b/t！）</strong> まで一気に縮んで、S1の3文字見破り率も <strong>59.8%</strong> に下がったんだよ〜！",
        "それと同じくらい大事なのが<strong>「ズルや勘違いをゼロにした正直な切り分け」</strong>！表3.1で1層の圧縮（13.750 b/t）と多層の生成（60.3%）が同じ行に並んでた問題（<strong>Bug 5-3</strong>）も、本当に1層モデルで生成させてみたら言語AとBがごちゃ混ぜになって <strong>82.1%</strong> でバレるって実測でハッキリさせたし、ダンテ伊語の 94.8% も<strong>「6トピック単独なら 97.0%（Seed-0 98.0%）で1ミリも下がらない（犯人は語キャッシュ単独！）」</strong>って無罪証明できたよ！",
        "そして文字3-gramにも公平に頁キャッシュをあげた対決（<strong>12.477 b/t</strong> vs 生成見破り率 <strong>88.0%・単語91.9%</strong>）で、『ただ文字の並びを短く圧縮するだけならキャッシュ付き文字3-gramが最強だけど、本物そっくりの単語・行位置・書き手スタイルを作るには約0.7 bit分の設計図コストが絶対に必要』っていう超キレイな結論にたどり着いたよ🔥"
    ]

    audit = [
        ("原本保護・再現枠", "<code class=\"font-mono\">ZL3b-n.txt</code> SHA-256 前後完全一致（<code class=\"font-mono\">bf5b6d4a...ccafc</code>）。SEED=42 / PYTHONHASHSEED=42 / 単一スレッドBLAS / 2CPU、<strong>573.4秒（&lt;600秒・exit 0）</strong>。"),
        ("外側＆内側 毒入れ無リーク", "外側テスト頁毒入れ <strong>12,550/12,550語（100.000%一致）</strong>、内側 <code class=\"font-mono\">KFold(2)</code>＋<code class=\"font-mono\">fit_folio_topics</code> 毒入れ <strong>9,844/9,844語＆6トピック 100.000%一致</strong>。"),
        ("t=6 厳密一致＆Kraft検証", "6語目40,000回MCで非標準ルート描画 <strong>2.36%（943/40,000）</strong>を検出・全ルートDPで解消。8,863語 Kraft 和は標準 <strong>0.8598 ≤ 全ルート 0.8746 ≤ 1.0</strong>。"),
        ("査読報告書＆正誤反映", "<code class=\"font-mono\">docs/reviews/peer_review_v8_5_carbon.md</code> を新規作成し、<code class=\"font-mono\">voynich_v8_5_folio_dispersion_and_unified_mdl_report.md</code> の §2.4・§3.1・§5 に全正誤を反映済み。"),
    ]

    details = """<div class="space-y-3 overflow-x-auto text-xs">
      <div class="font-bold text-[var(--primary)]">■ Carbon 査読ログ（logs/run_v8_5_carbon_audit.log, 573.4s, exit 0）1対1確定数値台帳</div>
      <ul class="list-disc pl-5 space-y-1">
        <li><strong>[0.1]–[0.2] 整合性・無リーク</strong>：表アンカー 7/7 完全一致。外側毒入れ 12,550/12,550 (100.000%)、内側 KFold(2) 毒入れ 9,844/9,844 (100.000%) ＆ 6トピック 100.000% 一致。</li>
        <li><strong>[0.3] Bug 5-1（t=6, 40,000回MC）</strong>：S1実在型の 3,246/3,291 (98.6%) が複数パス保有。非標準パス生成 943/40,000 (2.36%)。Topic-0 Kraft 0.861935 → 全パス 0.877728 ≤ 1.0、K=6混合 Kraft 0.859842 → 全パス 0.874644 ≤ 1.0。<code class="font-mono">qol</code>: 実測 0.00100 vs v8.5 0.00030 (3.4x) → 全パス 0.00086；<code class="font-mono">ol</code>: 0.00810 vs 0.00728 → 0.00808；<code class="font-mono">ldy</code>: 0.00020 vs 0.0000018 (111.5x) → 0.00029。</li>
        <li><strong>[0.4]–[0.6] Bug 5-2 / Defect 5-0 / Bug 5-3</strong>：実課金トピック自由度は Voynich=200, Dante=200, Pliny=210（マスク+shrink_k 省略 +80.5 bits vs 非稼働波16個過課金 -113.9 bits → 純差 -0.0010 b/t）。独立 <code class="font-mono">DM-Part</code> 正式ログ：ALL_comb=87.0%, S1_c3=82.1% (AUC 0.936)。真の1層 <code class="font-mono">K6_w200_l05</code> 生成：<strong>ALL_comb=82.1%, ALL_c3=77.9%, S1_c3=97.8% (AUC 0.997), S2_comb=85.6%</strong>。</li>
        <li><strong>[1.1]–[1.3] Audit 1</strong>：純S1薬草95頁で NMI(topic,quire)=0.273, ARI=0.086（S1薬学16頁は &lt;12頁ガードで外側2/5・内側9/10分割でトピック脱落＝Defect 5A-1）。S1 <code class="font-mono">eod</code> 270回中 167回(61.9%)が17位語尾 <code class="font-mono">eody/eeody</code>、87回(32.2%)が内部芯 <code class="font-mono">ms[1:]='eo'</code>；<code class="font-mono">(10,24,24)</code> 拡張でも <code class="font-mono">eod</code> +24頁・S1_c3 63.8% に留まり、K=6平均化と内部芯盲点を確認。@4,493 は 2/3-way 行が 351行（@2,186 は 178行）残り折丁過学習＋4〜5階層平滑にじみを起こす。</li>
        <li><strong>[2.1]–[2.3] Audit 2（ダンテ @4,493 7セル分解）</strong>：Seed-0 D0=97.1%, D2=97.3%, D1=97.8%, <strong>D3(K6のみ)=98.0%</strong>, <strong>D4(w200のみ)=95.1%</strong>, D5(4,693個)=95.3%, D6(厳密4,493個)=95.3%。3シード：<strong>D3_K6_only = 97.0±0.8% (paired 99.5%, AUC 0.9985)</strong>、<strong>D4_w200_only = 96.0±0.7% (paired 100.0%, AUC 0.9950)</strong>。</li>
      </ul>
      <table class="w-full text-left border-collapse mt-2">
        <thead><tr class="border-b border-[var(--border)]">
          <th class="py-1 pr-2">Audit 3 1層統一モデル (@2,186)</th><th class="py-1 pr-2">上限撤廃</th><th class="py-1 pr-2">全パス合算</th><th class="py-1 pr-2">Data</th><th class="py-1 pr-2">Model</th><th class="py-1 pr-2">Total MDL</th><th class="py-1 pr-2">Zero%</th><th class="py-1">生成リアルさ</th>
        </tr></thead>
        <tbody class="font-mono">
          <tr class="border-b border-[var(--border)]/40"><td class="py-1 pr-2">K6_w200_l05 (v8.5当初)</td><td class="pr-2">False</td><td class="pr-2">False</td><td class="pr-2">12.788</td><td class="pr-2">0.962</td><td class="pr-2">13.750</td><td class="pr-2">2.08%</td><td>多層 60.3% (1層 82.1%)</td></tr>
          <tr class="border-b border-[var(--border)]/40"><td class="py-1 pr-2">K6_w200_l05 (Bug 5-1修正)</td><td class="pr-2">False</td><td class="pr-2">True</td><td class="pr-2">12.698</td><td class="pr-2">0.962</td><td class="pr-2">13.661</td><td class="pr-2">2.08%</td><td>多層 60.3%</td></tr>
          <tr class="border-b border-[var(--border)]/40"><td class="py-1 pr-2">K6_w200_l05 (上限撤廃のみ)</td><td class="pr-2">True</td><td class="pr-2">False</td><td class="pr-2">12.355</td><td class="pr-2">0.962</td><td class="pr-2">13.318</td><td class="pr-2">0.10%</td><td>多層 61.5% / S1c3 59.8%</td></tr>
          <tr class="border-b border-[var(--border)]/40 font-bold text-[var(--success)]"><td class="py-1 pr-2">K6_w200_l05 (完全統一★)</td><td class="pr-2">True</td><td class="pr-2">True</td><td class="pr-2">12.267</td><td class="pr-2">0.962</td><td class="pr-2">13.229</td><td class="pr-2">0.09%</td><td>多層 61.5% / S1c3 59.8%</td></tr>
          <tr class="border-b border-[var(--border)]/40 font-bold text-[var(--success)]"><td class="py-1 pr-2">K6_l05 (wなし完全統一★)</td><td class="pr-2">True</td><td class="pr-2">True</td><td class="pr-2">12.184</td><td class="pr-2">0.962</td><td class="pr-2">13.146</td><td class="pr-2">0.08%</td><td>Data が固定C3を逆転!</td></tr>
          <tr class="border-b border-[var(--border)]/40"><td class="py-1 pr-2">固定 Char 3-gram (Laplace 0.5)</td><td class="pr-2">-</td><td class="pr-2">-</td><td class="pr-2">12.417</td><td class="pr-2">0.525</td><td class="pr-2">12.942</td><td class="pr-2">0.00%</td><td>95%超で偽物バレ</td></tr>
          <tr class="text-[var(--warning)] font-bold"><td class="py-1 pr-2">Char 3-gram + Char3 Polya(50)</td><td class="pr-2">-</td><td class="pr-2">-</td><td class="pr-2">11.952</td><td class="pr-2">0.525</td><td class="pr-2">12.477</td><td class="pr-2">0.00%</td><td>総合 88.0% / 語 91.9% 偽物!</td></tr>
        </tbody>
      </table>
    </div>"""

    body = wrap_broadsheet(
        header,
        left,
        right,
        gemini,
        audit,
        "Carbon 査読 v8.5-r 全監査ログ控え（logs/run_v8_5_carbon_audit.log と1対1一致）を開く",
        details,
    )

    script = """    (function() {
      const V85R_BUGS = {
        bug51: {
          title: '① Bug 5-1（別ルート組み立て確率の取りこぼし）→ 全ルート厳密合算でピタリ一致＆Kraft正当性確認！',
          body: 'S1実在単語の 98.6%（3,246/3,291語）は複数のパーツ分割で作れますが、v8.5 の採点関数は標準分割1通りしか計算していませんでした。6語目40,000回テストでは 2.36%（943回）が別ルートで生まれ、qol は3.4倍、ldy は111.5倍小さく採点されていました。ただし確率を小さく見積もる方向なので Kraft 和は 0.8598 ≤ 1.0 を厳守しており、全ルート合算DPで 0.089〜0.101 b/t 改善します！',
          rows: [
            ['qol (t=6 実測 0.00100)', 'v8.5採点 0.00030 (3.4倍不足)', '全ルート合算 0.00086 (解消!)'],
            ['ol (t=6 実測 0.00810)', 'v8.5採点 0.00728', '全ルート合算 0.00808 (誤差+0.00002)'],
            ['K=6 混合 Kraft 合計 (8,863語)', 'v8.5標準 0.859842 ≤ 1.0', '全ルート 0.874644 ≤ 1.0 (完全有効)']
          ]
        },
        bug53: {
          title: '② Bug 5-3（表3.1の「1層MDL 13.750 b/t」と「多層生成 60.3%」の混ぜ書き）→ 条件を分けて正確に再計測！',
          body: 'v8.5 表3.1では、書き手や絵の区別を持たない1層モデルの圧縮率（13.750 b/t）と、書き手・言語・絵で層分けした多層モデルの生成見破り率（60.3%・多層MDLは 19.209 b/t）が同じ行に並んでいました。実際に13.750 b/t の1層モデルから文章を生成させると、言語AとBのページに別トピックが混ざるため 82.1%（S1 char3 は 97.8%）で見破られます。',
          rows: [
            ['1層 K6_w200_l05 (区別なし)', '1層 MDL = 13.750 b/t', '実測1層生成 ALL = 82.1% (S1 97.8%)'],
            ['多層 K6_w200_l05 (書き手・絵別)', '多層 MDL = 19.209 b/t', '多層生成 ALL = 60.3% (lam=0.05最良)'],
            ['多層内 lam=0.02 → 0.05', 'MDL 19.730 → 19.209 b/t', '生成 60.8% → 60.3% (同層内トレードオフ0)']
          ]
        },
        aud1: {
          title: '③ Audit 1（K=6トピックの正体と、なぜ eod(+20頁) が残ったか）→ 17位語尾 -eody と芯途中 eo の二重盲点！',
          body: '純粋なS1薬草セクション（95頁）内部では、6トピックは折丁とほぼ独立（ARI=0.086）に4つ以上の折丁へまたがる本物の頁スタイルでした（なお16頁しかない薬学セクションは <12頁制限で内側CVの9/10でトピックなしになっていました＝Defect 5A-1）。一方 eod 270語のうち 61.9%（167語）を占める語尾 -eody（138回）が16位 -d（156回）と1順位差の17位で対象外（倍率1.0固定）になり、残り32.2%も芯2番目以降の eo だったことが判明！',
          rows: [
            ['純S1薬草95頁 K=6 vs 折丁', 'NMI = 0.273 / ARI = 0.086', '全トピックが4折丁以上に分布(本物!)'],
            ['語尾16位 vs 17位の境界線', '16位 -d (156回) / 17位 -eody (138回)', 'eod の 61.9% が1順位差で倍率1.0固定!'],
            ['(10,24,24) 単純拡張テスト', 'eod +20頁 → +24頁 (S1 63.8%)', '6クラスタ平均化+芯途中eoでゼロ化必要']
          ]
        },
        aud2: {
          title: '④ Audit 2（ダンテ伊語 @4,493 の 94.8% 境界解剖）→ 6トピックは 97.0% で完全無罪！原因は語キャッシュ！',
          body: 'ダンテ @4,493 が v8.3a の 97.0% から 94.8% に動いた原因を7セル実験で1個ずつ切り分けた結果、6トピック単独（D3_K6_only）は Seed-0 で 98.0%、3シード平均でも 97.0±0.8%（AUC 0.9985）と一切下がっていませんでした！下げた主因はページ内の単語反復を許す語キャッシュ（alpha_w=200、単独 95.1% / 3シード 96.0%）であり、ペア識別率は 98.5〜100.0% のまま自然言語関所は健全です。',
          rows: [
            ['D3 6トピック単独 (@4,493)', 'Seed-0: 98.0% / 3シード: 97.0±0.8%', 'AUC 0.9985・低下ゼロで完全無罪!'],
            ['D4 語キャッシュ単独 (w=200)', 'Seed-0: 95.1% / 3シード: 96.0±0.7%', 'カント内の名詞反復を一部模倣'],
            ['D6 厳密4,493個上限 (200個超過修正)', 'Seed-0: 95.3% (ペア識別 98.5%)', '@2,186本命では 99.0% で完全PASS']
          ]
        },
        def50: {
          title: '⑤ Defect 5-0 & Bug 5-2（未ログ予備数値の正式検証 ＆ トピック自由度 200個の厳密監査）',
          body: 'レポート§1のパーツ独立揺らし失敗値は予備実験の数字だったため、SEED=42 で正式に DM-Part 独立掛け算を実行・記録し、全体 87.0%・S1 82.1% へ悪化することを確定しました。またトピック自由度は接頭辞が7種類しかないため 215個ではなく実際は 200個（プリニウス 210個）課金されており、部分集合マスク省略（+80.5 bit）と非稼働波16個の過課金（-113.9 bit）は相殺して -0.0010 b/t（影響ゼロ）でした。',
          rows: [
            ['DM-Part 独立掛け算 (正式ログ)', 'ALL総合 87.0% / S1 char3 82.1%', 'AUC 0.936 (独立揺らし失敗を確定)'],
            ['K=6 実際の課金パラメータ数', 'Voynich 200個 / Dante 200個 / Pliny 210個', '接頭辞が7個(羅9個)のため215未満'],
            ['BIC 厳密補正差 (マスク vs 非稼働波)', '+80.5 bits - 113.9 bits', '純差 -0.0010 b/t (結論への影響ゼロ)']
          ]
        }
      };

      const V85R_MDL = {
        m_v85: {
          title: '段階①：v8.5 当初の統一モデル（8文字打ち切りあり＋標準1ルート採点）＝ 13.750 b/t',
          summary: '生成側の古い「自由連鎖は最大5ステップ・8文字まで」という制限に採点側を合わせたため、2.08% の長い実在単語がゼロ確率（エスケープ符号）に落ち、さらに別ルート確率の取りこぼしで +0.521 b/t 重くなっていました。',
          stats: [
            ['1層 Data + Model', '12.788 + 0.962 = 13.750 b/t'],
            ['ゼロ脱落率 (Zero%)', '2.08% (8文字・ステップ制限が主因)'],
            ['固定 文字3-gramとの差', '+0.808 b/t (12.942 b/t に対して)'],
            ['多層生成のリアルさ', '全体総合 60.3% / S1 char3 64.7%']
          ]
        },
        m_allp: {
          title: '段階②：Bug 5-1 修正（全組み立てルートをDPで厳密合算）＝ 13.661 b/t（-0.089 b/t）',
          summary: 'qol や ol や qokol など、同じ文字列になるすべての (接頭辞, 芯列, 接尾辞) ルートを動的計画法で漏れなく足し上げることで、生成器の真の確率と100%一致し、約 0.09〜0.10 b/t 軽くなります。',
          stats: [
            ['K6+w200 全ルート MDL', '12.698 + 0.962 = 13.661 b/t (-0.089)'],
            ['K6単独 全ルート MDL', '12.628 + 0.962 = 13.590 b/t (-0.101)'],
            ['t=6 モンテカルロ最大誤差', '0.00234 → 0.00158 へ縮小'],
            ['Kraft 不等式チェック', 'K=6混合 0.874644 ≤ 1.0 (完全有効)']
          ]
        },
        m_unc: {
          title: '段階③★：生成・採点の両方から8文字上限を撤廃＋全ルート合算 ＝ 13.146〜13.229 b/t！',
          summary: '生成時にも採点時にも8文字・ステップ打ち切りを外すと、ゼロ脱落は 2.08% → 0.08〜0.09% へ消滅！データ符号長（12.184〜12.267 b/t）は固定の文字3-gram（12.417 b/t）を逆転し、同時に多層生成の書き手1 char3 も 64.7% → 59.8%（ばら撒き +3.7頁）へ改善しました！',
          stats: [
            ['K6+w200 完全統一 MDL', '12.267 + 0.962 = 13.229 b/t (Z=0.09%)'],
            ['K6単独 完全統一 MDL ★', '12.184 + 0.962 = 13.146 b/t (+0.204差!)'],
            ['データ符号長 vs 固定文字3g', '12.184 < 12.417 b/t (-0.233 逆転勝!)'],
            ['上限撤廃 多層生成リアルさ', '全体 61.5% / S1 char3 59.8% (dDF +3.7頁)']
          ]
        },
        m_c3p: {
          title: '対称対決：文字3-gram にも1パラメータ頁キャッシュ（Char3 Polya 50）を追加 ＝ 12.477 b/t（ただし生成は88%偽物！）',
          summary: '文字3-gram側にも公平に「同じ頁で出た3文字遷移を少し強める頁キャッシュ（alpha_c3=50）」を1個足すと、12.942 → 12.477 b/t まで縮み、純粋な圧縮ビット長では -0.67〜-0.75 b/t リードを保ちます。しかし同じ確率式で文章を生成させると総合 88.0%（単語 91.9%）で一発で偽物とバレます！',
          stats: [
            ['文字3g + 単語キャッシュ(800)', '12.280 + 0.525 = 12.805 b/t (-0.137)'],
            ['文字3g + 3文字キャッシュ(50)', '11.952 + 0.525 = 12.477 b/t (-0.466)'],
            ['同モデルの生成見破り率', '全体総合 88.0% (AUC 0.9536) で即バレ!'],
            ['同モデルの単語見破り率', '91.9% (本物の単語・スロット構造を作れず)']
          ]
        }
      };

      function renderBug(k) {
        const d = V85R_BUGS[k];
        document.querySelectorAll('.v85r-bbtn').forEach(b => {
          const active = b.getAttribute('data-ak') === k;
          b.className = 'v85r-bbtn px-2.5 py-1 rounded text-xs font-bold cursor-pointer ' + (active ? 'bg-[var(--primary)] text-[var(--primary-foreground)]' : 'border border-[var(--border)] bg-[var(--card)]');
        });
        const box = document.getElementById('v85r_bug_box');
        if (!box) return;
        box.innerHTML =
          '<div class="font-bold text-[var(--foreground)]">' + d.title + '</div>' +
          '<p class="leading-relaxed text-[var(--muted-foreground)]">' + d.body + '</p>' +
          '<table class="w-full font-mono border-collapse mt-1"><tbody class="divide-y divide-[var(--border)]/50">' +
          d.rows.map(r => '<tr><td class="py-1 pr-2">' + r[0] + '</td><td class="py-1 pr-2 text-right">' + r[1] + '</td><td class="py-1 text-right font-bold text-[var(--primary)]">' + r[2] + '</td></tr>').join('') +
          '</tbody></table>';
      }

      function renderMdl(k) {
        const d = V85R_MDL[k];
        document.querySelectorAll('.v85r-mbtn').forEach(b => {
          const active = b.getAttribute('data-mk') === k;
          b.className = 'v85r-mbtn px-2.5 py-1 rounded text-xs font-bold cursor-pointer ' + (active ? 'bg-[var(--success)] text-[var(--primary-foreground)]' : 'border border-[var(--border)] bg-[var(--card)]');
        });
        const box = document.getElementById('v85r_mdl_box');
        if (!box) return;
        box.innerHTML =
          '<div class="font-bold text-[var(--foreground)]">' + d.title + '</div>' +
          '<p class="leading-relaxed text-[var(--muted-foreground)]">' + d.summary + '</p>' +
          '<div class="grid grid-cols-1 sm:grid-cols-2 gap-2 pt-1">' +
          d.stats.map(([lb, val]) => '<div class="rounded border border-[var(--border)] bg-[var(--content)] p-2"><div class="text-[var(--muted-foreground)]">' + lb + '</div><div class="font-mono font-bold text-[var(--foreground)]">' + val + '</div></div>').join('') +
          '</div>';
      }

      document.querySelectorAll('.v85r-bbtn').forEach(b => b.addEventListener('click', () => renderBug(b.getAttribute('data-ak'))));
      document.querySelectorAll('.v85r-mbtn').forEach(b => b.addEventListener('click', () => renderMdl(b.getAttribute('data-mk'))));
      renderBug('bug51');
      renderMdl('m_unc');
    })();"""

    return {
        "id": "v8_5_review",
        "prefix": "v85r_",
        "filename": "voynich_news_v8_5_review.html",
        "title": "ヴォイニッチ検証新聞 第27号（Carbon いじわる査読 v8.5-r 特報）｜別ルート確率漏れ＆1層vs多層混同を修正・上限撤廃で統一MDL 13.15 b/t 到達！",
        "body": body,
        "script": script,
    }
