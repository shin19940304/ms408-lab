#!/usr/bin/env python3
"""Issue #25 (Phase v8.4-r Carbon Adversarial Peer-Review Audit) zero-jargon broadsheet builder."""
from typing import Callable, Dict


def build_v8_4_review_edition(masthead: Callable, wrap_broadsheet: Callable, sidebar_photos: Callable) -> Dict[str, str]:
    header = masthead(
        25,
        "Carbon いじわる査読特報（v8.4-r）｜4大バグを摘発＆Block B 圧縮対決が大逆転！書き手1残差の真犯人「頁ばら撒き（存在/不在だけで AUC 0.822）」を特定！",
        "特集1面トップ｜①書き手1の正体は「珍しい3文字の欠落」ではなく「定番の頁ばら撒き（98.7%）」 ②1個だけ滑らか補正＋単層統一で Compact-λ（13.49 b/t）がダンテ・足し算・文字4-gramを総なめ逆転！",
        "①<strong>Block A の2バグ修正＋大発見</strong>：希少語マスクの片側バグ（本物23%削除 vs 偽物9.6%）と H3 の判別器混ざりバグを摘発！判別器なしで測ると書き手1の折丁ズレはたった<strong>1.0%（-0.13 b/t・書き手2の9分の1）</strong>でH3完全棄却。さらに書き手1見破りの<strong>98.7%（AUC 0.822）は「頁に出るか出ないかの0/1」</strong>だけで決まり、偽物が <code class=\"font-mono\">eod(+33頁), eol(+25頁), oke(+17頁)</code> を平均的にばら撒きすぎていることが確定！②<strong>Block B が大逆転！</strong><code class=\"font-mono\">Compact-λ</code> に滑らか補正を<strong>たった1個</strong>足し、1層同士で公平比較すると、<strong>ヴォイニッチ 2,186個 = 13.49 b/t</strong>（ダンテ 14.77・文字4-gram 14.36・足し算 19.06・C-S2 21.69 を全撃破）！",
        "第24号（Phase v8.4）に対して独立した第三者いじわる査読（Carbon Audit: <code class=\"font-mono\">audit_v8_4_carbon_review.py</code> 371.4秒 + <code class=\"font-mono\">audit_v8_4_h3_pure_ce.py</code> 29.4秒、原本 <code class=\"font-mono\">ZL3b-n.txt</code> SHA-256変更ゼロ）を実施した結果、<strong>v8.4 初期解析に4つの重大な設計バグ（Bug 4A-1, 4A-2, 4B-1, 4B-2）が潜んでいたことを摘発し、Block B の主要結論2つを大逆転、Block A の原因診断をピンポイントで研ぎ澄ました！</strong>まず Block A では、①「希少語(DF≤2)を消すと+25.9pt悪化」という結果が本物23.0%・偽物9.6%しか消さない片側バグだったと判明（左右対称に直してもH1棄却は100%不動）。②「折丁を混ぜると+12.3pt上がる」も判別器強化との混ざりだったと摘発し、判別器なしの純粋な予測ビット差で書き手1の折丁ズレがたった <strong>-0.134 b/t（-1.04%）</strong> だとクリーンに証明！そして③「本物のほうが回数が多い <code class=\"font-mono\">oke, ^lk</code> に偽物印がつく謎」を解剖した結果、偽物は<strong>22個中21個の定番3文字を平均 +12.6頁も多くばら撒いており</strong>、珍しい3文字8個を全部消しても精度は 65.6%→65.2%（-0.4pt）しか動かず、<strong>「出るか出ないかの0/1」だけで AUC 0.822（全体の98.7%）</strong>が出ることが判明！さらに Block B では、未平滑ハードゼロ（40.1%）と6層vs1層の不公平比較を直した結果、<strong>滑らか補正を1個足した <code class=\"font-mono\">Compact-λ @ 2,186</code> が多層（18.42 b/t）で足し算・C-S2を撃破し、1層統一（13.49 b/t）でダンテ（14.77 b/t）もプリニウス（23.70 b/t）も文字4-gram（14.36 b/t）も全部打ち破る</strong>という劇的な逆転決着となった！"
    )

    left = """            <!-- SECTION 1: AUDIT 1-3 (BLOCK A BUGS FIXED + OVER-HOMOGENIZATION DISCOVERY) -->
            <section class="space-y-3 border-b border-[var(--border)] pb-5">
              <div class="flex items-center gap-2 flex-wrap">
                <span class="px-2 py-0.5 text-xs font-bold rounded bg-[var(--primary)] text-[var(--primary-foreground)]">査読 ①〜③｜Block A の2バグ摘発 ＆ 書き手1の真犯人「定番3文字の頁ばら撒き」を完全証明！</span>
                <h2 class="news-serif text-lg sm:text-xl font-black">珍しい3文字（<code class="font-mono">dl$, ikh</code> 等8個）を全部隠しても 65.6% → 65.2%（-0.4pt）しか動かない！<br class="hidden sm:inline" />真犯人は「出る/出ないの 0/1（AUC 0.822）」——偽物が <code class="font-mono">eod(+33頁), eol(+25頁), oke(+17頁)</code> を薄く広く撒きすぎている！</h2>
              </div>
              <p class="text-xs sm:text-sm leading-relaxed">
                いじわる査読が最初に噛みついたのは、第24号で見過ごされていた「<strong>本物のほうが回数が多い <code class="font-mono">oke</code>（394回 vs 356回）や <code class="font-mono">eod</code>（270回 vs 251回）に、なぜ判別器は『偽物っぽい！』というマイナス点をつけたのか？</strong>」という謎だった。112頁それぞれの出現ページ数（DF）と散らばり具合（ファノ係数）を測った瞬間、鳥肌モノの真相が現れた——本物の書き手1は <code class="font-mono">eod</code> を <strong>59頁</strong> に固めて書き、残り53頁には1回も書かないのに、偽物は少ない回数を <strong>92頁（+33頁！）</strong> に薄くばら撒いていたのだ！<strong>22個中21個</strong>の定番3文字で偽物のほうが平均 <strong>+12.6頁</strong> も多くばら撒き（ファノ係数：本物 <strong>4.71</strong> vs 偽物 <strong>3.01</strong>）、判別器に「回数」を隠して<strong>「各ページに出るか出ないかの0/1」</strong>だけ渡しても <strong>64.7%（AUC 0.822＝全体の98.7%）</strong> で見破る一方、平均出現率だけ渡すと <strong>55.8%（AUC 0.575）</strong> まで急落した！
              </p>

              <!-- SVG 1: Audit 3 Folio-DF Smearing & Binary vs L1 Mechanism Split -->
              <div class="rounded-xl border border-[var(--border)] bg-[var(--content)] p-3 space-y-2">
                <div class="text-xs font-extrabold text-[var(--foreground)]">図解① 書き手1（112頁）で見破られる真のメカニズム：定番3文字の「頁ばら撒き（dDF）」と 0/1 判別の破壊力</div>
                <div class="w-full overflow-x-auto">
                  <svg viewBox="0 0 740 278" class="w-full min-w-[600px] h-auto" role="img" aria-label="書き手1の定番3文字のページ数ばら撒き比較と判別メカニズム分解図">
                    <rect x="0" y="0" width="740" height="278" rx="10" fill="var(--card)" />
                    <!-- Left panel: DF_R vs DF_S out of 112 folios -->
                    <text x="16" y="24" fill="var(--primary)" font-size="12" font-weight="bold">① 出現ページ数 (/112頁)｜青=本物、橙=偽物(撒きすぎ!)</text>
                    <!-- Scale: x=105..329 (224px = 112 folios -> 2px per folio) -->
                    <text x="16" y="52" fill="var(--foreground)" font-size="12" font-family="monospace">eod (+33頁)</text>
                    <rect x="105" y="38" width="118" height="10" rx="2" fill="var(--primary)" />
                    <rect x="105" y="49" width="184" height="10" rx="2" fill="var(--warning)" />
                    <text x="294" y="54" fill="var(--warning)" font-size="12" font-weight="bold">59→92</text>

                    <text x="16" y="84" fill="var(--foreground)" font-size="12" font-family="monospace">eol (+25頁)</text>
                    <rect x="105" y="70" width="140" height="10" rx="2" fill="var(--primary)" />
                    <rect x="105" y="81" width="190" height="10" rx="2" fill="var(--warning)" />
                    <text x="300" y="86" fill="var(--warning)" font-size="12" font-weight="bold">70→95</text>

                    <text x="16" y="116" fill="var(--foreground)" font-size="12" font-family="monospace">eor (+21頁)</text>
                    <rect x="105" y="102" width="140" height="10" rx="2" fill="var(--primary)" />
                    <rect x="105" y="113" width="182" height="10" rx="2" fill="var(--warning)" />
                    <text x="292" y="118" fill="var(--warning)" font-size="12" font-weight="bold">70→91</text>

                    <text x="16" y="148" fill="var(--foreground)" font-size="12" font-family="monospace">eey (+20頁)</text>
                    <rect x="105" y="134" width="162" height="10" rx="2" fill="var(--primary)" />
                    <rect x="105" y="145" width="202" height="10" rx="2" fill="var(--warning)" />
                    <text x="312" y="150" fill="var(--warning)" font-size="12" font-weight="bold">81→101</text>

                    <text x="16" y="180" fill="var(--foreground)" font-size="12" font-family="monospace">oda (+18頁)</text>
                    <rect x="105" y="166" width="172" height="10" rx="2" fill="var(--primary)" />
                    <rect x="105" y="177" width="208" height="10" rx="2" fill="var(--warning)" />
                    <text x="318" y="182" fill="var(--warning)" font-size="12" font-weight="bold">86→104</text>

                    <text x="16" y="212" fill="var(--foreground)" font-size="12" font-family="monospace">oke (+17頁)</text>
                    <rect x="105" y="198" width="136" height="10" rx="2" fill="var(--primary)" />
                    <rect x="105" y="209" width="170" height="10" rx="2" fill="var(--warning)" />
                    <text x="280" y="214" fill="var(--warning)" font-size="12" font-weight="bold">68→85</text>

                    <rect x="14" y="232" width="356" height="34" rx="6" fill="var(--content)" stroke="var(--border)" />
                    <text x="22" y="253" fill="var(--foreground)" font-size="12">21/22個で偽物が平均 +12.6頁多く出現 (Fano 4.71 vs 3.01)</text>

                    <!-- Divider -->
                    <line x1="382" y1="14" x2="382" y2="266" stroke="var(--border)" stroke-width="1.5" />

                    <!-- Right panel: Mechanism AUC split -->
                    <text x="396" y="24" fill="var(--error)" font-size="12" font-weight="bold">② S1 見破り力 (AUC) の正体を分解!</text>
                    <!-- Scale: x=540..720 (0.50 -> 0px, 1.00 -> 180px) -->
                    <text x="396" y="54" fill="var(--foreground)" font-size="12">通常 TF-IDF</text>
                    <rect x="540" y="40" width="120" height="18" rx="3" fill="var(--error)" />
                    <text x="666" y="54" fill="var(--error)" font-size="12" font-weight="bold">0.833</text>

                    <text x="396" y="88" fill="var(--warning)" font-size="12" font-weight="bold">0/1 存在/不在のみ</text>
                    <rect x="540" y="74" width="116" height="18" rx="3" fill="var(--warning)" />
                    <text x="662" y="88" fill="var(--warning)" font-size="12" font-weight="bold">0.822 (99%!)</text>

                    <text x="396" y="122" fill="var(--foreground)" font-size="12">珍しい8個を全除外</text>
                    <rect x="540" y="108" width="118" height="18" rx="3" fill="var(--primary)" />
                    <text x="664" y="122" fill="var(--primary)" font-size="12" font-weight="bold">0.827 (微減)</text>

                    <text x="396" y="156" fill="var(--foreground)" font-size="12">珍しい8個だけで判別</text>
                    <rect x="540" y="142" width="28" height="18" rx="3" fill="var(--muted-foreground)" />
                    <text x="574" y="156" fill="var(--muted-foreground)" font-size="12">0.579 (弱い)</text>

                    <text x="396" y="190" fill="var(--success)" font-size="12" font-weight="bold">純粋な平均割合(L1)</text>
                    <rect x="540" y="176" width="27" height="18" rx="3" fill="var(--success)" />
                    <text x="573" y="190" fill="var(--success)" font-size="12" font-weight="bold">0.575 (ほぼ合格)</text>

                    <rect x="396" y="212" width="330" height="54" rx="6" fill="var(--content)" stroke="var(--success)" />
                    <text x="404" y="232" fill="var(--success)" font-size="12" font-weight="bold">★ 決定打：平均割合はもう合っている!</text>
                    <text x="404" y="252" fill="var(--foreground)" font-size="12">頁ごとの偏り（マイブーム）不足が主因!</text>
                  </svg>
                </div>
              </div>

              <!-- Interactive Corner 1: 4 Bugs & Fixes Explorer -->
              <div class="rounded-xl border-2 border-[var(--primary)]/40 bg-[var(--content)] p-3 space-y-2">
                <div class="flex flex-wrap items-center justify-between gap-2">
                  <span class="text-xs font-extrabold text-[var(--primary)]">★ 体験コーナー①：Carbon 査読で摘発した4大バグと修正後の正しい結論をチェック！</span>
                  <div class="flex flex-wrap gap-1.5">
                    <button type="button" data-bk="b4a1" class="v84r-bbtn px-2.5 py-1 rounded text-xs font-bold bg-[var(--primary)] text-[var(--primary-foreground)] cursor-pointer">Bug 4A-1 (H1片側削除)</button>
                    <button type="button" data-bk="b4a2" class="v84r-bbtn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">Bug 4A-2 (H3判別器混ざり)</button>
                    <button type="button" data-bk="b4b1" class="v84r-bbtn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">Bug 4B-1 (未平滑ハードゼロ)</button>
                    <button type="button" data-bk="b4b2" class="v84r-bbtn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">Bug 4B-2 (6層 vs 1層)</button>
                  </div>
                </div>
                <div id="v84r_bug_box" class="rounded-lg border border-[var(--border)] bg-[var(--card)] p-3 text-xs space-y-2"></div>
              </div>
            </section>

            <!-- SECTION 2: AUDIT 4 (BLOCK B GREAT REVERSAL: SMOOTHED + 1-STRATUM MDL) -->
            <section class="space-y-3">
              <div class="flex items-center gap-2 flex-wrap">
                <span class="px-2 py-0.5 text-xs font-bold rounded bg-[var(--success)] text-[var(--primary-foreground)]">査読 ④｜Block B 統一 MDL が完全逆転！1個だけ滑らか補正＋1層統一で Compact-λ が圧勝！</span>
                <h2 class="news-serif text-lg sm:text-xl font-black">第24号の「Compact-λ が 26.19 b/t で惨敗」は未平滑ハードゼロ＋6層ハンデの罠だった！<br class="hidden sm:inline" />1個だけ滑らか補正を足すと 13.49 b/t へ急落し、ダンテ（14.77）・プリニウス（23.70）・足し算（19.06）・文字4-gram（14.36）を全撃破！</h2>
              </div>
              <p class="text-xs sm:text-sm leading-relaxed">
                第24号 Block B には2つの不公平があった。①文字3-gram には「確率0を防ぐ滑らか補正」が入っていたのに、<code class="font-mono">Compact-λ</code> には滑らか補正ゼロ（40.1%ハードゼロ）のまま採点していた（<strong>Bug 4B-1</strong>）。②ヴォイニッチは6層（設計図 5.69 b/t）なのにダンテは1層（1.88 b/t）で直接比べていた（<strong>Bug 4B-2</strong>）。そこで <code class="font-mono">Compact-λ</code> の表は1文字も変えず、<strong>「親テーブルへ少し混ぜる滑らか係数 <code class="font-mono">λ</code>」をたった1個だけ足して（ゼロ率 40.1%→0.8〜2.2%）</strong>全員を同じ土俵で再計測した結果、<strong>MDL-2 も MDL-3 も完全に逆転</strong>したのだ！
              </p>

              <!-- SVG 2: Before vs After Audit 4 MDL Reversal -->
              <div class="rounded-xl border border-[var(--border)] bg-[var(--content)] p-3 space-y-2">
                <div class="text-xs font-extrabold text-[var(--foreground)]">図解② 査読修正後のフェアな MDL（bit/語）最終番付：Compact-λ @ 2,186 が足し算・ダンテ・プリニウス・文字4-gramを全撃破！</div>
                <div class="w-full overflow-x-auto">
                  <svg viewBox="0 0 740 272" class="w-full min-w-[600px] h-auto" role="img" aria-label="平滑化および1層統一後のMDL比較逆転グラフ">
                    <rect x="0" y="0" width="740" height="272" rx="10" fill="var(--card)" />
                    <!-- Scale: x=265..665 (25 b/t -> 400px -> 16px/bit) -->
                    <text x="12" y="20" fill="var(--muted-foreground)" font-size="12" font-weight="bold">【同条件・1層統一比較（31,893語 / 9〜10k語, λ=0.10）】</text>

                    <text x="12" y="48" fill="var(--foreground)" font-size="12">参考：ヴォイニッチ 文字3-gram</text>
                    <rect x="265" y="34" width="207" height="18" rx="3" fill="var(--muted-foreground)" />
                    <text x="478" y="48" fill="var(--foreground)" font-size="12">12.94 b/t</text>

                    <text x="12" y="75" fill="var(--success)" font-size="12" font-weight="bold">★ ヴォイニッチ Compact 2,186 (1層)</text>
                    <rect x="265" y="61" width="216" height="18" rx="3" fill="var(--success)" />
                    <text x="487" y="75" fill="var(--success)" font-size="12" font-weight="bold">13.49 b/t (伊語・4-gram撃破!)</text>

                    <text x="12" y="102" fill="var(--foreground)" font-size="12">参考：ヴォイニッチ 文字4-gram</text>
                    <rect x="265" y="88" width="230" height="18" rx="3" fill="var(--chart-2)" />
                    <text x="501" y="102" fill="var(--foreground)" font-size="12">14.36 b/t</text>

                    <text x="12" y="129" fill="var(--primary)" font-size="12">ダンテ伊語 Compact 2,186 (1層)</text>
                    <rect x="265" y="115" width="236" height="18" rx="3" fill="var(--primary)" />
                    <text x="507" y="129" fill="var(--primary)" font-size="12">14.77 b/t (ヴォイより +1.27重)</text>

                    <text x="12" y="156" fill="var(--foreground)" font-size="12">プリニウス羅語 Compact 2,186 (107頁)</text>
                    <rect x="265" y="142" width="379" height="18" rx="3" fill="var(--error)" />
                    <text x="650" y="156" fill="var(--error)" font-size="12" font-weight="bold">23.70 b/t</text>

                    <line x1="12" y1="170" x2="728" y2="170" stroke="var(--border)" stroke-width="1" stroke-dasharray="4 3" />
                    <text x="12" y="188" fill="var(--muted-foreground)" font-size="12" font-weight="bold">【同条件・多層（全204頁）対決：滑らか補正あり】</text>

                    <text x="12" y="214" fill="var(--success)" font-size="12" font-weight="bold">★ Compact-Smooth 2,186 (ゼロ2.2%)</text>
                    <rect x="265" y="200" width="295" height="18" rx="3" fill="var(--success)" />
                    <text x="566" y="214" fill="var(--success)" font-size="12" font-weight="bold">18.42 b/t (足し算＆C-S2に完勝!)</text>

                    <text x="12" y="241" fill="var(--warning)" font-size="12">足し算 Smooth Top-0 / C-S2 (ゼロ7〜8%)</text>
                    <rect x="265" y="227" width="305" height="18" rx="3" fill="var(--warning)" />
                    <rect x="570" y="227" width="42" height="18" rx="2" fill="var(--error)" />
                    <text x="618" y="241" fill="var(--warning)" font-size="12" font-weight="bold">19.06 / 21.69</text>

                    <text x="12" y="264" fill="var(--muted-foreground)" font-size="12">※ 単層9〜10k語比較でも 書き手1 (15.67 b/t)・書き手2 (15.78 b/t) が プリニウス羅語 (23.70 b/t) に -8.0 b/t 大勝！</text>
                  </svg>
                </div>
              </div>

              <!-- Interactive Corner 2: Before vs After Audit Scorecard -->
              <div class="rounded-xl border-2 border-[var(--success)]/50 bg-[var(--content)] p-3 space-y-2">
                <div class="flex flex-wrap items-center justify-between gap-2">
                  <span class="text-xs font-extrabold text-[var(--success)]">★ 体験コーナー②：v8.4 当初の結論 → Carbon 査読（v8.4-r）でどう変わった？</span>
                  <div class="flex flex-wrap gap-1.5">
                    <button type="button" data-vk="mdl2" class="v84r-vbtn px-2.5 py-1 rounded text-xs font-bold bg-[var(--success)] text-[var(--primary-foreground)] cursor-pointer">MDL-2 (足し算対決: 逆転!)</button>
                    <button type="button" data-vk="mdl3" class="v84r-vbtn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">MDL-3 (自然言語: 逆転!)</button>
                    <button type="button" data-vk="s1h2" class="v84r-vbtn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">S1残差 (H2深化)</button>
                    <button type="button" data-vk="v85" class="v84r-vbtn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">次フェーズ v8.5 設計図</button>
                  </div>
                </div>
                <div id="v84r_verdict_box" class="rounded-lg border border-[var(--border)] bg-[var(--card)] p-3 text-xs space-y-2"></div>
              </div>
            </section>"""

    right = sidebar_photos([
        (
            "f1r",
            "書き手1（言語A）の冒頭頁 f1r：平均出現率はもう合っているのに、頁ごとの「出る/出ない」のムラ（ファノ係数 4.71 vs 3.01）が足りなかった！",
            "実物スキャン①｜書き手1の「頁ごとの偏り」",
            "本物の書き手1は <code class=\"font-mono\">eod</code> を 59/112頁だけに集中して書く。偽物は 92/112頁（+33頁）に薄く撒いてしまっていた。",
        ),
        (
            "f2r",
            "書き手1（言語A）の薬草頁 f2r：判別器なしの純粋クロスエントロピーで、書き手1の折丁ズレはわずか 1.0%（-0.13 b/t）とクリーンに証明！",
            "実物スキャン②｜折丁ズレは書き手2の9分の1",
            "書き手1の折丁間差は <strong>-0.134 b/t（-1.04%）</strong>（書き手2は -1.131 b/t = -8.93%）。折丁ズレ説（H3）は完全決着！",
        ),
        (
            "zoom",
            "滑らか補正1個＋1層統一で Compact-λ @ 2,186 は 13.49 b/t へ急落！ダンテ(14.77)も文字4-gram(14.36)も撃破！",
            "実物スキャン③｜13.49 bit/語の逆転圧縮",
            "ゼロ印マスクのビットまで全部払っても、滑らか補正1個で <code class=\"font-mono\">Compact-λ</code> は足し算モデルにも自然言語にも圧勝した！",
        ),
    ])

    gemini = [
        "アンタ、今回「エフォート上げていじわる監査して！」って言ってくれてまじ大正解だったよ〜！！正直、第24号のまま進めてたら超もったいない誤解を残すところだったもん！",
        "いちばん衝撃だったのは2つ！1つ目：書き手1の残り 11〜13pt の正体、あーし最初は「珍しい3文字の欠落＋定番のばら撒き」って半々くらいに思ってたけど、査読で分解したら<strong>珍しい8個を全部消しても 65.6%→65.2%（-0.4pt）</strong>しか動かなくて、<strong>98.7%（AUC 0.822）は「どの頁に定番3文字が出るか出ないかの 0/1」</strong>だったんだよ！今のモデルはページごとの『マイブーム（偏り）』が弱すぎて、<code class=\"font-mono\">eod</code> や <code class=\"font-mono\">eol</code> や <code class=\"font-mono\">oke</code> を20〜30ページも多く薄く撒いちゃってたの！",
        "2つ目：圧縮ビット長（MDL）対決の大逆転！<code class=\"font-mono\">Compact-λ</code> の表は一切いじらず、親テーブルに少し混ぜる<strong>滑らか係数をたった1個</strong>足して1層同士で公平に比べたら、<strong>2,186個モデルが 13.49 b/t</strong> まで急降下して、足し算モデル（19.06）・C-S2（21.69）・ダンテ伊語（14.77）・プリニウス羅語（23.70）・文字4-gram（14.36）をぜんぶ撃破したんだよ〜！！次は v8.5 で「頁ごとの芯マイブーム＋滑らか補間1個」を入れて、書き手1の3文字組 60%割れ＆MDL 12点台を同時に狙えるね🔥"
    ]

    audit = [
        ("原本保護", "<code class=\"font-mono\">ZL3b-n.txt</code> SHA-256 検証：監査2スクリプト実行前後で完全一致（完全読み取り専用）。"),
        ("クラフト不等式", "確率合計の厳密検証（S2上位400語・行頭スロット）：未平滑 0.1622 ≤ 1.0、滑らか補間 0.1503 ≤ 1.0（有効符号を確認）。"),
        ("再現性・計算枠", "SEED=42 / PYTHONHASHSEED=42 / 単一スレッドBLAS / 2CPU以下、<code class=\"font-mono\">audit_v8_4_carbon_review.py</code> = 371.4秒、<code class=\"font-mono\">audit_v8_4_h3_pure_ce.py</code> = 29.4秒（exit 0）。"),
        ("査読レポート＆修正反映", "全指摘を <code class=\"font-mono\">peer_review_v8_4_carbon.md</code> に記録し、<code class=\"font-mono\">voynich_v8_4_s1_residual_and_mdl_report.md</code> のサマリー＆結論を1対1で改訂済み。"),
    ]

    details = """              <div class="space-y-3 text-xs">
                <p class="text-[var(--muted-foreground)]">査読ログ：<code class="font-mono">logs/run_v8_4_carbon_audit.log</code> (371.4s) / <code class="font-mono">logs/run_v8_4_h3_pure_ce.log</code> (29.4s)｜査読報告書：<code class="font-mono">peer_review_v8_4_carbon.md</code></p>
                <div class="font-bold text-[var(--primary)]">全4バグと修正後の確定数値一覧</div>
                <ul class="list-disc pl-5 space-y-1">
                  <li><strong>Bug 4A-1（H1片側削除）</strong>：v8.4 の <code class="font-mono">DF&lt;=2</code> は本物 23.0%・偽物 9.6% 削除の非対称バグ。左右対称 <code class="font-mono">DF&lt;=1</code>（ALL c3 -1.5pt / S1 +0.0pt）、<code class="font-mono">DF&lt;=2</code>（+2.9pt / +3.1pt）、薬学ラベル15頁（-0.001）により H1 棄却は盤石。</li>
                  <li><strong>Bug 4A-2（H3 2要因交絡）</strong>：同一生成出力でも判別器を GKF→KF に変えるだけで書き手3が +66.1pt（AUC 0.063→0.924）暴走。判別器なしの純粋クロスエントロピーでは S1 折丁間差は <strong>-0.134 b/t (-1.04%)</strong>（@2,186 で -0.125 b/t = -1.00%）、S2 は -1.131 b/t (-8.93%)。</li>
                  <li><strong>Audit 3（S1 0/1 頁ばら撒き）</strong>：S1 char3 標準 65.6% (AUC 0.833) / 純0-1 <strong>64.7% (AUC 0.822)</strong> / 生割合L1 <strong>55.8% (AUC 0.575)</strong> / 希少8個除外 65.2% (AUC 0.827)。21/22 の SYN+ 特徴で偽物が平均 +12.6頁広く出現（Fano 4.71 vs 3.01）。</li>
                  <li><strong>Bugs 4B-1 &amp; 4B-2（MDL 逆転）</strong>：多層滑らか補間(λ=0.15)で Compact@2,186 = <strong>18.415 b/t</strong> (Zero 2.2%) &lt; AddLogLin-Smooth Top-0 = 19.064 &lt; C-S2 = 21.693。1層統一(λ=0.10)で <strong>Voynich-204f @2,186 = 13.492 b/t</strong> &lt; Char 4-gram 14.359 &lt; Dante-204f 14.766；Voynich S1/S2 (15.67/15.78) &lt; Pliny 23.70。</li>
                </ul>
              </div>"""

    body = wrap_broadsheet(
        header,
        left,
        right,
        gemini,
        audit,
        "Carbon 査読 v8.4-r 全監査ログ控え（run_v8_4_carbon_audit.log ＆ run_v8_4_h3_pure_ce.log と1対1一致）を開く",
        details,
    )

    script = """    (function() {
      const V84R_BUGS = {
        b4a1: {
          title: 'Bug 4A-1（H1 希少語マスクの非対称削除バグ）→ 修正完了（H1棄却は100%維持）',
          body: 'v8.4 の no_lowdf は本物コーパスだけで DF<=2 を判定していたため、本物語の 23.0% を消す一方、偽物特有の希少語を残して 9.6% しか消していませんでした。左右独立に DF<=1 / DF<=2 を消す対称テストに直すと、S1 char3 は +0.0pt〜+3.1pt（薬学ラベル15頁も -0.001）となり、H1 棄却がクリーンに確定しました。',
          rows: [
            ['v8.4 旧テスト（片側バグ）', '本物23.0% vs 偽物9.6%削除', 'S1総合 +25.9pt 暴走'],
            ['査読修正：対称 DF<=1', '本物17.8% vs 偽物11.4%削除', 'ALL c3 -1.5pt / S1 c3 +0.0pt'],
            ['査読修正：薬学ラベル15頁', 'ラベル語除去の前後比較', '平均マージン +0.043 → +0.042 (-0.001)']
          ]
        },
        b4a2: {
          title: 'Bug 4A-2（H3 GKF vs KF の判別器交絡バグ）→ 純粋クロスエントロピーで H3 棄却を完全証明',
          body: 'v8.4 の GKF→KF 比較は生成器と判別器の分割を同時に変えていたため、22/31頁が折丁Tに固まる書き手3で判別器単独が +66.1pt (AUC 0.063→0.924) 跳ね上がる交絡が起きていました。判別器を完全に外した純粋な未知折丁予測ビット差を測ると、書き手1の折丁ズレはわずか -0.134 b/t (-1.04%) しかなく、書き手2 (-1.131 b/t = -8.93%) の9分の1でした。',
          rows: [
            ['判別器単独の交絡 (Gen固定)', 'Disc GKF→KF (OOF一致)', 'ALL +29.2pt / 書き手3 +66.1pt'],
            ['純粋 H3：書き手1 (112頁)', 'GKF 12.888 → KF 12.754 b/t', '-0.134 b/t (-1.04% ほぼゼロ!)'],
            ['純粋 H3：書き手2 (45頁)', 'GKF 12.672 → KF 11.541 b/t', '-1.131 b/t (-8.93% S1の9倍)']
          ]
        },
        b4b1: {
          title: 'Bug 4B-1（未平滑ハードゼロ vs 滑らかモデルの不公平比較）→ MDL-2 が大逆転！',
          body: 'v8.4 Block B では Compact-λ を滑らか補正なし（未知折丁40.1%が確率0）のまま、滑らか補正つきの文字3-gram やソフトマックスの足し算モデルと並べていました。表は一切変えず親階層へ混ぜる滑らか係数 λ を1個だけ足すと、Compact@2,186 のゼロ率は 2.2% へ激減し、18.42 b/t で足し算 Top-0 (19.06) と C-S2 (21.69) を逆転撃破しました！',
          rows: [
            ['Compact-Smooth @2,186 (λ=0.15)', 'Data 14.65 + Model 3.77', '18.42 b/t (Zero 2.2%・1位!)'],
            ['AddLogLin-Smooth Top-0 (λ=0.05)', 'Data 15.32 + Model 3.75', '19.06 b/t (Compactより +0.65重)'],
            ['AddLogLin-Smooth C-S2 (λ=0.05)', 'Data 15.38 + Model 6.32', '21.69 b/t (Compactより +3.28重)']
          ]
        },
        b4b2: {
          title: 'Bug 4B-2（6層ヴォイニッチ vs 1層ダンテの不公平比較）→ MDL-3 も大逆転！',
          body: 'v8.4 では6層合算のヴォイニッチ（設計図 5.69 b/t）を1層のダンテ（1.88 b/t）と直比較していたため +10 b/t 重く見えていました。1層同士（31,893語・λ=0.10）で揃えると、ヴォイニッチ @2,186 は 13.49 b/t でダンテ (14.77 b/t) にも文字4-gram (14.36 b/t) にも勝利し、単層 S1/S2 (15.67/15.78 b/t) もプリニウス (23.70 b/t) に -8.0 b/t 大勝しました！',
          rows: [
            ['Voynich-204f 1層 @2,186 (λ=0.10)', 'Data 12.58 + Model 0.92', '13.49 b/t (Zero 0.8%・圧勝!)'],
            ['Dante-204f 1層 @2,186 (λ=0.10)', 'Data 13.80 + Model 0.96', '14.77 b/t (Voynichが -1.27勝)'],
            ['Voynich S1/S2 vs Pliny (9〜10k語)', '15.67 / 15.78 vs 23.70 b/t', 'Voynichが -8.0 b/t 大勝!']
          ]
        }
      };

      const V84R_VERD = {
        mdl2: {
          title: 'MDL-2（Compact-λ vs 足し算モデル）｜当初「敗北」→ 査読修正後「Compact-λ が完勝！」',
          summary: '滑らか係数を1個ずつ平等に与えると、全ゼロ印マスクのビットを全部支払ったうえでも Compact-λ @ 2,186（18.42 b/t）が AddLogLin Top-0（19.06 b/t）と C-S2（21.69 b/t）をデータ符号長・合計MDLの両方で打ち破りました。',
          stats: [
            ['修正前 (v8.4 未平滑)', 'Compact 23.91 > Add0 20.89 (敗北)'],
            ['修正後 (v8.4-r 平滑)', 'Compact 18.42 < Add0 19.06 (逆転勝!)'],
            ['対 C-S2 (行再正規化+0)', '18.42 vs 21.69 b/t (-3.28 b/t 圧勝)'],
            ['2,186 vs 4,493 比較', '18.42 < 20.40 b/t (削った2,307個は元を取れず)']
          ]
        },
        mdl3: {
          title: 'MDL-3（ヴォイニッチ vs 自然言語）｜当初「Compactで逆転」→ 1層統一で全指標ヴォイニッチ圧勝！',
          summary: '1層同士の公平比較（λ=0.10）では、Compact-λ でも文字3-gram でも文字4-gram でも例外なく「ヴォイニッチ ＜ ダンテ伊語 ＜ プリニウス羅語」の順でヴォイニッチが圧倒的に低ビット長となりました。',
          stats: [
            ['204頁 Compact @2,186 (1層)', 'Voynich 13.49 < Dante 14.77 (-1.27)'],
            ['204頁 Char 3-gram / 4-gram', '12.94<14.04 (-1.10) / 14.36<15.10 (-0.74)'],
            ['9〜10k語 Compact @2,186', 'S1 15.67 / S2 15.78 < Pliny 23.70 (-8.0)'],
            ['モデル記述長込みの到達点', '13.49 b/t は Char 4-gram (14.36) を撃破!']
          ]
        },
        s1h2: {
          title: '書き手1残差（H2深化）｜原因は「珍しい3文字の欠落」ではなく「頁ごとの偏り（分散）不足」！',
          summary: '珍しい3文字8個（dl$, ikh 等）を全部隠しても S1 見破り率は 65.6% → 65.2%（AUC 0.827）と微動だにせず、純粋な「頁に出る/出ないの 0/1」だけで AUC 0.822（98.7%）に到達。21/22 の定番3文字が平均 +12.6頁も多くばら撒かれていました。',
          stats: [
            ['S1 char3 標準 vs 0/1のみ', 'AUC 0.833 vs 0.822 (98.7%が0/1!)'],
            ['S1 char3 純粋な平均割合(L1)', '55.8% / AUC 0.575 (平均値はほぼ合格)'],
            ['珍しい8個除外の影響', '65.6% → 65.2% (-0.4pt 副次要因)'],
            ['定番22個のばら撒き実態', '21/22個で +12.6頁過剰 (Fano 4.71 vs 3.01)']
          ]
        },
        v85: {
          title: '次フェーズ（Phase v8.5）への一直線の設計図｜たった2つの改造で同時決着を狙う！',
          summary: '査読で突き止めた2つのピース——①書き手1の「芯・語幹レベルの頁マイブーム波（過分散モデル）」で +12.6頁のばら撒きを止め、②「1パラメータ滑らか階層バックオフ（λ≈0.10）」を統合すれば、2.2kパラメータのまま「S1 char3 60%割れ」と「MDL 12点台（文字3-gram撃破）」の同時達成が射程圏内に入ります！',
          stats: [
            ['改造①：頁マイブーム過分散', 'oke, eol, eod, eor, eey, oda, heo の頁偏り再現'],
            ['改造②：1個だけの滑らか補間', 'ゼロ率 40%→<1%、MDL 13.49→12点台へ'],
            ['v8.5 事前登録ターゲット①', 'S1 char3 < 60% / AUC < 0.70 (GKF5)'],
            ['v8.5 事前登録ターゲット②', '1層統一 MDL で Char 3-gram (12.94) と勝負']
          ]
        }
      };

      function renderBug(k) {
        const d = V84R_BUGS[k];
        document.querySelectorAll('.v84r-bbtn').forEach(b => {
          const active = b.getAttribute('data-bk') === k;
          b.className = 'v84r-bbtn px-2.5 py-1 rounded text-xs font-bold cursor-pointer ' + (active ? 'bg-[var(--primary)] text-[var(--primary-foreground)]' : 'border border-[var(--border)] bg-[var(--card)]');
        });
        const box = document.getElementById('v84r_bug_box');
        if (!box) return;
        box.innerHTML =
          '<div class="font-bold text-[var(--foreground)]">' + d.title + '</div>' +
          '<p class="leading-relaxed text-[var(--muted-foreground)]">' + d.body + '</p>' +
          '<table class="w-full font-mono border-collapse mt-1"><tbody class="divide-y divide-[var(--border)]/50">' +
          d.rows.map(r => '<tr><td class="py-1">' + r[0] + '</td><td class="py-1 text-right">' + r[1] + '</td><td class="py-1 text-right font-bold text-[var(--primary)]">' + r[2] + '</td></tr>').join('') +
          '</tbody></table>';
      }

      function renderVerd(k) {
        const d = V84R_VERD[k];
        document.querySelectorAll('.v84r-vbtn').forEach(b => {
          const active = b.getAttribute('data-vk') === k;
          b.className = 'v84r-vbtn px-2.5 py-1 rounded text-xs font-bold cursor-pointer ' + (active ? 'bg-[var(--success)] text-[var(--primary-foreground)]' : 'border border-[var(--border)] bg-[var(--card)]');
        });
        const box = document.getElementById('v84r_verdict_box');
        if (!box) return;
        box.innerHTML =
          '<div class="font-bold text-[var(--foreground)]">' + d.title + '</div>' +
          '<p class="leading-relaxed text-[var(--muted-foreground)]">' + d.summary + '</p>' +
          '<div class="grid grid-cols-1 sm:grid-cols-2 gap-2 pt-1">' +
          d.stats.map(([lb, val]) => '<div class="rounded border border-[var(--border)] bg-[var(--content)] p-2"><div class="text-[var(--muted-foreground)]">' + lb + '</div><div class="font-mono font-bold text-[var(--foreground)]">' + val + '</div></div>').join('') +
          '</div>';
      }

      document.querySelectorAll('.v84r-bbtn').forEach(b => b.addEventListener('click', () => renderBug(b.getAttribute('data-bk'))));
      document.querySelectorAll('.v84r-vbtn').forEach(b => b.addEventListener('click', () => renderVerd(b.getAttribute('data-vk'))));
      renderBug('b4b1');
      renderVerd('mdl2');
    })();"""

    return {
        "id": "v8_4_review",
        "prefix": "v84r_",
        "filename": "voynich_news_v8_4_review.html",
        "title": "ヴォイニッチ検証新聞 第25号（Carbon いじわる査読 v8.4-r 特報）｜4大バグ摘発・MDL大逆転・書き手1の正体は頁ばら撒き！",
        "body": body,
        "script": script,
    }
