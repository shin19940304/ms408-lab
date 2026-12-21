#!/usr/bin/env python3
"""Issue #23 (Phase v8.3 Complete Synthesis: NL Controls, 2.2k-4.5k Compression Frontier & Top-N Interactions) zero-jargon broadsheet builder."""
from typing import Callable, Dict


def build_v8_3_edition(masthead: Callable, wrap_broadsheet: Callable, sidebar_photos: Callable) -> Dict[str, str]:
    header = masthead(
        23,
        "Phase v8.3 完結特報｜自然言語97%合格・2,186〜4,493個圧縮フロンティア・「足し算＋上位N個」71.2%の壁を完全解明！",
        "特集1面トップ｜3大優先検証（①ダンテ・プリニウス対照 ②2,186〜4,493個連続削り ③足し算モデル＋2〜3部品セット追加）全結果発表！",
        "①ダンテ<strong>97.0%</strong>・ラテン語1対1<strong>98.1%</strong>で自然言語ゲート合格！②大事な表から残す連続削りなら<strong>2,186個でも62.7%</strong>（ただし「出ない0の印」込みなら実質約3,617個）！③足し算モデルに部品セットを<strong>2,077個</strong>足しても<strong>71.2%で頭打ち（60%台へ戻らず仮説H3棄却）</strong>！",
        "Phase v8.3 で掲げた3つの検証課題が、全5本の再現ログ（すべて2CPU・600秒以内・原本 <code class=\"font-mono\">ZL3b-n.txt</code> 変更ゼロ・毒入れリーク検査 12,550/12,550語 100.000%一致）によって完全決着した！<strong>【検証1】</strong>4,493個モデルに同じ長さのイタリア語（ダンテ『神曲』31,893語）とラテン語（プリニウス『博物誌』8,994語）を入れると、バグ修正・予算厳密統一（4,491個 / 4,490個）のもとで<strong>ダンテ 97.0±0.3%・プリニウス1対1対決 98.1±0.8%（語数補正後 91.1%）</strong>とあっさり見破られ、「4,493個あればどんな言語でも真似できる」という疑いは完全に否定された。<strong>【検証2】</strong>単語数・部品数を固定したまま効きの弱いマスから順に削る <code class=\"font-mono\">Compact-lambda</code> で 4,493個→2,186個まで連続実験すると、見破り率は <strong>61.1% → 61.0% → 62.5% → 63.1% → 62.7%</strong> とわずか +1.6ポイントしか悪化せず、前回の手動圧縮 <code class=\"font-mono\">True2k3</code>（75.9%）が崩れた原因は「個数不足」ではなく<strong>「6場所別の頻出200語リストを1本に潰した設計ミス」</strong>だったと判明（なお「絶対に出ない0のマス印」も個数に数える厳密ルールでは実質約3,617個分）。<strong>【検証3】</strong>足し算モデル（79.7%）に「相性のズレが大きい2〜3部品セット」を足すと、たった<strong>300個で 74.5%</strong> まで急降下して <code class=\"font-mono\">True2k3</code> を追い抜いたものの、<strong>2,077個（合計4,493個）足しても 71.2±0.7% で頭打ちとなり、60%台（69.9%以下）には戻らない（事前仮説 H3 棄却）</strong>という決定的な反証結果が得られた！"
    )

    left = """            <!-- SECTION 1: BLOCK A & BLOCK B (NL GATE PASS + 2,186-4,493 COMPRESSION FRONTIER) -->
            <section class="space-y-3 border-b border-[var(--border)] pb-5">
              <div class="flex items-center gap-2 flex-wrap">
                <span class="px-2 py-0.5 text-xs font-bold rounded bg-[var(--primary)] text-[var(--primary-foreground)]">検証 ①＆②｜自然言語90%ゲート合格 ＆ 4,493個→2,186個の連続ダイエット実験</span>
                <h2 class="news-serif text-lg sm:text-xl font-black">イタリア語97.0%・ラテン語98.1%は見破るのに、ヴォイニッチだけは 4,493個→2,186個まで削っても 61.1%〜62.7% をキープ！<br class="hidden sm:inline" />前回の 2,186個モデル（75.9%）が崩れた犯人は「場所別200語リスト」を1つに混ぜたことだった！</h2>
              </div>
              <p class="text-xs sm:text-sm leading-relaxed">
                まず最優先の<strong>検証①（ふつうの言語も真似できてしまうのか？）</strong>では、予算をきっちり 4,493個以下（ダンテ 4,491個・プリニウス 4,490個）に揃えてテストした結果、<strong>ダンテ伊語は 97.0±0.3%（ページ1対1対決 99.8%）、プリニウス羅語も1対1対決 98.1±0.8%（語数補正後 91.1%）</strong>で即座に偽物だと見破られた。たとえばラテン語の木の名前 <code class="font-mono">quercus, cupressorum, corticibus</code> は真ん中の語幹が平均 <strong>4.05部品</strong> と長く、上位80個の定番型では <strong>40.0%</strong> しかカバーできないのに対し、ヴォイニッチ（<code class="font-mono">qokedy, daiin, chol</code>）は真ん中が平均 <strong>1.90部品</strong> と極端に短く <strong>79.2%</strong> が定番型に収まるからだ。
              </p>

              <!-- SVG 1: Block A NL Gate + Block B Frontier Sweep -->
              <div class="rounded-xl border border-[var(--border)] bg-[var(--content)] p-3 space-y-2">
                <div class="text-xs font-extrabold text-[var(--foreground)]">図解① 4,493個→2,186個の連続削りフロンティア（3シード平均）と、自然言語対照・数え方2通りの正直な内訳</div>
                <div class="w-full overflow-x-auto">
                  <svg viewBox="0 0 740 264" class="w-full min-w-[600px] h-auto" role="img" aria-label="Block A 自然言語対照と Block B 圧縮フロンティアの比較図">
                    <rect x="0" y="0" width="740" height="264" rx="10" fill="var(--card)" />
                    <line x1="250" y1="22" x2="250" y2="220" stroke="var(--success)" stroke-width="2" stroke-dasharray="5 3" />
                    <text x="250" y="15" text-anchor="middle" fill="var(--success)" font-size="12" font-weight="bold">50%（見分け不能）</text>
                    <line x1="396" y1="22" x2="396" y2="220" stroke="var(--primary)" stroke-width="1.5" stroke-dasharray="3 3" />
                    <text x="396" y="15" text-anchor="middle" fill="var(--primary)" font-size="12" font-weight="bold">65.5%（合格帯上限）</text>
                    <line x1="626" y1="22" x2="626" y2="220" stroke="var(--error)" stroke-width="2" stroke-dasharray="4 3" />
                    <text x="626" y="15" text-anchor="middle" fill="var(--error)" font-size="12" font-weight="bold">90%（自然言語ゲート）</text>

                    <!-- Row 1: Compact-lambda 4,493 -->
                    <text x="12" y="42" fill="var(--primary)" font-size="12" font-weight="bold">① Compact-λ 4,493個 (上限統一)</text>
                    <rect x="250" y="28" width="104" height="19" rx="4" fill="var(--primary)" />
                    <text x="362" y="42" fill="var(--primary)" font-size="12" font-weight="bold">61.1±2.8% (2語並び 55.6%)</text>

                    <!-- Row 2: Compact-lambda 4,000 -->
                    <text x="12" y="69" fill="var(--primary)" font-size="12" font-weight="bold">② Compact-λ 4,000個 (-493個)</text>
                    <rect x="250" y="55" width="103" height="19" rx="4" fill="var(--primary)" />
                    <text x="361" y="69" fill="var(--primary)" font-size="12" font-weight="bold">61.0±1.7% (2語並び 57.4%)</text>

                    <!-- Row 3: Compact-lambda 3,500 -->
                    <text x="12" y="96" fill="var(--primary)" font-size="12" font-weight="bold">③ Compact-λ 3,500個 (-993個)</text>
                    <rect x="250" y="82" width="117" height="19" rx="4" fill="var(--primary)" />
                    <text x="375" y="96" fill="var(--primary)" font-size="12" font-weight="bold">62.5±2.8% (2語並び 59.2%)</text>

                    <!-- Row 4: Compact-lambda 3,000 -->
                    <text x="12" y="123" fill="var(--primary)" font-size="12" font-weight="bold">④ Compact-λ 3,000個 (伊語98.0%!)</text>
                    <rect x="250" y="109" width="123" height="19" rx="4" fill="var(--primary)" />
                    <text x="381" y="123" fill="var(--primary)" font-size="12" font-weight="bold">63.1±1.8% (2語並び 60.7%)</text>

                    <!-- Row 5: Compact-lambda 2,186 -->
                    <text x="12" y="150" fill="var(--success)" font-size="12" font-weight="bold">⑤ Compact-λ 2,186個 (伊語100%!)</text>
                    <rect x="250" y="136" width="119" height="19" rx="4" fill="var(--success)" />
                    <text x="377" y="150" fill="var(--success)" font-size="12" font-weight="bold">62.7±1.9% (※0の印込み約3,617個)</text>

                    <!-- Row 6: Legacy True2k3 2,186 -->
                    <text x="12" y="177" fill="var(--warning)" font-size="12" font-weight="bold">⑥ 旧 True2k3 2,186個 (共通200語)</text>
                    <rect x="250" y="163" width="243" height="19" rx="4" fill="var(--warning)" />
                    <text x="501" y="177" fill="var(--warning)" font-size="12" font-weight="bold">75.9±0.7% (+13.2pt悪化＝設計差!)</text>

                    <!-- Row 7: NL Controls -->
                    <text x="12" y="204" fill="var(--error)" font-size="12" font-weight="bold">⑦ ダンテ伊語 / プリニウス羅語</text>
                    <rect x="250" y="190" width="442" height="19" rx="4" fill="var(--error)" />
                    <text x="258" y="204" fill="var(--primary-foreground)" font-size="12" font-weight="bold">ダンテ 97.0±0.3% (2,186個では100.0%) ／ ラテン語 1対1 98.1% (補正91.1%)</text>

                    <rect x="12" y="225" width="716" height="30" rx="6" fill="var(--content)" stroke="var(--border)" />
                    <text x="22" y="244" fill="var(--foreground)" font-size="12">★ 正直な2通りの帳簿：確率の数字だけ数えれば 2,184〜2,186個、「出ない組み合わせ＝0」の印も1個ずつ数えると実質 約3,617個分！</text>
                  </svg>
                </div>
              </div>

              <p class="text-xs sm:text-sm leading-relaxed">
                続く<strong>検証②（4,493個からどこまで削れるか？）</strong>では、頻出語200個・芯部品75個・定番型80個の枠を固定したまま、データへの効き目が小さい項目から自動カットする <code class="font-mono">Compact-lambda</code> で 4,493 → 4,000 → 3,500 → 3,000 → 2,186個まで削った。すると<strong>総合見破り率は 61.1% から 62.7% までたった +1.6ポイントしか上がらず、2,186個でもダンテ伊語は 100.0% 見破った</strong>のだ！なぜ同じ 2,186個の旧モデル <code class="font-mono">True2k3</code>（75.9%）より <strong>13.2ポイント</strong> も強いのか？中身を比べると、自動カッターは「前の単語→次の単語」の細かい2語並び表を真っ先に捨てた（おかげで2語並び見破り率だけは 55.6%→64.3% へ上昇）代わりに、<strong>①行頭・行末・絵の横など6場所ごとの頻出200語リスト（557個）</strong>と、<strong>②頭文字ごとの定番型リスト（160個）・単語内の部品セット表</strong>を最後まで死守していた。ただし「6場所の200語リストのうち、その場所で1回も出ない0の単語枠」や「絶対繋がらない0の部品枠」のON/OFF印（合計1,433個分）もパラメータとして厳密に課金すると<strong>実質約3,617個分</strong>になるため、「ゼロの禁止枠込みで2,500個以下に収まった」とは主張せず、両方の数字を併記するのが科学的に一番誠実な結論となる。
              </p>

              <!-- Interactive Corner 1: Compression Frontier Explorer -->
              <div class="rounded-xl border-2 border-[var(--primary)]/40 bg-[var(--content)] p-3 space-y-2">
                <div class="flex flex-wrap items-center justify-between gap-2">
                  <span class="text-xs font-extrabold text-[var(--primary)]">★ 体験コーナー①：予算カッターで 4,493個 → 2,186個へ削ると何が残り、何が捨てられる？</span>
                  <div class="flex flex-wrap gap-1.5">
                    <button type="button" data-fk="b4493" class="v83-fbtn px-2.5 py-1 rounded text-xs font-bold bg-[var(--primary)] text-[var(--primary-foreground)] cursor-pointer">4,493個 (61.1%)</button>
                    <button type="button" data-fk="b3500" class="v83-fbtn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">3,500個 (62.5%)</button>
                    <button type="button" data-fk="b3000" class="v83-fbtn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">3,000個 (63.1%)</button>
                    <button type="button" data-fk="b2186" class="v83-fbtn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">2,186個 (62.7%)</button>
                    <button type="button" data-fk="true2k3" class="v83-fbtn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">旧True2k3 (75.9%)</button>
                  </div>
                </div>
                <div id="v83_frontier_box" class="rounded-lg border border-[var(--border)] bg-[var(--card)] p-3 text-xs space-y-2"></div>
              </div>
            </section>

            <!-- SECTION 2: BLOCK C (ADDITIVE MODEL + TOP-N 2/3-WAY INTERACTIONS -> H3 REFUTED AT 71.2%) -->
            <section class="space-y-3">
              <div class="flex items-center gap-2 flex-wrap">
                <span class="px-2 py-0.5 text-xs font-bold rounded bg-[var(--warning)] text-[var(--primary-foreground)]">検証 ③｜「足し算モデル（79.7%）＋上位N個の部品セット」で60%台へ戻れるか？（仮説H3の反証！）</span>
                <h2 class="news-serif text-lg sm:text-xl font-black">上位300個の「部品の相性ルール」を足した瞬間に 79.7% → 74.5% へ急降下して旧True2k3を撃破！<br class="hidden sm:inline" />しかし 2,077個（合計4,493個）足しても 71.2% でストップ——「足し算＋例外パッチ」では60%台に届かない！</h2>
              </div>
              <p class="text-xs sm:text-sm leading-relaxed">
                そして一番ワクワクする<strong>検証③</strong>だ。第21号で作った「頭・芯・語尾の点数を別々に足すだけのモデル（<code class="font-mono">AddLogLin-1WayMasked</code>、書き手2で 2,416個）」は見破り率が <strong>79.7±0.4%</strong>（計算回数を300回まで徹底しても Seed-0 <strong>78.9%</strong>）で止まっていた。ここに<strong>「足し算の予想から大きくズレている2部品・3部品のセットルール」を1個ずつ（1個＝1パラメータ）追加</strong>していったら、何個で60%台（69.9%以下）へ戻れるのか？ 100個・300個・500個・1,000個・2,077個（2,416 + 2,077 = <strong>4,493個</strong>で <code class="font-mono">Compact-4k5</code> と同数！）まで走査し、さらに「ただ出現回数が多い順（<code class="font-mono">Freq-N</code>）」と「ランダム（<code class="font-mono">Random-N</code>）」の2つの対照実験と真っ向勝負させた！
              </p>

              <!-- SVG 2: Block C Top-N Curve vs Freq-N & Random-N Controls -->
              <div class="rounded-xl border border-[var(--border)] bg-[var(--content)] p-3 space-y-2">
                <div class="text-xs font-extrabold text-[var(--foreground)]">図解② 足し算モデル＋上位N個の相性ルール曲線：300個で急降下するが、2,077個でも 71.2% の壁に阻まれ仮説H3は棄却！</div>
                <div class="w-full overflow-x-auto">
                  <svg viewBox="0 0 740 246" class="w-full min-w-[600px] h-auto" role="img" aria-label="足し算モデルに上位N個の相互作用を追加したときの見破り率推移グラフ">
                    <rect x="0" y="0" width="740" height="246" rx="10" fill="var(--card)" />
                    <!-- Y-axis grid lines: 80% -> y=42, 75% -> y=97, 70% -> y=152, 61.1% -> y=205 -->
                    <line x1="74" y1="42" x2="710" y2="42" stroke="var(--border)" stroke-width="1" />
                    <text x="66" y="46" text-anchor="end" fill="var(--muted-foreground)" font-size="12">80%</text>
                    <line x1="74" y1="97" x2="710" y2="97" stroke="var(--warning)" stroke-width="1.3" stroke-dasharray="4 3" />
                    <text x="66" y="101" text-anchor="end" fill="var(--warning)" font-size="12" font-weight="bold">75.9%</text>
                    <line x1="74" y1="153" x2="710" y2="153" stroke="var(--error)" stroke-width="1.8" stroke-dasharray="5 3" />
                    <text x="66" y="157" text-anchor="end" fill="var(--error)" font-size="12" font-weight="bold">69.9%</text>
                    <line x1="74" y1="205" x2="710" y2="205" stroke="var(--success)" stroke-width="1.8" stroke-dasharray="5 3" />
                    <text x="66" y="209" text-anchor="end" fill="var(--success)" font-size="12" font-weight="bold">61.1%</text>

                    <text x="706" y="92" text-anchor="end" fill="var(--warning)" font-size="12">旧 True2k3 ライン (75.9%)</text>
                    <text x="706" y="148" text-anchor="end" fill="var(--error)" font-size="12" font-weight="bold">「60%台」目標ゲート (69.9%)</text>
                    <text x="706" y="200" text-anchor="end" fill="var(--success)" font-size="12" font-weight="bold">行まるごと表 Compact-λ (61.1%)</text>

                    <!-- X positions: N=0:100, N=100:205, N=300:315, N=500:425, N=1000:545, N=2077:675 -->
                    <!-- Random-N control dashed line (N=0 79.9->43, N=500 79.2->51, N=2077 76.0->86) -->
                    <polyline points="100,43 425,51 675,86" fill="none" stroke="var(--muted-foreground)" stroke-width="2" stroke-dasharray="4 4" />
                    <circle cx="425" cy="51" r="4.5" fill="var(--muted-foreground)" />
                    <text x="425" y="37" text-anchor="middle" fill="var(--muted-foreground)" font-size="12">Random-500: 79.2%</text>
                    <circle cx="675" cy="86" r="4.5" fill="var(--muted-foreground)" />
                    <text x="615" y="77" text-anchor="end" fill="var(--muted-foreground)" font-size="12">Random-2077: 76.0%</text>

                    <!-- Freq-N markers (N=500 78.4->60, N=2077 71.6->134) -->
                    <circle cx="425" cy="60" r="4.5" fill="var(--warning)" />
                    <text x="492" y="66" fill="var(--warning)" font-size="12" font-weight="bold">Freq-500: 78.4%</text>

                    <!-- Top-N Seed-0 & 3-Seed trajectory:
                         N=0: 79.7% (y=45), N=100: 77.9% (y=65), N=300: 74.5% 3s / 72.5% s0 (y=102),
                         N=500: 74.0% 3s / 73.5% s0 (y=108), N=1000: 72.5% s0 (y=124), N=2077: 71.2% 3s (y=139) -->
                    <polyline points="100,45 205,65 315,102 425,108 545,124 675,139" fill="none" stroke="var(--primary)" stroke-width="3.2" />
                    <circle cx="100" cy="45" r="5.5" fill="var(--primary)" />
                    <text x="108" y="58" fill="var(--primary)" font-size="12" font-weight="bold">N=0: 79.7%</text>
                    <circle cx="205" cy="65" r="5" fill="var(--primary)" />
                    <text x="205" y="83" text-anchor="middle" fill="var(--foreground)" font-size="12">100個: 77.9%</text>
                    <circle cx="315" cy="102" r="6" fill="var(--primary)" />
                    <text x="315" y="122" text-anchor="middle" fill="var(--primary)" font-size="12" font-weight="bold">★300個: 74.5% (s0 72.5%)</text>
                    <circle cx="425" cy="108" r="6" fill="var(--primary)" />
                    <text x="425" y="128" text-anchor="middle" fill="var(--primary)" font-size="12" font-weight="bold">500個: 74.0% (-5pt圧勝)</text>
                    <circle cx="545" cy="124" r="5" fill="var(--primary)" />
                    <text x="545" y="114" text-anchor="middle" fill="var(--foreground)" font-size="12">1000個: 72.5%</text>
                    <circle cx="675" cy="139" r="6.5" fill="var(--error)" />
                    <text x="668" y="131" text-anchor="end" fill="var(--error)" font-size="12" font-weight="bold">2077個(4,493個): 71.2% (壁!)</text>

                    <!-- X-axis labels -->
                    <text x="100" y="234" text-anchor="middle" fill="var(--foreground)" font-size="12" font-family="monospace">+0 (2,416)</text>
                    <text x="205" y="234" text-anchor="middle" fill="var(--foreground)" font-size="12" font-family="monospace">+100</text>
                    <text x="315" y="234" text-anchor="middle" fill="var(--foreground)" font-size="12" font-family="monospace">+300</text>
                    <text x="425" y="234" text-anchor="middle" fill="var(--foreground)" font-size="12" font-family="monospace">+500</text>
                    <text x="545" y="234" text-anchor="middle" fill="var(--foreground)" font-size="12" font-family="monospace">+1,000</text>
                    <text x="675" y="234" text-anchor="middle" fill="var(--foreground)" font-size="12" font-family="monospace">+2,077 (4,493)</text>
                  </svg>
                </div>
              </div>

              <!-- SVG 3: Concrete Top Voynich Word-Part Rules & Why Row-Complete Tables Win -->
              <div class="rounded-xl border border-[var(--border)] bg-[var(--content)] p-3 space-y-2">
                <div class="text-xs font-extrabold text-[var(--foreground)]">図解③ 自動発掘されたヴォイニッチの「強烈な部品の相性トップ例」と、それでも 71.2% と 61.1% の間に10%の壁が残った理由</div>
                <div class="w-full overflow-x-auto">
                  <svg viewBox="0 0 740 218" class="w-full min-w-[600px] h-auto" role="img" aria-label="発掘された2部品・3部品ルール実例と構造差の図解">
                    <rect x="0" y="0" width="740" height="218" rx="10" fill="var(--card)" />

                    <!-- Left Box: Concrete discovered 2/3-way rules -->
                    <rect x="12" y="12" width="360" height="194" rx="8" fill="var(--content)" stroke="var(--primary)" stroke-width="1.6" />
                    <text x="24" y="33" fill="var(--primary)" font-size="13" font-weight="bold">発掘された「足し算を裏切る」部品ルール実例</text>
                    <text x="24" y="56" fill="var(--error)" font-size="12" font-family="monospace" font-weight="bold">✕ 芯 e → l   : 0.02倍(2回! o→l は804回なのに禁止)</text>
                    <text x="24" y="77" fill="var(--error)" font-size="12" font-family="monospace" font-weight="bold">✕ 芯 ch → ch : 0.09倍(15回) ／ o → o : 0.07倍(9回)</text>
                    <text x="24" y="98" fill="var(--error)" font-size="12" font-family="monospace" font-weight="bold">✕ 芯末 d + -y: 0.15倍(41回・裸の -y は嫌う)</text>
                    <text x="24" y="119" fill="var(--success)" font-size="12" font-family="monospace" font-weight="bold">◎ 芯末 d+-aiin: 2.38倍(378回 → daiin, chedaiin!)</text>
                    <text x="24" y="140" fill="var(--success)" font-size="12" font-family="monospace" font-weight="bold">◎ 芯 ee→o 4.43倍(216回) ／ ai→i 5.08倍(158回)</text>
                    <text x="24" y="161" fill="var(--primary)" font-size="12" font-family="monospace" font-weight="bold">★3連 q+o → k : 5.50倍(46回) ／ e+d → y : 7.19倍</text>
                    <text x="24" y="182" fill="var(--primary)" font-size="12" font-family="monospace" font-weight="bold">★3連 行頭・頭なし→t: 2.40倍(224回) vs ch: 0.28倍</text>
                    <text x="24" y="199" fill="var(--muted-foreground)" font-size="12">⇒ 上位300〜500個だけで回数順・ランダムに5pt圧勝！</text>

                    <!-- Right Box: Why 71.2% vs 61.1% -->
                    <rect x="384" y="12" width="344" height="194" rx="8" fill="var(--content)" stroke="var(--warning)" stroke-width="1.6" />
                    <text x="396" y="33" fill="var(--warning)" font-size="13" font-weight="bold">なぜ 2,077個足しても 71.2% で止まったのか？</text>
                    <rect x="396" y="44" width="320" height="70" rx="6" fill="var(--card)" stroke="var(--border)" />
                    <text x="406" y="63" fill="var(--error)" font-size="12" font-weight="bold">足し算＋個別パッチ方式（71.2%・3文字並び71.6%）</text>
                    <text x="406" y="81" fill="var(--foreground)" font-size="12">土台が「似た部品8グループの平均点」なので余計な組に</text>
                    <text x="406" y="98" fill="var(--foreground)" font-size="12">確率が漏れ、0回禁止マスや6場所辞書を足しても73〜75%止まり</text>

                    <rect x="396" y="122" width="320" height="74" rx="6" fill="var(--card)" stroke="var(--success)" />
                    <text x="406" y="141" fill="var(--success)" font-size="12" font-weight="bold">行まるごと条件表 Compact-λ（61.1〜62.7%・3文字64.1%）</text>
                    <text x="406" y="159" fill="var(--foreground)" font-size="12">残した組（例: qo+k の次）は「その行の出る語尾だけ」で</text>
                    <text x="406" y="176" fill="var(--foreground)" font-size="12">100%きっちり分け合い、出ない語尾は完全ゼロに締め出す！</text>
                  </svg>
                </div>
              </div>

              <p class="text-xs sm:text-sm leading-relaxed">
                実験結果は驚くほどハッキリ出た。まず<strong>上位300個（<code class="font-mono">Top-300</code>）</strong>を足した瞬間、見破り率は <strong>79.7% → 74.5±1.8%（Seed-0 では 72.5%）</strong>へ一気に 5.2ポイント急降下し、同じ共通200語リストを使う <code class="font-mono">True2k3</code>（75.9%）を追い抜いた！しかも 500個時点で比べると、相性のズレ順 <code class="font-mono">Top-500</code>（73.5%）は、ただ回数が多い順の <code class="font-mono">Freq-500</code>（78.4%）に <strong>4.9ポイント差</strong>、ランダムの <code class="font-mono">Random-500</code>（79.2%）に <strong>5.6ポイント差</strong>で圧勝しており、ヴォイニッチの単語の中に<strong>約300〜500個の強烈な2部品・3部品セット規則</strong>が実在することは間違いない（ダンテ伊語に <code class="font-mono">Top-2077</code> を使っても <strong>99.3%</strong> で見破られ合格）。<br />
                ところが、そこから 1,000個・<strong>2,077個（合計4,493個）</strong>まで増やしても <strong>71.2±0.7%</strong> でピタリと頭打ちになり、<strong>事前登録した「60%台（69.9%以下）へ戻る」という仮説 H3 は明確に棄却（反証）</strong>された！さらに追加診断で「0回の禁止3連コンボ 322個（D1）」や「<code class="font-mono">Compact-4k5</code> の6場所辞書＋単語間2語並び表（D2）」を丸ごと移植しても <strong>73.3%〜75.5%</strong> にとどまった。つまりヴォイニッチの単語づくりは「ざっくりした足し算ルール＋数百個の例外パッチ」ではなく、<strong><code class="font-mono">Compact-lambda</code> のように「残した条件の行はまるごと正確な比率＆出ない語尾は完全ゼロ」というきっちり閉じた条件表そのもの</strong>で動いていることが突き止められたのだ！
              </p>

              <!-- Interactive Corner 2: Block C Explorer -->
              <div class="rounded-xl border-2 border-[var(--warning)]/50 bg-[var(--content)] p-3 space-y-2">
                <div class="flex flex-wrap items-center justify-between gap-2">
                  <span class="text-xs font-extrabold text-[var(--warning)]">★ 体験コーナー②：足し算＋上位N個スキャンと「残り10%の壁」の犯人捜しをクリックで比較！</span>
                  <div class="flex flex-wrap gap-1.5">
                    <button type="button" data-ck="n300" class="v83-cbtn px-2.5 py-1 rounded text-xs font-bold bg-[var(--warning)] text-[var(--primary-foreground)] cursor-pointer">① Top-300の急降下 (74.5%)</button>
                    <button type="button" data-ck="ctrl500" class="v83-cbtn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">② 回数順・ランダム対照に圧勝</button>
                    <button type="button" data-ck="wall2077" class="v83-cbtn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">③ 2,077個でも71.2%の壁 (H3棄却)</button>
                    <button type="button" data-ck="gap10" class="v83-cbtn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">④ 残り10%の正体 (D1/D2診断)</button>
                  </div>
                </div>
                <div id="v83_inter_box" class="rounded-lg border border-[var(--border)] bg-[var(--card)] p-3 text-xs space-y-2"></div>
              </div>
            </section>"""

    photos = [
        (
            "f1r",
            "実物 f1r（薬草A・書き手1）：行頭と行中でまったく違う部品の相性（3連ルール行頭 t 2.40倍 vs ch 0.28倍）が働く",
            "写真① f1r 冒頭頁：",
            "行頭・段落末などの場所別200語リスト（6部屋）を残した <code class=\"font-mono\">Compact-lambda</code> は 2,186個でも 62.7% を維持した。",
        ),
        (
            "f2r",
            "実物 f2r（中央植物イラスト）：同じ型にイタリア語・ラテン語を流し込んでも 97〜100% 見破られる",
            "写真② f2r 植物頁：",
            "予算 4,491個に統一してもダンテ伊語は 97.0%、予算 2,186個なら 100.0% 見破られ、モデルの過剰柔軟性は完全否定された。",
        ),
        (
            "zoom",
            "実物拡大（f78r）：qokedy / daiin / chedaiin など「d の後は -y 0.15倍・-aiin 2.38倍」の部品セットが密集",
            "写真③ 文字拡大：",
            "上位300個の部品セット追加で 79.7%→74.5% へ急降下するが、61%台には「行まるごとの条件表」が不可欠と判明。",
        ),
    ]

    gemini = [
        "「アンタが立てた3つの検証プラン、順番どおり全部やり切ったらめちゃくちゃスッキリ答えが出たよ！一番心配だった『4,493個もあったらダンテやラテン語も真似できちゃうんじゃないの？』は、貼りっぱなしラベルのバグを直して4,491個以下に揃えたら ダンテ 97.0%・プリニウス1対1対決 98.1%（語数補正 91.1%）で一発合格！ヴォイニッチの 61%台は『なんでも真似できる魔法の箱』なんかじゃなかったの！」",
        "「さらにビックリなのが2つ目と3つ目の対比！『大事な表から残すカッター（Compact-lambda）』で削ると 4,493個→2,186個まで減らしても 61.1%→62.7% でほとんど崩れない（ただし『ここには出ないよ』っていう0の印1,433個も正直に足すと実質3,617個分ね！）。なのに逆に『足し算モデル（79.7%）』へ部品の相性パッチを 2,077個（合計4,493個）貼っても、300個で 74.5% まで落ちて旧 True2k3（75.9%）を倒したあと、71.2% でピタッと止まって60%台には戻れなかったの！」",
        "「要するにヴォイニッチの単語って、『だいたいの部品の点数＋ちょっとの例外ルール』じゃなくて、d の後ろは -y を避けて -aiin にする（daiin）とか、qo+k の行は出る語尾だけで100%分け合って他は完全ゼロにする、っていう『行まるごとのカッチリした組み合わせ表』でできてるってこと！自分の仮説（H3）もちゃんとデータで反証できて、超クリーンな前進だよ！」",
    ]

    audit = [
        ("原本保護・再現性：", "<code class=\"font-mono\">ZL3b-n.txt</code> SHA-256 完全一致（変更ゼロ）。Python 3.12.16 / <code class=\"font-mono\">SEED=42</code> / 2CPU 各スクリプト 315〜557秒（600秒制限内）で完走。"),
        ("毒入れ無リーク証明：", "Block A（366/366語）および Block C <code class=\"font-mono\">Top-500</code>（12,550/12,550語）でテスト頁書き換え後も 100.000% 完全一致。"),
        ("2通りの個数開示：", "確率パラメータ数（<code class=\"font-mono\">Compact-lambda @ 2,186</code> = S2: 2,184 / S1: 2,186）と、構造ゼロの禁止枠印込みの数（S2: 約3,617）の両方を明記。"),
        ("事前仮説の厳格判定：", "Block A 自然言語ゲート <strong>PASS</strong> ／ Block B <code class=\"font-mono\">H2-family</code> <strong>棄却</strong>（設計差 13.2pt） ／ Block C <code class=\"font-mono\">H3</code> <strong>棄却</strong>（2,077個で 71.2% &gt; 69.9%）。"),
    ]

    details = """        <div>全数値は <code>logs/run_v8_3a_nl_controls.log</code>・<code>logs/run_v8_3a_carbon_audit.log</code>・<code>logs/run_v8_3b_frontier.log</code>・<code>logs/run_v8_3c_interactions.log</code>・<code>logs/run_v8_3c2_interactions_3seed.log</code> および <code>voynich_v8_3_controls_and_frontier_report.md</code> と1対1完全一致。</div>
        <div class="overflow-x-auto mt-2">
          <table class="w-full text-left border-collapse font-mono">
            <thead>
              <tr class="border-b border-[var(--border)] text-[var(--foreground)]">
                <th class="py-1.5 pr-2">ブロック・実験条件</th>
                <th class="py-1.5 pr-2 text-right">パラメータ数 (S2/S1/maxF)</th>
                <th class="py-1.5 pr-2 text-right">単語 / 2語 / 3文字</th>
                <th class="py-1.5 pr-2 text-right">総合見破り率 (AUC)</th>
                <th class="py-1.5 text-right">見開きZ / 事前基準判定</th>
              </tr>
            </thead>
            <tbody class="divide-y divide-[var(--border)]/50">
              <tr>
                <td class="py-1 pr-2">[A] Clean ダンテ伊語 (204頁, Compact-4k5厳密上限)</td>
                <td class="py-1 pr-2 text-right">1部屋 4,491</td>
                <td class="py-1 pr-2 text-right">94.0 / 98.3 / 85.0%</td>
                <td class="py-1 pr-2 text-right font-bold text-[var(--error)]">97.0±0.3% (0.999)</td>
                <td class="py-1 text-right">1対1 99.8% → PASS (&ge;90%)</td>
              </tr>
              <tr>
                <td class="py-1 pr-2">[A] Clean プリニウス羅語 (107頁, 羅語分解・上限)</td>
                <td class="py-1 pr-2 text-right">1部屋 4,490</td>
                <td class="py-1 pr-2 text-right">83.2 / — / 79.4%(s0)</td>
                <td class="py-1 pr-2 text-right font-bold text-[var(--error)]">1対1 98.1±0.8% / K=5 91.1%</td>
                <td class="py-1 text-right">AUC 0.988/0.996 → PASS (+22.0pt)</td>
              </tr>
              <tr>
                <td class="py-1 pr-2">[B] Compact-lambda @ &le;4,493 (全部屋上限厳守)</td>
                <td class="py-1 pr-2 text-right">4493 / 4493 / 4493</td>
                <td class="py-1 pr-2 text-right">53.8 / 55.6 / 65.2%</td>
                <td class="py-1 pr-2 text-right font-bold text-[var(--primary)]">61.1±2.8% (0.726)</td>
                <td class="py-1 text-right">-2.51±1.32 (2/3) / 9,008で100%一致</td>
              </tr>
              <tr>
                <td class="py-1 pr-2">[B] Compact-lambda @ &le;4,000</td>
                <td class="py-1 pr-2 text-right">4000 / 4000 / 4000</td>
                <td class="py-1 pr-2 text-right">54.1 / 57.4 / 64.5%</td>
                <td class="py-1 pr-2 text-right font-bold text-[var(--primary)]">61.0±1.7% (0.722)</td>
                <td class="py-1 text-right">-2.47±1.31 (2/3)</td>
              </tr>
              <tr>
                <td class="py-1 pr-2">[B] Compact-lambda @ &le;3,500</td>
                <td class="py-1 pr-2 text-right">3500 / 3500 / 3500</td>
                <td class="py-1 pr-2 text-right">53.3 / 59.2 / 66.3%</td>
                <td class="py-1 pr-2 text-right font-bold text-[var(--primary)]">62.5±2.8% (0.737)</td>
                <td class="py-1 text-right">-3.26±0.74 (3/3)</td>
              </tr>
              <tr>
                <td class="py-1 pr-2">[B] Compact-lambda @ &le;3,000 (ダンテ 98.0%)</td>
                <td class="py-1 pr-2 text-right">2999 / 3000 / 3000</td>
                <td class="py-1 pr-2 text-right">53.8 / 60.7 / 66.7%</td>
                <td class="py-1 pr-2 text-right font-bold text-[var(--primary)]">63.1±1.8% (0.741)</td>
                <td class="py-1 text-right">-2.59±0.74 (3/3)</td>
              </tr>
              <tr>
                <td class="py-1 pr-2">[B] Compact-lambda @ &le;2,186 (ダンテ 100.0%)</td>
                <td class="py-1 pr-2 text-right">2184 / 2186 / 2186 (0印込~3617)</td>
                <td class="py-1 pr-2 text-right">56.5 / 64.3 / 64.1%</td>
                <td class="py-1 pr-2 text-right font-bold text-[var(--success)]">62.7±1.9% (0.738)</td>
                <td class="py-1 text-right">-3.32±0.63 (3/3) / 旧True2k3比 -13.2pt</td>
              </tr>
              <tr>
                <td class="py-1 pr-2">[C] AddLogLin + Top-0 (3シード / C3厳密収束s0)</td>
                <td class="py-1 pr-2 text-right">2416 / 2557 / 2917</td>
                <td class="py-1 pr-2 text-right">65.5 / 64.3 / 80.1%</td>
                <td class="py-1 pr-2 text-right font-bold">79.7±0.4% (C3: 78.9%)</td>
                <td class="py-1 text-right">-3.22±0.63 (3/3) / N=0完全一致</td>
              </tr>
              <tr>
                <td class="py-1 pr-2">[C] AddLogLin + Top-300 (3シード確認)</td>
                <td class="py-1 pr-2 text-right">2716 / 2857 / 3217</td>
                <td class="py-1 pr-2 text-right">62.0 / 63.4 / 74.3%</td>
                <td class="py-1 pr-2 text-right font-bold text-[var(--primary)]">74.5±1.8% (s0: 72.5%)</td>
                <td class="py-1 text-right">-3.00±1.51 (3/3) / 旧True2k3 75.9%超え</td>
              </tr>
              <tr>
                <td class="py-1 pr-2">[C] AddLogLin + Top-500 vs Freq-500 / Random-500</td>
                <td class="py-1 pr-2 text-right">2916 / 3057 / 3417</td>
                <td class="py-1 pr-2 text-right">61.8 / 64.3 / 72.9%</td>
                <td class="py-1 pr-2 text-right font-bold text-[var(--primary)]">74.0±2.8% (s0: 73.5%)</td>
                <td class="py-1 text-right">Freq 78.4%(-4.9pt) / Rand 79.2%(-5.6pt)</td>
              </tr>
              <tr>
                <td class="py-1 pr-2">[C] AddLogLin + Top-2077 (S2同数・ダンテ 99.3%)</td>
                <td class="py-1 pr-2 text-right">4493 / 4634 / 4994</td>
                <td class="py-1 pr-2 text-right">60.4 / 62.5 / 71.6%</td>
                <td class="py-1 pr-2 text-right font-bold text-[var(--warning)]">71.2±0.7% (0.807)</td>
                <td class="py-1 text-right">-2.10±1.03 (2/3) / &gt;69.9% → H3棄却</td>
              </tr>
              <tr>
                <td class="py-1 pr-2">[C診断] D1(0回禁止322個込 Top-2077) / D2(C4k5補助+Top-500)</td>
                <td class="py-1 pr-2 text-right">4493 / 3451(S2)</td>
                <td class="py-1 pr-2 text-right">c3: 71.6% / 74.3%</td>
                <td class="py-1 pr-2 text-right">73.3%(0.793) / 75.5%(0.844)</td>
                <td class="py-1 text-right">残り10%は「行まるごと条件表」の差</td>
              </tr>
              <tr>
                <td class="py-1 pr-2">[C実例] ズレ上位部品セット (e→l / d+-y / ee→o / d+-aiin / 3連)</td>
                <td class="py-1 pr-2 text-right">候補 S2:7178 / S1:8620</td>
                <td class="py-1 pr-2 text-right">ズレ値 359.1 / 322.3 / 311.3</td>
                <td class="py-1 pr-2 text-right">0.02x / 0.15x / 4.43x / 2.38x</td>
                <td class="py-1 text-right">3連 q+o→k 5.50x / e+d→y 7.19x</td>
              </tr>
            </tbody>
          </table>
        </div>"""

    body = wrap_broadsheet(
        header,
        left,
        sidebar_photos(photos),
        gemini,
        audit,
        "Phase v8.3 全ブロック精密計測データ控え（ログ5本・学術レポートと1対1完全一致）を開く",
        details,
    )

    script = """    (function () {
      const V83_FRONTIER = {
        b4493: {
          title: 'Compact-lambda @ ≤4,493個（全部屋4,493個以下を厳守）：総合 61.1±2.8%（ダンテ 97.0±0.3%）',
          summary: '書き手1（元5,204個）や書き手4の全体フォールバック（元9,008個）も含め、すべての部屋をきっちり4,493個以下に揃えた基準点。単語 53.8%・2語並び 55.6%・3文字並び 65.2% と全指標が低く抑えられ、ダンテ伊語は 97.0%・プリニウス羅語も1対1対決 98.1% で完全に見破ります。',
          stats: [
            ['S2 / S1 / 全Fold上限', '4,493 / 4,493 / 4,493個'],
            ['3シード総合見破り率', '61.1 ± 2.8% (AUC 0.726)'],
            ['単語 / 2語並び / 3文字', '53.8% / 55.6% / 65.2%'],
            ['自然言語対照（同予算）', 'ダンテ 97.0% / 羅語1対1 98.1%']
          ]
        },
        b3500: {
          title: 'Compact-lambda @ ≤3,500個（約1,000個カット）：総合 62.5±2.8%（見開き連動 3/3シード有意）',
          summary: '効きの弱い「単語間の細かい2語並び（fast_bi_w）」や周辺比率から約1,000個を自動カット。2語並び見破り率が 55.6% → 59.2% に少し上がる以外、単語（53.3%）も3文字並び（66.3%）もほぼ無傷のままキープします。',
          stats: [
            ['S2 / S1 / 全Fold上限', '3,500 / 3,500 / 3,500個'],
            ['3シード総合見破り率', '62.5 ± 2.8% (AUC 0.737)'],
            ['単語 / 2語並び / 3文字', '53.3% / 59.2% / 66.3%'],
            ['見開き表裏連動 BifZ', '-3.26 ± 0.74（3/3シード有意）']
          ]
        },
        b3000: {
          title: 'Compact-lambda @ ≤3,000個（約1,500個カット）：総合 63.1±1.8%（ダンテ対照 98.0%！）',
          summary: '3,000個まで絞っても総合見破り率は 63.1±1.8% と合格帯（65.5%以下）のど真ん中。同じ3,000個カッターにダンテ『神曲』を通すと見破り率は 98.0%（ページ1対1対決 100.0%）へさらに跳ね上がります。',
          stats: [
            ['S2 / S1 / 全Fold上限', '2,999 / 3,000 / 3,000個'],
            ['3シード総合見破り率', '63.1 ± 1.8% (AUC 0.741)'],
            ['単語 / 2語並び / 3文字', '53.8% / 60.7% / 66.7%'],
            ['Clean ダンテ伊語対照', '98.0%（1対1対決 100.0%）']
          ]
        },
        b2186: {
          title: 'Compact-lambda @ ≤2,186個（半分以下へ圧縮）：総合 62.7±1.9%（※0の禁止印込みなら約3,617個）',
          summary: '単語間2語並び表（fast_bi_w）をゼロまで削る一方、6場所別の頻出200語リスト（557個）と頭文字別の定番型表（160個）・主要な単語内組み合わせ表を死守したことで、総合 62.7%・ダンテ 100.0% を達成！ただし「出ない0の枠」の印（+1,433個）も数える厳密基準では約3,617個分にあたります。',
          stats: [
            ['確率パラメータ / 0印込み', '2,184〜2,186個 / 約3,617個(S2)'],
            ['3シード総合見破り率', '62.7 ± 1.9% (AUC 0.738)'],
            ['単語 / 2語並び / 3文字', '56.5% / 64.3% / 64.1%'],
            ['Clean ダンテ伊語対照', '100.0%（完全識別 AUC 1.000）']
          ]
        },
        true2k3: {
          title: '比較：旧 C12v4r-True2k3（人手で6場所200語リストを1本に統合）：総合 75.9±0.7%（+13.2pt悪化）',
          summary: '同じ 2,186個（確率パラメータ基準）でも、人手で「6場所ごとの200語リスト」を1本の共通リストに潰し、頭文字×定番型表や3連部品表を丸ごと外した旧モデルでは、単語見破り率が 56.5% → 68.2%、3文字並びが 64.1% → 74.4% へ急悪化していました。',
          stats: [
            ['S2 / S1 パラメータ数', '2,186 / 2,427個（0印込 ~2,982）'],
            ['3シード総合見破り率', '75.9 ± 0.7% (AUC 0.855)'],
            ['Compact-λ 2,186との差', '+13.2pt悪化（H2-family棄却）'],
            ['原因となった設計差', '6場所別辞書と頭文字×型表の削除']
          ]
        }
      };

      const V83_INTER = {
        n300: {
          title: '① たった300個の「部品セット相性」で 79.7% → 74.5%（Seed-0 72.5%）へ急降下！',
          body: '足し算モデル（79.7%）が特に苦手としていた「e→l 禁止（0.02倍）」「d + -y 抑制（0.15倍）＆ d + -aiin 倍増（2.38倍＝daiin）」「ee→o（4.43倍）」「q+o→k（5.50倍）」など上位300個を1個1パラメータで足すだけで、3文字並び見破り率は 80.1% → 74.3% へ急改善し、同じ共通辞書を使う旧 True2k3（75.9%）を追い抜きました。',
          rows: [
            ['Top-0（足し算ベース・3シード）', 'S2: 2,416個', '総合 79.7±0.4% (3文字 80.1%)'],
            ['Top-0（C3 300回厳密収束・Seed-0）', 'S2: 3,031個', '総合 78.9% (計算不足ではない!)'],
            ['Top-300（相性ズレ上位・3シード）', 'S2: 2,716個', '総合 74.5±1.8% (Seed-0: 72.5%)']
          ]
        },
        ctrl500: {
          title: '② N=500 対照実験：ただの回数順（Freq-500）やランダム（Random-500）に約5ポイント差で圧勝！',
          body: '「パラメータを500個増やしたから下がっただけじゃないの？」を確かめるため、同じ500個を「出現回数が多い順（Freq-500）」と「ランダム（Random-500）」で選んで比較。結果、相性のズレ順（Top-500: 73.5%）だけが5ポイント前後も低く、ヴォイニッチ特有の2〜3部品セット規則がピンポイントで効いていることが実証されました。',
          rows: [
            ['Top-500（足し算からのズレ順）', 'S2: 2,916個', 'Seed-0 73.5% (3シード 74.0±2.8%)'],
            ['Freq-500（ただ出現回数が多い順）', 'S2: 2,916個', 'Seed-0 78.4%（+4.9pt 悪化！）'],
            ['Random-500（ランダムに500個選択）', 'S2: 2,916個', 'Seed-0 79.2%（+5.6pt 悪化！）']
          ]
        },
        wall2077: {
          title: '③ 2,077個（合計4,493個）足しても 71.2±0.7% で頭打ち——事前仮説 H3 は明確に棄却！',
          body: 'Compact-4k5（4,493個）とピタリ同じ個数になるよう 2,077個（2部品セット710個＋3部品セット1,367個）まで追加しても、3シード平均は 71.2±0.7%（71.3% / 70.3% / 72.1%）で止まり、目標の69.9%以下（60%台）には届きませんでした。なおダンテ伊語に Top-2077 を使うと 99.3%（1対1 100.0%）で見破られます。',
          rows: [
            ['Top-1000（Seed-0）', 'S2: 3,416個', '総合 72.5% (AUC 0.808)'],
            ['Top-2077（3シード確認・S2同数）', 'S2: 4,493個', '総合 71.2±0.7% → 仮説H3 棄却'],
            ['Clean ダンテ伊語 vs Top-2077', '上限 4,490個', '総合 99.3% (1対1 100.0% 合格)']
          ]
        },
        gap10: {
          title: '④ なぜ 71.2% と 61.1% の間に10%の差が残る？——犯人は「補助テーブル」ではなく「行まるごとの条件表」！',
          body: '追加診断で、①まだ入れていなかった「0回の禁止3連コンボ322個（D1）」を解禁しても 73.3%（AUCは 0.818→0.793 へ改善）、②Compact-4k5 の「6場所別辞書＋単語間2語並び表（D2）」を丸ごと移植しても 75.5% でした。似た部品8グループの平均点から出発して1マスずつパッチを貼る方式では余計な組み合わせへの確率漏れが残るため、61%台には Compact-λ の「行まるごと比率＆未出現は完全ゼロ」の条件表が不可欠だと確定しました。',
          rows: [
            ['D1: 0回の禁止3連コンボ解禁 (Top-2077)', 'S2: 4,493個', 'Seed-0 73.3% (AUC 0.793 / c3 71.6%)'],
            ['D2: Compact-4k5補助全部＋足し算+Top500', 'S2: 3,451個', 'Seed-0 75.5% (AUC 0.844 / c3 74.3%)'],
            ['Compact-lambda（行まるごと条件表）', '2,186〜4,493個', '3シード 61.0〜62.7% (c3 64.1〜65.2%)']
          ]
        }
      };

      function renderV83Frontier(k) {
        const d = V83_FRONTIER[k];
        document.querySelectorAll('.v83-fbtn').forEach(b => {
          const active = b.getAttribute('data-fk') === k;
          b.className = 'v83-fbtn px-2.5 py-1 rounded text-xs font-bold cursor-pointer ' + (active ? 'bg-[var(--primary)] text-[var(--primary-foreground)]' : 'border border-[var(--border)] bg-[var(--card)]');
        });
        const box = document.getElementById('v83_frontier_box');
        if (!box) return;
        box.innerHTML =
          '<div class="font-bold text-[var(--foreground)]">' + d.title + '</div>' +
          '<p class="leading-relaxed text-[var(--muted-foreground)]">' + d.summary + '</p>' +
          '<div class="grid grid-cols-1 sm:grid-cols-2 gap-2 pt-1">' +
          d.stats.map(([lb, val]) => '<div class="rounded border border-[var(--border)] bg-[var(--content)] p-2"><div class="text-[var(--muted-foreground)]">' + lb + '</div><div class="font-mono font-bold text-[var(--foreground)]">' + val + '</div></div>').join('') +
          '</div>';
      }

      function renderV83Inter(k) {
        const d = V83_INTER[k];
        document.querySelectorAll('.v83-cbtn').forEach(b => {
          const active = b.getAttribute('data-ck') === k;
          b.className = 'v83-cbtn px-2.5 py-1 rounded text-xs font-bold cursor-pointer ' + (active ? 'bg-[var(--warning)] text-[var(--primary-foreground)]' : 'border border-[var(--border)] bg-[var(--card)]');
        });
        const box = document.getElementById('v83_inter_box');
        if (!box) return;
        box.innerHTML =
          '<div class="font-bold text-[var(--foreground)]">' + d.title + '</div>' +
          '<p class="leading-relaxed text-[var(--muted-foreground)]">' + d.body + '</p>' +
          '<table class="w-full font-mono border-collapse mt-1"><thead><tr class="border-b border-[var(--border)] text-left text-[var(--muted-foreground)]"><th class="py-1">比較条件</th><th class="py-1 text-right">個数(S2)</th><th class="py-1 text-right">計測結果・判定</th></tr></thead><tbody class="divide-y divide-[var(--border)]/50">' +
          d.rows.map(r => '<tr><td class="py-1">' + r[0] + '</td><td class="py-1 text-right">' + r[1] + '</td><td class="py-1 text-right font-bold text-[var(--primary)]">' + r[2] + '</td></tr>').join('') +
          '</tbody></table>';
      }

      document.querySelectorAll('.v83-fbtn').forEach(b => b.addEventListener('click', () => renderV83Frontier(b.getAttribute('data-fk'))));
      document.querySelectorAll('.v83-cbtn').forEach(b => b.addEventListener('click', () => renderV83Inter(b.getAttribute('data-ck'))));
      renderV83Frontier('b2186');
      renderV83Inter('wall2077');
    })();"""

    return {
        "id": "v8_3",
        "prefix": "v83_",
        "filename": "voynich_news_v8_3.html",
        "title": "ヴォイニッチ検証新聞 第23号（Phase v8.3 完結特報）｜自然言語97%合格・2,186〜4,493個圧縮フロンティア・足し算＋上位N個反証",
        "body": body,
        "script": script,
    }
