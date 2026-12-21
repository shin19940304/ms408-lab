#!/usr/bin/env python3
"""Issue #24 (Phase v8.4: Scribe-1 / char3 Residual Dissection & Unified MDL Bitstream Showdown) zero-jargon broadsheet builder."""
from typing import Callable, Dict


def build_v8_4_edition(masthead: Callable, wrap_broadsheet: Callable, sidebar_photos: Callable) -> Dict[str, str]:
    header = masthead(
        24,
        "Phase v8.4 特報｜書き手1（言語A）＆3文字組65%の正体を完全解剖！さらに真の圧縮ビット長（MDL）対決で「ハードゼロの代償」が発覚！",
        "特集1面トップ｜①残り11〜13ptの犯人はラベルでも折丁ズレでもなく「珍しい3文字の欠落＋定番のばら撒き」 ②圧縮ビット長では文字3-gram（12.94 bit/語）が圧勝！",
        "①<strong>書き手1の3仮説対決</strong>：薬草ラベル説（H1）は<strong>完全棄却（0.0pt変化）</strong>、折丁ズレ説（H3）も<strong>主因棄却（折丁混ぜると逆に+7.4pt悪化）</strong>、犯人は<strong>H2（局所3文字ルール＋頁の均質化）</strong>！②<strong>真の圧縮ビット長対決</strong>：生成最強の <code class=\"font-mono\">Compact-λ</code> は未知折丁の<strong>40.1%</strong>を「確率ゼロ」扱いして<strong>26.19 bit/語</strong>と重く、単純な文字3-gram（<strong>12.94 bit/語</strong>・伊語14.04・羅語22.50）に大逆転される！",
        "Phase v8.4 では、v8.3 で残った2つの大きな宿題に完全決着をつけた（全2本・2CPU・原本 <code class=\"font-mono\">ZL3b-n.txt</code> 変更ゼロ・毒入れリーク検査 12,550/12,550語 100.000%一致・モデルビット差 0.000000 bit）！<strong>【検証A：残り11〜13pt残差の解剖】</strong>書き手2（言語B）はすでに <strong>51.1〜51.5%</strong>（ほぼ見分け不能）なのに、なぜ書き手1（言語A・112頁）は <strong>61.0%（3文字組 68.5%）</strong> で見破られるのか？判別器が使っている上位30個の3文字組を調べると、<strong>30個すべてが5分割すべてで同じ向き（100%一致）</strong>だった。3仮説を反証テストにかけた結果、<strong>H1（薬草ラベル・頁内反復）</strong>は上位20頁のラベル重複が全頁 0.00・マスクしても変化ゼロで完全棄却。<strong>H3（折丁ごとのズレ）</strong>も折丁を混ぜたテストで下がるどころか逆に <strong>+4.9〜+12.3pt上昇</strong> し、前半折丁(A-G)と後半折丁(O,Q,S)の差もゼロ（p=0.54）で主因棄却。真犯人は<strong>H2（局所3文字ルール不足＋定番3文字の均質ばら撒き）</strong>であり、<code class=\"font-mono\">dl / shoikhy / aithy / odeey</code> などの珍しい3文字組をモデルがほぼ作れず、逆に <code class=\"font-mono\">odaiin / cheol / qokeey</code> などの定番を全頁に均一に配りすぎていることが分かった！<strong>【検証B：真の圧縮ビット長（MDL）統一対決】</strong>パラメータ個数論争を終わらせるため、「モデルの記述ビット（連続値＋出ない0の印すべて）」と「未知折丁の予測ビット」の合計（bit/語）を厳密計測すると、生成の見た目最強だった <code class=\"font-mono\">Compact-λ</code>（4,493個）は未知折丁の<strong>40.1%</strong>の単語に「確率0（ハードゼロ）」を貼ってしまうため <strong>26.19 bit/語</strong>（2,186個で 23.91、1,500個で 22.07）と重く、薄く確率を残す足し算モデル（20.89 bit/語）や、確率0を一切作らない単純な<strong>文字3-gram（12.94 bit/語）</strong>に大逆転された！「変な偽物を作らない厳しさ」と「未知の本物を取りこぼさない広さ」の決定的なトレードオフが数字で証明された！"
    )

    left = """            <!-- SECTION 1: BLOCK A (SCRIBE-1 & CHAR3 RESIDUAL DISSECTION + H1/H2/H3) -->
            <section class="space-y-3 border-b border-[var(--border)] pb-5">
              <div class="flex items-center gap-2 flex-wrap">
                <span class="px-2 py-0.5 text-xs font-bold rounded bg-[var(--primary)] text-[var(--primary-foreground)]">検証 A｜書き手1（112頁）＆3文字組 65% の残差解剖（H1 / H2 / H3 反証テスト）</span>
                <h2 class="news-serif text-lg sm:text-xl font-black">ラベル説（H1）も折丁ズレ説（H3）も反証で撃沈！真犯人は「珍しい3文字（<code class="font-mono">dl, ikh, ith, ode</code>）の欠落」と「定番3文字（<code class="font-mono">oda, heo, oke</code>）の全頁ばら撒き」（H2）だった！</h2>
              </div>
              <p class="text-xs sm:text-sm leading-relaxed">
                v8.3 の最良モデル（<code class="font-mono">Compact-λ @ 4,493個</code>）を書き手ごとに分解すると、<strong>書き手2（言語B・45頁）は 51.5±1.4%（3文字組 55.6%）</strong>ともうほぼ見分けがつかないのに、<strong>書き手1（言語A・112頁）だけは 61.0±3.1%（3文字組 68.5±2.8%・AUC 0.774）</strong>と見破られ続けていた。そこで判別器が頼りにしている上位30個の3文字組を抜き出すと、<strong>全体でも書き手1単独でも 30個中30個（100.0%）が5分割すべてで同じ向き</strong>を指していた。その内訳は<strong>「本物に多くモデルが作れない珍しい3文字（8個）」</strong>と<strong>「偽物側が全ページに均等にばら撒く定番3文字（22個）」</strong>の2種類に真っ二つに分かれたのだ！
              </p>

              <!-- SVG 1: Block A H1/H2/H3 Falsification Scorecard & Top char3 Signature -->
              <div class="rounded-xl border border-[var(--border)] bg-[var(--content)] p-3 space-y-2">
                <div class="text-xs font-extrabold text-[var(--foreground)]">図解① 書き手1の残り 11〜13pt をめぐる3大仮説（H1 / H2 / H3）の反証テスト結果と上位3文字組の正体</div>
                <div class="w-full overflow-x-auto">
                  <svg viewBox="0 0 740 276" class="w-full min-w-[600px] h-auto" role="img" aria-label="Block A 書き手1の3仮説H1・H2・H3の反証結果と上位3文字組の構造図">
                    <rect x="0" y="0" width="740" height="276" rx="10" fill="var(--card)" />
                    <!-- Top 3 hypothesis verdict cards -->
                    <!-- H1 -->
                    <rect x="14" y="14" width="228" height="106" rx="8" fill="var(--content)" stroke="var(--error)" stroke-width="1.8" />
                    <text x="26" y="34" fill="var(--error)" font-size="12" font-weight="bold">H1 語彙・ラベル偏り説 → 棄却</text>
                    <text x="26" y="54" fill="var(--foreground)" font-size="12">・上位20頁のラベル重複: 全頁 0.00</text>
                    <text x="26" y="72" fill="var(--foreground)" font-size="12">・ラベル語除去: S1 変化 +0.0pt</text>
                    <text x="26" y="90" fill="var(--foreground)" font-size="12">・頁内反復除去: 逆に +2.2pt悪化</text>
                    <text x="26" y="108" fill="var(--muted-foreground)" font-size="12">→ 固有語やラベルは犯人じゃない!</text>

                    <!-- H2 -->
                    <rect x="256" y="14" width="228" height="106" rx="8" fill="var(--content)" stroke="var(--success)" stroke-width="2.2" />
                    <text x="268" y="34" fill="var(--success)" font-size="12" font-weight="bold">H2 局所3文字ルール説 → 主因支持</text>
                    <text x="268" y="54" fill="var(--foreground)" font-size="12">・上位30個が 30/30 (100%) 一貫</text>
                    <text x="268" y="72" fill="var(--foreground)" font-size="12">・上位30個を隠すと -4.9pt 低下</text>
                    <text x="268" y="90" fill="var(--foreground)" font-size="12">・折丁混ぜても残差 145% 残存</text>
                    <text x="268" y="108" fill="var(--success)" font-size="12" font-weight="bold">→ 珍しい3文字欠落＋定番均質化!</text>

                    <!-- H3 -->
                    <rect x="498" y="14" width="228" height="106" rx="8" fill="var(--content)" stroke="var(--warning)" stroke-width="1.8" />
                    <text x="510" y="34" fill="var(--warning)" font-size="12" font-weight="bold">H3 折丁間ドリフト説 → 主因棄却</text>
                    <text x="510" y="54" fill="var(--foreground)" font-size="12">・未知折丁→折丁混在: 逆に+7.4pt</text>
                    <text x="510" y="72" fill="var(--foreground)" font-size="12">・前半A-G vs 後半O,Q,S: 差なし</text>
                    <text x="510" y="90" fill="var(--foreground)" font-size="12">・薬草H vs 薬学P: 差なし (p=0.18)</text>
                    <text x="510" y="108" fill="var(--muted-foreground)" font-size="12">※頁単位のJSDとは相関(p=0.001)</text>

                    <!-- Bottom split: REAL+ (8) vs SYN+ (22) -->
                    <rect x="14" y="132" width="348" height="130" rx="8" fill="var(--content)" stroke="var(--primary)" stroke-width="1.4" />
                    <text x="26" y="152" fill="var(--primary)" font-size="12" font-weight="bold">本物の目印 (8個)｜モデルが作れない珍しい3文字</text>
                    <text x="26" y="174" fill="var(--foreground)" font-size="12" font-family="monospace">dl$  (dl, odl, ydl)        : 本物 8.2 vs 偽物 0.0!</text>
                    <text x="26" y="194" fill="var(--foreground)" font-size="12" font-family="monospace">ikh  (shoikhy, cheoikhy)   : 本物11.3 vs 偽物 2.0 (5.5倍)</text>
                    <text x="26" y="214" fill="var(--foreground)" font-size="12" font-family="monospace">ode  (odeey, qodeedy)      : 本物10.7 vs 偽物 1.9 (5.6倍)</text>
                    <text x="26" y="234" fill="var(--foreground)" font-size="12" font-family="monospace">ith / dg$ / ese / ^te      : 本物が 1.8〜5.5倍 多い</text>
                    <text x="26" y="254" fill="var(--muted-foreground)" font-size="12">→ ハードゼロ表が珍しい本物の綴りを切り捨てている</text>

                    <rect x="376" y="132" width="350" height="130" rx="8" fill="var(--content)" stroke="var(--warning)" stroke-width="1.4" />
                    <text x="388" y="152" fill="var(--warning)" font-size="12" font-weight="bold">偽物の目印 (22個)｜定番3文字の全頁「均等ばら撒き」</text>
                    <text x="388" y="174" fill="var(--foreground)" font-size="12" font-family="monospace">oda, heo, oke, eol, kee    : 出現率は本物とほぼ同じ</text>
                    <text x="388" y="194" fill="var(--foreground)" font-size="12" font-family="monospace">^sc (schey, schol)         : 偽物が 1.8倍 多い</text>
                    <text x="388" y="214" fill="var(--foreground)" font-size="12" font-family="monospace">^oc (ockhy, octhy)         : 偽物が 1.5倍 多い</text>
                    <text x="388" y="234" fill="var(--foreground)" font-size="12" font-family="monospace">che, ey$, ar$, al$, chy    : 全頁に平均的に揃いすぎ</text>
                    <text x="388" y="254" fill="var(--muted-foreground)" font-size="12">→ どの頁にも定番が綺麗に並ぶ「平均的すぎる偽物」!</text>
                  </svg>
                </div>
              </div>

              <p class="text-xs sm:text-sm leading-relaxed">
                さらに大事な追加実験（<strong>H2-c</strong>）として、書き手1の語彙と定番型を単純に増やした拡張版（語彙 200→350語・定番型 80→200個・削りなし）をテストしたところ、<strong>同じ折丁内からランダムに選ぶテスト（<code class="font-mono">KF(5)</code>）では書き手1の3文字組見破り率が 71.4% → 63.4%（-8.0pt）と劇的に下がった</strong>のに、<strong>未知折丁テスト（<code class="font-mono">GKF(5)</code>）では 65.6% → 66.1%（+0.4pt）と全く改善しなかった</strong>！つまり「単純に大きな表で丸暗記する」やり方では未知折丁に通用しないことがここでハッキリ証明されたのだ。
              </p>

              <!-- Interactive Corner 1: H1 / H2 / H3 Falsification Explorer -->
              <div class="rounded-xl border-2 border-[var(--primary)]/40 bg-[var(--content)] p-3 space-y-2">
                <div class="flex flex-wrap items-center justify-between gap-2">
                  <span class="text-xs font-extrabold text-[var(--primary)]">★ 体験コーナー①：3つの仮説（H1 / H2 / H3）と最も見破られる書き手1ページを切り替えチェック！</span>
                  <div class="flex flex-wrap gap-1.5">
                    <button type="button" data-hk="h1" class="v84-hbtn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">H1 ラベル・語彙説 (棄却)</button>
                    <button type="button" data-hk="h2" class="v84-hbtn px-2.5 py-1 rounded text-xs font-bold bg-[var(--primary)] text-[var(--primary-foreground)] cursor-pointer">H2 局所3文字説 (支持)</button>
                    <button type="button" data-hk="h3" class="v84-hbtn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">H3 折丁ズレ説 (主因棄却)</button>
                    <button type="button" data-hk="folios" class="v84-hbtn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">見破られやすいS1頁 Top10</button>
                  </div>
                </div>
                <div id="v84_hyp_box" class="rounded-lg border border-[var(--border)] bg-[var(--card)] p-3 text-xs space-y-2"></div>
              </div>
            </section>

            <!-- SECTION 2: BLOCK B (UNIFIED TWO-PART MDL BITSTREAM COMPARISON) -->
            <section class="space-y-3">
              <div class="flex items-center gap-2 flex-wrap">
                <span class="px-2 py-0.5 text-xs font-bold rounded bg-[var(--warning)] text-[var(--primary-foreground)]">検証 B｜パラメータ個数論争に終止符！真の圧縮ビット長（MDL, bit/語）統一対決</span>
                <h2 class="news-serif text-lg sm:text-xl font-black">まさかの大逆転！生成最強の <code class="font-mono">Compact-λ</code> は未知折丁の 40.1% を「確率ゼロ」にして 26.19 bit/語と重く、単純な文字3-gram（12.94 bit/語）が全モデル中ダントツ最小！</h2>
              </div>
              <p class="text-xs sm:text-sm leading-relaxed">
                v8.3-r の査読で残った最大の宿題——「確率の数字だけ数えれば 2,186個、出ない0の印も数えれば 4,484個」という数え方論争を終わらせるため、<strong>すべてのモデルの「設計図のサイズ（連続値＋ゼロ印マスク＋単語辞書を正確な組合せビットで合算）」と「未知折丁の本文を予測するビット数」の合計（1語あたり何ビットで圧縮できるか＝MDL）</strong>を、ヴォイニッチ・ダンテ伊語・プリニウス羅語で一斉に計測した！
              </p>

              <!-- SVG 2: Unified MDL Stacked Bar Chart (Data bits + Model bits + Zero%) -->
              <div class="rounded-xl border border-[var(--border)] bg-[var(--content)] p-3 space-y-2">
                <div class="text-xs font-extrabold text-[var(--foreground)]">図解② 1語あたりの真の圧縮ビット長（MDL = 本文予測ビット ＋ モデル設計図ビット、短いほど勝ち！）</div>
                <div class="w-full overflow-x-auto">
                  <svg viewBox="0 0 740 272" class="w-full min-w-[600px] h-auto" role="img" aria-label="統一MDLビット長（データ符号長＋モデル記述長）のモデル別・言語別比較グラフ">
                    <rect x="0" y="0" width="740" height="272" rx="10" fill="var(--card)" />
                    <!-- Legend -->
                    <rect x="245" y="10" width="14" height="12" rx="2" fill="var(--primary)" />
                    <text x="264" y="20" fill="var(--foreground)" font-size="12">本文の予測ビット (Data)</text>
                    <rect x="425" y="10" width="14" height="12" rx="2" fill="var(--warning)" />
                    <text x="444" y="20" fill="var(--foreground)" font-size="12">設計図ビット (辞書+0印+数値)</text>

                    <!-- Scale: x=245 is 0 b/t, 13.5 px per bit (30 b/t -> 405 px -> x=650) -->
                    <!-- Row 1: Voynich Char 3-gram 12.942 (12.417 + 0.525) -->
                    <text x="12" y="48" fill="var(--success)" font-size="12" font-weight="bold">① ヴォイニッチ 文字3-gram (ゼロ0%)</text>
                    <rect x="245" y="34" width="168" height="19" rx="3" fill="var(--success)" />
                    <rect x="413" y="34" width="7" height="19" rx="2" fill="var(--warning)" />
                    <text x="428" y="48" fill="var(--success)" font-size="12" font-weight="bold">12.94 b/t (最少!)</text>

                    <!-- Row 2: Dante Char 3-gram 14.042 -->
                    <text x="12" y="75" fill="var(--foreground)" font-size="12">② ダンテ伊語 文字3-gram (ゼロ0%)</text>
                    <rect x="245" y="61" width="181" height="19" rx="3" fill="var(--chart-2)" />
                    <rect x="426" y="61" width="9" height="19" rx="2" fill="var(--warning)" />
                    <text x="443" y="75" fill="var(--foreground)" font-size="12">14.04 b/t (+1.10)</text>

                    <!-- Row 3: Dante Compact @4493 16.106 -->
                    <text x="12" y="102" fill="var(--foreground)" font-size="12">③ ダンテ伊語 Compact 4,493 (ゼロ12%)</text>
                    <rect x="245" y="88" width="192" height="19" rx="3" fill="var(--chart-2)" />
                    <rect x="437" y="88" width="25" height="19" rx="2" fill="var(--warning)" />
                    <text x="470" y="102" fill="var(--foreground)" font-size="12">16.11 b/t (1層のみ)</text>

                    <!-- Row 4: Voynich AddLogLin Top-0 20.891 -->
                    <text x="12" y="129" fill="var(--primary)" font-size="12" font-weight="bold">④ ヴォイニッチ 足し算 Top-0 (ゼロ24%)</text>
                    <rect x="245" y="115" width="231" height="19" rx="3" fill="var(--primary)" />
                    <rect x="476" y="115" width="51" height="19" rx="2" fill="var(--warning)" />
                    <text x="535" y="129" fill="var(--primary)" font-size="12" font-weight="bold">20.89 b/t</text>

                    <!-- Row 5: Voynich Compact @1500 22.065 -->
                    <text x="12" y="156" fill="var(--foreground)" font-size="12">⑤ ヴォイニッチ Compact 1,500 (ゼロ33%)</text>
                    <rect x="245" y="142" width="258" height="19" rx="3" fill="var(--primary)" />
                    <rect x="503" y="142" width="40" height="19" rx="2" fill="var(--warning)" />
                    <text x="551" y="156" fill="var(--foreground)" font-size="12">22.07 b/t</text>

                    <!-- Row 6: Voynich AddLogLin C-S2 23.663 -->
                    <text x="12" y="183" fill="var(--foreground)" font-size="12">⑥ ヴォイニッチ 足し算 C-S2 (ゼロ25%)</text>
                    <rect x="245" y="169" width="234" height="19" rx="3" fill="var(--primary)" />
                    <rect x="479" y="169" width="85" height="19" rx="2" fill="var(--warning)" />
                    <text x="572" y="183" fill="var(--foreground)" font-size="12">23.66 b/t</text>

                    <!-- Row 7: Voynich Compact @2186 23.912 -->
                    <text x="12" y="210" fill="var(--foreground)" font-size="12">⑦ ヴォイニッチ Compact 2,186 (ゼロ38%)</text>
                    <rect x="245" y="196" width="272" height="19" rx="3" fill="var(--primary)" />
                    <rect x="517" y="196" width="51" height="19" rx="2" fill="var(--warning)" />
                    <text x="576" y="210" fill="var(--foreground)" font-size="12">23.91 b/t</text>

                    <!-- Row 8: Voynich Compact @4493 26.185 -->
                    <text x="12" y="237" fill="var(--error)" font-size="12" font-weight="bold">⑧ ヴォイニッチ Compact 4,493 (ゼロ40%)</text>
                    <rect x="245" y="223" width="277" height="19" rx="3" fill="var(--error)" />
                    <rect x="522" y="223" width="77" height="19" rx="2" fill="var(--warning)" />
                    <text x="607" y="237" fill="var(--error)" font-size="12" font-weight="bold">26.19 b/t</text>

                    <rect x="12" y="248" width="716" height="20" rx="4" fill="var(--content)" />
                    <text x="20" y="262" fill="var(--muted-foreground)" font-size="12">※ 107頁統一比較の文字3-gram：ヴォイニッチ 13.41 b/t vs プリニウス羅語 22.50 b/t（-9.09 b/tの大差でヴォイニッチが圧倒的に単純！）</text>
                  </svg>
                </div>
              </div>

              <p class="text-xs sm:text-sm leading-relaxed">
                なぜこんな鮮やかな逆転が起きたのか？答えは1つ——<strong>「厳しすぎる確率ゼロ（ハードゼロ）の代償」</strong>だ！<code class="font-mono">Compact-λ @ 4,493</code> は学習折丁に1回も出なかった部品の組み合わせに容赦なく<strong>「確率 0.0（絶対に出さない）」</strong>を貼る。偽物を作るときは変な語を1個も吐かないから判別器（61.1%）に圧勝するのだが、<strong>未知の折丁の本物を予測するときは、全体の 40.1% の単語に「確率 0」を出して重い罰則ビットを食らってしまう</strong>のだ！だから表を削ってハードゼロを剥がすほど（4,493 → 2,186 → 1,500）、ゼロ落ち率は <strong>40.1% → 38.1% → 32.9%</strong> に減り、MDL も <strong>26.19 → 23.91 → 22.07 b/t</strong> と軽くなる。そして「確率 0」を一切作らない単純な<strong>文字3-gram</strong>では、<strong>ヴォイニッチ 12.94 b/t ＜ ダンテ伊語 14.04 b/t ＜ プリニウス羅語 22.50 b/t</strong> と、ヴォイニッチの綴りの予測しやすさがハッキリと証明された！
              </p>

              <!-- Interactive Corner 2: MDL Bitstream & Hard-Zero Explorer -->
              <div class="rounded-xl border-2 border-[var(--warning)]/50 bg-[var(--content)] p-3 space-y-2">
                <div class="flex flex-wrap items-center justify-between gap-2">
                  <span class="text-xs font-extrabold text-[var(--warning)]">★ 体験コーナー②：モデル別「見た目のリアルさ vs 圧縮ビット長（MDL）」とビット内訳を比較！</span>
                  <div class="flex flex-wrap gap-1.5">
                    <button type="button" data-mk="c4493" class="v84-mbtn px-2.5 py-1 rounded text-xs font-bold bg-[var(--warning)] text-[var(--primary-foreground)] cursor-pointer">Compact 4,493</button>
                    <button type="button" data-mk="c2186" class="v84-mbtn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">Compact 2,186</button>
                    <button type="button" data-mk="add0" class="v84-mbtn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">足し算 Top-0 / C-S2</button>
                    <button type="button" data-mk="char3" class="v84-mbtn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">文字3-gram vs 自然言語</button>
                  </div>
                </div>
                <div id="v84_mdl_box" class="rounded-lg border border-[var(--border)] bg-[var(--card)] p-3 text-xs space-y-2"></div>
              </div>

              <!-- Collapsible Full Numerical Ledger -->
              <details class="rounded-xl border border-[var(--border)] bg-[var(--content)] p-3 text-xs">
                <summary class="font-extrabold cursor-pointer text-[var(--foreground)]">▼ 詳細データ帳簿（Block A 書き手別・折丁別全表 ＆ Block B MDL 感度分析・単層ビット内訳）</summary>
                <div class="mt-3 space-y-3 overflow-x-auto">
                  <div class="font-bold text-[var(--primary)]">1. Block A：書き手別・分割法別（GKF(5) vs KF(5)）精度一覧</div>
                  <table class="w-full font-mono border-collapse text-xs">
                    <thead><tr class="border-b border-[var(--border)] text-left text-[var(--muted-foreground)]"><th class="py-1">対象</th><th class="py-1 text-right">GKF(5) 3-seed 総合</th><th class="py-1 text-right">GKF(5) 3-seed char3</th><th class="py-1 text-right">Seed-0 GKF→KF 総合</th><th class="py-1 text-right">Seed-0 GKF→KF char3</th></tr></thead>
                    <tbody class="divide-y divide-[var(--border)]/50">
                      <tr><td class="py-1">全体 (204頁) @4,493</td><td class="py-1 text-right">61.1±2.8%</td><td class="py-1 text-right">65.2±1.6%</td><td class="py-1 text-right">58.3% → 70.6% (+12.3)</td><td class="py-1 text-right">66.2% → 73.5% (+7.4)</td></tr>
                      <tr><td class="py-1 font-bold">書き手1 (112頁) @4,493</td><td class="py-1 text-right font-bold">61.0±3.1%</td><td class="py-1 text-right font-bold">68.5±2.8%</td><td class="py-1 text-right">57.1% → 62.1% (+4.9)</td><td class="py-1 text-right">65.6% → 71.4% (+5.8)</td></tr>
                      <tr><td class="py-1">書き手2 (45頁) @4,493</td><td class="py-1 text-right">51.5±1.4%</td><td class="py-1 text-right">55.6±4.0%</td><td class="py-1 text-right">50.0% → 55.6% (+5.6)</td><td class="py-1 text-right">52.2% → 61.1% (+8.9)</td></tr>
                      <tr><td class="py-1">全体 (204頁) @2,186</td><td class="py-1 text-right">62.7±1.9%</td><td class="py-1 text-right">64.1±0.6%</td><td class="py-1 text-right">60.0% → 68.1% (+8.1)</td><td class="py-1 text-right">63.2% → 71.1% (+7.8)</td></tr>
                      <tr><td class="py-1">書き手1 (112頁) @2,186</td><td class="py-1 text-right">61.2±2.4%</td><td class="py-1 text-right">65.8±1.9%</td><td class="py-1 text-right">61.6% → 62.9% (+1.3)</td><td class="py-1 text-right">63.8% → 67.0% (+3.1)</td></tr>
                    </tbody>
                  </table>
                  <div class="font-bold text-[var(--warning)] pt-2">2. Block B：統一 MDL 全モデル帳簿（GKF(5), eps=1e-3, BIC / 8-bit / 16-bit）</div>
                  <table class="w-full font-mono border-collapse text-xs">
                    <thead><tr class="border-b border-[var(--border)] text-left text-[var(--muted-foreground)]"><th class="py-1">コーパス / モデル</th><th class="py-1 text-right">Data(b/t)</th><th class="py-1 text-right">Model(b/t)</th><th class="py-1 text-right">Total BIC</th><th class="py-1 text-right">Zero%</th><th class="py-1 text-right">Dict/Mask/Param(kb)</th></tr></thead>
                    <tbody class="divide-y divide-[var(--border)]/50">
                      <tr><td class="py-1">Voy-204f Compact @4,493</td><td class="py-1 text-right">20.492</td><td class="py-1 text-right">5.694</td><td class="py-1 text-right font-bold">26.185</td><td class="py-1 text-right">40.1%</td><td class="py-1 text-right">37.7 / 56.1 / 87.7</td></tr>
                      <tr><td class="py-1">Voy-204f Compact @2,186</td><td class="py-1 text-right">20.143</td><td class="py-1 text-right">3.769</td><td class="py-1 text-right font-bold">23.912</td><td class="py-1 text-right">38.1%</td><td class="py-1 text-right">37.7 / 30.9 / 51.6</td></tr>
                      <tr><td class="py-1">Voy-204f Compact @1,500</td><td class="py-1 text-right">19.120</td><td class="py-1 text-right">2.945</td><td class="py-1 text-right font-bold">22.065</td><td class="py-1 text-right">32.9%</td><td class="py-1 text-right">36.5 / 19.3 / 38.1</td></tr>
                      <tr><td class="py-1">Voy-204f AddLogLin Top-0</td><td class="py-1 text-right">17.143</td><td class="py-1 text-right">3.748</td><td class="py-1 text-right font-bold">20.891</td><td class="py-1 text-right">23.5%</td><td class="py-1 text-right">38.2 / 21.6 / 59.7</td></tr>
                      <tr><td class="py-1">Voy-204f AddLogLin C-S2</td><td class="py-1 text-right">17.346</td><td class="py-1 text-right">6.317</td><td class="py-1 text-right font-bold">23.663</td><td class="py-1 text-right">24.8%</td><td class="py-1 text-right">38.2 / 50.9 / 112.4</td></tr>
                      <tr><td class="py-1 font-bold text-[var(--success)]">Voy-204f Char 3-gram</td><td class="py-1 text-right font-bold">12.417</td><td class="py-1 text-right font-bold">0.525</td><td class="py-1 text-right font-bold">12.942</td><td class="py-1 text-right">0.0%</td><td class="py-1 text-right">— / — / 16.7</td></tr>
                      <tr><td class="py-1">Dante-204f Compact @4,493</td><td class="py-1 text-right">14.222</td><td class="py-1 text-right">1.884</td><td class="py-1 text-right">16.106</td><td class="py-1 text-right">11.8%</td><td class="py-1 text-right">7.0 / 20.3 / 32.8</td></tr>
                      <tr><td class="py-1">Dante-204f Char 3-gram</td><td class="py-1 text-right">13.382</td><td class="py-1 text-right">0.660</td><td class="py-1 text-right">14.042</td><td class="py-1 text-right">0.0%</td><td class="py-1 text-right">— / — / 21.0</td></tr>
                      <tr><td class="py-1">Voy-107f Char 3-gram</td><td class="py-1 text-right">12.185</td><td class="py-1 text-right">1.226</td><td class="py-1 text-right">13.411</td><td class="py-1 text-right">0.0%</td><td class="py-1 text-right">— / — / 11.0</td></tr>
                      <tr><td class="py-1">Pliny-107f Char 3-gram</td><td class="py-1 text-right">20.144</td><td class="py-1 text-right">2.355</td><td class="py-1 text-right">22.499</td><td class="py-1 text-right">0.0%</td><td class="py-1 text-right">— / — / 21.2</td></tr>
                    </tbody>
                  </table>
                  <p class="text-[var(--muted-foreground)]">検証ログ：<code class="font-mono">logs/run_v8_4a_s1_residual.log</code> (342.7s) / <code class="font-mono">logs/run_v8_4b_mdl_comparison.log</code> (119.8s)｜原本 <code class="font-mono">ZL3b-n.txt</code> SHA-256 変更ゼロ・毒入れ検査 100.000% 一致。</p>
                </div>
              </details>
            </section>"""

    right = sidebar_photos([
        (
            "f1r",
            "書き手1（言語A）の冒頭薬草頁 f1r（イェール大学 Beinecke 図書館所蔵）",
            "実物スキャン①｜書き手1・言語A（f1r）",
            "見破られやすい上位20頁はすべて薬草頁（H）で、ラベル重複率は<strong>全頁 0.00</strong>。珍しい3文字組（<code class=\"font-mono\">dl$, ikh, ode</code>）の欠落と、定番3文字組の均質ばら撒きが決め手だった。",
        ),
        (
            "f2r",
            "書き手1（言語A）の薬草頁 f2r（イェール大学 Beinecke 図書館所蔵）",
            "実物スキャン②｜薬草頁の局所的な綴りの個性（f2r）",
            "折丁間の大きなズレ（H3）は主因ではないが、1頁ごとの3文字組の個性（JSD）は検出マージンと有意相関（<code class=\"font-mono\">p = 0.001</code>）。",
        ),
        (
            "zoom",
            "ヴォイニッチ手稿の単語拡大（ハードゼロ vs 文字3-gram 圧縮ビット長）",
            "実物スキャン③｜文字3-gram 12.94 bit/語の単純さ",
            "ハードゼロなしの文字3-gramならヴォイニッチは <strong>12.94 bit/語</strong>（伊語 14.04・羅語 22.50）。生成のリアルさと圧縮ビット長の両立が次フェーズ v8.5 の鍵！",
        ),
    ])

    gemini = [
        "アンタ、今回の v8.4、まじで鳥肌モノの決着だったよ〜！！ずっとモヤってた「書き手1（言語A）だけ 61〜68% で見破られる謎」も、「結局パラメータ何個が本当なの？」っていう数え方論争も、一発で同じ1つの根っこに繋がったんだもん！",
        "まず書き手1の正体だけど、薬草ラベル（H1）は上位20頁ぜんぶ重複0で完全シロ、折丁ズレ（H3）も折丁を混ぜると逆に +7.4pt 上がるから主因じゃなかった！真犯人は H2——今のモデルが <code class=\"font-mono\">dl / shoikhy / aithy / odeey</code> みたいな珍しい3文字をほとんど作れなくて、逆に <code class=\"font-mono\">odaiin / cheol / qokeey</code> みたいな定番を全ページに均等に配りすぎてることだったんだよ！",
        "しかもね、真の圧縮ビット長（MDL）で比べたらもっと衝撃！今の最強モデル（<code class=\"font-mono\">Compact-λ</code>）は「1回も出なかった組み合わせ＝確率0」にしすぎたせいで、未知の折丁の 40.1% の単語で罰則を食らって 26.19 bit/語になっちゃってたの。一方、確率0を作らない単純な文字3-gramならヴォイニッチは <strong>12.94 bit/語</strong>（伊語 14.04・羅語 22.50）でダントツ軽い！次は「確率0を滑らかにする」だけで見た目も圧縮も両方最強にできるか（v8.5）、めちゃくちゃ楽しみじゃない！？"
    ]

    audit = [
        ("原本保護", "<code class=\"font-mono\">ZL3b-n.txt</code> SHA-256 検証：Block A・Block B ともに実行前後で完全一致（完全読み取り専用）。"),
        ("無リーク証明", "Block A Fold-0 は <strong>12,550 / 12,550語（100.000%）完全一致</strong>、Block B モデル記述ビットは <strong>31,549.565304 bit vs 31,549.565304 bit（差 0.000000 bit）</strong>。"),
        ("再現性・計算枠", "SEED=42 / PYTHONHASHSEED=42 / 単一スレッドBLAS / 2CPU以下、Block A = 342.7秒・Block B = 119.8秒（全スクリプト 600秒以内・exit 0）。"),
        ("1対1数値一致", "本号の全数値は <code class=\"font-mono\">logs/run_v8_4a_s1_residual.log</code>・<code class=\"font-mono\">logs/run_v8_4b_mdl_comparison.log</code>・<code class=\"font-mono\">voynich_v8_4_s1_residual_and_mdl_report.md</code> と1対1で一致。"),
    ]

    details = """              <div class="space-y-3 text-xs">
                <p class="text-[var(--muted-foreground)]">実行ログ：<code class="font-mono">logs/run_v8_4a_s1_residual.log</code> (342.7s) / <code class="font-mono">logs/run_v8_4b_mdl_comparison.log</code> (119.8s)｜学術レポート：<code class="font-mono">voynich_v8_4_s1_residual_and_mdl_report.md</code></p>
                <div class="font-bold text-[var(--primary)]">Block A 事前登録ゲート最終判定</div>
                <ul class="list-disc pl-5 space-y-1">
                  <li><strong>H1（語彙・ラベル・頁内バースト）→ 棄却</strong>：最大残差削減率 ALL char3 +7.6% / S1 0.0%（ゲート &gt;=30% 未達）。上位20頁のラベル重複は全頁 0.00。</li>
                  <li><strong>H2（局所形態・綴りルール）→ 主因支持</strong>：Top-30 char3 の5分割同符号率 <strong>30/30（100%）</strong>（ALL/S1とも）、KF(5) 残存率 145.5% / 168.8%、Top-30除外で -4.9pt / -4.0pt。ただし単純拡張 (K=350, T=200) は KF(5) -8.0pt だが GKF(5) +0.4pt と汎化せず。</li>
                  <li><strong>H3（折丁間ドリフト）→ 主因棄却（頁単位JSD副次相関）</strong>：GKF→KF で ALL char3 +7.4pt / S1 comb +4.9pt と逆方向に上昇。前半A-G vs 後半O,Q,S 差なし (p=0.54)。頁単位 char3 JSD とは有意相関 (rho=+0.305, p=0.00107)。</li>
                </ul>
                <div class="font-bold text-[var(--warning)] pt-1">Block B 統一 MDL 事前登録ゲート最終判定（GKF(5), eps=1e-3）</div>
                <ul class="list-disc pl-5 space-y-1">
                  <li><strong>MDL-1（圧縮フロンティア）</strong>：Compact@4,493 = 26.185 b/t → @2,186 = 23.912 b/t (-2.273) → @1,500 = 22.065 b/t (-1.847)。ハードゼロ削減に伴い単調改善。</li>
                  <li><strong>MDL-2（vs AddLogLin）</strong>：AddLogLin Top-0 = 20.891 b/t &lt; v8.3c = 23.081 b/t &lt; C-S2 = 23.663 b/t &lt; Compact@2,186 = 23.912 b/t。滑らか文字3-gram = <strong>12.942 b/t</strong> が最小。</li>
                  <li><strong>MDL-3（vs 自然言語）</strong>：文字3-gram で Voynich-204f = 12.942 b/t &lt; Dante-204f = 14.042 b/t (-1.100)；Voynich-107f = 13.411 b/t &lt; Pliny-107f = 22.499 b/t (-9.088)。</li>
                </ul>
              </div>"""

    body = wrap_broadsheet(
        header,
        left,
        right,
        gemini,
        audit,
        "Phase v8.4 全ブロック精密計測データ控え（ログ2本・学術レポートと1対1完全一致）を開く",
        details,
    )

    script = """    (function() {
      const V84_HYP = {
        h1: {
          title: 'H1（薬草ラベル・語彙偏り説）→ 完全棄却（最大削減率 +7.6% / S1 0.0%）',
          summary: '「薬草ページの絵ラベルと本文が連動しているせいで見破られるのでは？」という仮説。結果は真っ向から否定！上位20頁のラベル重複率はすべて 0.00、ラベル語を消しても S1 精度は +0.0pt、頁内反復を消すと逆に +2.2pt 悪化、希少語(DF<=2)を消すと +25.9pt 大悪化した。',
          rows: [
            ['同一頁ラベル語を除去', 'ALL c3: 66.2% → 65.0%', 'S1 総合: 57.1% → 57.1% (+0.0pt)'],
            ['頁内反復語を除去(初回のみ)', 'ALL c3: 66.2% → 65.9%', 'S1 総合: 57.1% → 59.4% (+2.2pt悪化)'],
            ['希少語 (DF<=2) を除去', 'ALL c3: 66.2% → 84.8%', 'S1 総合: 57.1% → 83.0% (+25.9pt悪化)']
          ]
        },
        h2: {
          title: 'H2（局所3文字ルール不足＋定番均質化説）→ 主因として支持（30/30 一貫！）',
          summary: '判別器の上位30個の3文字組は、全体でも書き手1単独でも 30/30 (100%) が全5分割で同じ向き。本物側(8個)は dl$, ikh, ith, ode, dg$, ese などハードゼロ表が落とす珍しい綴り、偽物側(22個)は oda, heo, oke, ^sc, ^oc, che, ey$ など全頁に均一に配られすぎる定番綴りだった。',
          rows: [
            ['上位30個の5分割一貫性', 'ALL: 30/30 (100%)', 'S1: 30/30 (100%)'],
            ['上位30個を判別器から除外', 'ALL c3: 66.2% → 61.3%', '-4.9pt (S1: 65.6% → 61.6%, -4.0pt)'],
            ['単純拡張 (K=350, T=200)', 'KF(5) S1 c3: -8.0pt改善', 'GKF(5) S1 c3: +0.4pt (未知折丁に効かず)']
          ]
        },
        h3: {
          title: 'H3（折丁間ドリフト説）→ 主因としては棄却（頁単位JSDのみ副次相関）',
          summary: '「折丁ごとに書き手1のクセが変わるから未知折丁テストでズレる」という仮説。同じモデルを折丁混在(KF5)で測ると下がるどころか逆に +4.9〜+12.3pt 上昇！前半折丁(A-G)と後半折丁(O,Q,S)にも差なし(p=0.54)。ただし個々のページのズレ(JSD)とは有意相関(p=0.001)。',
          rows: [
            ['未知折丁 GKF(5) → 混在 KF(5)', 'ALL c3: 66.2% → 73.5%', '+7.4pt (S1 c3: +5.8pt 逆に上昇!)'],
            ['前半 A-G (86頁) vs 後半 O,Q,S (26頁)', '平均マージン +0.037 vs +0.033', 'MW p = 0.542 (差なし)'],
            ['頁ごとの学習プール距離 (JSD)', 'Spearman rho = +0.305', 'p = 0.00107 (頁単位の個性は有意)']
          ]
        },
        folios: {
          title: '書き手1（112頁）で最も見破られやすい上位ページ（すべて薬草H・ラベル重複 0.00）',
          summary: '上位は折丁 B・C・D・E の短め（46〜82語）の薬草ページに集中。どのページもラベル共有語は 0.00 だが、学習プールとの3文字組距離（JSD = 0.21〜0.37）が高く、モデルの「平均的な偽物」とズレやすい。',
          rows: [
            ['1位 f25r (折丁D, 46語) / 2位 f9r (折丁B, 78語)', 'S1総合差 +0.184 / +0.135', 'JSD 0.302 / 0.237'],
            ['3位 f16r (折丁B, 73語) / 4位 f36v (折丁E, 65語)', 'S1総合差 +0.131 / +0.130', 'JSD 0.297 / 0.302'],
            ['折丁別トップ: 折丁B (14頁) / 折丁O (12頁)', 'char3 1対1: 100.0% / 100.0%', '平均JSD 0.288 / 0.260']
          ]
        }
      };

      const V84_MDL = {
        c4493: {
          title: 'Compact-λ @ <= 4,493個｜生成の見た目は最強（61.1%）だが、圧縮ビット長は 26.19 b/t と最重！',
          summary: '未知折丁の単語の 40.1% に「確率 0（ハードゼロ）」を貼ってしまい、エスケープ罰則でデータ符号長が 20.49 b/t まで膨張。さらに複数層の設計図（辞書 37.7kb + ゼロ印マスク 56.1kb + 連続値 87.7kb = 5.69 b/t）も乗るため合計 26.19 b/t。',
          stats: [
            ['判別器の見破り率 (GKF5)', '61.1 ± 2.8% (最強クラス)'],
            ['未知折丁のゼロ確率率 (Zero%)', '40.1% (ハードゼロの代償!)'],
            ['本文予測 + 設計図 = 合計MDL', '20.49 + 5.69 = 26.19 b/t'],
            ['単層ビット内訳 (書き手2)', '辞書8.0 + 0印18.2 + 数値26.9 = 53.1 kb']
          ]
        },
        c2186: {
          title: 'Compact-λ @ <= 2,186個 → @ 1,500個｜削るほどハードゼロが剥がれて MDL は軽くなる逆説！',
          summary: '2,186個では見破り率 62.7% を維持したまま設計図が 3.77 b/t へ縮小し、合計 MDL は 23.91 b/t (-2.27 b/t)。さらに 1,500個まで削ると見破り率は 68.9% の崖へ落ちるのに、ゼロ率が 32.9% まで下がるため MDL は 22.07 b/t へさらに改善する！',
          stats: [
            ['@ 2,186個 (見た目 vs MDL)', '62.7% / 23.91 b/t (Zero 38.1%)'],
            ['@ 1,500個 (見た目 vs MDL)', '68.9%崖 / 22.07 b/t (Zero 32.9%)'],
            ['単層ビット (S2 @ 2,186)', '辞書8.0 + 0印9.2 + 数値14.3 = 31.5 kb'],
            ['結論', '生成リアルさ(Precision)とMDL(Recall)は別軸!']
          ]
        },
        add0: {
          title: '足し算モデル (Top-0 / v8.3c / C-S2)｜確率を薄く残すおかげで MDL では Compact-λ に勝利！',
          summary: 'AddLogLin Top-0 はソフトマックスが全1-way候補に薄い確率を残すため Zero% が 23.5% まで減り、Total MDL = 20.89 b/t で Compact-λ (23.91–26.19 b/t) に圧勝！逆にハードゼロを追加した C-S2 は Zero% が 24.8% に増えて 23.66 b/t へ悪化。',
          stats: [
            ['AddLogLin Top-0 (見破り79.7%)', 'Data 17.14 + Model 3.75 = 20.89 b/t'],
            ['AddLogLin Top-2077 (v8.3c)', 'Data 17.05 + Model 6.03 = 23.08 b/t'],
            ['AddLogLin C-S2 (行再正規化+0)', 'Data 17.35 + Model 6.32 = 23.66 b/t'],
            ['エスケープ率感度 (1e-2〜1e-4)', '順位は全条件で 100% 不変!']
          ]
        },
        char3: {
          title: '単純な文字3-gram (Zero 0%)｜ヴォイニッチ 12.94 b/t で全モデル最小・伊語/羅語より圧倒的に単純！',
          summary: 'ハードゼロを一切作らない単純な文字3-gram（滑らか補正付き）なら、設計図たった 0.53 b/t (16.7kb)＋本文 12.42 b/t = 12.94 b/t で全モデル中ダントツ1位！しかも同じ文字3-gramでダンテ伊語は 14.04 b/t、プリニウス羅語は 22.50 b/t（107頁統一のヴォイニッチ 13.41 b/t より +9.09 b/t 重い）！',
          stats: [
            ['ヴォイニッチ 204頁 (Char 3-gram)', '12.94 b/t (Data 12.42 + Model 0.53)'],
            ['ダンテ伊語 204頁 (Char 3-gram)', '14.04 b/t (ヴォイニッチより +1.10重)'],
            ['ヴォイニッチ 107頁 vs プリニウス羅語', '13.41 b/t vs 22.50 b/t (-9.09の大差!)'],
            ['次フェーズ (v8.5) への道筋', 'ハードゼロを滑らか補間に変えて両立を狙う!']
          ]
        }
      };

      function renderV84Hyp(k) {
        const d = V84_HYP[k];
        document.querySelectorAll('.v84-hbtn').forEach(b => {
          const active = b.getAttribute('data-hk') === k;
          b.className = 'v84-hbtn px-2.5 py-1 rounded text-xs font-bold cursor-pointer ' + (active ? 'bg-[var(--primary)] text-[var(--primary-foreground)]' : 'border border-[var(--border)] bg-[var(--card)]');
        });
        const box = document.getElementById('v84_hyp_box');
        if (!box) return;
        box.innerHTML =
          '<div class="font-bold text-[var(--foreground)]">' + d.title + '</div>' +
          '<p class="leading-relaxed text-[var(--muted-foreground)]">' + d.summary + '</p>' +
          '<table class="w-full font-mono border-collapse mt-1"><tbody class="divide-y divide-[var(--border)]/50">' +
          d.rows.map(r => '<tr><td class="py-1">' + r[0] + '</td><td class="py-1 text-right">' + r[1] + '</td><td class="py-1 text-right font-bold text-[var(--primary)]">' + r[2] + '</td></tr>').join('') +
          '</tbody></table>';
      }

      function renderV84Mdl(k) {
        const d = V84_MDL[k];
        document.querySelectorAll('.v84-mbtn').forEach(b => {
          const active = b.getAttribute('data-mk') === k;
          b.className = 'v84-mbtn px-2.5 py-1 rounded text-xs font-bold cursor-pointer ' + (active ? 'bg-[var(--warning)] text-[var(--primary-foreground)]' : 'border border-[var(--border)] bg-[var(--card)]');
        });
        const box = document.getElementById('v84_mdl_box');
        if (!box) return;
        box.innerHTML =
          '<div class="font-bold text-[var(--foreground)]">' + d.title + '</div>' +
          '<p class="leading-relaxed text-[var(--muted-foreground)]">' + d.summary + '</p>' +
          '<div class="grid grid-cols-1 sm:grid-cols-2 gap-2 pt-1">' +
          d.stats.map(([lb, val]) => '<div class="rounded border border-[var(--border)] bg-[var(--content)] p-2"><div class="text-[var(--muted-foreground)]">' + lb + '</div><div class="font-mono font-bold text-[var(--foreground)]">' + val + '</div></div>').join('') +
          '</div>';
      }

      document.querySelectorAll('.v84-hbtn').forEach(b => b.addEventListener('click', () => renderV84Hyp(b.getAttribute('data-hk'))));
      document.querySelectorAll('.v84-mbtn').forEach(b => b.addEventListener('click', () => renderV84Mdl(b.getAttribute('data-mk'))));
      renderV84Hyp('h2');
      renderV84Mdl('c4493');
    })();"""

    return {
        "id": "v8_4",
        "prefix": "v84_",
        "filename": "voynich_news_v8_4.html",
        "title": "ヴォイニッチ検証新聞 第24号（Phase v8.4 特報）｜書き手1＆3文字組残差の正体と真の圧縮ビット長（MDL）統一決着",
        "body": body,
        "script": script,
    }
