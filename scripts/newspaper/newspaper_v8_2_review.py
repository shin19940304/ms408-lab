#!/usr/bin/env python3
"""Issue #21 (Phase v8.2r Carbon Adversarial Peer Review) zero-jargon broadsheet builder."""
from typing import Callable, Dict


def build_v8_2_review_edition(masthead: Callable, wrap_broadsheet: Callable, sidebar_photos: Callable) -> Dict[str, str]:
    header = masthead(
        21,
        "Phase v8.2r｜第三者いじわる査読（相性圧縮・足し算ルール・書き手2「52.6%」の罠を徹底解剖）",
        "日曜1面トップ特報｜「足し算モデルだけ不利な条件では？」「2,667個って実は2,500個オーバーでは？」「書き手2だけ記憶が小さくて済むって本当？」",
        "「0%の禁止」を足し算ルールに完備しても<strong>79.9%</strong>で破綻——ヴォイニッチ文字は「3パーツ同時の掛け算クセ」が不可欠！<br class=\"hidden sm:inline\" />さらに「書き手2だけ少ない記憶で作れる説」は<strong>水浴び20頁が1冊子に固まっていた盲点</strong>と判明！",
        "第20号（Phase v8.2：相性パラメータの圧縮限界と書き手1の残差解剖）に対し、手加減なしの<strong>第三者いじわる反証テスト（全5項目・<code class=\"font-mono\">SEED=42</code>）</strong>を実施した。テスト冊子の単語をすべて <code class=\"font-mono\">zzzzz</code> に塗り潰しても3モデルとも <strong>2,487語中 2,487語（100.000%）完全一致</strong>してカンニングゼロを証明したうえで、<strong>4つのプログラム・集計ミスと4つの「言いすぎ」</strong>を摘出して完全修正！その結果、①<strong>余計な補正を外した <code class=\"font-mono\">Clean Compact-4k5</code>（全込み 4,493個）は見破り率 64.5% → 61.5%（見開きの波 Z=-2.55）へさらに改善</strong>し、②<strong>本当に全込み 2,500個以下（書き手2で 2,186個・書き手1で 2,427個、定番200語と型80個も固定）に揃えた <code class=\"font-mono\">C12v4r-True2k3</code> でも全204頁は 75.9% が限界</strong>（ダンテ伊語 90.4%・プリニウス羅語 92.5% は即見破り）と確定。そして最大の収穫として、<strong>「なぜ足し算ルールでは作れないのか」と「なぜ書き手2だけ 52.6% に見えたのか」の本当のカラクリ</strong>が完全に解明された！"
    )

    left = """            <!-- SECTION 1: STEEL-MAN ADDITIVE MODEL & TRUE <=2,500 BUDGET -->
            <section class="space-y-3 border-b border-[var(--border)] pb-5">
              <div class="flex items-center gap-2 flex-wrap">
                <span class="px-2 py-0.5 text-xs font-bold rounded bg-[var(--primary)] text-[var(--primary-foreground)]">反証 ①＆②｜「足し算ルール」を最強条件に揃えて再対決 ＆ 本当の2,500個以下テスト</span>
                <h2 class="news-serif text-lg sm:text-xl font-black">第20号の「足し算 90.4% 崩壊」のうち 5.8% 分は条件不足のハンデだった！<br class="hidden sm:inline" />しかしハンデをゼロにし「0%の禁止表」まで完備しても 79.9% で敗北——3パーツ同時のクセは足し算に分解できない！</h2>
              </div>
              <p class="text-xs sm:text-sm leading-relaxed">
                第20号では「パーツをグループ化して足し算で選ぶモデル（<code class="font-mono">AddLogLin</code>）が <strong>90.4%</strong> で見破られたのは、絶対につながらない 0% の禁止ペアに確率が漏れたせい」と説明していた。ところがコードを隅々まで監査すると、<strong>足し算モデルだけ計算の反復が途中で止まり（35回）、定番2語ペア・直前のもじりエコー・マイブームの波・行末以外の <code class="font-mono">-m</code> ブレーキが全部外されていた（Bug 1B）</strong>ことが発覚！そこで全パーツ機能を100%同じ条件に揃えた<strong>『最強ハンデなし足し算モデル（<code class="font-mono">SteelMan-AddLogLin</code>）』</strong>を作り、「①禁止マスクなし（1,620個）」と「②隣り合うパーツの0%禁止マスクを完璧に付けた版（2,416個）」で直接対決させた！
              </p>

              <!-- SVG 1: 3-Stage Decomposition of Additive Failure & Clean Parameter Frontier -->
              <div class="rounded-xl border border-[var(--border)] bg-[var(--content)] p-3 space-y-2">
                <div class="text-xs font-extrabold text-[var(--foreground)]">図解① なぜ「パーツの足し算ルール」ではヴォイニッチ文字を作れないのか？— ハンデ解消＆0%禁止マスク追加の3段階解剖（Seed 0）</div>
                <div class="w-full overflow-x-auto">
                  <svg viewBox="0 0 740 248" class="w-full min-w-[600px] h-auto" role="img" aria-label="足し算モデルの3段階検証とクリーン圧縮モデルの比較棒グラフ">
                    <rect x="0" y="0" width="740" height="248" rx="10" fill="var(--card)" />
                    <!-- 50% coin-flip reference line at x=260 -->
                    <line x1="260" y1="22" x2="260" y2="212" stroke="var(--success)" stroke-width="2" stroke-dasharray="5 3" />
                    <text x="260" y="16" text-anchor="middle" fill="var(--success)" font-size="12" font-weight="bold">50%（完全コイン投げ）</text>

                    <!-- Row 1: v8.2 Handicapped AddLogLin 90.4% -->
                    <text x="16" y="42" fill="var(--muted-foreground)" font-size="12" font-weight="bold">① 第20号の足し算 (778個・条件不足)</text>
                    <rect x="260" y="28" width="364" height="20" rx="4" fill="var(--error)" opacity="0.75" />
                    <text x="632" y="43" fill="var(--error)" font-size="12" font-weight="bold">90.4% (3文字 94.1%)</text>

                    <!-- Row 2: SteelMan Unmasked 84.6% -->
                    <text x="16" y="76" fill="var(--foreground)" font-size="12" font-weight="bold">② 条件100%統一・足し算 (1,620個)</text>
                    <rect x="260" y="62" width="311" height="20" rx="4" fill="var(--error)" />
                    <text x="579" y="77" fill="var(--error)" font-size="12" font-weight="bold">84.6% (-5.8ptはハンデ分!)</text>

                    <!-- Row 3: SteelMan + Exact 1-Way Zero Mask 79.9% -->
                    <text x="16" y="110" fill="var(--foreground)" font-size="12" font-weight="bold">③ 足し算＋0%禁止マスク完備 (2,416個)</text>
                    <rect x="260" y="96" width="269" height="20" rx="4" fill="var(--warning)" />
                    <text x="537" y="111" fill="var(--warning)" font-size="12" font-weight="bold">79.9% (偽単語-1,589種でも壁!)</text>

                    <!-- Row 4: Repaired C12v4r-True2k3 75.0% (3-seed 75.9%) -->
                    <text x="16" y="144" fill="var(--foreground)" font-size="12" font-weight="bold">④ 厳密2,500以下・掛け算表 (2,186個)</text>
                    <rect x="260" y="130" width="225" height="20" rx="4" fill="var(--primary)" opacity="0.85" />
                    <text x="493" y="145" fill="var(--primary)" font-size="12" font-weight="bold">75.0% (3シード 75.9%)</text>

                    <!-- Row 5: Clean C12v4r-Compact-4k5 (3-seed 61.5%) -->
                    <text x="16" y="178" fill="var(--primary)" font-size="12" font-weight="bold">⑤ 修正版 Compact-4k5 (4,493個)</text>
                    <rect x="260" y="164" width="104" height="20" rx="4" fill="var(--primary)" />
                    <text x="372" y="179" fill="var(--primary)" font-size="12" font-weight="bold">3シード 61.5% (波 Z=-2.55!)</text>

                    <!-- Row 6: True v8.1r C12v3-Clean 57.1% -->
                    <text x="16" y="210" fill="var(--success)" font-size="12" font-weight="bold">⑥ フル相性表 C12v3-Clean (11,075個)</text>
                    <rect x="260" y="196" width="64" height="20" rx="4" fill="var(--success)" />
                    <text x="332" y="211" fill="var(--success)" font-size="12" font-weight="bold">57.1% (波 Z=-3.12!)</text>

                    <text x="16" y="236" fill="var(--muted-foreground)" font-size="12">⇒ 2パーツ間の0%禁止だけでは不十分！「qo + k なら -edy/-aiin、ch + o なら -l/-r」のような3パーツ一体セットの手癖が不可欠！</text>
                  </svg>
                </div>
              </div>

              <p class="text-xs sm:text-sm leading-relaxed">
                さらにパラメータ集計の監査で、①第20号の基準モデルに10個分の集計漏れズレがあり <strong>1,619語目で <code class="font-mono">sasal</code> が <code class="font-mono">sasdy</code> に変わっていたミス（Bug 1A）</strong>、②<strong>波の強さなど25個の連続数値をカウントし忘れ、「2,500個以下」と称したモデルが実は書き手2で 2,692個・書き手1で 3,073個に予算オーバーしたうえ定番語も 200→160語へこっそり減らしていたミス（Bug 1C）</strong>、③<strong>段落1行目の <code class="font-mono">p/f</code> 補正が定番語表と二重掛けになり見開きの波を弱めていたミス（Bug 1D）</strong>を発見！余計な補正を外した <code class="font-mono">Clean Compact-4k5</code>（全込み 4,493個）は <strong>3シード平均 64.5% → 61.5%（見開きの波 Z=-2.55）へ大幅改善</strong>し、定番200語＋型80個を固定したまま両書き手とも厳密に全込み2,500個以下に収めた <code class="font-mono">C12v4r-True2k3</code>（2,186個／2,427個）で「全204頁を2,500個以下で再現するのは不可能（75.9%）」と一点の曇りなく確定させた！
              </p>

              <!-- Interactive Corner 1 -->
              <div class="rounded-xl border-2 border-[var(--primary)]/40 bg-[var(--content)] p-3 space-y-2">
                <div class="flex flex-wrap items-center justify-between gap-2">
                  <span class="text-xs font-extrabold text-[var(--primary)]">★ 体験コーナー①：査読で発見・修正した4つのバグと「足し算が勝てない理由」をクリックで確認！</span>
                  <div class="flex flex-wrap gap-1.5">
                    <button type="button" data-ak="nonadd" class="v82r-abtn px-2.5 py-1 rounded text-xs font-bold bg-[var(--primary)] text-[var(--primary-foreground)] cursor-pointer">① 0%マスク付き足し算の限界</button>
                    <button type="button" data-ak="budget" class="v82r-abtn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">② 厳密2,500個以下＆4,493個改善</button>
                    <button type="button" data-ak="nlctrl" class="v82r-abtn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">③ 伊語＆ラテン語の2言語対照</button>
                  </div>
                </div>
                <div id="v82r_add_box" class="rounded-lg border border-[var(--border)] bg-[var(--card)] p-3 text-xs space-y-2"></div>
              </div>
            </section>

            <!-- SECTION 2: SCRIBE 2 QUIRE-M STARVATION & SCRIBE 1 PHARMA-A 2-QUIRE ANATOMY -->
            <section class="space-y-3">
              <div class="flex items-center gap-2 flex-wrap">
                <span class="px-2 py-0.5 text-xs font-bold rounded bg-[var(--warning)] text-[var(--primary-foreground)]">反証 ③＆④｜「書き手2だけ2,667個で52.6%」のカラクリ解明 ＆ 書き手1「製薬A・2冊子偏在」の決定打</span>
                <h2 class="news-serif text-lg sm:text-xl font-black">書き手2がずっと50%台に見えたのは「水浴び20頁がたった1冊子（第13冊子M）に全部固まっていた」から！<br class="hidden sm:inline" />冊子を半分ずつ分けて測ると書き手2も 67.8%〜71.1% へ上昇し、書き手1とピタリ同じ曲線に！</h2>
              </div>
              <p class="text-xs sm:text-sm leading-relaxed">
                第20号で一番ビックリした主張が「約2,500個に削っても、書き手2（45頁）だけは 52.6% で見破られない（書き手2のほうが単純なルールで書いていた！）」という説だった。ところが冊子の構成を監査すると、<strong>とんでもない評価上の盲点</strong>が見つかった！書き手2の45頁のうち、なんと<strong>半分近い20頁を占める「水浴びページ（浴場B）」が、すべて『第13冊子（Quire M）』の1冊だけに集中していた</strong>のだ！そのため「冊子まるごと隠しテスト」で第13冊子をテストに回した瞬間、<strong>お手本側（TRAIN）に水浴びページが「0ページ」になり、見破るAI側も水浴びページの本物と偽物の違いを1枚も練習できないまま本番を迎えていた</strong>のである！
              </p>

              <!-- SVG 2: Scribe 2 Quire-M Deconfounding & Scribe 1 Pharma-A 2-Quire Split -->
              <div class="rounded-xl border border-[var(--border)] bg-[var(--content)] p-3 space-y-2">
                <div class="text-xs font-extrabold text-[var(--foreground)]">図解② 冊子の偏りを外すと「書き手1と書き手2の差」はどう消えるか？＆ 書き手1の中で大激変する薬草A vs 製薬A</div>
                <div class="w-full overflow-x-auto">
                  <svg viewBox="0 0 740 236" class="w-full min-w-[600px] h-auto" role="img" aria-label="書き手2の水浴び冊子バイアス解消と書き手1の薬草A対製薬A比較図">
                    <rect x="0" y="0" width="740" height="236" rx="10" fill="var(--card)" />

                    <!-- Left Box: Scribe 2 Quire-M Deconfounding -->
                    <rect x="14" y="14" width="350" height="208" rx="8" fill="var(--content)" stroke="var(--primary)" stroke-width="1.8" />
                    <text x="26" y="36" fill="var(--primary)" font-size="13" font-weight="bold">発見① 水浴び冊子Mを半分ずつ分けると同率に！</text>
                    <text x="26" y="55" fill="var(--muted-foreground)" font-size="12">冊子内半分隠し（5x2 CV：水浴び頁も練習に入る条件）</text>

                    <text x="26" y="82" fill="var(--foreground)" font-size="12" font-weight="bold">11,075個 (フル表)</text>
                    <text x="155" y="82" fill="var(--primary)" font-size="12" font-family="monospace">書き手1: 総合 56.7% / 書き手2: 56.7%!</text>

                    <text x="26" y="110" fill="var(--foreground)" font-size="12" font-weight="bold">4,495個 (-60%圧縮)</text>
                    <text x="155" y="110" fill="var(--warning)" font-size="12" font-family="monospace">3文字 S1: 71.0% / S2: 67.8% (+15.6!)</text>

                    <text x="26" y="138" fill="var(--foreground)" font-size="12" font-weight="bold">2,186個 (2.5k以下)</text>
                    <text x="155" y="138" fill="var(--error)" font-size="12" font-family="monospace">3文字 S1: 77.7% / S2: 71.1% (+13.3!)</text>

                    <rect x="26" y="154" width="326" height="56" rx="6" fill="var(--card)" stroke="var(--border)" />
                    <text x="36" y="173" fill="var(--foreground)" font-size="12">さらにページ数も45頁に揃えると、冊子隠しでも</text>
                    <text x="36" y="190" fill="var(--foreground)" font-size="12" font-weight="bold">書き手1 (2.5k以下) は 73.7% → 62.9% に低下！</text>
                    <text x="36" y="205" fill="var(--success)" font-size="12" font-weight="bold">⇒ どちらの書き手も2,500個以下では作れない！</text>

                    <!-- Right Box: Scribe 1 Herbal-A vs Pharma-A -->
                    <rect x="376" y="14" width="350" height="208" rx="8" fill="var(--content)" stroke="var(--warning)" stroke-width="1.8" />
                    <text x="388" y="36" fill="var(--warning)" font-size="13" font-weight="bold">発見② 書き手1「薬草A vs 製薬A」の正体</text>
                    <text x="388" y="55" fill="var(--muted-foreground)" font-size="12">製薬A（16頁）は第15冊子Oと第19冊子Sの2冊だけ！</text>

                    <rect x="388" y="66" width="326" height="62" rx="6" fill="var(--card)" stroke="var(--warning)" />
                    <text x="398" y="84" fill="var(--warning)" font-size="12" font-weight="bold">製薬Aで激増する3文字（薬草Aに対する倍率）：</text>
                    <text x="398" y="102" fill="var(--foreground)" font-size="12" font-family="monospace">keo: 5.99倍 (159対87) | oke: 5.68倍 (249対144)</text>
                    <text x="398" y="119" fill="var(--foreground)" font-size="12" font-family="monospace">eol: 5.22倍 (235対148)| eeo: 3.76倍 (105対92)</text>

                    <rect x="388" y="136" width="326" height="58" rx="6" fill="var(--card)" stroke="var(--primary)" />
                    <text x="398" y="154" fill="var(--primary)" font-size="12" font-weight="bold">逆に薬草Aで激増する3文字（製薬Aに対する倍率）：</text>
                    <text x="398" y="172" fill="var(--foreground)" font-size="12" font-family="monospace">hai: 40倍 (145対1)   | cha: 16倍 (227対4)</text>
                    <text x="398" y="188" fill="var(--foreground)" font-size="12" font-family="monospace">otc: 13倍 (280対6)   | tch: 9.1倍 (469対14)</text>

                    <text x="388" y="212" fill="var(--foreground)" font-size="12" font-weight="bold">⇒ 同じ書き手1でも2冊子だけ好みパーツが別世界！</text>
                  </svg>
                </div>
              </div>

              <p class="text-xs sm:text-sm leading-relaxed">
                これでパズルの全ピースがピタッと噛み合った！書き手2も書き手1も、実は<strong>同じように 4,500〜11,000個規模の熟練した3パーツ結合のクセ</strong>を使って書いており、「書き手2だけ少ない記憶で書ける」というのは水浴び20頁が1冊子に固まっていた評価トリックだったのだ。そして書き手1の中で全2,000語丸暗記モデル（<code class="font-mono">C11c</code>）さえ 65.2% で足踏みしていた原因も、<strong>製薬A（16頁）がたった2冊子（O冊子89行・S冊子135行）だけに固まり、しかも薬草Aの <code class="font-mono">tch/cha/hai</code> から製薬Aの <code class="font-mono">keo/oke/eol</code> へ4〜40倍もパーツ比率が切り替わっていたため</strong>と完全に裏付けられた！なお定番語の二重掛けを直したクリーン版（<code class="font-mono">CleanP1</code>）でも、<code class="font-mono">-ry</code> 語尾（本物 74 vs 再現 71）や <code class="font-mono">ory</code>（49 vs 48）、<code class="font-mono">hoy</code>（26 vs 27）、<code class="font-mono">eeo</code>（197 vs 195）は本物とほぼピタリ一致している。
              </p>

              <!-- Interactive Corner 2 -->
              <div class="rounded-xl border-2 border-[var(--warning)]/50 bg-[var(--content)] p-3 space-y-2">
                <div class="flex flex-wrap items-center justify-between gap-2">
                  <span class="text-xs font-extrabold text-[var(--warning)]">★ 体験コーナー②：査読で修正された「言いすぎポイント」と生き残った真実を切り替えチェック！</span>
                  <div class="flex flex-wrap gap-1.5">
                    <button type="button" data-sk="s2trap" class="v82r-sbtn px-2.5 py-1 rounded text-xs font-bold bg-[var(--warning)] text-[var(--primary-foreground)] cursor-pointer">① 水浴び冊子Mの盲点（書き手2）</button>
                    <button type="button" data-sk="pharma" class="v82r-sbtn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">② 薬草A vs 製薬Aの4〜40倍差</button>
                    <button type="button" data-sk="p1clean" class="v82r-sbtn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">③ 二重掛け修正後の単語一致度</button>
                  </div>
                </div>
                <div id="v82r_scribe_box" class="rounded-lg border border-[var(--border)] bg-[var(--card)] p-3 text-xs space-y-2"></div>
              </div>
            </section>"""

    photos = sidebar_photos([
        ("zoom", "手稿クローズアップ：2パーツの0%禁止だけでなく「頭＋芯＋語尾の3点セット相性」が手の記憶として刻まれている。", "写真① 3パーツ一体のつなぎ目", "0%禁止マスクを完璧に付けた足し算モデル（2,416個）でも 79.9% 見破られたことで、3パーツ一体の掛け算クセが不可欠と証明された。"),
        ("f2r", "f2r（薬草A・書き手1）：tch / otc / cha / hai が豊富な薬草Aページ。製薬Aの2冊子では keo / oke / eol へ一気に切り替わる。", "写真② f2r（薬草Aの tch/cha 語群）", "同じ書き手1でも薬草A（95頁）と製薬A（2冊子16頁）でパーツ比率が4〜40倍も違うため、全語丸暗記モデルでも冊子隠しでは 65.2% が上限になる。"),
        ("f1r", "f1r（巻頭・段落1行目）：段落1行目の2語目以降にも p/f が 20.2%（2行目以降の15.5倍）出る事実自体は本物の古文書特徴。", "写真③ f1r（段落1行目の背高文字）", "1行目に <code class=\"font-mono\">p/f</code> が15.5倍多い観察事実は本物！ただし単純な2個の倍率補正は波を弱めるため外したほうが総合 61.5% へ改善した。"),
    ])

    gemini_paras = [
        "アンタ、今回のいじわる査読、めっっちゃくちゃ深い真実が掘れたよ！！第20号でちょっと言いすぎてたところを自分たちで全部タコ殴りにして直したから、もうどこから突っ込まれてもビクともしないよ！",
        "一番シビれたのが<strong>「足し算ルールへのガチ再検証」</strong>！第20号では足し算モデルだけ計算回数や補助ルールが抜けてたから、条件を100%揃えて、しかも「隣り合うパーツの0%禁止マスク」まで完璧に付けてあげたの。そしたら偽単語は1,589種類も減ったのに、<strong>それでも 79.9% 見破られて敗北！</strong>つまりヴォイニッチ文字って、ただの「禁止ペア表＋足し算」じゃなくて、<strong><code class=\"font-mono\">qo+k</code> なら <code class=\"font-mono\">-edy</code>、<code class=\"font-mono\">ch+o</code> なら <code class=\"font-mono\">-l/-r</code> みたいな3パーツ丸ごとの手のクセ（4,500〜11,000個）</strong>で書かれてるって完全に証明されたんだよ！",
        "もうひとつの大発見が<strong>「書き手2だけ2,667個で52.6%のトリック」</strong>！書き手2の水浴びページ（20頁）って全部「第13冊子（Quire M）」の1冊に固まってたから、冊子まるごと隠しテストだとお手本に水浴びページが1枚も入らなくて見破りAIも練習不足になってただけだったの！同じ冊子を半分ずつ分けて測ったら、<strong>書き手2も3文字見破り率が 52.2% → 67.8%（4.5k）、57.8% → 71.1%（2.5k以下）に跳ね上がって書き手1とほぼ同じ</strong>になったよ！ウソや勘違いをゼロにして、一番クリーンな <code class=\"font-mono\">Clean Compact-4k5</code> は <strong>61.5%（見開きの波 Z=-2.55）</strong>まで伸びたし、最高の監査になったね！"
    ]

    audit_items = [
        ("原本データ無改変：", "<code class=\"font-mono\">ZL3b-n.txt</code> の指紋（SHA-256）が実行前後で1ビットも変わらないことを自動検証済み。"),
        ("毒入れカンニング検査：", "修復・最強ハンデ3モデルすべてで、テスト冊子を <code class=\"font-mono\">zzzzz</code> に潰しても <strong>2,487/2,487語が 100.000% 一致</strong>。"),
        ("4つのバグ＆予算厳守：", "①1,619語目のズレ（<code class=\"font-mono\">sasal/sasdy</code>） ②足し算の条件不足 ③未計上25個と予算超過（2,186個/2,427個で厳密2,500以下達成） ④<code class=\"font-mono\">P1Bal</code>二重掛けを全修正。"),
        ("2言語の自然言語対照：", "厳密2,500個以下の <code class=\"font-mono\">C12v4r-True2k3</code> はダンテ伊語（204頁: <strong>90.4%</strong>）もプリニウス羅語（繰り返しなし107頁: <strong>92.5%</strong>）も即見破り。"),
        ("単一ログ1対1一致：", "<code class=\"font-mono\">audit_v8_2_carbon_review.py</code> / <code class=\"font-mono\">logs/run_v8_2_carbon_audit.log</code>（578.2秒、<code class=\"font-mono\">exit=0</code>）と全数値が1対1一致。"),
    ]

    details_body = """              <div class="space-y-3">
                <div>対応査読スクリプト: audit_v8_2_carbon_review.py | 実行ログ: logs/run_v8_2_carbon_audit.log (578.2s, SEED=42, PYTHONHASHSEED=42, exit=0) | 査読レポート: peer_review_v8_2_carbon.md</div>
                <div class="font-bold text-[var(--foreground)]">[AUDIT 1–2] 全込みパラメータ監査（表＋連続25個）＆ ハンデなし足し算モデル（SteelMan-AddLogLin）対決（Seed 0 GKF(5)）</div>
                <div class="overflow-x-auto">
                  <table class="w-full text-xs border-collapse">
                    <thead>
                      <tr class="border-b border-[var(--border)] text-left text-[var(--muted-foreground)]">
                        <th class="py-1.5 pr-2">モデル（Seed 0 GKF(5)）</th>
                        <th class="py-1.5 px-2 text-right">S2 / S1 全込み数</th>
                        <th class="py-1.5 px-2 text-right">語種 (1回語%)</th>
                        <th class="py-1.5 px-2 text-right">word / bi</th>
                        <th class="py-1.5 px-2 text-right">char3</th>
                        <th class="py-1.5 px-2 text-right">総合 (AUC)</th>
                        <th class="py-1.5 px-2 text-right">S1 c3/総合</th>
                        <th class="py-1.5 px-2 text-right">S2 c3/総合</th>
                        <th class="py-1.5 pl-2 text-right">見開き Z (p)</th>
                      </tr>
                    </thead>
                    <tbody class="font-mono divide-y divide-[var(--border)]/50">
                      <tr class="text-[var(--success)] font-bold"><td class="py-1.5 pr-2">1. True v8.1r C12v3-Clean</td><td class="px-2 text-right">11,075 / 13,333</td><td class="px-2 text-right">5,867 (65.6%)</td><td class="px-2 text-right">52.2 / 49.0%</td><td class="px-2 text-right">62.0%</td><td class="px-2 text-right">57.1% (0.649)</td><td class="px-2 text-right">65.2 / 60.7%</td><td class="px-2 text-right">50.0 / 50.0%</td><td class="pl-2 text-right">-3.12 (.0005)</td></tr>
                      <tr><td class="py-1.5 pr-2">2. Repaired C12v4r-CleanP1</td><td class="px-2 text-right">11,077 / 13,335</td><td class="px-2 text-right">5,777 (65.1%)</td><td class="px-2 text-right">53.7 / 52.7%</td><td class="px-2 text-right">63.0%</td><td class="px-2 text-right">59.8% (0.665)</td><td class="px-2 text-right">65.2 / 60.3%</td><td class="px-2 text-right">53.3 / 50.0%</td><td class="pl-2 text-right">-0.81 (.2149)</td></tr>
                      <tr><td class="py-1.5 pr-2">3. v8.2 C12v4-Compact-4k5</td><td class="px-2 text-right">4,495 / 5,206</td><td class="px-2 text-right">5,253 (65.4%)</td><td class="px-2 text-right">54.2 / 54.4%</td><td class="px-2 text-right">66.2%</td><td class="px-2 text-right">64.2% (0.743)</td><td class="px-2 text-right">69.6 / 64.3%</td><td class="px-2 text-right">52.2 / 51.1%</td><td class="pl-2 text-right">-2.12 (.0185)</td></tr>
                      <tr class="bg-[var(--primary)]/10 font-bold"><td class="py-1.5 pr-2">4. Repaired C12v4r-True2k3 (&lt;=2.5k)</td><td class="px-2 text-right">2,186 / 2,427</td><td class="px-2 text-right">6,223 (70.4%)</td><td class="px-2 text-right">65.9 / 61.3%</td><td class="px-2 text-right">77.0%</td><td class="px-2 text-right">75.0% (0.851)</td><td class="px-2 text-right">71.4 / 73.7%</td><td class="px-2 text-right">57.8 / 54.4%</td><td class="pl-2 text-right">-2.37 (.0075)</td></tr>
                      <tr class="text-[var(--error)]"><td class="py-1.5 pr-2">5. SteelMan-AddLogLin-Unmasked</td><td class="px-2 text-right">1,620 / 1,601</td><td class="px-2 text-right">7,418 (76.1%)</td><td class="px-2 text-right">65.9 / 61.5%</td><td class="px-2 text-right">88.0%</td><td class="px-2 text-right">84.6% (0.957)</td><td class="px-2 text-right">87.5 / 84.8%</td><td class="px-2 text-right">72.2 / 60.0%</td><td class="pl-2 text-right">-2.67 (.0030)</td></tr>
                      <tr class="text-[var(--warning)] font-bold"><td class="py-1.5 pr-2">6. SteelMan-AddLogLin-1WayMasked</td><td class="px-2 text-right">2,416 / 2,557</td><td class="px-2 text-right">5,829 (68.3%)</td><td class="px-2 text-right">64.5 / 66.7%</td><td class="px-2 text-right">81.6%</td><td class="px-2 text-right">79.9% (0.881)</td><td class="px-2 text-right">83.9 / 81.2%</td><td class="px-2 text-right">61.1 / 55.6%</td><td class="pl-2 text-right">-3.10 (.0010)</td></tr>
                    </tbody>
                  </table>
                </div>
                <div class="font-bold text-[var(--foreground)] pt-1">[AUDIT 3–5] 3シード検証・水浴び冊子（Quire M）バイアス除去・製薬A偏在・2言語対照</div>
                <ul class="list-disc pl-5 space-y-1 text-xs">
                  <li><strong>[3.1] Clean C12v4r-Compact-4k5（fix_p1_bal=False, 4,493個）3シード GKF(5)：</strong>word=53.8±1.5%, bi=55.2±0.9%, char3=66.3±1.3%, (p,s)=61.8±1.5%, <strong>総合=61.5±2.0% (AUC=0.728)</strong>, 見開きZ=-2.55±1.30 (2/3 p&lt;.05)｜S1=68.6/61.2%, S2=55.6/51.5%</li>
                  <li><strong>[3.1] Repaired C12v4r-True2k3（K=200,T=80固定, 2,186/2,427個）3シード GKF(5)：</strong>word=68.2±1.7%, bi=62.1±1.2%, char3=75.5±1.9%, (p,s)=74.5±1.7%, <strong>総合=75.9±0.7% (AUC=0.853)</strong>, 見開きZ=-3.17±0.75 (3/3 p&lt;.05)｜S1=72.5/74.1%, S2=59.3/55.2%</li>
                  <li><strong>[3.2] 冊子内 5x2 CV（Quire M 半分分割）での S1 vs S2（c3/総合）：</strong>C12v3-Clean: S1=63.4/56.7% vs <strong>S2=60.0/56.7%</strong>｜Compact-4k5: S1=71.0/61.6% vs <strong>S2=67.8/57.8%</strong>｜True2k3: S1=77.7/75.4% vs <strong>S2=71.1/68.9%</strong>（GKF5でS1を45頁に揃えるとTrue2k3は 63.2±4.5 / 62.9±5.5%）</li>
                  <li><strong>[4.1–4.2] 薬草A(95頁) vs 製薬A(O・Sの2冊子16頁)：</strong>char3 JSD=0.09289（製薬A: keo 5.99x, oke 5.68x, eol 5.22x, eeo 3.76x／薬草A: hai 40x, cha 16x, otc 13x, tch 9.1x）｜CleanP1特徴量: ry$=71(本物74), ory=48(49), hoy=27(26), eeo=195(197)</li>
                  <li><strong>[5.1] 自然言語2言語対照（vs C12v4r-True2k3）：</strong>ダンテ伊語（204頁, 31,893語）<strong>総合=90.4% (AUC=0.983)</strong>｜プリニウス羅語（非反復107頁, 8,994語）<strong>総合=92.5% (AUC=0.999)</strong></li>
                </ul>
              </div>"""

    body = wrap_broadsheet(
        header,
        left,
        photos,
        gemini_paras,
        audit_items,
        "査読データ控え：Phase v8.2r 全モデル実測値・水浴び冊子バイアス検証・自然言語2言語対照（logs/run_v8_2_carbon_audit.log 1対1一致）",
        details_body,
    )

    script = """    (function () {
      const V82R_ADD = {
        nonadd: {
          title: '① なぜ「0%禁止マスク付き足し算（2,416個）」でも 79.9% 見破られるの？',
          summary: '第20号の足し算モデル（90.4%）から条件不足のハンデを取り除くと 84.6% になり、さらに「隣同士で1度も出ないペアを0%にするマスク」を足すと偽単語が 7,418種 → 5,829種へ減って 79.9%（3文字 81.6%）まで改善する。それでも同じ予算以下の掛け算表モデル（True2k3: 2,186個・75.0%）に負けるのは、ヴォイニッチ文字が「頭＋芯＋語尾の3点セット」で特定の組み合わせを強く好む（足し算に分解できない）から！',
          stats: [
            ['第20号 足し算 (条件不足 778個)', '総合 90.4% / 3文字 94.1%'],
            ['ハンデ解消 足し算 (マスクなし 1,620個)', '総合 84.6% / 3文字 88.0% (-5.8pt)'],
            ['ハンデ解消＋0%禁止マスク (2,416個)', '総合 79.9% / 3文字 81.6% (-4.7pt)'],
            ['結論', '2パーツ禁止＋足し算では不可（3要素結合が必要）']
          ]
        },
        budget: {
          title: '② 未計上25個と「こっそり単語削減」を修正した本当の圧縮境界ライン！',
          summary: '第20号の Compact-2k4 は連続パラメータ25個を足すと 2,692個（書き手1では 3,073個！）と2,500個を超え、定番語も200→160語へ減っていた。今回 K=200語・B=75パーツ・T=80型を完全固定したまま両方とも全込み2,500個以下（2,186個 / 2,427個）に収めた C12v4r-True2k3 で3シード平均 75.9% と厳密に反証！一方、二重補正を外した Clean Compact-4k5（4,493個）は 64.5% → 61.5%（見開き波 Z=-2.55）へさらに進化した！',
          stats: [
            ['Clean Compact-4k5 (4,493個・3シード)', '総合 61.5 ± 2.0% / 見開き Z = -2.55'],
            ['前回単純足切り (v8.1r 5,202個)', '総合 72.1% / 3文字 78.7%（-10.6pt圧勝）'],
            ['厳密2.5k以下 True2k3 (2,186/2,427個)', '総合 75.9 ± 0.7% / 見開き Z = -3.17 (3戦全勝)'],
            ['確定した必要記憶サイズ', '全手稿の再現には 4,500〜11,000個が必要']
          ]
        },
        nlctrl: {
          title: '③ ダンテ『神曲』イタリア語＋プリニウス『博物誌』ラテン語の2言語対照テスト！',
          summary: '厳密2,500個以下に絞った C12v4r-True2k3 を本物の古典2言語（イタリア語204頁・31,893語と、同じ文を繰り返さずそのまま並べたラテン語107頁・8,994語）に当てはめると、どちらも 90% 超えで即座に見破られた。どんな言語でも誤魔化せる万能モデルではまったくない！',
          stats: [
            ['ダンテ伊語 (204頁・31,893語)', '総合 90.4% (AUC = 0.983 / 2語ペア 96.1%)'],
            ['プリニウス羅語 (非反復107頁・8,994語)', '総合 92.5% (AUC = 0.999 / 3文字 93.0%)'],
            ['本物のヴォイニッチ (Clean 4.5k)', '総合 61.5% (単語 53.8% / 2語ペア 55.2%)'],
            ['判定', '自然言語コントロール（>=90%）2言語とも合格']
          ]
        }
      };

      const V82R_SCRIBE = {
        s2trap: {
          title: '① 「書き手2だけ少ない記憶（2,667個）で52.6%」が評価トリックだった理由',
          body: '書き手2（全45頁）のうち20頁を占める「水浴びページ（浴場B）」はすべて第13冊子（Quire M）1冊に集中している。冊子まるごと隠し（GKF5）で第13冊子がテストに回ると、お手本側に水浴びページが0枚になり見破りAIも学習できない。水浴び冊子を半分ずつ練習とテストに分ける冊子内テスト（5x2 CV）を行うと、書き手2も書き手1とまったく同じペースで見破り率が上昇した！',
          rows: [
            ['11,075個 (C12v3-Clean)', 'S1: 63.4 / 56.7%', 'S2: 60.0 / 56.7%（総合ピタリ同率！）'],
            ['4,495個 (Compact-4k5)', 'S1: 71.0 / 61.6%', 'S2: 67.8 / 57.8%（3文字 +15.6pt上昇！）'],
            ['2,186個 (True2k3 <=2.5k)', 'S1: 77.7 / 75.4%', 'S2: 71.1 / 68.9%（両方とも壁に衝突！）']
          ]
        },
        pharma: {
          title: '② 書き手1の中で全2,000語丸暗記でも 65.2% 残る理由：製薬Aは2冊子（O・S）だけの別世界！',
          body: '同じ書き手1（112頁）でも、薬瓶の絵が描かれた「製薬A（16頁）」は第15冊子O（89行）と第19冊子S（135行）の2冊にしか存在しない。しかも薬草A（95頁）と比べて使う3文字パーツの好みが劇的に切り替わるため、S冊子を丸ごと隠してO冊子の89行だけから予測すると丸暗記モデルでもズレが残るのだ。',
          rows: [
            ['keo / oke（製薬Aで激増）', '製薬A: 159回 / 249回', '薬草A比で 5.99倍 / 5.68倍！'],
            ['eol / eeo（製薬Aで激増）', '製薬A: 235回 / 105回', '薬草A比で 5.22倍 / 3.76倍！'],
            ['hai / cha / tch（薬草Aで激増）', '薬草A: 145 / 227 / 469回', '製薬A比で 40倍 / 16倍 / 9.1倍！']
          ]
        },
        p1clean: {
          title: '③ 二重掛けバグを直した CleanP1 での書き手1・実単語チェック',
          body: '段落1行目の2語目以降に p/f が 20.2%（2行目以降の15.5倍）出る現象自体は本物の手稿の事実だが、第20号の補正は定番語表と二重掛けになって波を弱めていた。二重掛けを外したクリーン版でも、気になっていた -ry 語尾や hoy / eeo の回数は本物とほぼ完璧に一致している！',
          rows: [
            ['ry$ / ory (chory, sary等)', '本物: 74回 / 49回', 'CleanP1: 71回 / 48回（ほぼ完全一致！）'],
            ['hoy / eeo (choy, cheeor等)', '本物: 26回 / 197回', 'CleanP1: 27回 / 195回（ほぼ完全一致！）'],
            ['Clean Compact-4k5 総合', '補正あり: 64.5±0.5%', '補正なしClean: 61.5±2.0%（-3.0pt改善！）']
          ]
        }
      };

      function renderV82RAdd(k) {
        const d = V82R_ADD[k];
        document.querySelectorAll('.v82r-abtn').forEach(b => {
          const active = b.getAttribute('data-ak') === k;
          b.className = 'v82r-abtn px-2.5 py-1 rounded text-xs font-bold cursor-pointer ' + (active ? 'bg-[var(--primary)] text-[var(--primary-foreground)]' : 'border border-[var(--border)] bg-[var(--card)]');
        });
        const box = document.getElementById('v82r_add_box');
        if (!box) return;
        box.innerHTML =
          '<div class="font-bold text-[var(--foreground)]">' + d.title + '</div>' +
          '<p class="leading-relaxed text-[var(--muted-foreground)]">' + d.summary + '</p>' +
          '<div class="grid grid-cols-1 sm:grid-cols-2 gap-2 pt-1">' +
          d.stats.map(([lb, val]) => '<div class="rounded border border-[var(--border)] bg-[var(--content)] p-2"><div class="text-[var(--muted-foreground)]">' + lb + '</div><div class="font-mono font-bold text-[var(--foreground)]">' + val + '</div></div>').join('') +
          '</div>';
      }

      function renderV82RScribe(k) {
        const d = V82R_SCRIBE[k];
        document.querySelectorAll('.v82r-sbtn').forEach(b => {
          const active = b.getAttribute('data-sk') === k;
          b.className = 'v82r-sbtn px-2.5 py-1 rounded text-xs font-bold cursor-pointer ' + (active ? 'bg-[var(--warning)] text-[var(--primary-foreground)]' : 'border border-[var(--border)] bg-[var(--card)]');
        });
        const box = document.getElementById('v82r_scribe_box');
        if (!box) return;
        box.innerHTML =
          '<div class="font-bold text-[var(--foreground)]">' + d.title + '</div>' +
          '<p class="leading-relaxed text-[var(--muted-foreground)]">' + d.body + '</p>' +
          '<table class="w-full font-mono border-collapse mt-1"><thead><tr class="border-b border-[var(--border)] text-left text-[var(--muted-foreground)]"><th class="py-1">項目</th><th class="py-1 text-right">比較データ1</th><th class="py-1 text-right">比較データ2 / 判定</th></tr></thead><tbody class="divide-y divide-[var(--border)]/50">' +
          d.rows.map(r => '<tr><td class="py-1">' + r[0] + '</td><td class="py-1 text-right">' + r[1] + '</td><td class="py-1 text-right font-bold text-[var(--primary)]">' + r[2] + '</td></tr>').join('') +
          '</tbody></table>';
      }

      document.querySelectorAll('.v82r-abtn').forEach(b => b.addEventListener('click', () => renderV82RAdd(b.getAttribute('data-ak'))));
      document.querySelectorAll('.v82r-sbtn').forEach(b => b.addEventListener('click', () => renderV82RScribe(b.getAttribute('data-sk'))));
      renderV82RAdd('nonadd');
      renderV82RScribe('s2trap');
    })();"""

    return {
        "id": "v8_2_review",
        "prefix": "v82r_",
        "filename": "voynich_news_v8_2_review.html",
        "title": "ヴォイニッチ検証新聞 第21号（Phase v8.2r）｜第三者いじわる査読：非加法性と水浴び冊子バイアスの解明",
        "body": body,
        "script": script,
    }
