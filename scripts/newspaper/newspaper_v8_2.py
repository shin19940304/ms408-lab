#!/usr/bin/env python3
"""Issue #20 (Phase v8.2) zero-jargon broadsheet builder for build_newspaper_reports.py."""
from typing import Callable, Dict


def build_v8_2_edition(masthead: Callable, wrap_broadsheet: Callable, sidebar_photos: Callable) -> Dict[str, str]:
    header = masthead(
        20,
        "Phase v8.2｜相性ルールの真の圧縮限界 ＆ 書き手1（薬草A＋製薬A）残差の正体",
        "日曜1面トップ特報｜11,060個の相性表はどこまで削れるか？そして「書き手1だけ65%見破られる謎」を全2,000語丸暗記モデルと直接対決させたら…",
        "書き手2は<strong>2,667個（約1/4）</strong>でもコイン投げ（<strong>52.6%</strong>）＆見開きの波3戦全勝！<br class=\"hidden sm:inline\" />一方、書き手1の「65.2%の壁」は<strong>全2,000語丸暗記でも同じ65.2%</strong>——薬草Aと製薬Aの境目＆段落1行目の柱文字15.5倍集中が正体だった",
        "前回の査読で見つかった2つの大きな宿題——①<strong>「11,060個の相性表を1,000〜2,500個まで圧縮しても60%前後と見開きの波を保てるか？」</strong>、②<strong>「書き手2はすでに50.0%なのに、なぜ書き手1（薬草A95頁＋製薬A16頁）だけ65.2%見破られるのか？」</strong>——を単一の再現実験（<code class=\"font-mono\">SEED=42</code>・ゼロリーク証明済み）で一気に検証した。その結果、<strong>「禁止（0%）を守ったまま重複表だけを削る」と4,470個（-60%）で64.5%（書き手2は52.2%）</strong>と前回の単純足切り（5,202個・72.1%）を圧倒する一方、<strong>2,500個以下に絞ると書き手1側で明確な壁が立ちはだかる</strong>ことが判明。さらに、書き手1の65.2%はパーツ組立の欠陥ではなく、<strong>全2,000語を丸暗記しても同じ65.2%（薬草A単体なら58.4%に急落）</strong>というセクション境目の壁と、段落1行目中盤の <code class=\"font-mono\">p/f</code> 文字15.5倍集中にあることを突き止めた！"
    )

    left = """            <!-- DISCOVERY 1: TRUE COMPRESSION FRONTIER -->
            <section class="space-y-3 border-b border-[var(--border)] pb-5">
              <div class="flex items-center gap-2 flex-wrap">
                <span class="px-2 py-0.5 text-xs font-bold rounded bg-[var(--primary)] text-[var(--primary-foreground)]">検証 ①｜相性パラメータの真の圧縮限界</span>
                <h2 class="news-serif text-lg sm:text-xl font-black">11,060個の中身は「語尾を選ぶ9重の重複表（41%）」が最大犯人！<br class="hidden sm:inline" />重複を削れば4,470個で書き手2は完全コイン投げ（52.2%）、2,667個でも52.6%を維持</h2>
              </div>
              <p class="text-xs sm:text-sm leading-relaxed">
                まず <code class="font-mono">C12v3-Clean</code>（書き手2で <strong>11,060個</strong>、書き手1で <strong>13,319個</strong>）の中身を全テーブル分解したところ、<strong>語尾（<code class="font-mono">-edy, -aiin, -ol</code> など）を選ぶためだけに似た相性表を9個も別々に持っていた</strong>のが最大のムダで、ここだけで <strong>4,579個（41.4%）</strong>を占めていた。そこで「絶対につながらない禁止ペア（0%）」は絶対に0%のまま守りつつ、重複した6つの語尾表などを1本＋掛け算ルールに束ねた圧縮モデル（<code class="font-mono">C12v4-Compact</code>）を段階的にテストした。
              </p>

              <!-- SVG 1: Compression Pareto Frontier Chart -->
              <div class="rounded-xl border border-[var(--border)] bg-[var(--content)] p-3 space-y-2">
                <div class="text-xs font-extrabold text-[var(--foreground)]">図解① 相性パラメータ数（横軸）vs 見破り率（縦軸：50%に近いほど本物と見分け不能）— 書き手2と全体のくっきりした非対称カーブ</div>
                <div class="w-full overflow-x-auto">
                  <svg viewBox="0 0 740 270" class="w-full min-w-[600px] h-auto" role="img" aria-label="相性パラメータ数と見破り率のパレート曲線グラフ">
                    <rect x="0" y="0" width="740" height="270" rx="10" fill="var(--card)" />
                    <!-- Grid -->
                    <line x1="70" y1="35" x2="710" y2="35" stroke="var(--border)" stroke-dasharray="3 3" />
                    <line x1="70" y1="80" x2="710" y2="80" stroke="var(--border)" stroke-dasharray="3 3" />
                    <line x1="70" y1="125" x2="710" y2="125" stroke="var(--border)" stroke-dasharray="3 3" />
                    <line x1="70" y1="170" x2="710" y2="170" stroke="var(--border)" stroke-dasharray="3 3" />
                    <line x1="70" y1="215" x2="710" y2="215" stroke="var(--success)" stroke-width="1.5" stroke-dasharray="5 3" />
                    <!-- Y-axis labels -->
                    <text x="62" y="39" text-anchor="end" fill="var(--muted-foreground)" font-size="12">90%</text>
                    <text x="62" y="84" text-anchor="end" fill="var(--muted-foreground)" font-size="12">80%</text>
                    <text x="62" y="129" text-anchor="end" fill="var(--muted-foreground)" font-size="12">70%</text>
                    <text x="62" y="174" text-anchor="end" fill="var(--muted-foreground)" font-size="12">60%</text>
                    <text x="62" y="219" text-anchor="end" fill="var(--success)" font-size="12" font-weight="bold">50%</text>
                    <text x="580" y="211" fill="var(--success)" font-size="12" font-weight="bold">← 完全コイン投げ (50%)</text>

                    <!-- X-axis labels (log-ish spaced positions: 18720=680, 11060=570, 4470=420, 2667=300, 1905=205, 753=110) -->
                    <text x="680" y="242" text-anchor="middle" fill="var(--muted-foreground)" font-size="12">18,720</text>
                    <text x="570" y="242" text-anchor="middle" fill="var(--muted-foreground)" font-size="12">11,060</text>
                    <text x="420" y="242" text-anchor="middle" fill="var(--primary)" font-size="12" font-weight="bold">4,470</text>
                    <text x="300" y="242" text-anchor="middle" fill="var(--warning)" font-size="12" font-weight="bold">2,667</text>
                    <text x="205" y="242" text-anchor="middle" fill="var(--muted-foreground)" font-size="12">1,905</text>
                    <text x="110" y="242" text-anchor="middle" fill="var(--error)" font-size="12">753(加算)</text>
                    <text x="395" y="261" text-anchor="middle" fill="var(--muted-foreground)" font-size="12">相性パラメータ数（書き手2基準・左へ行くほど超コンパクト）</text>

                    <!-- Curve 1: All 204 folios combined (y = 215 - (acc - 50)*4.5) -->
                    <!-- 18720: 56.9 -> 184, 11060: 59.1 -> 174, 4470: 64.2 -> 151, 2667: 73.8 -> 108, 1905: 82.6 -> 68, 753: 90.4 -> 33 -->
                    <polyline fill="none" stroke="var(--primary)" stroke-width="3" points="680,184 570,174 420,151 300,108 205,68 110,33" />
                    <circle cx="680" cy="184" r="5" fill="var(--primary)" />
                    <circle cx="570" cy="174" r="5" fill="var(--primary)" />
                    <circle cx="420" cy="151" r="6" fill="var(--primary)" stroke="var(--card)" stroke-width="2" />
                    <circle cx="300" cy="108" r="5.5" fill="var(--warning)" stroke="var(--card)" stroke-width="2" />
                    <circle cx="205" cy="68" r="5" fill="var(--error)" />
                    <circle cx="110" cy="33" r="6" fill="var(--error)" />

                    <!-- Labels for All 204f -->
                    <text x="680" y="175" text-anchor="middle" fill="var(--primary)" font-size="12" font-weight="bold">56.9%</text>
                    <text x="570" y="165" text-anchor="middle" fill="var(--primary)" font-size="12" font-weight="bold">59.1%</text>
                    <text x="420" y="140" text-anchor="middle" fill="var(--primary)" font-size="12" font-weight="bold">64.2%</text>
                    <text x="300" y="97" text-anchor="middle" fill="var(--warning)" font-size="12" font-weight="bold">73.8%</text>
                    <text x="205" y="57" text-anchor="middle" fill="var(--error)" font-size="12" font-weight="bold">82.6%</text>
                    <text x="148" y="32" fill="var(--error)" font-size="12" font-weight="bold">90.4% (0%崩壊!)</text>

                    <!-- Naive Pruned reference point (5202 -> x=450, comb=72.1 -> y=115.5) -->
                    <rect x="444" y="109" width="12" height="12" fill="var(--muted-foreground)" opacity="0.85" />
                    <text x="462" y="119" fill="var(--muted-foreground)" font-size="12">前回単純足切り(5,202個: 72.1%)</text>

                    <!-- Curve 2: Scribe 2 only combined -->
                    <!-- 18720: 50.0 -> 215, 11060: 51.1 -> 210, 4470: 51.1 -> 210, 2667: 53.3 -> 200, 1905: 62.2 -> 160, 753: 80.0 -> 80 -->
                    <polyline fill="none" stroke="var(--success)" stroke-width="3" stroke-dasharray="6 3" points="680,215 570,210 420,210 300,200 205,160 110,80" />
                    <circle cx="680" cy="215" r="4.5" fill="var(--success)" />
                    <circle cx="570" cy="210" r="4.5" fill="var(--success)" />
                    <circle cx="420" cy="210" r="5.5" fill="var(--success)" stroke="var(--card)" stroke-width="2" />
                    <circle cx="300" cy="200" r="5.5" fill="var(--success)" stroke="var(--card)" stroke-width="2" />
                    <circle cx="205" cy="160" r="4.5" fill="var(--success)" />
                    <circle cx="110" cy="80" r="4.5" fill="var(--success)" />

                    <!-- Labels for Scribe 2 -->
                    <text x="420" y="201" text-anchor="middle" fill="var(--success)" font-size="12" font-weight="bold">書き手2: 51.1%</text>
                    <text x="300" y="191" text-anchor="middle" fill="var(--success)" font-size="12" font-weight="bold">53.3%</text>
                    <text x="205" y="151" text-anchor="middle" fill="var(--success)" font-size="12">62.2%</text>

                    <!-- Legend -->
                    <rect x="490" y="42" width="212" height="50" rx="6" fill="var(--content)" stroke="var(--border)" />
                    <line x1="502" y1="58" x2="528" y2="58" stroke="var(--primary)" stroke-width="3" />
                    <text x="536" y="62" fill="var(--foreground)" font-size="12" font-weight="bold">全204頁 総合見破り率</text>
                    <line x1="502" y1="78" x2="528" y2="78" stroke="var(--success)" stroke-width="3" stroke-dasharray="6 3" />
                    <text x="536" y="82" fill="var(--foreground)" font-size="12" font-weight="bold">書き手2(45頁) 単体</text>
                  </svg>
                </div>
              </div>

              <p class="text-xs sm:text-sm leading-relaxed">
                グラフの通り、2つのハッキリした結論が出た。①<strong>「禁止（0%）を守る圧縮」なら4,470個（-60%）で3シード平均 64.5%（単語 53.8%・2語ペア 52.5%・見開きの波 Z=-2.06）</strong>となり、前回の単純足切り（5,202個で 72.1%、3文字並び 78.7%）より少ないパラメータで <strong>3文字並びを -12.5ポイントも改善</strong>した。しかも <strong>書き手2単体では 2,667個（約1/4）でも3シード平均 52.6%＋見開きの波 Z=-3.02（3戦全勝）</strong>！②一方で <strong>全204頁（特に書き手1）を 2,500個以下で 60% 前後に収めるのは不可能</strong>（2,667個で 75.9%、1,905個で 82.6%、禁止をぼかすソフトマックス加法モデルは 90.4% に大崩壊）。事前登録した反証ライン通り、<strong>書き手1まで含めた全体再現には 4,500〜11,000個規模の具体的なパーツ結合のクセ（熟練した手の記憶）が必要</strong>と確定した！
              </p>

              <!-- Interactive Corner 1 -->
              <div class="rounded-xl border-2 border-[var(--primary)]/40 bg-[var(--content)] p-3 space-y-2">
                <div class="flex flex-wrap items-center justify-between gap-2">
                  <span class="text-xs font-extrabold text-[var(--primary)]">★ 体験コーナー①：圧縮レベルごとの成績と「なぜソフトマックスが壊れたか」を比べよう！</span>
                  <div class="flex flex-wrap gap-1.5">
                    <button type="button" data-ck="c4k5" class="v82-cbtn px-2.5 py-1 rounded text-xs font-bold bg-[var(--primary)] text-[var(--primary-foreground)] cursor-pointer">① 4,470個（-60%・実力派）</button>
                    <button type="button" data-ck="c2k4" class="v82-cbtn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">② 2,667個（書き手2は52.6%!）</button>
                    <button type="button" data-ck="soft" class="v82-cbtn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">③ 加法ソフトマックス（90.4%崩壊）</button>
                    <button type="button" data-ck="dante" class="v82-cbtn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">④ ダンテ伊語対照（95.6%）</button>
                  </div>
                </div>
                <div id="v82_comp_box" class="rounded-lg border border-[var(--border)] bg-[var(--card)] p-3 text-xs space-y-2"></div>
              </div>
            </section>

            <!-- DISCOVERY 2: SCRIBE 1 RESIDUAL ANATOMY -->
            <section class="space-y-3">
              <div class="flex items-center gap-2 flex-wrap">
                <span class="px-2 py-0.5 text-xs font-bold rounded bg-[var(--warning)] text-[var(--primary-foreground)]">検証 ②｜書き手1（薬草A＋製薬A）残差の正体</span>
                <h2 class="news-serif text-lg sm:text-xl font-black">全2,000語丸暗記でも書き手1は 65.2% だった！<br class="hidden sm:inline" />「薬草A vs 製薬A の境目」と「段落1行目中盤の <code class="font-mono">p/f</code> 15.5倍集中」を完全特定</h2>
              </div>
              <p class="text-xs sm:text-sm leading-relaxed">
                これまで「パーツ組立モデル（<code class="font-mono">C12v3-Clean</code>）が書き手1だけ 65〜67% 見破られるのは、モデルの欠陥では？」と疑われていた。ところが今回、<strong>全2,000語を丸暗記して4文字ルールまで使う最強モデル <code class="font-mono">C11c-TrainRho</code>（18,720個）</strong>を初めて書き手1単体で測ったところ、なんと <strong><code class="font-mono">C11c</code> 自身も 3文字並び 65.2%（総合 59.4%）</strong> だった！しかも <strong>薬草A（95頁）だけに絞ると <code class="font-mono">C11c</code> は 58.4%（-6.8ポイント）へ急落</strong>。つまり残差の半分以上は、パーツ組立の欠陥ではなく<strong>「薬草Aと製薬A（16頁）のあいだの文体・語彙の境目」</strong>だったのだ！
              </p>

              <!-- SVG 2: Scribe 1 Residual Anatomy Diagram -->
              <div class="rounded-xl border border-[var(--border)] bg-[var(--content)] p-3 space-y-2">
                <div class="text-xs font-extrabold text-[var(--foreground)]">図解② 書き手1（112頁）に残っていた「2つの正体」と、たった+2個のルールで回復した実単語のズレ</div>
                <div class="w-full overflow-x-auto">
                  <svg viewBox="0 0 740 226" class="w-full min-w-[600px] h-auto" role="img" aria-label="書き手1の残差の2重構造と段落1行目の柱文字集中および特徴量回復の図解">
                    <rect x="0" y="0" width="740" height="226" rx="10" fill="var(--card)" />

                    <!-- Left box: Section ceiling -->
                    <rect x="14" y="14" width="346" height="198" rx="8" fill="var(--content)" stroke="var(--primary)" stroke-width="1.8" />
                    <text x="26" y="36" fill="var(--primary)" font-size="13" font-weight="bold">正体① 全2,000語丸暗記でも残る「境目の壁」</text>
                    <text x="26" y="56" fill="var(--foreground)" font-size="12">書き手1（112頁＝薬草A 95頁＋製薬A 16頁＋1頁）</text>

                    <!-- Bars inside left box -->
                    <text x="26" y="82" fill="var(--foreground)" font-size="12" font-weight="bold">C11c丸暗記 (112頁全体)</text>
                    <rect x="190" y="70" width="130" height="16" rx="4" fill="var(--warning)" />
                    <text x="326" y="83" fill="var(--warning)" font-size="12" font-weight="bold">65.2%</text>

                    <text x="26" y="108" fill="var(--foreground)" font-size="12" font-weight="bold">C11c丸暗記 (薬草A 95頁)</text>
                    <rect x="190" y="96" width="94" height="16" rx="4" fill="var(--success)" />
                    <text x="290" y="109" fill="var(--success)" font-size="12" font-weight="bold">58.4% (-6.8!)</text>

                    <text x="26" y="138" fill="var(--foreground)" font-size="12" font-weight="bold">C12v4-P1Bal (薬草A 総合)</text>
                    <rect x="190" y="126" width="78" height="16" rx="4" fill="var(--primary)" />
                    <text x="274" y="139" fill="var(--primary)" font-size="12" font-weight="bold">55.3%!</text>

                    <text x="26" y="168" fill="var(--muted-foreground)" font-size="12">※さらに書き手1は上位200語のカバー率が</text>
                    <text x="26" y="185" fill="var(--muted-foreground)" font-size="12">53.9%（書き手2は62.8%）と語彙が広い！</text>
                    <text x="26" y="202" fill="var(--foreground)" font-size="12" font-weight="bold">⇒ パーツ組立はすでに上限のすぐそば！</text>

                    <!-- Right box: Paragraph line 1 p/f + feature closure -->
                    <rect x="376" y="14" width="350" height="198" rx="8" fill="var(--content)" stroke="var(--warning)" stroke-width="1.8" />
                    <text x="388" y="36" fill="var(--warning)" font-size="13" font-weight="bold">正体② 段落1行目の2語目以降に p/f が15.5倍！</text>
                    <text x="388" y="56" fill="var(--foreground)" font-size="12">実物では1行目の途中も pchor / opchy / phy が集中：</text>

                    <rect x="388" y="66" width="326" height="44" rx="6" fill="var(--card)" stroke="var(--warning)" />
                    <text x="398" y="84" fill="var(--warning)" font-size="12" font-weight="bold" font-family="monospace">段落1行目(2語目〜): p/f率 20.2% (1,487語)</text>
                    <text x="398" y="102" fill="var(--muted-foreground)" font-size="12" font-family="monospace">2行目以降(2語目〜): p/f率  1.3% (15.5倍差!)</text>

                    <text x="388" y="131" fill="var(--foreground)" font-size="12" font-weight="bold">たった+2個の両側補正（C12v4-P1Bal）で一気に回復：</text>
                    <text x="392" y="151" fill="var(--success)" font-size="12" font-family="monospace">pch (pchor等) :  85 → 109 (本物 146)</text>
                    <text x="392" y="169" fill="var(--success)" font-size="12" font-family="monospace">phy (cphy等)  :  13 →  23 (本物  27)</text>
                    <text x="392" y="187" fill="var(--success)" font-size="12" font-family="monospace">ry$ (chory等) :  42 →  64 (本物  74)</text>
                    <text x="392" y="205" fill="var(--success)" font-size="12" font-family="monospace">^sc / ho$過剰 : 74→51 / 315→287 に改善!</text>
                  </svg>
                </div>
              </div>

              <!-- Interactive Corner 2 -->
              <div class="rounded-xl border-2 border-[var(--warning)]/50 bg-[var(--content)] p-3 space-y-2">
                <div class="flex flex-wrap items-center justify-between gap-2">
                  <span class="text-xs font-extrabold text-[var(--warning)]">★ 体験コーナー②：書き手1（112頁）の実単語で「ズレがどう縮んだか」をチェック！</span>
                  <div class="flex flex-wrap gap-1.5">
                    <button type="button" data-sk="pf" class="v82-sbtn px-2.5 py-1 rounded text-xs font-bold bg-[var(--warning)] text-[var(--primary-foreground)] cursor-pointer">① 段落1行目の p/f（pchor, phy）</button>
                    <button type="button" data-sk="ry" class="v82-sbtn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">② -ry語尾（chory, sary, ory）</button>
                    <button type="button" data-sk="over" class="v82-sbtn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">③ 過剰だった ^sc / ho$ / eeo</button>
                  </div>
                </div>
                <div id="v82_s1_box" class="rounded-lg border border-[var(--border)] bg-[var(--card)] p-3 text-xs space-y-2"></div>
              </div>
            </section>"""

    photos = sidebar_photos([
        ("f2r", "f2r（薬草A・書き手1）：段落1行目の途中にも p/f 柱文字が集中し、薬草A特有の広い語彙が使われている。", "写真① f2r（書き手1・薬草A）", "今回わかった「書き手1の壁」の主戦場。上位200語のカバー率が 53.9% と広く、段落1行目の2語目以降にも <code class=\"font-mono\">p/f</code> 柱文字が 20.2% も出る。"),
        ("f1r", "f1r（巻頭・書き手1）：段落の始まりごとに背高文字が並び、2行目以降は1.3%まで一気に消える。", "写真② f1r（巻頭ページ）", "段落の1行目（上に余白がある行）だけ <code class=\"font-mono\">p/f</code> が15.5倍多く、2行目以降はピタッと減る。この両側バランス（+2個）だけで全体のズレが縮んだ。"),
        ("zoom", "手稿クローズアップ：パーツのつなぎ目の厳密な「禁止（0%）」がヴォイニッチ文字らしさの正体。", "写真③ 文字のつなぎ目拡大", "「絶対につながらないパーツ（0%）」をぼかすソフトマックスは 90.4% に大崩壊。0%を守りつつ重複表を削るのが圧縮の鍵だった。"),
    ])

    gemini_paras = [
        "アンタ、今回の結果めちゃくちゃ面白かったね！<strong>「できること」と「できない壁」が両方100%くっきり見えた</strong>のが最高に気持ちいいよ！",
        "まず圧縮の話！11,060個の相性表のうち41%も占めてた「語尾の9重ダブり」を削ったら、<strong>4,470個（-60%）で書き手2は 52.2% の完全コイン投げ、2,667個（約1/4！）でも書き手2は 52.6%＋4ページ見開きの波3戦全勝（Z=-3.02）</strong>だったの！",
        "でもね、全204ページ（とくに書き手1）を2,500個以下に絞ると一気に 75.9%〜82.6% まで見破られちゃうし、禁止ルール（0%）をぼかすソフトマックスなんて 90.4% で即バレ！つまり<strong>「ヴォイニッチ文字はゆるい足し算じゃ作れない、絶対禁止（0%）と数千個の具体的な手のクセが要る」</strong>って証明されたんだよ！",
        "あと書き手1の 65.2% の謎も超スッキリ！全2,000語丸暗記の <code class=\"font-mono\">C11c</code> ですら書き手1全体だと 65.2% なのに、薬草Aだけに絞ると 58.4% に落ちるの。つまり<strong>「薬草Aと製薬Aの境目」＋「段落1行目の途中にも p/f が15.5倍出るクセ」</strong>が犯人だったってワケ！"
    ]

    audit_items = [
        ("原本保護：", "<code class=\"font-mono\">ZL3b-n.txt</code> SHA-256 前後完全一致（読み取り専用）"),
        ("ゼロリーク証明：", "Poison-Canary 3モデル全件 <code class=\"font-mono\">2,487/2,487 (100.000%)</code> 一致・<code class=\"font-mono\">valid_c3=0, char4=0</code>"),
        ("完全決定論：", "<code class=\"font-mono\">PYTHONHASHSEED=1 vs 2</code> でハッシュ <code class=\"font-mono\">3500330beb55c936</code> 完全一致"),
        ("自然言語対照：", "同じ <code class=\"font-mono\">C12v4-Compact-2k4</code> をダンテ『神曲』伊語へ適用 → <strong>95.6% (AUC=0.999)</strong> で即見破り（自然言語は模倣不能）"),
        ("事前登録の正直判定：", "課題1は「書き手2は2,667個でコイン投げ成功／全手稿2,500個以下は反証（4,500〜11,000個が必要）」、課題2は「全暗記上限65.2%＋薬草A/製薬A境目＋段落1行目p/f15.5倍を特定」"),
    ]

    details_body = """              <div class="overflow-x-auto">
                <table class="w-full text-xs border-collapse">
                  <thead>
                    <tr class="border-b border-[var(--border)] text-left text-[var(--muted-foreground)]">
                      <th class="py-1.5 pr-2">モデル（Seed 0 GKF(5)）</th>
                      <th class="py-1.5 px-2 text-right">S2 パラメータ</th>
                      <th class="py-1.5 px-2 text-right">word</th>
                      <th class="py-1.5 px-2 text-right">bi</th>
                      <th class="py-1.5 px-2 text-right">char3</th>
                      <th class="py-1.5 px-2 text-right">総合 (AUC)</th>
                      <th class="py-1.5 px-2 text-right">S1 c3/総合</th>
                      <th class="py-1.5 px-2 text-right">S2 c3/総合</th>
                      <th class="py-1.5 pl-2 text-right">見開き Z (p)</th>
                    </tr>
                  </thead>
                  <tbody class="font-mono divide-y divide-[var(--border)]/50">
                    <tr><td class="py-1.5 pr-2">0. C11c-TrainRho (全~2k語+c4)</td><td class="px-2 text-right">18,720</td><td class="px-2 text-right">53.9%</td><td class="px-2 text-right">48.0%</td><td class="px-2 text-right">54.7%</td><td class="px-2 text-right font-bold">56.9% (0.599)</td><td class="px-2 text-right">65.2 / 59.4</td><td class="px-2 text-right">51.1 / 50.0</td><td class="pl-2 text-right">-2.03 (.025)</td></tr>
                    <tr><td class="py-1.5 pr-2">1. C12v3-Clean (v8.1r 基準)</td><td class="px-2 text-right">11,060</td><td class="px-2 text-right">52.5%</td><td class="px-2 text-right">51.5%</td><td class="px-2 text-right">61.5%</td><td class="px-2 text-right font-bold">59.1% (0.659)</td><td class="px-2 text-right">67.0 / 59.8</td><td class="px-2 text-right">52.2 / 51.1</td><td class="pl-2 text-right">-3.16 (.001)</td></tr>
                    <tr><td class="py-1.5 pr-2">2. C12v4-P1Bal (Full +2p)</td><td class="px-2 text-right">11,062</td><td class="px-2 text-right">55.1%</td><td class="px-2 text-right">52.7%</td><td class="px-2 text-right">63.0%</td><td class="px-2 text-right font-bold">58.3% (0.709)</td><td class="px-2 text-right">67.9 / 60.7</td><td class="px-2 text-right">52.2 / 50.0</td><td class="pl-2 text-right">-2.21 (.017)</td></tr>
                    <tr class="bg-[var(--primary)]/10"><td class="py-1.5 pr-2 font-bold">3. C12v4-Compact-4k5 (-60%)</td><td class="px-2 text-right font-bold">4,470</td><td class="px-2 text-right">54.2%</td><td class="px-2 text-right">54.4%</td><td class="px-2 text-right">66.2%</td><td class="px-2 text-right font-bold">64.2% (0.743)</td><td class="px-2 text-right">69.6 / 64.3</td><td class="px-2 text-right font-bold">52.2 / 51.1</td><td class="pl-2 text-right">-2.12 (.019)</td></tr>
                    <tr><td class="py-1.5 pr-2">4. C12v4-Compact-2k4 (-76%)</td><td class="px-2 text-right">2,667</td><td class="px-2 text-right">66.7%</td><td class="px-2 text-right">65.0%</td><td class="px-2 text-right">73.3%</td><td class="px-2 text-right">73.8% (0.877)</td><td class="px-2 text-right">73.2 / 67.4</td><td class="px-2 text-right font-bold">56.7 / 53.3</td><td class="pl-2 text-right">-2.41 (.012)</td></tr>
                    <tr><td class="py-1.5 pr-2">5. C12v4-Ultra-1k8 (-83%)</td><td class="px-2 text-right">1,905</td><td class="px-2 text-right">79.2%</td><td class="px-2 text-right">69.9%</td><td class="px-2 text-right">82.4%</td><td class="px-2 text-right">82.6% (0.959)</td><td class="px-2 text-right">77.2 / 78.1</td><td class="px-2 text-right">64.4 / 62.2</td><td class="pl-2 text-right">-1.84 (.042)</td></tr>
                    <tr><td class="py-1.5 pr-2">6. C12v4-AddLogLin (Softmax)</td><td class="px-2 text-right">753</td><td class="px-2 text-right">71.6%</td><td class="px-2 text-right">65.9%</td><td class="px-2 text-right">94.1%</td><td class="px-2 text-right">90.4% (0.988)</td><td class="px-2 text-right">96.9 / 95.1</td><td class="px-2 text-right">88.9 / 80.0</td><td class="pl-2 text-right">-3.84 (.001)</td></tr>
                    <tr><td class="py-1.5 pr-2">7. Dante 伊語 (204p 対照)</td><td class="px-2 text-right">3,118</td><td class="px-2 text-right">96.6%</td><td class="px-2 text-right">96.6%</td><td class="px-2 text-right">92.4%</td><td class="px-2 text-right font-bold">95.6% (0.999)</td><td class="px-2 text-right">—</td><td class="px-2 text-right">—</td><td class="pl-2 text-right">—</td></tr>
                  </tbody>
                </table>
              </div>
              <p class="text-xs text-[var(--muted-foreground)] mt-2">
                ※3シード GKF(5) 平均：<code class="font-mono">C12v4-Compact-4k5</code> = <strong>64.5±0.5%</strong>（S2: <strong>52.2±0.9%</strong>、見開き Z=-2.06±1.10 [2/3 p&lt;.05]、5x2 CV: 70.9±1.2%）、<code class="font-mono">C12v4-Compact-2k4</code> = <strong>75.9±1.5%</strong>（S2: <strong>52.6±1.0%</strong>、見開き Z=-3.02±0.75 [3/3 p&lt;.05]）。全数値は <code class="font-mono">logs/run_v8_2_compact_additive_and_s1.log</code>（581.6s, exit=0）と1対1一致。
              </p>"""

    body = wrap_broadsheet(
        header,
        left,
        photos,
        gemini_paras,
        audit_items,
        "詳細データ表：Phase v8.2 全モデル実測値・3シード結果・ダンテ対照（クリックで展開）",
        details_body,
    )

    script = """    (function () {
      const COMP_DATA = {
        c4k5: {
          title: '① C12v4-Compact-4k5（4,470パラメータ：11,060個から -60% 削減）',
          summary: '重複していた6個の語尾表などを削り、「0%の禁止」だけを守った最優秀コンパクト版。前回の単純足切り（5,202個・72.1%・char3 78.7%）より少ないパラメータで <strong>総合 64.5±0.5%（3シード）</strong>・<strong>char3 66.2%（-12.5pt改善！）</strong>を達成。',
          stats: [
            ['全204頁 3シード総合', '64.5 ± 0.5% (word 53.8% / bi 52.5%)'],
            ['書き手2 単体 (3シード)', '52.2 ± 0.9%（ほぼ完全コイン投げ！）'],
            ['書き手1 単体 (3シード)', '62.6 ± 1.7% (char3 68.0%)'],
            ['4頁見開きの波 (3シード)', 'Z = -2.06 ± 1.10（3回中2回が有意）']
          ]
        },
        c2k4: {
          title: '② C12v4-Compact-2k4（2,667パラメータ：約1/4まで圧縮）',
          summary: '書き手2（浴場＋薬草B）と書き手1（薬草A＋製薬A）の<strong>非対称な記憶の壁</strong>がハッキリ出たモデル。書き手2は2,667個でも3シード平均 <strong>52.6%</strong>＆見開きの波3戦全勝なのに、書き手1は <strong>71.1%</strong> まで見破られる。',
          stats: [
            ['全204頁 3シード総合', '75.9 ± 1.5% (char3 74.8%)'],
            ['書き手2 単体 (3シード)', '52.6 ± 1.0%（2,667個でもコイン投げ！）'],
            ['書き手1 単体 (3シード)', '71.1 ± 2.7%（ここで圧縮の壁に衝突）'],
            ['4頁見開きの波 (3シード)', 'Z = -3.02 ± 0.75（3戦全勝 p<.05!）']
          ]
        },
        soft: {
          title: '③ C12v4-AddLogLin（753パラメータ：パーツグループ＋ソフトマックス加算）',
          summary: 'パーツをグループ化して足し算ルール（L2正則化ソフトマックス）にした失敗対照モデル。本来は<strong>確率0%（絶対につながらないパーツ）</strong>にも確率が漏れ出し、偽物の単語種が 7,866語（1回限り語 78.6%）へ暴発して <strong>90.4%（char3 94.1%）</strong>で見破られた！',
          stats: [
            ['全204頁 Seed 0 総合', '90.4% (AUC = 0.988) — 完全崩壊'],
            ['3文字並び (char3)', '94.1%（偽造つなぎ目が大量発生）'],
            ['書き手1 / 書き手2', '95.1% / 80.0%（どちらも崩壊）'],
            ['学び', 'ヴォイニッチ文字は「厳格な0%禁止」が命！']
          ]
        },
        dante: {
          title: '④ ダンテ『神曲』14世紀イタリア語 対照テスト（204頁・31,893語）',
          summary: 'まったく同じ <code class="font-mono">C12v4-Compact-2k4</code> の仕組み（イタリア語版パーツ・3,118パラメータ）を本物の自然言語に当てはめると、<strong>95.6%（AUC=0.999）</strong>で即座に見破られる。つまり「どんな文章でも誤魔化せるズルいモデル」ではない！',
          stats: [
            ['単語 / 2語ペア見破り率', '96.6% / 96.6%'],
            ['3文字並び (char3)', '92.4%'],
            ['総合見破り率 (AUC)', '95.6% (AUC = 0.999)'],
            ['判定', '自然言語コントロール（>=90%）完全合格']
          ]
        }
      };

      const S1_DATA = {
        pf: {
          title: '① 段落1行目の2語目以降に集中する p/f 柱文字（pchor, opchy, phy など）',
          body: '実物のヴォイニッチ手稿では、段落の1行目は1語目だけでなく<strong>2語目以降にも p/f 文字が 20.2%</strong>（2行目以降の 1.3% の <strong>15.5倍</strong>）も出る。たった2個のバランス補正（1行目を上げ、2行目以降を下げる）だけで不足が一気に回復！',
          rows: [
            ['pch (pchor, opchy等)', '146回', '85回', '109回（回復！）'],
            ['^pc (pchor, pcheol等)', '49回', '27回', '38回（回復！）'],
            ['phy (cphy, ophy等)', '27回', '13回', '23回（ほぼ一致！）']
          ]
        },
        ry: {
          title: '② 書き手1だけ半減していた -ry 語尾（chory, shory, sary, dary, ory）',
          body: '書き手2では元々 57対57 で一致していたのに、書き手1だけ半減していた <code class="font-mono">-ry</code> 語尾。バランス補正版の <code class="font-mono">C12v4-P1Bal</code> では一気に本物水準へ近づいた！',
          rows: [
            ['ry$ (chory, sary等)', '74回', '42回', '64回（大幅回復！）'],
            ['ory (chory, shory等)', '49回', '26回', '43回（ほぼ一致！）'],
            ['薬草A (95頁) 総合見破り率', '基準 50%', '57.9%', '55.3%（-2.6pt改善）']
          ]
        },
        over: {
          title: '③ 作りすぎていた ^sc / ho$ と、書き手1では合っていた eeo',
          body: '書き手1に多い <code class="font-mono">chol, chor</code> に余計な頭が付くズレ（<code class="font-mono">^sc</code>）や裸止め（<code class="font-mono">ho$</code>）も改善。ちなみに <code class="font-mono">eeo</code>（<code class="font-mono">cheeor, okeeol</code>）は書き手1単体ではすでに 197 vs 187 でほぼ一致していた！',
          rows: [
            ['^sc (schol等・過剰)', '41回', '74回', '51回（過剰を抑制！）'],
            ['ho$ (cho等・過剰)', '249回', '315回', '287回（改善）'],
            ['eeo (cheeor, okeeol等)', '197回', '185回', '187回（すでに一致）']
          ]
        }
      };

      function renderComp(k) {
        const d = COMP_DATA[k];
        document.querySelectorAll('.v82-cbtn').forEach(b => {
          const active = b.getAttribute('data-ck') === k;
          b.className = 'v82-cbtn px-2.5 py-1 rounded text-xs font-bold cursor-pointer ' + (active ? 'bg-[var(--primary)] text-[var(--primary-foreground)]' : 'border border-[var(--border)] bg-[var(--card)]');
        });
        const box = document.getElementById('v82_comp_box');
        if (!box) return;
        box.innerHTML =
          '<div class="font-bold text-[var(--foreground)]">' + d.title + '</div>' +
          '<p class="leading-relaxed text-[var(--muted-foreground)]">' + d.summary + '</p>' +
          '<div class="grid grid-cols-1 sm:grid-cols-2 gap-2 pt-1">' +
          d.stats.map(([lb, val]) => '<div class="rounded border border-[var(--border)] bg-[var(--content)] p-2"><div class="text-[var(--muted-foreground)]">' + lb + '</div><div class="font-mono font-bold text-[var(--foreground)]">' + val + '</div></div>').join('') +
          '</div>';
      }

      function renderS1(k) {
        const d = S1_DATA[k];
        document.querySelectorAll('.v82-sbtn').forEach(b => {
          const active = b.getAttribute('data-sk') === k;
          b.className = 'v82-sbtn px-2.5 py-1 rounded text-xs font-bold cursor-pointer ' + (active ? 'bg-[var(--warning)] text-[var(--primary-foreground)]' : 'border border-[var(--border)] bg-[var(--card)]');
        });
        const box = document.getElementById('v82_s1_box');
        if (!box) return;
        box.innerHTML =
          '<div class="font-bold text-[var(--foreground)]">' + d.title + '</div>' +
          '<p class="leading-relaxed text-[var(--muted-foreground)]">' + d.body + '</p>' +
          '<table class="w-full font-mono border-collapse mt-1"><thead><tr class="border-b border-[var(--border)] text-left text-[var(--muted-foreground)]"><th class="py-1">特徴</th><th class="py-1 text-right">本物</th><th class="py-1 text-right">v8.1r</th><th class="py-1 text-right">v8.2 (P1Bal)</th></tr></thead><tbody class="divide-y divide-[var(--border)]/50">' +
          d.rows.map(r => '<tr><td class="py-1">' + r[0] + '</td><td class="py-1 text-right">' + r[1] + '</td><td class="py-1 text-right">' + r[2] + '</td><td class="py-1 text-right font-bold text-[var(--success)]">' + r[3] + '</td></tr>').join('') +
          '</tbody></table>';
      }

      document.querySelectorAll('.v82-cbtn').forEach(b => b.addEventListener('click', () => renderComp(b.getAttribute('data-ck'))));
      document.querySelectorAll('.v82-sbtn').forEach(b => b.addEventListener('click', () => renderS1(b.getAttribute('data-sk'))));
      renderComp('c4k5');
      renderS1('pf');
    })();"""

    return {
        "id": "v8_2",
        "prefix": "v82_",
        "filename": "voynich_news_v8_2.html",
        "title": "ヴォイニッチ検証新聞 第20号（Phase v8.2）｜相性パラメータの真の圧縮限界＆書き手1残差の正体",
        "body": body,
        "script": script,
    }
