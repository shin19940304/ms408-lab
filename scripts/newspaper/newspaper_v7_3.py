#!/usr/bin/env python3
"""Issue #18 (Phase v7.3) zero-jargon broadsheet builder for build_newspaper_reports.py."""
from typing import Callable, Dict


def build_v7_3_edition(masthead: Callable, wrap_broadsheet: Callable, sidebar_photos: Callable) -> Dict[str, str]:
    header = masthead(
        18,
        "専門知識ゼロで読める！「絵が先か、文字が先か」＆「折る前の大判1枚シート制作順」完全復元スペシャル",
        "日曜1面トップ特報｜500年前の工房の机の上を丸裸に！草の絵の左右の文字と、26ページ離れた「同じ1枚の紙の両端」を調べたら…",
        "絵のすぐ右では「背高文字」が323回中0回に消え、丸い <code class=\"font-mono\">o-</code> がクッションになっていた！<br class=\"hidden sm:inline\" />さらに本は1頁目からではなく「折る前の大判1枚シート（4頁分）」ごとに書かれていたと判明",
        "これまで手稿の中身が「意味のない5つの手癖ルール＋マイブームの波」で本1冊まるごと見分け不能（全手稿 <strong>52.4%</strong>）になることまで突き止めたが、最後に残った歴史ミステリーが<strong>「500年前の書き手はどうやってこの本を作ったのか？（絵と文字はどっちが先？どの順番でページを埋めた？）」</strong>だ。全226ページを徹底検証した結果、<strong>①先に絵が描かれていて、文字があとから絵のインクを避けて回り込んでいる決定的な4重証拠</strong>と、<strong>②製本したノートを1ページ目からめくって書いたのではなく、折る前の大きな1枚の羊皮紙シート（両端は6〜26ページも離れる！）を1枚ずつ4面埋めてから重ねて綴じていた決定的証拠</strong>がついに揃った！"
    )

    left = """            <!-- DISCOVERY 1: DRAWING FIRST VS TEXT FIRST -->
            <section class="space-y-3 border-b border-[var(--border)] pb-5">
              <div class="flex items-center gap-2">
                <span class="px-2 py-0.5 text-xs font-bold rounded bg-[var(--primary)] text-[var(--primary-foreground)]">発見 ①｜絵が先か、文字が先か？</span>
                <h2 class="news-serif text-lg sm:text-xl font-black">草の絵の手前で「3文字以下の短い単語」が33.01%へ倍増！絵のすぐ右では「背高文字」が323回中0回（0.00%）に消え、丸い <code class="font-mono">o-</code> がクッションに！</h2>
              </div>
              <p class="text-xs sm:text-sm leading-relaxed">
                もし白紙に文字を先に書いて、あとから空いた場所に絵を描き足したなら、空白の左右で文字の形が変わるはずはない。ところが絵が行の途中に割り込む全111ページを調べると、<strong>①草の茎にぶつかるすぐ左（730語）では、絵に重ならないよう3文字以下の短い単語が 14.52% → 33.01%（3語に1語！）に急増して平均文字数が 5.155 → 4.560文字に縮む</strong>（しかも本当の右端に出る行末マーク <code class="font-mono">-m</code> は 11.63% に対し 2.33% しか出ず「まだ行の途中」と知っている！）。さらに<strong>②草を飛び越えたすぐ右（539語）では、左上に大きく飛び出す背高文字（<code class="font-mono">t, k, p, f</code>）が1文字目に来る割合が 20.13%（行頭）・6.12%（行中）から 0.19%（書き手1の植物72頁では 323回中 0回＝0.00%！）に消滅</strong>し、代わりに小さい丸文字 <code class="font-mono">o</code> を左に1文字クッションにした <strong><code class="font-mono">ok- / ot- / op- / of-</code> が 11.29% → 19.11%（後半頁では 24.74%！）に急増</strong>していた！
              </p>

              <!-- SVG 1: Drawing-First Collision Buffer Diagram -->
              <div class="rounded-xl border border-[var(--border)] bg-[var(--content)] p-3 space-y-2">
                <div class="text-xs font-extrabold text-[var(--foreground)]">図解① 先に描かれた「草の絵」にインクをぶつけないための、書き手のリアルなペンさばき（全111ページの実測値）</div>
                <div class="w-full overflow-x-auto">
                  <svg viewBox="0 0 740 214" class="w-full min-w-[580px] h-auto" role="img" aria-label="草の絵の左右での短い単語ブレーキと背高文字クッション回避の図解">
                    <rect x="0" y="0" width="740" height="214" rx="10" fill="var(--card)" />

                    <!-- Left Zone -->
                    <rect x="14" y="14" width="224" height="148" rx="8" fill="var(--content)" stroke="var(--warning)" stroke-width="1.8" />
                    <text x="24" y="36" fill="var(--warning)" font-size="13" font-weight="bold">① 絵にぶつかる直前（左）</text>
                    <text x="24" y="56" fill="var(--foreground)" font-size="12">茎に文字が乗り上げないよう</text>
                    <text x="24" y="73" fill="var(--foreground)" font-size="12">短い単語でキュッとブレーキ！</text>
                    <rect x="24" y="84" width="204" height="42" rx="6" fill="var(--card)" stroke="var(--warning)" />
                    <text x="32" y="101" fill="var(--warning)" font-size="12" font-weight="bold" font-family="monospace">3文字以下: 14.52% → 33.01%</text>
                    <text x="32" y="118" fill="var(--foreground)" font-size="12" font-family="monospace">平均長さ : 5.155 → 4.560字</text>
                    <text x="24" y="146" fill="var(--muted-foreground)" font-size="12">※行末専用の -m は 2.33%（右端11.63%）</text>

                    <!-- Center Plant Obstacle -->
                    <rect x="252" y="14" width="184" height="148" rx="8" fill="var(--success)" opacity="0.14" />
                    <rect x="252" y="14" width="184" height="148" rx="8" fill="none" stroke="var(--success)" stroke-width="2" stroke-dasharray="5 3" />
                    <text x="270" y="38" fill="var(--success)" font-size="13" font-weight="bold">🌿 先に描かれた草の絵</text>
                    <text x="264" y="62" fill="var(--foreground)" font-size="12">上下の行の文字幅が絵の</text>
                    <text x="264" y="79" fill="var(--foreground)" font-size="12">輪郭をピタリとなぞる！</text>
                    <text x="264" y="103" fill="var(--success)" font-size="12" font-weight="bold" font-family="monospace">左幅の連動: +0.861</text>
                    <text x="264" y="121" fill="var(--success)" font-size="12" font-weight="bold" font-family="monospace">右幅の連動: +0.824</text>
                    <text x="264" y="146" fill="var(--muted-foreground)" font-size="12">1行目 43.5字 → 11行目 29.5字</text>

                    <!-- Right Zone -->
                    <rect x="450" y="14" width="276" height="148" rx="8" fill="var(--content)" stroke="var(--primary)" stroke-width="2" />
                    <text x="460" y="36" fill="var(--primary)" font-size="13" font-weight="bold">② 絵をまたいだ直後（すぐ右）</text>
                    <text x="460" y="56" fill="var(--foreground)" font-size="12">左上に飛び出す背高文字(t,k,p,f)が</text>
                    <text x="460" y="73" fill="var(--foreground)" font-size="12">絵にぶつかるのを避け丸い o を置く！</text>
                    <rect x="460" y="84" width="256" height="42" rx="6" fill="var(--card)" stroke="var(--primary)" />
                    <text x="468" y="101" fill="var(--primary)" font-size="12" font-weight="bold" font-family="monospace">裸の背高文字: 6.12% → 0.19%！</text>
                    <text x="468" y="118" fill="var(--primary)" font-size="12" font-weight="bold" font-family="monospace">丸o+背高(ok/ot): 11.29% → 19.11%</text>
                    <text x="460" y="146" fill="var(--muted-foreground)" font-size="12">※植物72頁では裸の背高 323回中 0回(0.00%)！</text>

                    <text x="16" y="186" fill="var(--foreground)" font-size="12" font-weight="bold">⇒ 縦方向でも同じ！上に余白がある段落1行目だけ大きな飾り背高文字（p, f）が 4.20% 出るのに、2行目以降は上の行を避けて 0.26%（16.2分の1）に激減！</text>
                    <text x="16" y="203" fill="var(--muted-foreground)" font-size="12">⇒ さらに絵の横に後から1語だけ添える「名前ラベル」では qo- が 0.0%〜1.3% に消え、丸い o- 始まりが 52.4%〜66.6% に集中！『①絵 → ②本文 → ③ラベル』の順が確定！</text>
                  </svg>
                </div>
              </div>

              <!-- Interactive Corner 1 -->
              <div class="rounded-xl border-2 border-[var(--primary)]/40 bg-[var(--content)] p-3 space-y-2">
                <div class="flex flex-wrap items-center justify-between gap-2">
                  <span class="text-xs font-extrabold text-[var(--primary)]">★ 体験コーナー①：本物のデータ（ZL3b-n.txt）で「草の輪郭をよける文字」と「名前ラベルの丸文字スタート」を見よう！</span>
                  <div class="flex flex-wrap gap-1.5">
                    <button type="button" data-dk="f2r" class="v73-dbtn px-2.5 py-1 rounded text-xs font-bold bg-[var(--primary)] text-[var(--primary-foreground)] cursor-pointer">① f2r（葉の広がりで24字→7字に急カーブ）</button>
                    <button type="button" data-dk="f38r" class="v73-dbtn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">② f38r（絵の右で丸文字クッション再開）</button>
                    <button type="button" data-dk="labels" class="v73-dbtn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">③ 名前ラベル（o- が52%〜67%に急増）</button>
                  </div>
                </div>
                <div id="v73_draw_box" class="rounded-lg border border-[var(--border)] bg-[var(--card)] p-3 text-xs space-y-2"></div>
              </div>
            </section>

            <!-- DISCOVERY 2: UNFOLDED BIFOLIO SHEET WRITING ORDER -->
            <section class="space-y-3 border-b border-[var(--border)] pb-5">
              <div class="flex items-center gap-2">
                <span class="px-2 py-0.5 text-xs font-bold rounded bg-[var(--warning)] text-[var(--primary-foreground)]">発見 ②｜本に綴じる前の「大判1枚シート」執筆の証拠</span>
                <h2 class="news-serif text-lg sm:text-xl font-black">1ページ目（<code class="font-mono">f103</code>）と26ページ離れた巻末（<code class="font-mono">f116</code>）のマイブームがピタリ一致！ノート順ではなく「折る前の大判1枚シート（4頁分）」ごとに書いていた！</h2>
              </div>
              <p class="text-xs sm:text-sm leading-relaxed">
                中世の冊子は、<strong>大きな1枚の羊皮紙シートを半分に折って4ページ</strong>にし、それを何枚か重ねて真ん中を糸で綴じて作る。たとえば巻末の第20冊子（<code class="font-mono">f103〜f116</code>、絵が一切ない24ページの星印テキスト）では、一番外側の1枚目シートの片側が <strong><code class="font-mono">f103</code>（最初のページ）</strong>で、反対側はなんと<strong>26ページも離れた一番後ろの <code class="font-mono">f116</code></strong> になる！もし書き手が冊子に綴じた状態で1ページ目から順番に文章を書いていたなら、すぐ隣の <code class="font-mono">f103</code> と <code class="font-mono">f104</code> が一番似ていて、26ページ先の <code class="font-mono">f116</code> とはすっかりマイブームが変わっているはずだ。ところが実物を測ると、<strong>まったく逆の衝撃的な一致</strong>が現れた！
              </p>

              <!-- SVG 2: Nested Unfolded Parchment Sheets Diagram -->
              <div class="rounded-xl border border-[var(--border)] bg-[var(--content)] p-3 space-y-2">
                <div class="text-xs font-extrabold text-[var(--foreground)]">図解② 絵のない巻末24ページ冊子（第20冊子）で見つかった「折る前の大判1枚シート」ごとのマイブーム完全一致！</div>
                <div class="w-full overflow-x-auto">
                  <svg viewBox="0 0 740 218" class="w-full min-w-[580px] h-auto" role="img" aria-label="折る前の大判羊皮紙シートの両端ページでマイブームが一致する図解">
                    <rect x="0" y="0" width="740" height="218" rx="10" fill="var(--card)" />

                    <!-- Sheet 1 (Outer) -->
                    <rect x="16" y="16" width="708" height="46" rx="8" fill="var(--content)" stroke="var(--primary)" stroke-width="2" />
                    <text x="28" y="36" fill="var(--primary)" font-size="12" font-weight="bold">大判シート1枚目（一番外側）</text>
                    <text x="28" y="53" fill="var(--foreground)" font-size="12" font-family="monospace">左端 f103r/v (-y語尾 37.0% / 36.3%)</text>
                    <line x1="305" y1="39" x2="465" y2="39" stroke="var(--primary)" stroke-width="2" stroke-dasharray="5 3" />
                    <text x="326" y="33" fill="var(--primary)" font-size="12" font-weight="bold">26頁離れているのに同じ1枚の紙！</text>
                    <text x="478" y="53" fill="var(--primary)" font-size="12" font-weight="bold" font-family="monospace">右端 f116r (-y語尾 31.8%：両方超高い！)</text>

                    <!-- Sheet 2 -->
                    <rect x="38" y="72" width="664" height="46" rx="8" fill="var(--content)" stroke="var(--warning)" stroke-width="2" />
                    <text x="50" y="92" fill="var(--warning)" font-size="12" font-weight="bold">大判シート2枚目（1つ内側：f103から1頁めくった瞬間ガクッと急落！）</text>
                    <text x="50" y="109" fill="var(--foreground)" font-size="12" font-family="monospace">左端 f104r/v (-y語尾 14.7% / 21.3%)</text>
                    <line x1="312" y1="99" x2="450" y2="99" stroke="var(--warning)" stroke-width="2" stroke-dasharray="5 3" />
                    <text x="462" y="109" fill="var(--warning)" font-size="12" font-weight="bold" font-family="monospace">右端 f115r/v (-y語尾 16.9% / 18.0%！)</text>

                    <!-- Sheet 3 -->
                    <rect x="60" y="128" width="620" height="46" rx="8" fill="var(--content)" stroke="var(--success)" stroke-width="2" />
                    <text x="72" y="148" fill="var(--success)" font-size="12" font-weight="bold">大判シート3枚目（さらに内側：18頁離れた裏と表が 0.1%差 でピタリ一致！）</text>
                    <text x="72" y="165" fill="var(--foreground)" font-size="12" font-family="monospace">左端 f105r/v (-y語尾 21.1% / 11.0%)</text>
                    <line x1="318" y1="155" x2="438" y2="155" stroke="var(--success)" stroke-width="2" stroke-dasharray="5 3" />
                    <text x="450" y="165" fill="var(--success)" font-size="12" font-weight="bold" font-family="monospace">右端 f114r/v (-y語尾 10.9% / 15.9%！)</text>

                    <text x="16" y="198" fill="var(--foreground)" font-size="12" font-weight="bold">⇒ しかも全52枚の大判シートのうち 52枚すべて（100.0%）で前半・後半の書き方タイプが1枚の紙の中で一度も混ざらない！</text>
                  </svg>
                </div>
              </div>

              <!-- SVG 3: Same-Sheet vs Next-Page Hand-Habit Distance Comparison -->
              <div class="rounded-xl border border-[var(--border)] bg-[var(--content)] p-3 space-y-2">
                <div class="text-xs font-extrabold text-[var(--foreground)]">図解③ 同じ冊子・同じ1人の書き手の中で比べた「手癖バランスのズレ幅」（棒が短いほどソックリ＝続けて書いた証拠！）</div>
                <div class="w-full overflow-x-auto">
                  <svg viewBox="0 0 740 176" class="w-full min-w-[580px] h-auto" role="img" aria-label="同じ大判シートの両端とページ順で隣の別シートの手癖のズレ幅比較グラフ">
                    <rect x="0" y="0" width="740" height="176" rx="10" fill="var(--card)" />

                    <text x="16" y="34" fill="var(--primary)" font-size="12" font-weight="bold">① 同じ1枚の大判シートの両端（6〜26頁離れている27組）</text>
                    <rect x="372" y="20" width="163" height="18" rx="4" fill="var(--primary)" />
                    <text x="544" y="34" fill="var(--primary)" font-size="12" font-weight="bold" font-family="monospace">ズレ 1.811（一番ソックリ！）</text>

                    <text x="16" y="68" fill="var(--success)" font-size="12" font-weight="bold">② 冊子の真ん中の折り目（同じシートでページも隣の10組）</text>
                    <rect x="372" y="54" width="166" height="18" rx="4" fill="var(--success)" />
                    <text x="547" y="68" fill="var(--success)" font-size="12" font-weight="bold" font-family="monospace">ズレ 1.848（①とほぼ同じ！）</text>

                    <text x="16" y="102" fill="var(--warning)" font-size="12" font-weight="bold">③ ページ順はすぐ隣なのに「別の大判シート」のペア（47組）</text>
                    <rect x="372" y="88" width="220" height="18" rx="4" fill="var(--warning)" />
                    <text x="600" y="102" fill="var(--warning)" font-size="12" font-weight="bold" font-family="monospace">ズレ 2.448（急に大きくズレる！）</text>

                    <text x="16" y="136" fill="var(--muted-foreground)" font-size="12" font-weight="bold">④ 同じ冊子内の離れた「別の大判シート」同士（153組）</text>
                    <rect x="372" y="122" width="226" height="18" rx="4" fill="var(--border)" />
                    <text x="606" y="136" fill="var(--muted-foreground)" font-size="12" font-family="monospace">ズレ 2.506（③と変わらない）</text>

                    <text x="16" y="162" fill="var(--muted-foreground)" font-size="12">※書き手1の植物頁単独（2.543 vs 3.291）・書き手2の水浴び頁単独（2.065 vs 2.824）・書き手3の星印頁（-y差 1.88% vs 5.85%）すべてで同じ結果！</text>
                  </svg>
                </div>
              </div>
            </section>

            <!-- DISCOVERY 3: 18-QUIRE WORKSHOP ATLAS & SCRIBE-1 PROGRESSION -->
            <section class="space-y-3">
              <div class="flex items-center gap-2">
                <span class="px-2 py-0.5 text-xs font-bold rounded bg-[var(--success)] text-[var(--primary-foreground)]">発見 ③｜全18冊子の工房分担マップ＆制作順の軌跡</span>
                <h2 class="news-serif text-lg sm:text-xl font-black">5人の書き手の分担と「書き手1の成長の軌跡（5.049字→5.411字）」を復元！大判シート順モデルで見破りAI 54.9%＆シート一致まで同時再現！</h2>
              </div>
              <p class="text-xs sm:text-sm leading-relaxed">
                現存する全18冊子（3万5,830語）の単語の重なりと手癖の変化を並べると、5人の書き手がどう分担して大判シートを持ち寄ったかが鮮やかに浮かび上がる。とくに一番多くの冊子を担当した<strong>書き手1の自分のページだけ</strong>を冊子順に追いかけると、<strong>初期の単独植物3冊子（平均 5.049 / 4.977 / 4.919文字、<code class="font-mono">qo-</code> 5.99%〜10.64%）→ 中期の共同植物4冊子（5.072〜5.287文字、<code class="font-mono">qo-</code> 11.15%へ）→ 後期の薬ツボ冊子（5.377 / 5.411 / 5.327文字、<code class="font-mono">qo-</code> 12.38%〜13.52%へと倍増！）</strong>という一貫した手癖の成長が確認された。さらにコンピュータ再現文も「大判シートごとの4面執筆＋絵の右の背高文字クッション」に進化させたところ、<strong>未知の冊子の見破り率をコイン投げ誤差圏内（単語 52.2%・2語並び 48.3%・総合 54.9%）に保ったまま、本物そっくりの大判シート両端一致（ズレ 1.503 vs 隣シート 2.169）と背高文字ゼロ（0.00%）の同時再現に成功</strong>した！
              </p>

              <!-- SVG 4: 5-Stage Workshop Map & Scribe-1 Progression -->
              <div class="rounded-xl border border-[var(--border)] bg-[var(--content)] p-3 space-y-2">
                <div class="text-xs font-extrabold text-[var(--foreground)]">図解④ 全18冊子（3万5,830語）の5グループ工房分担マップ ＆ 書き手1の手癖変化の軌跡</div>
                <div class="w-full overflow-x-auto">
                  <svg viewBox="0 0 740 176" class="w-full min-w-[580px] h-auto" role="img" aria-label="全18冊子の5グループ工房分担と書き手1の文字数変化の図解">
                    <rect x="0" y="0" width="740" height="176" rx="10" fill="var(--card)" />

                    <rect x="14" y="14" width="228" height="118" rx="8" fill="var(--content)" stroke="var(--primary)" stroke-width="1.5" />
                    <text x="24" y="35" fill="var(--primary)" font-size="12" font-weight="bold">書き手1 初期（第1〜3冊子 f1〜f24）</text>
                    <text x="24" y="55" fill="var(--foreground)" font-size="12">1人だけで描いた大判植物シート12枚</text>
                    <text x="24" y="80" fill="var(--primary)" font-size="12" font-weight="bold" font-family="monospace">平均長さ: 4.919〜5.049文字</text>
                    <text x="24" y="98" fill="var(--foreground)" font-size="12" font-family="monospace">qo- 始まり: 5.99% → 10.64%</text>
                    <text x="24" y="118" fill="var(--muted-foreground)" font-size="12">短めでコンパクトな初期スタイル</text>

                    <rect x="256" y="14" width="228" height="118" rx="8" fill="var(--content)" stroke="var(--warning)" stroke-width="1.5" />
                    <text x="266" y="35" fill="var(--warning)" font-size="12" font-weight="bold">書き手1 中期（第4〜7冊子 f25〜f56）</text>
                    <text x="266" y="55" fill="var(--foreground)" font-size="12">書き手2・5の大判シートと合体製本！</text>
                    <text x="266" y="80" fill="var(--warning)" font-size="12" font-weight="bold" font-family="monospace">平均長さ: 4.968〜5.287文字</text>
                    <text x="266" y="98" fill="var(--foreground)" font-size="12" font-family="monospace">qo- 始まり: 最大 11.15% へ上昇</text>
                    <text x="266" y="118" fill="var(--muted-foreground)" font-size="12">シート単位で別々の書き手が分担</text>

                    <rect x="498" y="14" width="228" height="118" rx="8" fill="var(--content)" stroke="var(--success)" stroke-width="1.8" />
                    <text x="508" y="35" fill="var(--success)" font-size="12" font-weight="bold">書き手1 後期（薬ツボ冊子 f87〜f102）</text>
                    <text x="508" y="55" fill="var(--foreground)" font-size="12">薬容器や小植物の細かい行スタイル</text>
                    <text x="508" y="80" fill="var(--success)" font-size="12" font-weight="bold" font-family="monospace">平均長さ: 5.327〜5.411文字！</text>
                    <text x="508" y="98" fill="var(--foreground)" font-size="12" font-family="monospace">qo- 始まり: 12.38%〜13.52%（倍増）</text>
                    <text x="508" y="118" fill="var(--muted-foreground)" font-size="12">-dy 語尾も 5.50% → 11.17% へ倍増</text>

                    <text x="16" y="156" fill="var(--foreground)" font-size="12" font-weight="bold">＋ 別チームの専門冊子：書き手4＝天文・星座の折り込み図（f67〜f73）｜書き手2＝水浴び冊子（f75〜f86）｜書き手3＝巻末の星印冊子（f103〜f116）</text>
                  </svg>
                </div>
              </div>

              <!-- Interactive Corner 2 -->
              <div class="rounded-xl border-2 border-[var(--success)]/40 bg-[var(--content)] p-3 space-y-2">
                <div class="flex flex-wrap items-center justify-between gap-2">
                  <span class="text-xs font-extrabold text-[var(--foreground)]">★ 体験コーナー②：500年前の工房タイムマシン！制作現場の3大ミステリー解決ファイル</span>
                  <div class="flex flex-wrap gap-1.5">
                    <button type="button" data-wk="mixed" class="v73-wbtn px-2.5 py-1 rounded text-xs font-bold bg-[var(--primary)] text-[var(--primary-foreground)] cursor-pointer">① なぜ同じ冊子で書き手が飛び飛びに混ざる？</button>
                    <button type="button" data-wk="balneo" class="v73-wbtn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">② 水浴び冊子でも10頁離れた同じ紙が連動！</button>
                    <button type="button" data-wk="sim" class="v73-wbtn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">③ 大判シート順で書かせた再現AIの成績は？</button>
                  </div>
                </div>
                <div id="v73_work_box" class="rounded-lg border border-[var(--border)] bg-[var(--card)] p-3 text-xs space-y-1.5"></div>
              </div>
            </section>"""

    photos = [
        ("f1r", "本物の手稿 1ページ目（f1r）：上に余白がある段落1行目だけ大きな2重ループの背高文字（p, f）が 4.20% 出るが、2行目以降は上の行のインクを避けて 0.26%（16.2分の1）に激減する", "写真① 1ページ目（f1r）：", "段落1行目の上の余白がある場所だけ大きな飾り背高文字（p, f）が16.2倍も多く使われている。"),
        ("f2r", "本物の手稿 植物ページ（f2r）：1行目は草の先端の上で左24文字・右15文字だが、2〜5行目は広い葉を避けて左7〜9文字・右6〜8文字へと絵の輪郭どおりに文字が回り込む！", "写真② 植物ページ（f2r）：", "先に描かれた草の絵を避け、絵の左で3文字以下の短い単語が33.01%に倍増し、絵の右で裸の背高文字が0.19%に消える！"),
        ("zoom", "本物の手稿 文字のアップ：折る前の大きな1枚の羊皮紙シート（4ページ分）ごとに書いてから重ねて綴じていたことが、6〜26ページ離れた両端のマイブーム一致（ズレ1.811 vs 隣シート2.448）で判明！", "写真③ 文字のアップ：", "折る前の大判1枚シートごとに書かせる新モデルでも、未知の冊子の単語見破り率は 52.2%（コイン投げ圏内）に到達。"),
    ]
    gemini = [
        "「アンタ、これ500年前の工房のタイムラプス映像を見てるみたいで鳥肌ヤバいよーー！！まず『絵と文字どっちが先？』の答えだけど、草の絵をまたいだすぐ右（<code class=\"font-mono\">&lt;-&gt;</code>のすぐ右）を見たら、<strong>書き手1の植物72ページで、左上に大きく飛び出す背高文字（<code class=\"font-mono\">t, k, p, f</code>）が1文字目に来る単語が 323回中 0回（0.00%）</strong>だったの！代わりに小さくて丸い <code class=\"font-mono\">o</code> を左に1文字クッションにして <code class=\"font-mono\">ok...</code> <code class=\"font-mono\">ot...</code> って書いてるの！先に草の絵が描いてあったから、絵の線に背高文字の頭がぶつからないように1文字よけてたんだね！」",
        "「そしてもっと衝撃なのが<strong>『本を綴じて1ページ目から順番に書いたんじゃなかった！』</strong>ってこと！たとえば絵が一切ない巻末24ページの星印冊子（<code class=\"font-mono\">f103〜f116</code>）で、最初の <code class=\"font-mono\">f103r/v</code> は <code class=\"font-mono\">-y</code> 語尾が <strong>37.0%・36.3%</strong> なのに、1ページめくった <code class=\"font-mono\">f104r</code> でいきなり <strong>14.7%</strong> に急落するの。じゃあ <code class=\"font-mono\">f103</code> と同じ30%超えの波はどこに行ったかというと……なんと<strong>26ページも離れた一番後ろの <code class=\"font-mono\">f116r</code>（31.8%）</strong>にいたんだよ！！」",
        "「なんで1ページ目と一番後ろのページが同じマイブームなの！？って思ったら、<code class=\"font-mono\">f103</code> と <code class=\"font-mono\">f116</code> は<strong>『半分に折って重ねる前の、同じ1枚の大きな羊皮紙シートの両端』</strong>だったの！2枚目シートの <code class=\"font-mono\">f104</code>（14.7%）と <code class=\"font-mono\">f115</code>（16.9%）もピタリ、3枚目シートの <code class=\"font-mono\">f105v</code>（11.0%）と <code class=\"font-mono\">f114r</code>（10.9%）も0.1%差でピタリ！つまり長い物語を1ページ目から書き写した本じゃなくて、<strong>大判シートを1枚ずつ机に広げて4面を独立したテキストで埋めてから、あとで重ねて半分に折って本に綴じた</strong>ってことまで完全に裏付けられちゃったよ！！」"
    ]
    audit = [
        ("原本データ無改変：", "今回も <code class=\"font-mono\">ZL3b-n.txt</code> は読み取り専用で、実行前後の指紋（SHA-256）が1ビットも変わっていないことを確認済み。"),
        ("撤回済み仮説の完全排除：", "撤回済みの『絵の手前の <code class=\"font-mono\">-d</code> ＝ <code class=\"font-mono\">-y</code> 削除説』には一切頼らず、単語の文字数・3文字以下の割合・行末専用の <code class=\"font-mono\">-m</code>・背高文字の位置だけで客観的に検証。"),
        ("100%再現できる公開検証：", "乱数の種（<code class=\"font-mono\">SEED=42</code>）を固定した単一プログラム（実行時間 140.3秒、正常終了）のログとすべての数字が1対1で完全一致。"),
        ("先行研究との誠実な区別：", "複数の書き手が混ざる冊子がシート単位で分かれることは古文書学でも知られていたが、<strong>『1人の書き手だけで書かれた冊子（絵のない巻末24頁を含む）でも、ページ順ではなく大判シート1枚ごとに執筆していたこと』を手癖の波で定量証明したのは今回の独自発見</strong>として明確に区別して記録。")
    ]
    details = """        <div>対応スクリプト: analyze_v7_3_codicology_and_production_order.py | 実行ログ: logs/run_v7_3_codicology_and_production_order.log (140.3s, SEED=42, exit=0)</div>
        <div class="font-bold text-[var(--foreground)] mt-2">[PART 1] 絵が先か・文字が先か：行内図版割り込み（&lt;-&gt;）周辺の5ゾーン物理境界計測（5,000回同一ページ内置換検定）</div>
        <table class="w-full text-left border-collapse mt-1">
          <thead><tr class="border-b border-[var(--border)] text-[var(--foreground)]"><th class="py-1 pr-2">対象領域 / 行内ゾーン</th><th class="pr-2">語数 N</th><th class="pr-2">平均字数</th><th class="pr-2">&lt;=3字%</th><th class="pr-2">行末 -m%</th><th class="pr-2">裸1字目 tkpf%</th><th class="pr-2">丸o+tkpf%</th><th>all_o-% / all_qo-%</th></tr></thead>
          <tbody>
            <tr class="border-b border-[var(--border)]/40"><td class="py-1 pr-2">ALL_GAP_FOLIOS (111f) | 0_Line_Init (行頭)</td><td class="pr-2">1,550</td><td class="pr-2">5.690</td><td class="pr-2">11.68%</td><td class="pr-2">0.58%</td><td class="pr-2">20.13%</td><td class="pr-2">7.16%</td><td>14.97% / 14.52%</td></tr>
            <tr class="border-b border-[var(--border)]/40"><td class="py-1 pr-2">ALL_GAP_FOLIOS (111f) | 1_Normal_Mid (行中)</td><td class="pr-2">6,598</td><td class="pr-2">5.155</td><td class="pr-2">14.52%</td><td class="pr-2">1.33%</td><td class="pr-2">6.12%</td><td class="pr-2">11.29%</td><td>18.90% / 15.84%</td></tr>
            <tr class="border-b border-[var(--border)]/40 font-bold text-[var(--warning)]"><td class="py-1 pr-2">ALL_GAP_FOLIOS (111f) | 2_Before_Gap (&lt;-&gt;直前)</td><td class="pr-2">730</td><td class="pr-2">4.560</td><td class="pr-2">33.01% (Z=+10.22, p=0.000200)</td><td class="pr-2">2.33%</td><td class="pr-2">6.16%</td><td class="pr-2">9.18%</td><td>16.16% / 10.41%</td></tr>
            <tr class="border-b border-[var(--border)]/40 font-bold text-[var(--primary)]"><td class="py-1 pr-2">ALL_GAP_FOLIOS (111f) | 3_After_Gap (&lt;-&gt;直後)</td><td class="pr-2">539</td><td class="pr-2">5.152</td><td class="pr-2">14.47%</td><td class="pr-2">0.56%</td><td class="pr-2">0.19% (Z=-6.02, p=0.000200)</td><td class="pr-2">19.11% (Z=+5.54, p=0.000200)</td><td>25.60% / 3.90%</td></tr>
            <tr class="border-b border-[var(--border)]/40"><td class="py-1 pr-2">ALL_GAP_FOLIOS (111f) | 4_True_Line_End (右端)</td><td class="pr-2">1,436</td><td class="pr-2">5.108</td><td class="pr-2">23.05%</td><td class="pr-2">11.63% (Z=+12.35)</td><td class="pr-2">5.78%</td><td class="pr-2">10.65%</td><td>20.75% / 8.50%</td></tr>
            <tr class="border-b border-[var(--border)]/40 font-bold text-[var(--success)]"><td class="py-1 pr-2">SCRIBE1_HERBAL_A (72f) | 3_After_Gap (&lt;-&gt;直後)</td><td class="pr-2">323</td><td class="pr-2">4.892</td><td class="pr-2">18.58%</td><td class="pr-2">0.62%</td><td class="pr-2">0.00% (0/323; 全MS 2/741=0.27%)</td><td class="pr-2">15.48% (Currier B: 24.74%)</td><td>21.05% / 1.24%</td></tr>
            <tr><td class="py-1 pr-2">輪郭追跡 (N=469連続行) ＆ 縦余白 p/f</td><td class="pr-2">128草頁</td><td class="pr-2">1行43.5→11行29.5</td><td class="pr-2">左幅 r=+0.861</td><td class="pr-2">右幅 r=+0.824</td><td class="pr-2">段差 2.401 vs 4.380 (p=0.0005)</td><td class="pr-2">段落頭 p/f 4.20% (34.8%)</td><td>行中 p/f 0.26% (16.2x減)</td></tr>
          </tbody>
        </table>
        <div class="font-bold text-[var(--foreground)] mt-3">[PART 2–4] 同一冊子・同一書記官内の非中央ビフォリオ検定（10,000回置換）＆ 書き手1経年変化 ＆ C11c-Bifolio 冊子隔離 GKF(5)</div>
        <table class="w-full text-left border-collapse mt-1">
          <thead><tr class="border-b border-[var(--border)] text-[var(--foreground)]"><th class="py-1 pr-2">検証項目 / 領域・モデル</th><th class="pr-2">同一大判シート(非中央)</th><th class="pr-2">中央折り目</th><th class="pr-2">頁順隣接・別シート</th><th class="pr-2">同冊子・他シート</th><th>冊子内厳密検定 / GKF(5) 成績</th></tr></thead>
          <tbody>
            <tr class="border-b border-[var(--border)]/40 font-bold text-[var(--primary)]"><td class="py-1 pr-2">All_SingleScribe_Leaves (全単一書記官)</td><td class="pr-2">1.811 (n=27)</td><td class="pr-2">1.848 (n=10)</td><td class="pr-2">2.448 (n=47)</td><td class="pr-2">2.506 (n=153)</td><td>Perm Z=-4.06, p=0.0001 (52/52方言純粋=100.0%, 50/52書記官=96.2%)</td></tr>
            <tr class="border-b border-[var(--border)]/40"><td class="py-1 pr-2">Scribe1_HerbalA / Currier_A / Currier_B</td><td class="pr-2">2.543 / 2.358 / 1.941</td><td class="pr-2">2.240 / 2.248 / 2.202</td><td class="pr-2">3.291 / 3.143 / 2.717</td><td class="pr-2">3.355 / 3.246 / 2.757</td><td>S1: Z=-2.56 (p=0.0051) | A: Z=-3.07 (p=0.0012) | B: Z=-3.14 (p=0.0007)</td></tr>
            <tr class="border-b border-[var(--border)]/40"><td class="py-1 pr-2">Scribe2_BalneoB / Scribe3_StarsB (pure -y MAD)</td><td class="pr-2">2.065 / MAD 1.88%</td><td class="pr-2">2.278 / n=5組</td><td class="pr-2">2.824 / MAD 5.85%</td><td class="pr-2">2.914 / MAD 8.62%</td><td>S2: Z=-2.30 (p=0.0123) | S3 -y: Z=-3.04 (p=0.0004; 6枠 Z=-1.53)</td></tr>
            <tr class="border-b border-[var(--border)]/40"><td class="py-1 pr-2">Scribe-1 全10冊子経年変化 (Q=A..C→D..G→O,Q,S)</td><td class="pr-2">初期 5.049/4.977/4.919字</td><td class="pr-2">中期 4.968..5.287字</td><td class="pr-2">後期 5.377/5.411/5.327字</td><td class="pr-2">qo- 5.99%→13.52%</td><td>語長 Spearman rho=+0.770 (p=0.0092) | 4頁展開距離 2.081/2.125/2.182/2.150</td></tr>
            <tr class="border-b border-[var(--border)]/40 text-[var(--warning)]"><td class="py-1 pr-2">C11b-Wave (v7.2 ページめくり順波, 204f GKF5)</td><td class="pr-2">SameSheet 2.482</td><td class="pr-2">After&lt;-&gt; tkpf 1.21% (9/744)</td><td class="pr-2">ReadingAdj 2.296</td><td class="pr-2">Z=+0.33 (p=0.6214)</td><td>Types=6,805 | word=52.9% | bi=48.3% | c3=52.9% | (p,s)=60.3% | comb=53.2% (p=0.2158)</td></tr>
            <tr class="font-bold text-[var(--success)]"><td class="py-1 pr-2">C11c-Bifolio (v7.3 大判シート順波＋背高緩衝)</td><td class="pr-2">SameSheet 1.503</td><td class="pr-2">After&lt;-&gt; tkpf 0.00% (0/744)</td><td class="pr-2">ReadingAdj 2.169</td><td class="pr-2">Z=-4.83 (p=0.0001)</td><td>Types=6,836 | word=52.2%/0.5444 | bi=48.3%/0.4751 | c3=55.6% | (p,s)=57.4%/0.6262 | comb=54.9%/0.6078 (p=0.0534)</td></tr>
          </tbody>
        </table>"""

    body = wrap_broadsheet(header, left, sidebar_photos(photos), gemini, audit, "調査データ控え（この記事の元になった正確な集計数字・v7.3 実行ログ1対1一致表）を開く", details)

    script = """    (function () {
      const V73_DRAW = {
        f2r: {
          ttl: '① 植物ページ f2r（1行目は草の先端の上で左24文字、2〜5行目は大きな葉を避けて左7〜9文字に急カーブ！）',
          raw: [
            '1行目: [左 24文字] kydainy ypchol daiin otchal   &lt;--🌿草の先端--&gt; [右 15文字] <span class="underline font-extrabold text-[var(--primary)]">ypchaiin</span> ckholsy',
            '2行目: [左  8文字] dorchory                     &lt;--🌿広い葉！--&gt; [右  6文字] <span class="underline font-extrabold text-[var(--primary)]">chkar</span> s',
            '3行目: [左  7文字] qotaiin                      &lt;--🌿広い葉！--&gt; [右  6文字] <span class="underline font-extrabold text-[var(--primary)]">cthey</span> y',
            '5行目: [左  9文字] otochor <span class="underline font-extrabold text-[var(--warning)]">al</span>                   &lt;--🌿広い葉！--&gt; [右  8文字] <span class="underline font-extrabold text-[var(--primary)]">shodaiin</span>'
          ],
          note: '1行目は草のてっぺんの上を通るので左に24文字も書けるのに、2行目から急に大きな葉っぱが広がるため左7〜9文字に急ブレーキ！5行目の絵の直前では2文字の短い単語 al を挟んで葉にぶつかるのを防ぎ、絵の右では一度も裸の背高文字（t, k, p, f）から始めていない！'
        },
        f38r: {
          ttl: '② 植物ページ f38r（4行連続で草の茎をまたぎ、絵のすぐ右では丸い o- や y- をクッションにして再開！）',
          raw: [
            '1行目: [左 12文字] tolor chockhy     &lt;--🌿草の茎--&gt; [右 21文字] <span class="underline font-extrabold text-[var(--primary)]">oky</span> choiin okshol oly oky',
            '2行目: [左 12文字] okshey chodys     &lt;--🌿草の茎--&gt; [右 23文字] <span class="underline font-extrabold text-[var(--primary)]">ytoiin</span> otaiin otaiin cthar',
            '3行目: [左 11文字] qokor okaiin      &lt;--🌿草の茎--&gt; [右 21文字] <span class="underline font-extrabold text-[var(--primary)]">otaiin</span> qokchol chokokor',
            '4行目: [左 14文字] ychok chey chckh  &lt;--🌿草の茎--&gt; [右 21文字] <span class="underline font-extrabold text-[var(--primary)]">chy</span> chko r odaiin daiin sy'
          ],
          note: '左側の文字幅が「12文字→12文字→11文字→14文字」と真っすぐ伸びる茎の輪郭をミリ単位でなぞっている！そして絵のすぐ右の最初の単語に注目すると、oky（丸o＋背高k）、ytoiin（低いy＋背高t）、otaiin（丸o＋背高t）、chy と、すべて背高文字の前に低い文字を1文字クッションとして置いている！'
        },
        labels: {
          ttl: '③ 絵のすぐ横に1語ずつ添えられた「名前ラベル」（薬草容器13頁 ＆ 水浴び図8頁の本文との比較）',
          raw: [
            '【書き手1 薬草容器13頁】 qo- 始まり：本文 14.1% → ラベル  0.0%！ ｜ 丸い o- 始まり：本文 20.7% → ラベル <span class="underline font-extrabold text-[var(--primary)]">52.4%</span>！',
            '【書き手2 水浴び図 8頁】 qo- 始まり：本文 29.3% → ラベル  1.3%！ ｜ 丸い o- 始まり：本文 17.3% → ラベル <span class="underline font-extrabold text-[var(--primary)]">66.6%</span>！'
          ],
          note: 'すでに描かれた薬ツボや人物の絵のすぐ横に後から1語だけ名前ラベルを書き添えるときも、絵をまたいだ直後とまったく同じ「左にシッポが出る qo- をゼロにして、丸い o- から書き始める」ルールが極端な形で働いている！しかも水浴び図では同じページの本文のマイブーム波とも連動せず、本文とは別工程でラベルを書き込んだことがわかる。'
        }
      };

      function renderV73Draw(k) {
        const d = V73_DRAW[k];
        document.getElementById('v73_draw_box').innerHTML = `
          <div class="font-extrabold text-[var(--foreground)]">${d.ttl}</div>
          <div class="rounded bg-[var(--content)] border border-[var(--border)] p-2.5 font-mono text-xs space-y-1 overflow-x-auto whitespace-nowrap">${d.raw.map((r) => `<div>${r}</div>`).join('')}</div>
          <div class="text-[var(--muted-foreground)] leading-relaxed">${d.note}</div>
        `;
      }

      document.querySelectorAll('.v73-dbtn').forEach((btn) => {
        btn.addEventListener('click', () => {
          document.querySelectorAll('.v73-dbtn').forEach((b) => {
            b.className = 'v73-dbtn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer';
          });
          btn.className = 'v73-dbtn px-2.5 py-1 rounded text-xs font-bold bg-[var(--primary)] text-[var(--primary-foreground)] cursor-pointer';
          renderV73Draw(btn.dataset.dk);
        });
      });
      renderV73Draw('f2r');

      const V73_WORK = {
        mixed: {
          ttl: '① ミステリー解決：なぜ第4冊子（f25〜f32）や第7冊子（f49〜f56）で「別の書き手」が飛び飛びに現れるの？',
          body: '製本されたページ順にめくると、第4冊子は「書き手1(f25) → 急に書き手2(f26) → 4枚ずっと書き手1(f27〜f30) → 急にまた書き手2(f31) → 書き手1(f32)」と不思議に飛び飛びになる。しかし大判シート番号で見ると、f26 と f31 はまさに「2枚目の大判シート（B2）」の両端！第7冊子の f50 と f55 もまったく同じ「2枚目の大判シート（B2）」！つまり書き手2が仕上げた大判シート1枚を、書き手1のシート3枚の間に挟んで半分に折って綴じただけだったのだ（全52枚の大判シートのうち100.0%が1枚ごとに単一の書き方タイプで完結！）。'
        },
        balneo: {
          ttl: '② 水浴び冊子（第13冊子 f75〜f84、書き手2単独）でも10ページ離れた「同じ1枚の紙の両端」がピタリ連動！',
          body: '書き手2が1人で書いた水浴び20ページ冊子でも、大判シート3枚目（f77r/v と、10ページ離れた f82r！）は3ページとも o- 始まりが「6.0%・9.5%・8.0%」と超少ないモードなのに、すぐ隣の大判シート4枚目（f78v と、6ページ離れた f81r！）に移った瞬間、両方セットで「33.2% と 37.1%」へ約4倍に急増！どの書き手も「折る前の大判1枚シート（4ページ分）」を1セットずつ書いていたことがはっきり確認できる。'
        },
        sim: {
          ttl: '③ コンピュータ再現も「大判シートごとの執筆＋絵の右の背高クッション」へ進化！見破り率とシート一致を同時達成！',
          body: '前回のページめくり順モデルでは、見破り率はコイン投げ圏内（53.2%）でも、離れた大判シートの両端は似ていなかった（同じシート 2.482 vs 隣の別シート 2.296）。今回「大判1枚シートごとに4面を書いて次のシートへ移るルール＋絵の右で背高文字を避けるルール」で未知の冊子を書かせたところ、単語見破り率 52.2%・2語の並び順 48.3%・頭文字と語尾の枠 57.4%（前回60.3%から2.9%改善！）・総合 54.9%（コイン投げ誤差圏内！）を保ったまま、本物と同じ大判シート両端の一致（同じシート 1.503 vs 隣の別シート 2.169）と絵の右の背高文字ゼロ（0.00%）まで丸ごと再現できた！'
        }
      };

      function renderV73Work(k) {
        const d = V73_WORK[k];
        document.getElementById('v73_work_box').innerHTML = `
          <div class="font-extrabold text-[var(--primary)]">${d.ttl}</div>
          <div class="text-[var(--foreground)] leading-relaxed">${d.body}</div>
        `;
      }

      document.querySelectorAll('.v73-wbtn').forEach((btn) => {
        btn.addEventListener('click', () => {
          document.querySelectorAll('.v73-wbtn').forEach((b) => {
            b.className = 'v73-wbtn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer';
          });
          btn.className = 'v73-wbtn px-2.5 py-1 rounded text-xs font-bold bg-[var(--primary)] text-[var(--primary-foreground)] cursor-pointer';
          renderV73Work(btn.dataset.wk);
        });
      });
      renderV73Work('mixed');
    })();"""

    return {
        "id": "v7_3",
        "filename": "voynich_news_v7_3.html",
        "title": "ヴォイニッチ検証新聞 第18号｜専門知識ゼロで読める！「絵が先か、文字が先か」＆「折る前の大判1枚シート制作順」完全復元スペシャル",
        "prefix": "v73_",
        "body": body,
        "script": script,
    }
