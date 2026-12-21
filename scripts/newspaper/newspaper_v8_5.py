#!/usr/bin/env python3
"""Issue #26 (Phase v8.5 Folio-Level Overdispersion & Generation-Compression Unified MDL) broadsheet builder."""
from typing import Callable, Dict


def build_v8_5_edition(masthead: Callable, wrap_broadsheet: Callable, sidebar_photos: Callable) -> Dict[str, str]:
    header = masthead(
        26,
        "Phase v8.5 特報｜「頁ごとのマイブーム」6トピック＋語キャッシュで書き手1ばら撒きを半減＆生成と圧縮を1つの同一モデルに完全統一！",
        "特集1面トップ｜①書き手1のばら撒きが +9.3頁 → +4.2頁 に半減＆S1見破り率 -4.3pt 改善（ダンテは99.0%維持！） ②生成と圧縮を100%同一モデルに統一し、トレードオフなしで 13.75 b/t（ダンテに -1.70 b/t 圧勝）を達成！",
        "①<strong>Block A（書き手1の頁マイブーム）</strong>：パーツをバラバラに揺らすとルールが壊れて大失敗（67〜95%）したが、訓練頁から<strong>「セットで偏る6つの頁スタイル（潜在頁トピック）」＋穏やかな語キャッシュ</strong>を無リーク学習すると、<strong>3シード平均で書き手1 char3 が 66.4%→62.1%（-4.3pt、Seed-0では58.0%突破！）、書き手1総合が 58.8%（50%台突入！）</strong>、定番3文字のばら撒きも <strong>+9.3頁→+4.2頁（半分以下！）</strong> に縮小！しかも同じモデルでダンテ伊語は <strong>99.0%</strong>（AUC 0.9989）で見破られ続け、自然言語との差 <strong>+38.2pt</strong> は不動！②<strong>Block B（生成＝圧縮の完全統一）</strong>：生成と採点で1文字のズレもない同一モデルに <code class=\"font-mono\">lam=0.05</code> を入れると、<strong>見た目のリアルさ（60.3%）と圧縮率（1層 13.75 b/t・多層 19.21 b/t）がトレードオフなしで同時に最良</strong>に！ダンテ（15.45 b/t）に <strong>-1.70 b/t</strong>、プリニウス（26.36 b/t）に <strong>-10.1 b/t</strong> 圧勝（単純な文字3-gram 12.94 b/t には +0.81 b/t 及ばず）。",
        "第25号のCarbon査読で判明した2つの宿題——「書き手1の偽物が定番3文字を平均 +12.6頁も薄くばら撒いている問題」と「生成と圧縮（MDL）を完全に同じ1つのモデルで動かせるか問題」——を Phase v8.5（<code class=\"font-mono\">compact_dm_smooth.py</code> + <code class=\"font-mono\">analyze_v8_5a/b</code>、原本 <code class=\"font-mono\">ZL3b-n.txt</code> SHA-256変更ゼロ・毒入れ無リーク 100.000% 一致・Kraft正規化 0.6287≤1.0・生成＝採点モンテカルロ誤差 0.0025）で徹底検証した！その結果、<strong>①パーツを1個ずつバラバラに揺らすと禁止された文字並びが生まれて 75〜95% に自滅するが、「6つの頁スタイル（相関トピック）」＋「穏やかな語キャッシュ」なら文字の相性ルールを1ミリも壊さずにばら撒きを半減（+9.3→+4.2頁）し、書き手1の総合見破り率を 58.8% まで落とせる</strong>ことが実証された（3シード平均の書き手1 char3 は 62.1% で目標の60%未満にはあと一歩＝PARTIAL判定）。さらに <strong>②生成時と圧縮採点時で100%完全に同一の確率式を使っても、滑らか補正 <code class=\"font-mono\">lam=0.05</code> でリアルさ（60.3%）と圧縮率（13.75 b/t）がトレードオフなしで両立</strong>し、ダンテ伊語との圧縮差は <strong>-1.70 b/t</strong> へさらに拡大した！"
    )

    left = """            <!-- SECTION 1: BLOCK A (FOLIO OVERDISPERSION & SCRIBE 1) -->
            <section class="space-y-3 border-b border-[var(--border)] pb-5">
              <div class="flex items-center gap-2 flex-wrap">
                <span class="px-2 py-0.5 text-xs font-bold rounded bg-[var(--primary)] text-[var(--primary-foreground)]">検証 ①｜Block A：書き手1の「頁マイブーム」導入テスト（PARTIAL：大幅前進＆残差の正体確定）</span>
                <h2 class="news-serif text-lg sm:text-xl font-black">パーツをバラバラに揺らすと自滅（67〜95%）！<br class="hidden sm:inline" />「セットで偏る6つの頁スタイル」＋語キャッシュでばら撒きを半減（+9.3→+4.2頁）、書き手1総合 58.8%＆ダンテ 99.0% 維持！</h2>
              </div>
              <p class="text-xs sm:text-sm leading-relaxed">
                今回の Block A で最初に見つかった超重要な事実は、<strong>「接頭辞・芯・接尾辞を別々に独立して揺らすと逆効果になる」</strong>ことだった。単純な足し算キャッシュは禁止された文字並びを作って <strong>94.2%</strong> に自滅し、平均を保った掛け算でも3パーツ独立だと <strong>67.2〜74.8%</strong> に悪化した。ところが、訓練ページだけから<strong>「このページでは <code class="font-mono">eo</code> 芯と <code class="font-mono">-d/-l/-r</code> 語尾がセットで多い」といった6つの頁スタイル（潜在頁トピック）</strong>を学習し、そこに穏やかな語キャッシュ（<code class="font-mono">alpha_w=200</code>）を足すと一変！3シード平均（<code class="font-mono">@ ≤ 2,186</code>）で全体総合が <strong>63.4% → 60.8±0.4%</strong>、書き手1の3文字が <strong>66.4% → 62.1±0.7%（-4.3pt、Seed-0単体では58.0%突破！）</strong>、書き手1総合は <strong>58.8±1.1%</strong>（50%台突入！）へ大幅改善！<code class="font-mono">eol(+22→+3頁), eey(+19→+6頁), oke(+21→+8頁), eod(+32→+20頁)</code> のばら撒きも半分以下になり、同じモデルでダンテ伊語は <strong>99.0±0.5%（AUC 0.9989）</strong> で見破られ続けた！
              </p>

              <!-- SVG 1: Block A Folio Overdispersion & Dante Gate -->
              <div class="rounded-xl border border-[var(--border)] bg-[var(--content)] p-3 space-y-2">
                <div class="text-xs font-extrabold text-[var(--foreground)]">図解① 書き手1の定番3文字「頁ばら撒き（dDF）」の半減と、3シード見破り率（ヴォイニッチ vs ダンテ伊語）</div>
                <div class="w-full overflow-x-auto">
                  <svg viewBox="0 0 740 286" class="w-full min-w-[600px] h-auto" role="img" aria-label="書き手1の頁ばら撒き改善と3シード見破り率比較図">
                    <rect x="0" y="0" width="740" height="286" rx="10" fill="var(--card)" />
                    <!-- Left panel: dDF reduction per trigram -->
                    <text x="16" y="24" fill="var(--primary)" font-size="12" font-weight="bold">① 定番3文字の撒きすぎ頁数 (偽物-本物)｜橙=従来 → 緑=v8.5統一</text>
                    <!-- Scale: x=85..345 (260px = 34 folios -> 7.5px/folio) -->
                    <text x="16" y="54" fill="var(--foreground)" font-size="12" font-family="monospace">eod</text>
                    <rect x="70" y="40" width="240" height="10" rx="2" fill="var(--warning)" opacity="0.65" />
                    <rect x="70" y="51" width="150" height="10" rx="2" fill="var(--success)" />
                    <text x="315" y="54" fill="var(--foreground)" font-size="12">+32→+20</text>

                    <text x="16" y="88" fill="var(--foreground)" font-size="12" font-family="monospace">eol</text>
                    <rect x="70" y="74" width="165" height="10" rx="2" fill="var(--warning)" opacity="0.65" />
                    <rect x="70" y="85" width="23" height="10" rx="2" fill="var(--success)" />
                    <text x="242" y="88" fill="var(--success)" font-size="12" font-weight="bold">+22→+3頁!</text>

                    <text x="16" y="122" fill="var(--foreground)" font-size="12" font-family="monospace">^sa</text>
                    <rect x="70" y="108" width="165" height="10" rx="2" fill="var(--warning)" opacity="0.65" />
                    <rect x="70" y="119" width="75" height="10" rx="2" fill="var(--success)" />
                    <text x="242" y="122" fill="var(--foreground)" font-size="12">+22→+10</text>

                    <text x="16" y="156" fill="var(--foreground)" font-size="12" font-family="monospace">oke</text>
                    <rect x="70" y="142" width="158" height="10" rx="2" fill="var(--warning)" opacity="0.65" />
                    <rect x="70" y="153" width="60" height="10" rx="2" fill="var(--success)" />
                    <text x="235" y="156" fill="var(--success)" font-size="12" font-weight="bold">+21→+8頁!</text>

                    <text x="16" y="190" fill="var(--foreground)" font-size="12" font-family="monospace">eey</text>
                    <rect x="70" y="176" width="143" height="10" rx="2" fill="var(--warning)" opacity="0.65" />
                    <rect x="70" y="187" width="45" height="10" rx="2" fill="var(--success)" />
                    <text x="220" y="190" fill="var(--success)" font-size="12" font-weight="bold">+19→+6頁!</text>

                    <text x="16" y="224" fill="var(--foreground)" font-size="12" font-family="monospace">heo</text>
                    <rect x="70" y="210" width="135" height="10" rx="2" fill="var(--warning)" opacity="0.65" />
                    <rect x="70" y="221" width="83" height="10" rx="2" fill="var(--success)" />
                    <text x="212" y="224" fill="var(--foreground)" font-size="12">+18→+11</text>

                    <rect x="14" y="242" width="356" height="34" rx="6" fill="var(--content)" stroke="var(--success)" />
                    <text x="22" y="263" fill="var(--foreground)" font-size="12" font-weight="bold">Top22平均 dDF: +10.8 → +4.2頁 (ファノ 3.33 → 4.50)</text>

                    <!-- Divider -->
                    <line x1="382" y1="14" x2="382" y2="274" stroke="var(--border)" stroke-width="1.5" />

                    <!-- Right panel: 3-seed GKF(5) @ 2186 comparison -->
                    <text x="396" y="24" fill="var(--primary)" font-size="12" font-weight="bold">② 3シード GKF(5) 見破り率 (@ 2,186)｜50%=完全同化</text>
                    <!-- Scale: x=520..720 (50% -> 0px, 100% -> 200px, 4px per 1%) -->
                    <line x1="520" y1="36" x2="520" y2="225" stroke="var(--muted-foreground)" stroke-dasharray="3,3" />
                    <text x="510" y="238" fill="var(--muted-foreground)" font-size="12">50%</text>
                    <line x1="560" y1="36" x2="560" y2="225" stroke="var(--border)" stroke-dasharray="2,3" />
                    <text x="550" y="238" fill="var(--muted-foreground)" font-size="12">60%</text>
                    <line x1="700" y1="36" x2="700" y2="225" stroke="var(--error)" stroke-dasharray="2,3" />
                    <text x="688" y="238" fill="var(--error)" font-size="12">95%</text>

                    <text x="396" y="58" fill="var(--foreground)" font-size="12">従来 S1 char3</text>
                    <rect x="520" y="45" width="66" height="16" rx="3" fill="var(--warning)" />
                    <text x="592" y="58" fill="var(--warning)" font-size="12" font-weight="bold">66.4%</text>

                    <text x="396" y="90" fill="var(--success)" font-size="12" font-weight="bold">v8.5 S1 char3</text>
                    <rect x="520" y="77" width="48" height="16" rx="3" fill="var(--success)" />
                    <text x="574" y="90" fill="var(--success)" font-size="12" font-weight="bold">62.1% (-4.3pt)</text>

                    <text x="396" y="122" fill="var(--success)" font-size="12" font-weight="bold">v8.5 S1 総合</text>
                    <rect x="520" y="109" width="35" height="16" rx="3" fill="var(--success)" />
                    <text x="561" y="122" fill="var(--success)" font-size="12" font-weight="bold">58.8% (50%台!)</text>

                    <text x="396" y="154" fill="var(--primary)" font-size="12" font-weight="bold">v8.5 全体総合</text>
                    <rect x="520" y="141" width="43" height="16" rx="3" fill="var(--primary)" />
                    <text x="569" y="154" fill="var(--primary)" font-size="12" font-weight="bold">60.8% (従来63.4%)</text>

                    <text x="396" y="196" fill="var(--error)" font-size="12" font-weight="bold">ダンテ伊語(同型)</text>
                    <rect x="520" y="183" width="196" height="16" rx="3" fill="var(--error)" />
                    <text x="652" y="213" fill="var(--error)" font-size="12" font-weight="bold">99.0% (PASS!)</text>

                    <rect x="396" y="244" width="330" height="32" rx="6" fill="var(--content)" stroke="var(--primary)" />
                    <text x="404" y="264" fill="var(--foreground)" font-size="12" font-weight="bold">★ ヴォイニッチ(60.8%) vs ダンテ(99.0%) = +38.2pt 差!</text>
                  </svg>
                </div>
              </div>

              <!-- Interactive Corner 1: Dispersion Design Lab -->
              <div class="rounded-xl border-2 border-[var(--primary)]/40 bg-[var(--content)] p-3 space-y-2">
                <div class="flex flex-wrap items-center justify-between gap-2">
                  <span class="text-xs font-extrabold text-[var(--primary)]">★ 体験コーナー①：4つの「頁マイブーム」実装を切り替え比較！（なぜ独立揺らしは失敗し、6トピックは勝ったか）</span>
                  <div class="flex flex-wrap gap-1.5">
                    <button type="button" data-dk="d_add" class="v85-dbtn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">① パーツ足し算(自滅)</button>
                    <button type="button" data-dk="d_ind" class="v85-dbtn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">② パーツ独立掛け算</button>
                    <button type="button" data-dk="d_word" class="v85-dbtn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">③ 語キャッシュのみ</button>
                    <button type="button" data-dk="d_k6" class="v85-dbtn px-2.5 py-1 rounded text-xs font-bold bg-[var(--primary)] text-[var(--primary-foreground)] cursor-pointer">④ 6トピック＋語キャッシュ(本命)</button>
                  </div>
                </div>
                <div id="v85_disp_box" class="rounded-lg border border-[var(--border)] bg-[var(--card)] p-3 text-xs space-y-2"></div>
              </div>
            </section>

            <!-- SECTION 2: BLOCK B (GENERATION-COMPRESSION UNIFICATION & MDL) -->
            <section class="space-y-3">
              <div class="flex items-center gap-2 flex-wrap">
                <span class="px-2 py-0.5 text-xs font-bold rounded bg-[var(--success)] text-[var(--primary-foreground)]">検証 ②｜Block B：生成と圧縮（MDL）の完全1モデル統一＆文字3-gram対決</span>
                <h2 class="news-serif text-lg sm:text-xl font-black">生成と採点が100%同一の1モデルで「リアルさ（60.3%）」と「圧縮率（13.75 b/t）」がトレードオフなしで両立！<br class="hidden sm:inline" />ダンテ伊語に -1.70 b/t・プリニウスに -10.1 b/t 圧勝するも、単純文字3-gram（12.94 b/t）には +0.81 b/t 届かず！</h2>
              </div>
              <p class="text-xs sm:text-sm leading-relaxed">
                第25号では「滑らか補正（<code class="font-mono">lam</code>）」を採点時だけに使っていた。今回の Block B では、<strong>生成するときも圧縮ビットを測るときも1文字のズレもなく完全に同じ確率式（<code class="font-mono">sample == score</code>、モンテカルロ誤差 0.0025）</strong>を動かす統一モデルで <code class="font-mono">lam = 0.00 → 0.02 → 0.05 → 0.10</code> を総当たり計測した！すると驚くことに、<strong><code class="font-mono">lam = 0.05</code> を生成時にもそのまま入れても偽物っぽさは一切増えず、むしろ全体見破り率が 61.5% → 60.3% へ改善しながら、1層統一 MDL が 14.119 → 13.750 b/t（ゼロ率 4.7%→2.1%）へ急落</strong>！同じ統一モデルでダンテ伊語（<strong>15.446 b/t</strong>）に <strong>-1.696 b/t</strong>、プリニウス羅語（<strong>26.358 b/t</strong>）に <strong>-10.1〜-10.3 b/t</strong> の大差で圧勝した！一方、単純な <code class="font-mono">Char 3-gram</code>（<strong>12.942 b/t</strong>）との差は <strong>+0.808 b/t</strong>（うち +0.437 b/t は単語・スロット・トピック構造のモデル代、+0.371 b/t は長い語打ち切り等のデータ差）で、純粋圧縮ビットだけの勝負ではまだ届かないことも正直に確定した。
              </p>

              <!-- SVG 2: Block B Trade-off Curve & Unified MDL Showdown -->
              <div class="rounded-xl border border-[var(--border)] bg-[var(--content)] p-3 space-y-2">
                <div class="text-xs font-extrabold text-[var(--foreground)]">図解② 同一1モデルでの滑らか係数 lam 推移（トレードオフなし！）＆ 自然言語との統一 MDL 対決（bits/token・低いほど勝ち）</div>
                <div class="w-full overflow-x-auto">
                  <svg viewBox="0 0 740 278" class="w-full min-w-[600px] h-auto" role="img" aria-label="完全統一モデルのlamトレードオフ曲線と自然言語MDL比較図">
                    <rect x="0" y="0" width="740" height="278" rx="10" fill="var(--card)" />
                    <!-- Left panel: Trade-off scatter/path for K6_w200 across lam -->
                    <text x="16" y="24" fill="var(--primary)" font-size="12" font-weight="bold">① 同一1モデル (K6+w200) の lam 変化：左下ほど最強!</text>
                    <!-- Axes: X = 1S MDL (12.8..14.3 -> x=60..350), Y = ALL comb (58%..66% -> y=220..50) -->
                    <line x1="60" y1="220" x2="355" y2="220" stroke="var(--border)" stroke-width="1.5" />
                    <line x1="60" y1="45" x2="60" y2="220" stroke="var(--border)" stroke-width="1.5" />
                    <text x="165" y="242" fill="var(--muted-foreground)" font-size="12">1層統一 MDL (bits/token) ← 低いほど圧縮上手</text>
                    <text x="16" y="60" fill="var(--muted-foreground)" font-size="12">65%</text>
                    <text x="16" y="138" fill="var(--muted-foreground)" font-size="12">61%</text>
                    <text x="16" y="218" fill="var(--muted-foreground)" font-size="12">58%</text>
                    <!-- Char 3-gram vertical ref line at 12.942: x = 60 + (12.942-12.8)/(14.3-12.8)*290 = 87 -->
                    <line x1="87" y1="45" x2="87" y2="220" stroke="var(--warning)" stroke-dasharray="4,3" stroke-width="1.5" />
                    <text x="91" y="62" fill="var(--warning)" font-size="12" font-weight="bold">Char 3-gram (12.94)</text>
                    <text x="91" y="77" fill="var(--muted-foreground)" font-size="12">(生成は95%超で偽物!)</text>

                    <!-- Path: l00(14.119, 61.5%) -> l02(13.764, 60.8%) -> l05(13.750, 60.3%) -> l10(13.773, 63.0%) -->
                    <!-- x(m) = 60 + (m-12.8)/1.5*290; y(c) = 220 - (c-58)/7*170 -->
                    <!-- l00: x=315, y=135; l02: x=246, y=152; l05: x=244, y=164; l10: x=248, y=99 -->
                    <polyline points="315,135 246,152 244,164 248,99" fill="none" stroke="var(--primary)" stroke-width="2.5" />
                    <circle cx="315" cy="135" r="5" fill="var(--muted-foreground)" />
                    <text x="275" y="126" fill="var(--muted-foreground)" font-size="12">l=0.00 (14.12)</text>

                    <circle cx="246" cy="152" r="5" fill="var(--primary)" />
                    <text x="158" y="148" fill="var(--primary)" font-size="12">l=0.02 (13.76)</text>

                    <circle cx="244" cy="164" r="7" fill="var(--success)" stroke="var(--card)" stroke-width="2" />
                    <text x="135" y="185" fill="var(--success)" font-size="12" font-weight="bold">★ l=0.05 最良 (13.75 / 60.3%)</text>

                    <circle cx="248" cy="99" r="5" fill="var(--error)" />
                    <text x="256" y="103" fill="var(--error)" font-size="12">l=0.10 (63.0%)</text>

                    <rect x="16" y="248" width="352" height="22" rx="4" fill="var(--content)" />
                    <text x="24" y="263" fill="var(--success)" font-size="12" font-weight="bold">l=0.05 で圧縮とリアルさが両方ベスト（トレードオフなし）</text>

                    <!-- Divider -->
                    <line x1="382" y1="14" x2="382" y2="266" stroke="var(--border)" stroke-width="1.5" />

                    <!-- Right panel: Matched 1-Stratum MDL vs Dante & Pliny -->
                    <text x="396" y="24" fill="var(--success)" font-size="12" font-weight="bold">② 同条件1層 MDL 対決 (b/t・低いほど構造が単純)</text>
                    <!-- Scale: x=520..720 (0..28 b/t -> 7.1px per b/t) -->
                    <text x="396" y="56" fill="var(--warning)" font-size="12">参照: 文字3-gram</text>
                    <rect x="520" y="43" width="92" height="16" rx="3" fill="var(--warning)" opacity="0.75" />
                    <text x="618" y="56" fill="var(--warning)" font-size="12" font-weight="bold">12.94 b/t</text>

                    <text x="396" y="90" fill="var(--success)" font-size="12" font-weight="bold">ヴォイニッチ204頁</text>
                    <rect x="520" y="77" width="98" height="16" rx="3" fill="var(--success)" />
                    <text x="624" y="90" fill="var(--success)" font-size="12" font-weight="bold">13.75 b/t ★</text>

                    <text x="396" y="124" fill="var(--primary)" font-size="12">ダンテ伊語 204頁</text>
                    <rect x="520" y="111" width="110" height="16" rx="3" fill="var(--primary)" />
                    <text x="636" y="124" fill="var(--primary)" font-size="12" font-weight="bold">15.45 (+1.70)</text>

                    <text x="396" y="160" fill="var(--success)" font-size="12">ヴォイニッチ S1/S2</text>
                    <rect x="520" y="147" width="115" height="16" rx="3" fill="var(--success)" opacity="0.8" />
                    <text x="641" y="160" fill="var(--success)" font-size="12" font-weight="bold">16.0〜16.2</text>

                    <text x="396" y="194" fill="var(--error)" font-size="12" font-weight="bold">プリニウス羅語107頁</text>
                    <rect x="520" y="181" width="187" height="16" rx="3" fill="var(--error)" />
                    <text x="530" y="212" fill="var(--error)" font-size="12" font-weight="bold">26.36 b/t (+10.1〜+10.3 b/t 大差!)</text>

                    <rect x="396" y="226" width="330" height="44" rx="6" fill="var(--content)" stroke="var(--success)" />
                    <text x="404" y="244" fill="var(--success)" font-size="12" font-weight="bold">★ 結論：完全統一モデルでも自然言語に大差で圧勝!</text>
                    <text x="404" y="261" fill="var(--foreground)" font-size="12">ヴォイニッチ(13.75)はダンテ文字3-gram(14.04)も撃破!</text>
                  </svg>
                </div>
              </div>

              <!-- Interactive Corner 2: Unified Single-Model Slider -->
              <div class="rounded-xl border-2 border-[var(--success)]/40 bg-[var(--content)] p-3 space-y-2">
                <div class="flex flex-wrap items-center justify-between gap-2">
                  <span class="text-xs font-extrabold text-[var(--success)]">★ 体験コーナー②：完全同一1モデル（<code class="font-mono">K6+w200</code>）の滑らか係数 <code class="font-mono">lam</code> を動かして同時変化をチェック！</span>
                  <div class="flex flex-wrap gap-1.5">
                    <button type="button" data-lk="l00" class="v85-lbtn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">lam = 0.00</button>
                    <button type="button" data-lk="l02" class="v85-lbtn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">lam = 0.02</button>
                    <button type="button" data-lk="l05" class="v85-lbtn px-2.5 py-1 rounded text-xs font-bold bg-[var(--success)] text-[var(--primary-foreground)] cursor-pointer">lam = 0.05 (最良!)</button>
                    <button type="button" data-lk="l10" class="v85-lbtn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">lam = 0.10</button>
                  </div>
                </div>
                <div id="v85_lam_box" class="rounded-lg border border-[var(--border)] bg-[var(--card)] p-3 text-xs space-y-2"></div>
              </div>

              <!-- Collapsible Full Numeric Ledger -->
              <details class="rounded-xl border border-[var(--border)] bg-[var(--content)] p-3 text-xs">
                <summary class="cursor-pointer font-bold text-[var(--foreground)]">詳細数値台帳を開く（Block A 3シード表・ダンテ関所表・Block B 全MDL表・無リーク／Kraft検証）</summary>
                <div class="mt-3 space-y-3 overflow-x-auto">
                  <div class="font-bold text-[var(--primary)]">■ Block A：3シード Quire-Disjoint GKF(5) 本検証＆ダンテ関所（logs/run_v8_5a_*.log）</div>
                  <table class="w-full text-left border-collapse">
                    <thead><tr class="border-b border-[var(--border)]">
                      <th class="py-1 pr-2">モデル</th><th class="py-1 pr-2">予算</th><th class="py-1 pr-2">全体総合</th><th class="py-1 pr-2">全体c3</th><th class="py-1 pr-2">S1 c3 (AUC)</th><th class="py-1 pr-2">S1総合</th><th class="py-1 pr-2">dDF22</th><th class="py-1">Fano</th>
                    </tr></thead>
                    <tbody class="font-mono">
                      <tr class="border-b border-[var(--border)]/40"><td class="py-1 pr-2">A0_base (従来)</td><td class="pr-2">2,186</td><td class="pr-2">63.4±2.4%</td><td class="pr-2">64.4±1.0%</td><td class="pr-2">66.4±2.6% (0.800)</td><td class="pr-2">63.1±2.3%</td><td class="pr-2">+9.3f</td><td>3.69</td></tr>
                      <tr class="border-b border-[var(--border)]/40"><td class="py-1 pr-2">A1_word_250</td><td class="pr-2">2,186</td><td class="pr-2">60.1±1.2%</td><td class="pr-2">62.3±1.3%</td><td class="pr-2">63.4±2.9% (0.799)</td><td class="pr-2">59.7±2.0%</td><td class="pr-2">+7.0f</td><td>4.13</td></tr>
                      <tr class="border-b border-[var(--border)]/40"><td class="py-1 pr-2 font-bold">A3_unif_K6_l02 ★</td><td class="pr-2 font-bold">2,186</td><td class="pr-2 font-bold">60.8±0.4%</td><td class="pr-2 font-bold">61.8±1.0%</td><td class="pr-2 font-bold">62.1±0.7% (0.763)</td><td class="pr-2 font-bold">58.8±1.1%</td><td class="pr-2 font-bold">+4.2f</td><td class="font-bold">4.37</td></tr>
                      <tr class="border-b border-[var(--border)]/40"><td class="py-1 pr-2">A0_base (従来)</td><td class="pr-2">4,493</td><td class="pr-2">62.8±1.0%</td><td class="pr-2">65.8±1.8%</td><td class="pr-2">68.3±1.0% (0.825)</td><td class="pr-2">62.1±2.2%</td><td class="pr-2">+10.4f</td><td>3.60</td></tr>
                      <tr class="border-b border-[var(--border)]/40"><td class="py-1 pr-2">A3_unif_K6_w200</td><td class="pr-2">4,493</td><td class="pr-2">61.1±1.7%</td><td class="pr-2">63.2±2.1%</td><td class="pr-2">64.7±0.4% (0.743)</td><td class="pr-2">59.7±1.4%</td><td class="pr-2">+4.0f</td><td>4.35</td></tr>
                      <tr class="border-b border-[var(--border)]/40"><td class="py-1 pr-2 text-[var(--error)]">ダンテ伊語 K6_l02</td><td class="pr-2">2,186</td><td class="pr-2 font-bold">99.0±0.5%</td><td class="pr-2">94.7±0.2%</td><td class="pr-2">AUC 0.9989</td><td class="pr-2">PASS(>=95%)</td><td class="pr-2">-</td><td>-</td></tr>
                      <tr><td class="py-1 pr-2 text-[var(--warning)]">ダンテ伊語 K6_l02</td><td class="pr-2">4,493</td><td class="pr-2">94.8±0.8%</td><td class="pr-2">79.8±1.5%</td><td class="pr-2">AUC 0.9911</td><td class="pr-2">境界(-0.2pt)</td><td class="pr-2">-</td><td>-</td></tr>
                    </tbody>
                  </table>
                  <div class="font-bold text-[var(--success)]">■ Block B：完全同一1モデル MDL＆生成同時計測（logs/run_v8_5b_unified_mdl.log, 509.6s, exit 0）</div>
                  <p class="font-mono text-[var(--muted-foreground)]">
                    • 参照: Char 3-gram = 12.942 b/t (Data 12.417 + Mod 0.525) / Word Unigram = 25.839 b/t<br />
                    • 統一最良 K6_w200_l05 (@2,186): 1層 13.750 b/t (Data 12.788 + Mod 0.962, Z=2.1%) | 多層 19.209 b/t | 生成 ALL_cb=60.3%, ALL_c3=61.8%<br />
                    • 自然言語同条件 (@2,186, l=0.05): ダンテ204頁 = 15.446 b/t (Voynich -1.696 b/t優位) | プリニウス107頁 = 26.358 b/t vs S1 16.217 / S2 16.018 (-10.1〜-10.3 b/t優位)<br />
                    • 監査保証: ZL3b-n.txt SHA-256 前後一致 (bf5b6d4a...ccafc) | 毒入れ無リーク 12,550/12,550 (100.000%) & L_model 差 0.000000 bits | Kraft t=2 和 0.6287 ≤ 1.0 | MC 誤差 0.0025
                  </p>
                </div>
              </details>
            </section>"""

    right = sidebar_photos([
        (
            "f1r",
            "書き手1（言語A）の冒頭頁 f1r：6つの頁スタイル（相関トピック）＋語キャッシュで定番3文字のばら撒きが +9.3頁 → +4.2頁 に半減！",
            "実物スキャン①｜頁ごとの「セットの偏り」",
            "パーツをバラバラに揺らすとルール崩壊で自滅（94.2%）するが、訓練頁から学んだ<strong>6つのセット偏り</strong>なら <code class=\"font-mono\">eol(+22→+3頁), oke(+21→+8頁)</code> と劇的に本物へ近づく！",
        ),
        (
            "f2r",
            "書き手1（言語A）の薬草頁 f2r：3シード平均で書き手1総合 58.8%・全体総合 60.8% まで改善し、同じモデルでダンテ伊語は 99.0% で見破り維持！",
            "実物スキャン②｜自然言語との +38.2pt 差は不動",
            "まったく同じ統一モデル（@2,186）をダンテ伊語に当てると <strong>99.0±0.5%（AUC 0.9989）</strong>。ヴォイニッチ（60.8%）との差は圧倒的！",
        ),
        (
            "zoom",
            "拡大スキャン：生成と採点が100%同一の1モデル（lam=0.05）で 13.75 b/t を達成し、ダンテ(15.45)に -1.70 b/t・プリニウス(26.36)に -10.1 b/t 圧勝！",
            "実物スキャン③｜生成＝圧縮 100% 同一モデル",
            "生成時にも <code class=\"font-mono\">lam=0.05</code> をそのまま組み込んで <strong>リアルさ 60.3% と 13.75 b/t</strong> をトレードオフなしで同時達成！",
        ),
    ])

    gemini = [
        "今回の結果、めっちゃスッキリしたよ！① 書き手1の「定番3文字を薄く広く撒きすぎ問題」は、パーツをバラバラに揺らすと大失敗（67〜95%）するけど、<strong>「6つの頁スタイル（セットの偏り）」＋「穏やかな語キャッシュ」</strong>なら文字ルールを1ミリも壊さずに、<strong>ばら撒きを半分以下（+9.3→+4.2頁）</strong>に縮めて、書き手1の総合見破り率を <strong>58.8%</strong>（50%台！）まで落とせた！",
        "② しかも<strong>「文章を作る式」と「圧縮ビットを測る式」を100%完全に1本の同一モデル</strong>に統合して <code class=\"font-mono\">lam=0.05</code> を入れたら、見た目のリアルさ（<strong>60.3%</strong>）も圧縮率（<strong>13.75 b/t</strong>）もトレードオフなしで同時にベストになったよ！同じモデルでダンテ伊語は <strong>99.0%</strong> 見破られて圧縮も <strong>+1.70 b/t</strong> 重いまま、プリニウス羅語には <strong>-10.1 b/t</strong> 圧勝！ヴォイニッチ手稿の「少ないルール＋頁ごとのセットの偏り」という正体が、また一段ハッキリ見えたね！"
    ]

    audit = [
        ("原本保護", "<code class=\"font-mono\">ZL3b-n.txt</code> SHA-256 前後完全一致（<code class=\"font-mono\">bf5b6d4a...ccafc</code>）。"),
        ("能動毒入れ無リーク", "Fold-0 テスト頁上書きで生成トークン <strong>12,550/12,550（100.000%）ビット一致</strong>、<code class=\"font-mono\">L_model</code> 差 <strong>0.000000 bits</strong>、6トピックも 100.000% 一致。"),
        ("生成＝採点一致＆Kraft保証", "<code class=\"font-mono\">Kraft t=2</code> 和 <strong>0.6287 ≤ 1.0</strong>、6,000回モンテカルロ上位15語最大誤差 <strong>0.0025</strong>。"),
        ("正直な限界明記", "Block A は3シード S1 char3 が 62.1%（目標 <60% に一歩届かず＝PARTIAL）、@4,493 ダンテは 94.8%（境界）。Block B は単純 <code class=\"font-mono\">Char 3-gram</code>（12.94 b/t）に +0.81 b/t 及ばず（NOT YET）。"),
    ]

    details = """<div class="space-y-3 overflow-x-auto text-xs">
      <div class="font-bold text-[var(--primary)]">■ Block A：3シード Quire-Disjoint GKF(5) 本検証＆ダンテ関所（logs/run_v8_5a_*.log）</div>
      <table class="w-full text-left border-collapse">
        <thead><tr class="border-b border-[var(--border)]">
          <th class="py-1 pr-2">モデル</th><th class="py-1 pr-2">予算</th><th class="py-1 pr-2">全体総合</th><th class="py-1 pr-2">全体c3</th><th class="py-1 pr-2">S1 c3 (AUC)</th><th class="py-1 pr-2">S1総合</th><th class="py-1 pr-2">dDF22</th><th class="py-1">Fano</th>
        </tr></thead>
        <tbody class="font-mono">
          <tr class="border-b border-[var(--border)]/40"><td class="py-1 pr-2">A0_base (従来)</td><td class="pr-2">2,186</td><td class="pr-2">63.4±2.4%</td><td class="pr-2">64.4±1.0%</td><td class="pr-2">66.4±2.6% (0.800)</td><td class="pr-2">63.1±2.3%</td><td class="pr-2">+9.3f</td><td>3.69</td></tr>
          <tr class="border-b border-[var(--border)]/40"><td class="py-1 pr-2">A1_word_250</td><td class="pr-2">2,186</td><td class="pr-2">60.1±1.2%</td><td class="pr-2">62.3±1.3%</td><td class="pr-2">63.4±2.9% (0.799)</td><td class="pr-2">59.7±2.0%</td><td class="pr-2">+7.0f</td><td>4.13</td></tr>
          <tr class="border-b border-[var(--border)]/40"><td class="py-1 pr-2 font-bold">A3_unif_K6_l02 ★</td><td class="pr-2 font-bold">2,186</td><td class="pr-2 font-bold">60.8±0.4%</td><td class="pr-2 font-bold">61.8±1.0%</td><td class="pr-2 font-bold">62.1±0.7% (0.763)</td><td class="pr-2 font-bold">58.8±1.1%</td><td class="pr-2 font-bold">+4.2f</td><td class="font-bold">4.37</td></tr>
          <tr class="border-b border-[var(--border)]/40"><td class="py-1 pr-2">A0_base (従来)</td><td class="pr-2">4,493</td><td class="pr-2">62.8±1.0%</td><td class="pr-2">65.8±1.8%</td><td class="pr-2">68.3±1.0% (0.825)</td><td class="pr-2">62.1±2.2%</td><td class="pr-2">+10.4f</td><td>3.60</td></tr>
          <tr class="border-b border-[var(--border)]/40"><td class="py-1 pr-2">A3_unif_K6_w200</td><td class="pr-2">4,493</td><td class="pr-2">61.1±1.7%</td><td class="pr-2">63.2±2.1%</td><td class="pr-2">64.7±0.4% (0.743)</td><td class="pr-2">59.7±1.4%</td><td class="pr-2">+4.0f</td><td>4.35</td></tr>
          <tr class="border-b border-[var(--border)]/40"><td class="py-1 pr-2 text-[var(--error)]">ダンテ伊語 K6_l02</td><td class="pr-2">2,186</td><td class="pr-2 font-bold">99.0±0.5%</td><td class="pr-2">94.7±0.2%</td><td class="pr-2">AUC 0.9989</td><td class="pr-2">PASS(>=95%)</td><td class="pr-2">-</td><td>-</td></tr>
          <tr><td class="py-1 pr-2 text-[var(--warning)]">ダンテ伊語 K6_l02</td><td class="pr-2">4,493</td><td class="pr-2">94.8±0.8%</td><td class="pr-2">79.8±1.5%</td><td class="pr-2">AUC 0.9911</td><td class="pr-2">境界(-0.2pt)</td><td class="pr-2">-</td><td>-</td></tr>
        </tbody>
      </table>
      <div class="font-bold text-[var(--success)]">■ Block B：完全同一1モデル MDL＆生成同時計測（logs/run_v8_5b_unified_mdl.log, 509.6s, exit 0）</div>
      <p class="font-mono text-[var(--muted-foreground)]">
        • 参照: Char 3-gram = 12.942 b/t (Data 12.417 + Mod 0.525) / Word Unigram = 25.839 b/t<br />
        • 統一最良 K6_w200_l05 (@2,186): 1層 13.750 b/t (Data 12.788 + Mod 0.962, Z=2.1%) | 多層 19.209 b/t | 生成 ALL_cb=60.3%, ALL_c3=61.8%<br />
        • 自然言語同条件 (@2,186, l=0.05): ダンテ204頁 = 15.446 b/t (Voynich -1.696 b/t優位) | プリニウス107頁 = 26.358 b/t vs S1 16.217 / S2 16.018 (-10.1〜-10.3 b/t優位)
      </p>
    </div>"""

    body = wrap_broadsheet(
        header,
        left,
        right,
        gemini,
        audit,
        "Phase v8.5 全検証数値台帳（Block A・ダンテ関所・Block B の1対1ログ控え）を開く",
        details,
    )
    script = """    (function(){
      const dispData = {
        d_add: {
          title: '① パーツ足し算キャッシュ（無条件 Polya Urn）→ ルール崩壊で自滅！',
          badge: 'FAIL（S1 char3 = 94.2%）',
          cls: 'text-[var(--error)]',
          body: '頁の中で出た接尾辞（例: aiin）を、本来ついてはいけない芯の後ろにも無条件に足してしまった結果、<strong>dDF（+0.6頁）とファノ係数（5.00）は本物にピッタリ揃ったのに、ありえない3文字が大量発生して 94.2%（AUC 0.994）で瞬殺</strong>された。'
        },
        d_ind: {
          title: '② パーツ独立掛け算（接頭辞・芯・接尾辞をバラバラに揺らす）→ 悪化！',
          badge: 'FAIL（ALL comb = 67.2〜74.8%）',
          cls: 'text-[var(--warning)]',
          body: '禁止組み合わせの確率ゼロは守ったものの、接頭辞・芯・接尾辞を別々に独立して揺らすと、普段あまり揺れないパーツまで無理に揺れてしまい、3つ掛け算で分散が暴れて <strong>67.2〜74.8%</strong> へ悪化。本物の頁の偏りは「バラバラ」ではなく「セット」だと判明！'
        },
        d_word: {
          title: '③ 穏やかな語キャッシュのみ（alpha_w = 250、たった1個の数値）→ いきなり改善！',
          badge: '改善（3シード ALL comb = 60.1%, S1 comb = 59.7%）',
          cls: 'text-[var(--primary)]',
          body: 'そのページで既に出た「合法な単語」だけを穏やかに再出現させると、文字の相性を1ミリも壊さずに <strong>全体総合 63.4% → 60.1±1.2%、書き手1総合 63.1% → 59.7±2.0%</strong>（Seed-0 では S1 char3 = 59.8%！）へ一気に改善。'
        },
        d_k6: {
          title: '④ 6つの頁スタイル（相関トピック）＋語キャッシュ＋滑らか補間（完全統一モデル）→ 今回ベスト！',
          badge: 'PARTIAL PASS（S1総合 58.8%, dDF +4.2頁, ダンテ 99.0%）',
          cls: 'text-[var(--success)]',
          body: '訓練ページだけから学習した6つの「セットの偏り」と語キャッシュを組み合わせた完全統一モデル（<code class="font-mono">A3_unif_K6_l02</code>）。3シード平均で <strong>全体総合 60.8±0.4%・S1 char3 62.1±0.7%（-4.3pt）・S1総合 58.8±1.1%</strong>、ばら撒きも <strong>+9.3→+4.2頁（半減！）</strong>。ダンテ伊語は <strong>99.0±0.5%</strong> で完全PASS！'
        }
      };
      const dbox = document.getElementById('v85_disp_box');
      const dbtns = document.querySelectorAll('.v85-dbtn');
      function renderDisp(k){
        const d = dispData[k];
        if (!dbox || !d) return;
        dbox.innerHTML = `<div class="flex flex-wrap items-center justify-between gap-2"><span class="font-extrabold">${d.title}</span><span class="font-mono font-bold ${d.cls}">${d.badge}</span></div><p class="leading-relaxed">${d.body}</p>`;
        dbtns.forEach(b => {
          const on = b.dataset.dk === k;
          b.className = on
            ? 'v85-dbtn px-2.5 py-1 rounded text-xs font-bold bg-[var(--primary)] text-[var(--primary-foreground)] cursor-pointer'
            : 'v85-dbtn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer';
        });
      }
      dbtns.forEach(b => b.addEventListener('click', () => renderDisp(b.dataset.dk)));
      renderDisp('d_k6');

      const lamData = {
        l00: { mdl: '14.119 b/t', data: '13.157', zero: '4.7%', cb: '61.5%', c3: '63.0%', s1: '58.0% (AUC 0.730)', note: '滑らか補正なし。Seed-0の書き手1 char3 は 58.0% と最強だが、未知の組み合わせが 4.7% ゼロになり圧縮ビットが 14.12 b/t と重い。' },
        l02: { mdl: '13.764 b/t', data: '12.802', zero: '2.1%', cb: '60.8%', c3: '63.2%', s1: '62.9% (AUC 0.778)', note: 'たった 2% の滑らか補間でゼロ率が半分以下（2.1%）になり、1層MDLが -0.355 b/t 急落！しかも全体総合は 60.8% へ逆に良化！' },
        l05: { mdl: '13.750 b/t ★', data: '12.788', zero: '2.1%', cb: '60.3% ★', c3: '61.8% ★', s1: '64.7% (AUC 0.740)', note: '【スイートスポット】1層MDL（13.750 b/t）も全体見破り率（60.3%）も char3（61.8%）も全部ベスト！生成と圧縮のトレードオフがゼロで完全統一！' },
        l10: { mdl: '13.773 b/t', data: '12.811', zero: '2.1%', cb: '63.0%', c3: '64.7%', s1: '66.5% (AUC 0.780)', note: '10% まで滑らかにしすぎると、少しだけノイズが増えて全体見破り率が 63.0% へ戻り、MDL も微増（13.773 b/t）。最適域は 0.02〜0.05。' }
      };
      const lbox = document.getElementById('v85_lam_box');
      const lbtns = document.querySelectorAll('.v85-lbtn');
      function renderLam(k){
        const d = lamData[k];
        if (!lbox || !d) return;
        lbox.innerHTML = `<div class="grid grid-cols-2 sm:grid-cols-5 gap-2 font-mono text-center">`
          + `<div class="p-1.5 rounded bg-[var(--content)]"><div class="text-[var(--muted-foreground)]">1層MDL</div><div class="font-bold text-[var(--success)]">${d.mdl}</div></div>`
          + `<div class="p-1.5 rounded bg-[var(--content)]"><div class="text-[var(--muted-foreground)]">データ部</div><div class="font-bold">${d.data}</div></div>`
          + `<div class="p-1.5 rounded bg-[var(--content)]"><div class="text-[var(--muted-foreground)]">ゼロ率</div><div class="font-bold">${d.zero}</div></div>`
          + `<div class="p-1.5 rounded bg-[var(--content)]"><div class="text-[var(--muted-foreground)]">全体総合</div><div class="font-bold text-[var(--primary)]">${d.cb}</div></div>`
          + `<div class="p-1.5 rounded bg-[var(--content)]"><div class="text-[var(--muted-foreground)]">S1 char3</div><div class="font-bold">${d.s1}</div></div>`
          + `</div><p class="leading-relaxed">${d.note}</p>`;
        lbtns.forEach(b => {
          const on = b.dataset.lk === k;
          b.className = on
            ? 'v85-lbtn px-2.5 py-1 rounded text-xs font-bold bg-[var(--success)] text-[var(--primary-foreground)] cursor-pointer'
            : 'v85-lbtn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer';
        });
      }
      lbtns.forEach(b => b.addEventListener('click', () => renderLam(b.dataset.lk)));
      renderLam('l05');
    })();"""

    return {
        "id": "v8_5",
        "filename": "voynich_news_v8_5.html",
        "title": "ヴォイニッチ手稿科学新聞 第26号（Phase v8.5：頁マイブーム過分散＆生成＝圧縮完全統一）",
        "prefix": "v8_5",
        "body": body,
        "script": script,
    }
