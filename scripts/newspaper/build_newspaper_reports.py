#!/usr/bin/env python3
"""
build_newspaper_reports.py

Reproducible generator for all 8 historical Voynich broadsheet newspaper editions
(v4.5 through v6.1) matching the Phase v6.2/v6.2r flagship design
(reports/voynich_news_v6_2.html & reports/voynich_news_v6_2_review.html),
plus the unified 10-issue Collected Archive (voynich_newspaper_archive.html).

Reads verbatim manuscript JPEG base64 scans from reports/voynich_tv_report_v6_1.html,
Issue 9 content from reports/voynich_news_v6_2.html, and Issue 10 content from
reports/voynich_news_v6_2_review.html, ensuring:
- Zero modification to ZL3b-n.txt or reports/voynich_tv_report_*.html
- Zero duplicate DOM IDs or JS symbol collisions across the 10-issue archive
- Semantic CSS variables only (generative_ui CSP compliant)
- >= 2 bespoke inline SVG infographics per back-issue (>= 25 in 10-issue archive)
"""

from __future__ import annotations

import base64
import html as html_lib
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

REPO_DIR = Path(__file__).resolve().parents[2]
REPORTS_DIR = REPO_DIR / "reports"
SRC_SCAN_HTML = REPORTS_DIR / "voynich_tv_report_v6_1.html"
FLAGSHIP_V62_HTML = REPORTS_DIR / "voynich_news_v6_2.html"
FLAGSHIP_V62R_HTML = REPORTS_DIR / "voynich_news_v6_2_review.html"
ARTIFACT_DIR = REPO_DIR / "reports"
FLAGSHIP_V62_ART = ARTIFACT_DIR / "voynich_news_v6_2.html"
FLAGSHIP_V62R_ART = ARTIFACT_DIR / "voynich_news_v6_2_review.html"
ARCHIVE_OUT_REPO = REPORTS_DIR / "voynich_newspaper_archive.html"
ARCHIVE_OUT_ART = ARTIFACT_DIR / "voynich_newspaper_archive.html"



def extract_verified_scans() -> Dict[str, str]:
    src = SRC_SCAN_HTML.read_text(encoding="utf-8")
    m = re.search(r"const IMGS = \{(.*?)\};", src, flags=re.S)
    if not m:
        raise RuntimeError(f"Could not find IMGS map in {SRC_SCAN_HTML}")
    scans: Dict[str, str] = {}
    for key in ("f1r", "f2r", "zoom"):
        km = re.search(rf"{key}\s*:\s*'([^']+)'", m.group(1))
        if not km:
            raise RuntimeError(f"Missing scan key '{key}' in {SRC_SCAN_HTML}")
        uri = km.group(1)
        if not uri.startswith("data:image/jpeg;base64,"):
            raise RuntimeError(f"Unexpected URI format for '{key}'")
        raw = base64.b64decode(uri.split(",", 1)[1])
        if raw[:3] != b"\xff\xd8\xff":
            raise RuntimeError(f"Invalid JPEG magic bytes for '{key}'")
        scans[key] = uri
    return scans


def masthead(issue_no: int, phase_label: str, kicker: str, headline_html: str, deck_html: str, is_h1: bool = True) -> str:
    tag = "h1" if is_h1 else "h2"
    return f"""    <header class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 sm:p-6 shadow-sm">
      <div class="flex flex-wrap items-center justify-between gap-2 text-xs text-[var(--muted-foreground)] pb-2 border-b border-[var(--border)]">
        <div class="flex flex-wrap items-center gap-2 font-bold">
          <span class="px-2 py-0.5 bg-[var(--foreground)] text-[var(--background)] rounded-sm tracking-wider">MS 408 科学検証</span>
          <span>第 {issue_no} 号（{phase_label}）</span>
          <span>｜</span>
          <span>乱数種 SEED=42</span>
        </div>
        <div class="font-mono">原本 ZL3b-n.txt 読み取り専用・完全再現</div>
      </div>

      <div class="py-3 text-center news-rule-double border-[var(--foreground)]/75 my-3">
        <div class="text-xs tracking-[0.25em] text-[var(--muted-foreground)] font-bold">VOYNICH RESEARCH CHRONICLE</div>
        <div class="news-serif text-2xl sm:text-4xl font-black tracking-wide mt-0.5">ヴォイニッチ検証新聞</div>
      </div>

      <div class="space-y-2 pt-1">
        <div class="inline-block px-2 py-0.5 text-xs font-bold bg-[var(--primary)]/15 text-[var(--primary)] border border-[var(--primary)]/30 rounded">
          {kicker}
        </div>
        <{tag} class="news-serif text-xl sm:text-3xl font-black leading-tight">
          {headline_html}
        </{tag}>
        <p class="text-xs sm:text-sm text-[var(--muted-foreground)] leading-relaxed border-l-4 border-[var(--primary)] pl-3 py-0.5">
          {deck_html}
        </p>
      </div>
    </header>"""


def sidebar_photos(photos: List[Tuple[str, str, str, str]]) -> str:
    # Each item: (img_key, lb_caption, photo_label, caption_html)
    blocks = []
    for key, lb_cap, label, cap_html in photos:
        esc_cap = lb_cap.replace("'", "\\'")
        blocks.append(f"""            <figure class="rounded-lg border border-[var(--border)] bg-[var(--content)] p-2 space-y-1.5">
              <button type="button" onclick="openLightbox('{key}', '{esc_cap}')"
                class="w-full block overflow-hidden rounded border border-[var(--border)] cursor-pointer">
                <img data-img="{key}" alt="{label}" class="w-full h-36 object-cover hover:opacity-90 transition" />
              </button>
              <figcaption class="text-xs text-[var(--muted-foreground)] leading-snug">
                <strong class="text-[var(--foreground)]">{label}</strong> {cap_html}
              </figcaption>
            </figure>""")
    return "\n".join(blocks)


def wrap_broadsheet(header_html: str, left_articles_html: str, photos_html: str, gemini_paras: List[str], audit_items: List[Tuple[str, str]], details_title: str, details_body_html: str) -> str:
    g_paras = "\n".join(f'            <p class="text-xs leading-relaxed">{p}</p>' for p in gemini_paras)
    a_items = "\n".join(
        f'              <li><strong class="text-[var(--foreground)]">{k}</strong> {v}</li>'
        for k, v in audit_items
    )
    return f"""    <div class="space-y-5">
{header_html}

      <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 sm:p-6 shadow-sm">
        <div class="grid grid-cols-1 lg:grid-cols-12 gap-6">
          <article class="lg:col-span-8 lg:pr-6 lg:border-r border-[var(--border)] space-y-6 min-w-0">
{left_articles_html}
          </article>

          <aside class="lg:col-span-4 space-y-5 min-w-0">
            <div class="space-y-3">
              <h3 class="news-serif text-sm font-black border-b-2 border-[var(--foreground)]/70 pb-1">■ 本物の手稿写真（クリックで拡大）</h3>
{photos_html}
            </div>

            <div class="rounded-xl border-2 border-[var(--primary)]/50 bg-[var(--primary)]/5 p-4 space-y-2.5">
              <div class="flex items-center justify-between border-b border-[var(--primary)]/30 pb-1.5">
                <span class="news-serif text-sm font-black text-[var(--primary)]">✎ ジェミニの取材メモ</span>
                <span class="text-xs text-[var(--muted-foreground)]">担当記者</span>
              </div>
{g_paras}
            </div>

            <div class="rounded-xl border border-[var(--border)] bg-[var(--content)] p-3.5 space-y-2 text-xs">
              <div class="news-serif text-sm font-black border-b border-[var(--border)] pb-1">■ 編集局チェック（再現性・記録）</div>
              <ul class="list-disc pl-4 space-y-1.5 text-[var(--muted-foreground)] leading-relaxed">
{a_items}
              </ul>
            </div>
          </aside>
        </div>
      </div>

      <details class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 text-xs shadow-sm">
        <summary class="cursor-pointer font-extrabold text-[var(--foreground)]">📋 {details_title}</summary>
        <div class="mt-3 space-y-2 font-mono text-[var(--muted-foreground)] overflow-x-auto">
{details_body_html}
        </div>
      </details>
    </div>"""


def wrap_standalone(title: str, prefix: str, body_html: str, script_js: str, scans: Dict[str, str]) -> str:
    return f"""<!DOCTYPE html>
<html lang="ja">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{title}</title>
  <script src="https://www.gstatic.com/antigravity/web/dev/tailwindcss.min.js"></script>
  <style>
    .news-serif {{ font-family: "Hiragino Mincho ProN", "Yu Mincho", "Noto Serif JP", Georgia, serif; }}
    .news-rule-double {{ border-top: 3px solid currentColor; border-bottom: 1px solid currentColor; padding: 3px 0; }}
  </style>
</head>
<body class="bg-[var(--background)] text-[var(--foreground)] antialiased m-0 p-0">
  <div class="max-w-5xl mx-auto px-3 sm:px-6 py-4 sm:py-6">
{body_html}
  </div>

  <!-- LIGHTBOX MODAL -->
  <div id="{prefix}lightbox" class="fixed inset-0 z-50 hidden items-center justify-center bg-black/80 p-4" onclick="{prefix}CloseLightbox()">
    <div class="max-w-3xl w-full bg-[var(--card)] border border-[var(--border)] rounded-2xl overflow-hidden shadow-2xl" onclick="event.stopPropagation()">
      <div class="flex items-center justify-between px-4 py-3 border-b border-[var(--border)]">
        <div id="{prefix}lightboxCap" class="text-xs sm:text-sm font-bold text-[var(--foreground)]"></div>
        <button type="button" onclick="{prefix}CloseLightbox()" class="px-2.5 py-1 rounded-lg text-xs font-bold bg-[var(--secondary)] text-[var(--secondary-foreground)] cursor-pointer">✕ とじる</button>
      </div>
      <div class="p-3 bg-black flex justify-center">
        <img id="{prefix}lightboxImg" src="" alt="拡大画像" class="max-h-[75vh] w-auto object-contain rounded" />
      </div>
    </div>
  </div>

  <script>
    const IMGS = {{
      f1r: '{scans["f1r"]}',
      f2r: '{scans["f2r"]}',
      zoom: '{scans["zoom"]}'
    }};
    document.querySelectorAll('img[data-img]').forEach((img) => {{ img.src = IMGS[img.dataset.img]; }});

    function openLightbox(key, caption) {{
      document.getElementById('{prefix}lightboxImg').src = IMGS[key];
      document.getElementById('{prefix}lightboxCap').textContent = caption;
      const lb = document.getElementById('{prefix}lightbox');
      lb.classList.remove('hidden');
      lb.classList.add('flex');
    }}
    function {prefix}CloseLightbox() {{
      const lb = document.getElementById('{prefix}lightbox');
      lb.classList.add('hidden');
      lb.classList.remove('flex');
    }}
    document.addEventListener('keydown', (e) => {{ if (e.key === 'Escape') {prefix}CloseLightbox(); }});

{script_js}
  </script>
</body>
</html>
"""


# ==============================================================================
# ISSUE 1: v4.5
# ==============================================================================
def build_v4_5() -> Dict[str, str]:
    header = masthead(
        1,
        "v4.3〜v4.5 基盤検証",
        "１面トップ｜基礎構造の発見",
        "改行と絵の割り込みで、直前との繋がりが完全リセット<br />既存の「自然言語折返し・暗号・コピー説」の3説すべてが不一致",
        "ヴォイニッチ手稿（全204頁・約32,000語）を対象に、改行や挿絵をまたいだ前後の関係と、行内の語順・距離ごとの綴りの似かたを一斉検証した。ふつうの行内では強い規則（-y の後に qo- が4.55倍、ch/sh 反発）が働くのに、改行や絵をまたぐと毎回ゼロへ戻る一方、同じ頁内ではレア語や1文字違いの別単語が近くへ集まる独特の性質が確認された。"
    )

    left = """            <section class="space-y-2.5">
              <div class="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border)] pb-1.5">
                <h2 class="news-serif text-base sm:text-lg font-black">■ 図解１：行内 vs 改行・絵割り込みのリセット現象と3仮説総点検</h2>
                <span class="text-xs text-[var(--muted-foreground)]">ボタンで場所別の繋がり切替</span>
              </div>
              <div class="rounded-xl border border-[var(--border)] bg-[var(--content)] p-3 space-y-3">
                <div class="overflow-x-auto">
                  <svg viewBox="0 0 740 240" class="w-full min-w-[620px] h-auto block" role="img" aria-label="v4.5 改行と絵によるリセット模式図">
                    <defs>
                      <marker id="v45_arr_g" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                        <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--success)" />
                      </marker>
                      <marker id="v45_arr_r" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                        <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--error)" />
                      </marker>
                    </defs>
                    <!-- Row 1: Inside Line -->
                    <rect x="10" y="10" width="350" height="104" rx="10" fill="var(--card)" stroke="var(--success)" stroke-width="2" />
                    <text x="24" y="32" fill="var(--success)" font-size="13" font-weight="bold">① ふつうの行の中（強い繋がり）</text>
                    <rect x="26" y="46" width="96" height="32" rx="6" fill="var(--content)" stroke="var(--border)" />
                    <text x="74" y="66" text-anchor="middle" fill="var(--foreground)" font-size="13" font-weight="bold">shedy (-y)</text>
                    <line x1="126" y1="62" x2="178" y2="62" stroke="var(--success)" stroke-width="2.5" marker-end="url(#v45_arr_g)" />
                    <rect x="184" y="46" width="112" height="32" rx="6" fill="var(--content)" stroke="var(--success)" stroke-width="1.5" />
                    <text x="240" y="66" text-anchor="middle" fill="var(--foreground)" font-size="13" font-weight="bold">qokedy (qo-)</text>
                    <text x="24" y="100" fill="var(--foreground)" font-size="12" font-weight="bold">倍率 4.55倍（p&lt;1e-16）／ 芯MI +0.03520b</text>

                    <!-- Row 1 Right: Line Wrap -->
                    <rect x="376" y="10" width="354" height="104" rx="10" fill="var(--card)" stroke="var(--error)" stroke-width="2" />
                    <text x="390" y="32" fill="var(--error)" font-size="13" font-weight="bold">④ 改行またぎ（同じ段落でも消失）</text>
                    <rect x="392" y="46" width="94" height="32" rx="6" fill="var(--content)" stroke="var(--border)" />
                    <text x="439" y="66" text-anchor="middle" fill="var(--foreground)" font-size="13" font-weight="bold">shody ↩</text>
                    <line x1="490" y1="62" x2="546" y2="62" stroke="var(--error)" stroke-width="2" stroke-dasharray="4,3" marker-end="url(#v45_arr_r)" />
                    <rect x="552" y="46" width="118" height="32" rx="6" fill="var(--content)" stroke="var(--error)" stroke-width="1.5" />
                    <text x="611" y="66" text-anchor="middle" fill="var(--foreground)" font-size="13" font-weight="bold">pchedy (切断)</text>
                    <text x="390" y="100" fill="var(--error)" font-size="12" font-weight="bold">倍率 0.95倍（p=0.704）／ 芯MI -0.00405b</text>

                    <!-- Row 2: Across Illustration & Resume -->
                    <rect x="10" y="126" width="720" height="104" rx="10" fill="var(--card)" stroke="var(--primary)" stroke-width="2" />
                    <text x="24" y="148" fill="var(--primary)" font-size="13" font-weight="bold">②③ 絵の割り込み（111頁 f2r 等）：絵をまたぐとゼロ、右側の1→2語目で即復活！</text>
                    <rect x="26" y="162" width="102" height="34" rx="6" fill="var(--content)" stroke="var(--border)" />
                    <text x="77" y="183" text-anchor="middle" fill="var(--foreground)" font-size="13" font-weight="bold">chedy (-y)</text>
                    <line x1="132" y1="179" x2="180" y2="179" stroke="var(--error)" stroke-width="2" stroke-dasharray="4,3" />
                    <rect x="184" y="158" width="110" height="42" rx="8" fill="var(--warning)" opacity="0.18" stroke="var(--warning)" stroke-width="1.5" />
                    <text x="239" y="183" text-anchor="middle" fill="var(--warning)" font-size="13" font-weight="bold">🌿 挿絵が割込</text>
                    <line x1="298" y1="179" x2="342" y2="179" stroke="var(--error)" stroke-width="2" stroke-dasharray="4,3" marker-end="url(#v45_arr_r)" />
                    <rect x="346" y="162" width="136" height="34" rx="6" fill="var(--content)" stroke="var(--warning)" stroke-width="1.5" />
                    <text x="414" y="183" text-anchor="middle" fill="var(--foreground)" font-size="13" font-weight="bold">okedy (ok/ot 89.4%)</text>
                    <line x1="486" y1="179" x2="544" y2="179" stroke="var(--success)" stroke-width="2.5" marker-end="url(#v45_arr_g)" />
                    <rect x="548" y="162" width="154" height="34" rx="6" fill="var(--content)" stroke="var(--success)" stroke-width="1.5" />
                    <text x="625" y="183" text-anchor="middle" fill="var(--foreground)" font-size="13" font-weight="bold">qokain (3.93倍復活!)</text>
                    <text x="24" y="218" fill="var(--muted-foreground)" font-size="12">絵またぎ: 1.13倍 [0.71–1.77] (行中 2.16倍) → 右側の1→2語目 (Lang B): 3.93倍 [1.73–8.94] (p=0.0016)</text>
                  </svg>
                </div>

                <div class="flex flex-wrap gap-1.5" id="v45_zone_btns">
                  <button type="button" data-z="within" class="v45-z-btn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] text-[var(--foreground)] cursor-pointer">① ふつうの行の中</button>
                  <button type="button" data-z="img" class="v45-z-btn px-2.5 py-1 rounded text-xs font-bold bg-[var(--primary)] text-[var(--primary-foreground)] cursor-pointer">② 絵をまたぐ場所</button>
                  <button type="button" data-z="after" class="v45-z-btn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] text-[var(--foreground)] cursor-pointer">③ 絵のすぐ次(1→2語)</button>
                  <button type="button" data-z="wrap" class="v45-z-btn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] text-[var(--foreground)] cursor-pointer">④ 改行をまたぐ場所</button>
                </div>
                <div id="v45_zone_svg" class="overflow-x-auto"></div>
              </div>
            </section>

            <section class="space-y-3 pt-2 border-t border-[var(--border)]">
              <h2 class="news-serif text-lg sm:text-xl font-black">
                【第１報】改行と絵で繋がり消失、一方で「行内の並べ方ルール」も明確
              </h2>
              <p class="text-xs sm:text-sm leading-relaxed">
                ふつうの行のなかでは、前の単語が <code class="font-mono">-y</code>（<code class="font-mono">shedy</code>）で終わると次の単語が <code class="font-mono">qo-</code>（<code class="font-mono">qokedy</code>）で始まる確率が <strong>偶然の 4.55倍</strong> もある。しかし「行の終わりから次の行の最初」および「花や茎の絵をまたぐ箇所（111頁）」を計測すると、この繋がりは <strong>0.95倍（p=0.704）と 1.13倍</strong> まで消滅していた。しかも絵のすぐ右側1語目だけは頭文字が <code class="font-mono">ok / ot / yk / yt</code> へ変わり（<strong>89.4%</strong>）、その次の2語目へ進むとたちまち繋がりが復活した（<strong>3.93倍</strong>）。
              </p>
              <p class="text-xs sm:text-sm leading-relaxed">
                さらに「<code class="font-mono">-y → qo-</code> のルール」や同じ芯の繰り返しを全部取り除いて、1行の中だけで順番をシャッフルしても、なお明確な語順が残った（Z=+5.29, p=0.0010）。具体的には <code class="font-mono">sh</code> と <code class="font-mono">ch</code> はすぐ隣に並びにくく（<code class="font-mono">sh→ch</code> 0.65倍、<code class="font-mono">ch→sh</code> 0.66倍）間に <code class="font-mono">qokedy</code> 等を挟み、<code class="font-mono">ol</code> は <code class="font-mono">chedy / shedy</code> の前（110回）にしか来にくい（逆順は64回）。ダンテやプリニウス、話題の <strong>Naibbe 暗号（2025）</strong>・<strong>Timm コピー説（2020）</strong> では、これらの規則がまったく再現されなかった。
              </p>
            </section>

            <section class="space-y-2.5 pt-2 border-t border-[var(--border)]">
              <div class="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border)] pb-1.5">
                <h2 class="news-serif text-base sm:text-lg font-black">■ 図解２：行内の語順ルールと、3つの既存説のベンチマーク比較</h2>
                <span class="text-xs text-[var(--muted-foreground)]">どれも本物と4項目すべては合わず</span>
              </div>
              <div class="rounded-xl border border-[var(--border)] bg-[var(--content)] p-3 overflow-x-auto">
                <svg viewBox="0 0 740 255" class="w-full min-w-[620px] h-auto block" role="img" aria-label="v4.5 語順ルールと既存説の定量比較">
                  <!-- LEFT: Word Order Rules -->
                  <rect x="8" y="8" width="356" height="238" rx="8" fill="var(--card)" stroke="var(--border)" />
                  <text x="22" y="30" fill="var(--foreground)" font-size="13" font-weight="bold">行内の並べ方ルール（シャッフル後 Z=+5.29）</text>

                  <rect x="22" y="44" width="328" height="82" rx="6" fill="var(--content)" stroke="var(--border)" />
                  <text x="34" y="64" fill="var(--primary)" font-size="12" font-weight="bold">ルールA：ch と sh の反発（間に k を挟む）</text>
                  <text x="34" y="85" fill="var(--error)" font-size="12">✕ sh→ch (73 vs 期待111.9 = 0.65倍)</text>
                  <text x="34" y="103" fill="var(--error)" font-size="12">✕ ch→sh (74 vs 期待112.7 = 0.66倍)</text>
                  <text x="34" y="120" fill="var(--success)" font-size="12" font-weight="bold">◎ shedy → qokedy → chedy の順に交互</text>

                  <rect x="22" y="138" width="328" height="94" rx="6" fill="var(--content)" stroke="var(--border)" />
                  <text x="34" y="158" fill="var(--primary)" font-size="12" font-weight="bold">ルールB：ol の左→右の非対称な語順</text>
                  <!-- 110 vs 64 bar -->
                  <text x="34" y="182" fill="var(--success)" font-size="12" font-weight="bold">ol → chedy/shedy</text>
                  <rect x="166" y="170" width="120" height="14" rx="3" fill="var(--success)" />
                  <text x="292" y="182" fill="var(--foreground)" font-size="12" font-weight="bold">110回</text>
                  <text x="34" y="206" fill="var(--muted-foreground)" font-size="12">chedy/shedy → ol</text>
                  <rect x="166" y="194" width="70" height="14" rx="3" fill="var(--warning)" />
                  <text x="242" y="206" fill="var(--foreground)" font-size="12">64回</text>
                  <text x="34" y="224" fill="var(--muted-foreground)" font-size="12">ol→sh 45:24 (p=.015) / ol→ch 65:40 (p=.019)</text>

                  <!-- RIGHT: 3 Hypotheses TF2 & Near Similarity -->
                  <rect x="378" y="8" width="354" height="238" rx="8" fill="var(--card)" stroke="var(--border)" />
                  <text x="392" y="30" fill="var(--foreground)" font-size="13" font-weight="bold">ページ集中(TF2) と 近傍の別単語綴り類似</text>
                  <text x="392" y="54" fill="var(--muted-foreground)" font-size="12">【2回しか出ない語の同頁集中】</text>
                  <text x="392" y="74" fill="var(--success)" font-size="12" font-weight="bold">本物ヴォイニッチ</text>
                  <rect x="524" y="62" width="44" height="13" rx="3" fill="var(--success)" />
                  <text x="574" y="73" fill="var(--foreground)" font-size="12" font-weight="bold">+6.92 (適正)</text>
                  <text x="392" y="94" fill="var(--foreground)" font-size="12">ダンテ（自然言語）</text>
                  <rect x="524" y="82" width="44" height="13" rx="3" fill="var(--primary)" />
                  <text x="574" y="93" fill="var(--foreground)" font-size="12">+6.96 (近い)</text>
                  <text x="392" y="114" fill="var(--error)" font-size="12">Naibbe暗号 (2025)</text>
                  <rect x="524" y="102" width="4" height="13" rx="2" fill="var(--error)" />
                  <text x="536" y="113" fill="var(--error)" font-size="12">+0.15 (集中ゼロ)</text>
                  <text x="392" y="134" fill="var(--error)" font-size="12">Timmコピー説</text>
                  <rect x="524" y="122" width="160" height="13" rx="3" fill="var(--error)" />
                  <text x="532" y="133" fill="var(--card)" font-size="12" font-weight="bold">+51.1 (7倍過剰!)</text>

                  <line x1="392" y1="146" x2="718" y2="146" stroke="var(--border)" />
                  <text x="392" y="166" fill="var(--muted-foreground)" font-size="12">【近くの別単語どうしの綴り類似】</text>
                  <text x="392" y="186" fill="var(--success)" font-size="12" font-weight="bold">本物：+0.020（1〜100語先まで集まる）</text>
                  <text x="392" y="206" fill="var(--foreground)" font-size="12">ダンテ：-0.0005 ／ プリニウス：-0.0031（ゼロ）</text>
                  <text x="392" y="226" fill="var(--error)" font-size="12">Naibbe：-0.0043（ゼロ）</text>
                </svg>
              </div>
              <p class="text-xs sm:text-sm leading-relaxed">
                4つの統計を横に並べると、①ふつうの言語（改行で切れない・近傍で他語の綴りが似ない）、②Naibbe暗号（語順ルールもページ集中もゼロ）、③Timmコピー説（語順ゼロ・ページ集中が7倍過剰）のいずれも、本物ヴォイニッチの特徴セットとは合致しないことが判明した。
              </p>
            </section>"""

    photos = [
        ("f1r", "本物の1ページ目（f1r）：全204頁・約32,000語の最初のページ", "写真① f1r：", "手稿の冒頭ページ。各行内部と改行またぎ・近距離の文字類似を比較。"),
        ("f2r", "実物 f2r：中央の花と茎の絵が12行ぜんぶを左右に分割している", "写真② f2r：", "絵の直後1語目だけ直前との繋がりが切れ、頭文字も <code class=\"font-mono\">ok/ot/yk/yt</code> へ変わる（89.4%）。"),
        ("zoom", "実物アップ（f78r）：赤い下線 qokedy と黄色下線 qokeedy の密集", "写真③ 文字拡大：", "同じ単語の反復だけでなく、1文字ちがいの別単語が近くに集まる。"),
    ]
    gemini = [
        "「つまり今のところ、ヴォイニッチ手稿は『ふつうの文章のそのままの折り返し』でもないし、『Naibbe暗号』でもないし、『Timmのコピー説』でもないってことが4つのデータでハッキリしたよ！」",
        "「本物は、①改行や絵のたびに単語の繋がりがリセットされるのに、②同じページの中では同じレア単語や似た綴りの単語がほどよく集まっているっていう、すごく珍しい特徴をぜんぶ同時に持ってるんだよね。」"
    ]
    audit = [
        ("対象コーパス：", "全204頁・約32,000語（原本 <code class=\"font-mono\">ZL3b-n.txt</code> 読み取り専用・SEED=42）。"),
        ("改行・絵判定：", "1,000回行内シャッフル・Mantel-Haenszel検定により対照制御。"),
        ("次号の宿題：", "段落1行目、近距離類似の正体（列位置/上下行）、10モデル総当たり検証（v4.6）へ。")
    ]
    details = """        <div>出典：reports/voynich_tv_report_v4_5.html (v4.3〜v4.5 ログと1対1一致)</div>
        <table class="w-full text-left border-collapse mt-2">
          <thead><tr class="border-b border-[var(--border)] text-[var(--foreground)]"><th class="py-1.5 pr-3">観測項目</th><th class="py-1.5 pr-3">場所・対象</th><th class="py-1.5 pr-3">実測値</th><th class="py-1.5">比較・備考</th></tr></thead>
          <tbody>
            <tr class="border-b border-[var(--border)]/40"><td class="py-1 pr-3">-y → qo- 倍率</td><td class="pr-3">行の中 vs 改行またぎ</td><td class="pr-3">4.55x (p&lt;1e-16) / +0.03520b</td><td>改行 0.95x (p=0.704) / -0.00405b</td></tr>
            <tr class="border-b border-[var(--border)]/40"><td class="py-1 pr-3">絵の割り込み</td><td class="pr-3">111頁 絵またぎ / 直後1→2語</td><td class="pr-3">1.13x [0.71–1.77] / 直後 3.93x</td><td>行中 2.16x、絵直後頭文字 ok/ot/yk/yt 89.4%</td></tr>
            <tr class="border-b border-[var(--border)]/40"><td class="py-1 pr-3">行内の語順超過</td><td class="pr-3">Top20 芯MI / qo・反復除外</td><td class="pr-3">+0.03213b (Z=+18.9) / +0.01549b</td><td>sh→ch 0.65x (73 vs 111.9) / ol→sh/ch 110 vs 64</td></tr>
            <tr class="border-b border-[var(--border)]/40"><td class="py-1 pr-3">レア語頁集中 (TF=2)</td><td class="pr-3">同頁内2回出現の超過</td><td class="pr-3">本物 +6.92</td><td>ダンテ +6.96 / Naibbe +0.15 / Timm +51.1</td></tr>
            <tr><td class="py-1 pr-3">近傍の他語綴り類似</td><td class="pr-3">反復除外・1〜100語以内</td><td class="pr-3">本物 +0.020</td><td>ダンテ -0.0005 / プリニウス -0.0031 / Naibbe -0.0043</td></tr>
          </tbody>
        </table>"""

    body = wrap_broadsheet(header, left, sidebar_photos(photos), gemini, audit, "調査データ控え（v4.3〜v4.5 再現ログ・1対1一致）を開く", details)

    script = """    (function () {
      const ZONES = {
        within: { headline: '① ふつうの行の中：繋がり強い（4.55倍）', ex: 'shedy → qokedy', power: 92, col: 'var(--success)', desc: '前の単語が y で終わると次が qo で始まる確率が 4.55倍（芯の繋がり +0.03520b）。' },
        img:    { headline: '② 絵をまたぐ場所：繋がり消失（1.13倍）', ex: 'chedy [🌿絵] okedy', power: 12, col: 'var(--error)', desc: '絵をまたいだ瞬間、繋がりが偶然へ（行中 2.16倍→1.13倍）。直後1語目は ok/ot/yk/yt に変化（89.4%）。' },
        after:  { headline: '③ 絵のすぐ次(1→2語目)：即復活（3.93倍）', ex: 'okedy → qokain', power: 86, col: 'var(--primary)', desc: '絵右側の1語目を書いたら、すぐ2語目からは通常行と同じ強い繋がりが即復活（p=0.0016）。' },
        wrap:   { headline: '④ 改行をまたぐ場所：完全リセット（0.95倍）', ex: 'shody ↩ pchedy', power: 5, col: 'var(--error)', desc: '同じ段落でも行の終わり→次の行の最初へ移ると、4.55倍あった繋がりが 0.95倍（完全偶然）に消失。' }
      };
      function renderV45(k) {
        const d = ZONES[k];
        const w = Math.max(8, d.power * 5.2);
        document.getElementById('v45_zone_svg').innerHTML = `
          <svg viewBox="0 0 650 105" class="w-full min-w-[540px] h-auto block" role="img" aria-label="場所別繋がり強度">
            <rect x="0" y="0" width="650" height="105" rx="8" fill="var(--card)" stroke="var(--border)" />
            <text x="16" y="25" fill="${d.col}" font-size="13" font-weight="bold">${d.headline}</text>
            <text x="634" y="25" text-anchor="end" fill="var(--foreground)" font-size="13" font-weight="bold">${d.ex}</text>
            <rect x="16" y="38" width="520" height="14" rx="7" fill="var(--content)" stroke="var(--border)" />
            <rect x="16" y="38" width="${w}" height="14" rx="7" fill="${d.col}" />
            <text x="548" y="50" fill="${d.col}" font-size="13" font-weight="bold">${d.power}%</text>
            <text x="16" y="76" fill="var(--foreground)" font-size="12">${d.desc}</text>
          </svg>
        `;
      }
      document.querySelectorAll('.v45-z-btn').forEach((btn) => {
        btn.addEventListener('click', () => {
          document.querySelectorAll('.v45-z-btn').forEach((b) => {
            b.className = 'v45-z-btn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] text-[var(--foreground)] cursor-pointer';
          });
          btn.className = 'v45-z-btn px-2.5 py-1 rounded text-xs font-bold bg-[var(--primary)] text-[var(--primary-foreground)] cursor-pointer';
          renderV45(btn.dataset.z);
        });
      });
      renderV45('img');
    })();"""

    return {"id": "v4_5", "filename": "voynich_news_v4_5.html", "title": "ヴォイニッチ検証新聞 第1号｜v4.3〜v4.5 基盤検証特集", "prefix": "v45_", "body": body, "script": script}


# ==============================================================================
# ISSUE 2: v4.6
# ==============================================================================
def build_v4_6() -> Dict[str, str]:
    header = masthead(
        2,
        "v4.6 段落・近傍・10モデル総当たり",
        "１面トップ｜段落構造とモデル大対決",
        "段落の壁は本物の「話題の壁」だった<br />詩・1対1暗号など10モデル×30回総当たり、複合B2が最小ズレ",
        "v4.5で残った3つの疑問——①段落1行目は見出しか中身と同じ文章か、②近くの別単語どうしで綴りが似る仕組みは何か、③詩行や語尾保存暗号で説明できるか——を検証した。段落をまたぐと隣接レア語の一致が 0/503 へ落ちる「話題の壁」が確認され、2語目・10語目（約1行先）の再上昇など空間構造が浮上した（※なお垂直同列の因果仮説は次号の第3号査読で訂正）。"
    )

    left = """            <section class="space-y-2.5">
              <div class="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border)] pb-1.5">
                <h2 class="news-serif text-base sm:text-lg font-black">■ 図解１：段落4ゾーン解剖図と「段落またぎ 0.000%」の壁</h2>
                <span class="text-xs text-[var(--muted-foreground)]">全707段落・154頁を計測</span>
              </div>
              <div class="rounded-xl border border-[var(--border)] bg-[var(--content)] p-3 space-y-3">
                <div class="overflow-x-auto">
                  <svg viewBox="0 0 740 248" class="w-full min-w-[620px] h-auto block" role="img" aria-label="v4.6 段落4ゾーンと話題の壁">
                    <rect x="8" y="8" width="402" height="232" rx="10" fill="var(--card)" stroke="var(--border)" />
                    <text x="22" y="30" fill="var(--foreground)" font-size="13" font-weight="bold">段落の4つの場所：見た目だけ特別・中身は通常ルール</text>

                    <rect x="22" y="42" width="182" height="84" rx="6" fill="var(--content)" stroke="var(--error)" stroke-width="1.5" />
                    <text x="32" y="61" fill="var(--error)" font-size="12" font-weight="bold">① P1 先頭語 (707語)</text>
                    <text x="32" y="80" fill="var(--foreground)" font-size="12">p/f始まり 51.34% (約200倍)</text>
                    <text x="32" y="98" fill="var(--muted-foreground)" font-size="12">背の高い文字92.5%/長6.77</text>
                    <text x="32" y="116" fill="var(--muted-foreground)" font-size="12">例: fachys / potoy</text>

                    <rect x="214" y="42" width="182" height="84" rx="6" fill="var(--content)" stroke="var(--primary)" stroke-width="1.5" />
                    <text x="224" y="61" fill="var(--primary)" font-size="12" font-weight="bold">② P1 真ん中 (4,114語)</text>
                    <text x="224" y="80" fill="var(--foreground)" font-size="12">中身は通常と同じ語順！</text>
                    <text x="224" y="98" fill="var(--muted-foreground)" font-size="12">-y→qo 3.94倍 / ch/sh 0.45</text>
                    <text x="224" y="116" fill="var(--muted-foreground)" font-size="12">CoreMI +0.02008b (Z=+3.89)</text>

                    <rect x="22" y="138" width="182" height="86" rx="6" fill="var(--content)" stroke="var(--chart-3)" stroke-width="1.5" />
                    <text x="32" y="157" fill="var(--chart-3)" font-size="12" font-weight="bold">③ 通常行の最後</text>
                    <text x="32" y="176" fill="var(--foreground)" font-size="12">-m終わり 16.83%</text>
                    <text x="32" y="194" fill="var(--muted-foreground)" font-size="12">(行真ん中 1.05% の約16倍)</text>
                    <text x="32" y="212" fill="var(--muted-foreground)" font-size="12">例: dam / am / sheam</text>

                    <rect x="214" y="138" width="182" height="86" rx="6" fill="var(--content)" stroke="var(--success)" stroke-width="1.5" />
                    <text x="224" y="157" fill="var(--success)" font-size="12" font-weight="bold">④ 段落の最終語 (699語)</text>
                    <text x="224" y="176" fill="var(--foreground)" font-size="12">-m は 9.16% に減る</text>
                    <text x="224" y="194" fill="var(--muted-foreground)" font-size="12">長5.83文字 / -y 46.6%</text>
                    <text x="224" y="212" fill="var(--muted-foreground)" font-size="12">例: ydaraishy / teody</text>

                    <!-- RIGHT: Paragraph Boundary Wall -->
                    <rect x="424" y="8" width="308" height="232" rx="10" fill="var(--card)" stroke="var(--border)" />
                    <text x="438" y="30" fill="var(--foreground)" font-size="13" font-weight="bold">隣り合う行の「レア語一致」</text>
                    <text x="438" y="58" fill="var(--foreground)" font-size="12" font-weight="bold">同段落 2行目以降</text>
                    <rect x="438" y="66" width="236" height="14" rx="3" fill="var(--success)" />
                    <text x="680" y="78" fill="var(--success)" font-size="12" font-weight="bold">0.358%</text>

                    <text x="438" y="102" fill="var(--foreground)" font-size="12" font-weight="bold">同段落 1行目→2行目</text>
                    <rect x="438" y="110" width="136" height="14" rx="3" fill="var(--primary)" />
                    <text x="580" y="122" fill="var(--primary)" font-size="12" font-weight="bold">0.205%</text>

                    <text x="438" y="146" fill="var(--error)" font-size="12" font-weight="bold">段落またぎ (0回 / 503箇所!)</text>
                    <rect x="438" y="154" width="4" height="14" rx="2" fill="var(--error)" />
                    <text x="450" y="166" fill="var(--error)" font-size="12" font-weight="bold">0.000%</text>

                    <line x1="438" y1="180" x2="718" y2="180" stroke="var(--border)" />
                    <text x="438" y="198" fill="var(--foreground)" font-size="12" font-weight="bold">154頁 P1→P2+ 全体（長さ補正）</text>
                    <text x="438" y="218" fill="var(--primary)" font-size="12" font-weight="bold">同段落 0.363% vs 別段落 0.089% (4倍)</text>
                    <text x="438" y="234" fill="var(--muted-foreground)" font-size="12">Wilcoxon p=0.0385 / Fisher p=1.06e-03</text>
                  </svg>
                </div>
              </div>
            </section>

            <section class="space-y-3 pt-2 border-t border-[var(--border)]">
              <h2 class="news-serif text-lg sm:text-xl font-black">
                【第２報】「10語先で再び綴りが似る」空間クセ＆10モデル×30回総当たり対決
              </h2>
              <p class="text-xs sm:text-sm leading-relaxed">
                同じページ内の別の単語どうしを距離別に調べると、1語となり（d=1: +0.0089, 1文字違い1.34倍）よりも <strong>2語先（d=2: +0.0107）</strong> が高く、<code class="font-mono">shedy → qokedy → chedy</code> の1語おきの交互パターンが見えた。さらに 5語先より <strong>10語先（ちょうど1行下・+0.0071）</strong> で再び上昇し、50〜100語先でゼロに戻る。同じ列位置の類似度差も本物は +0.00439 と大きく、ダンテ（+0.00054）や Naibbe（-0.00072）とは異なっていた。
              </p>

              <!-- SVG 2: DISTANCE CURVE -->
              <div class="rounded-xl border border-[var(--border)] bg-[var(--content)] p-3 overflow-x-auto">
                <div class="text-xs font-extrabold mb-2">■ 図解２：同頁内の距離別 綴り類似度（d=2 最大 ＋ d=10 で再上昇 vs ダンテ 0）</div>
                <svg viewBox="0 0 740 190" class="w-full min-w-[620px] h-auto block" role="img" aria-label="距離別綴り類似度カーブ">
                  <rect x="6" y="6" width="728" height="178" rx="8" fill="var(--card)" stroke="var(--border)" />
                  <line x1="80" y1="145" x2="700" y2="145" stroke="var(--border)" />
                  <line x1="80" y1="26" x2="80" y2="145" stroke="var(--border)" />
                  <text x="72" y="148" text-anchor="end" fill="var(--muted-foreground)" font-size="12">0.000</text>
                  <text x="72" y="92" text-anchor="end" fill="var(--muted-foreground)" font-size="12">+0.005</text>
                  <text x="72" y="38" text-anchor="end" fill="var(--muted-foreground)" font-size="12">+0.011</text>
                  <line x1="80" y1="90" x2="700" y2="90" stroke="var(--border)" stroke-dasharray="3,3" />
                  <!-- d=1(x=130): +0.0089(y=56), d=2(x=240): +0.0107(y=38), d=10(x=410): +0.0071(y=74), d=50(x=560): +0.0012(y=133), d=100(x=680): -0.0011(y=154) -->
                  <polyline points="130,149 240,145 410,145 560,145 680,145" fill="none" stroke="var(--muted-foreground)" stroke-width="2" stroke-dasharray="5,3" />
                  <polyline points="130,56 240,38 410,74 560,133 680,154" fill="none" stroke="var(--primary)" stroke-width="3" />
                  <circle cx="130" cy="56" r="5" fill="var(--primary)" />
                  <text x="130" y="45" text-anchor="middle" fill="var(--primary)" font-size="12" font-weight="bold">d=1 (+0.0089)</text>
                  <circle cx="240" cy="38" r="5" fill="var(--success)" />
                  <text x="240" y="24" text-anchor="middle" fill="var(--success)" font-size="12" font-weight="bold">d=2 (+0.0107 最大)</text>
                  <circle cx="410" cy="74" r="5" fill="var(--warning)" />
                  <text x="410" y="61" text-anchor="middle" fill="var(--warning)" font-size="12" font-weight="bold">d=10 再上昇 (+0.0071)</text>
                  <circle cx="560" cy="133" r="4" fill="var(--primary)" />
                  <text x="560" y="122" text-anchor="middle" fill="var(--muted-foreground)" font-size="12">d=50 (+0.0012)</text>
                  <circle cx="680" cy="154" r="4" fill="var(--muted-foreground)" />
                  <text x="680" y="168" text-anchor="middle" fill="var(--muted-foreground)" font-size="12">d=100 (-0.0011)</text>
                  <text x="410" y="168" text-anchor="middle" fill="var(--muted-foreground)" font-size="12">破線：ダンテ（d=1で -0.0005、以降ずっと 0）</text>
                </svg>
              </div>
            </section>

            <section class="space-y-3 pt-2 border-t border-[var(--border)]">
              <div class="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border)] pb-1.5">
                <h2 class="news-serif text-base sm:text-lg font-black">■ 図解３：10モデル×30回総当たりランキング（短い棒ほど本物に近い）</h2>
                <span class="text-xs text-[var(--muted-foreground)]">未見の偶数102頁・15,692語で採点</span>
              </div>
              <div class="rounded-xl border border-[var(--border)] bg-[var(--content)] p-3 space-y-3">
                <div class="overflow-x-auto">
                  <svg viewBox="0 0 740 275" class="w-full min-w-[620px] h-auto block" role="img" aria-label="10モデル総合距離ランキング">
                    <rect x="6" y="6" width="728" height="263" rx="8" fill="var(--card)" stroke="var(--border)" />
                    <text x="260" y="26" fill="var(--muted-foreground)" font-size="12">共通7指標の総合ズレ距離 D_univ（30シード平均・0 に近いほど本物）</text>
                    <!-- bars start x=260, width = val * 220 -->
                    <text x="18" y="52" fill="var(--success)" font-size="12" font-weight="bold">5. 複合B2 (話題+行リセット+弱変形) ★1位</text>
                    <rect x="260" y="40" width="207" height="14" rx="3" fill="var(--success)" /><text x="475" y="52" fill="var(--success)" font-size="12" font-weight="bold">0.940</text>
                    <text x="18" y="78" fill="var(--foreground)" font-size="12" font-weight="bold">2c. 詩行・単語1対1暗号 (Dante)</text>
                    <rect x="260" y="66" width="222" height="14" rx="3" fill="var(--chart-2)" /><text x="490" y="78" fill="var(--foreground)" font-size="12" font-weight="bold">1.011</text>
                    <text x="18" y="104" fill="var(--foreground)" font-size="12">4. 複合B1 (位置+話題+行リセット)</text>
                    <rect x="260" y="92" width="231" height="14" rx="3" fill="var(--primary)" /><text x="499" y="104" fill="var(--foreground)" font-size="12">1.052</text>
                    <text x="18" y="130" fill="var(--foreground)" font-size="12">2a. 散文・単語1対1暗号 (Dante)</text>
                    <rect x="260" y="118" width="284" height="14" rx="3" fill="var(--warning)" /><text x="552" y="130" fill="var(--foreground)" font-size="12">1.292</text>
                    <text x="18" y="156" fill="var(--foreground)" font-size="12">1b. ダンテ本物の詩行 (自然言語)</text>
                    <rect x="260" y="144" width="286" height="14" rx="3" fill="var(--warning)" /><text x="554" y="156" fill="var(--foreground)" font-size="12">1.299</text>
                    <text x="18" y="182" fill="var(--error)" font-size="12">6. Naibbe v2 公式 (2025)</text>
                    <rect x="260" y="170" width="293" height="14" rx="3" fill="var(--error)" /><text x="561" y="182" fill="var(--error)" font-size="12">1.332</text>
                    <text x="18" y="208" fill="var(--error)" font-size="12">2b. 語幹+語尾保存暗号 (活用形)</text>
                    <rect x="260" y="196" width="344" height="14" rx="3" fill="var(--error)" /><text x="612" y="208" fill="var(--error)" font-size="12">1.565</text>
                    <text x="18" y="234" fill="var(--error)" font-size="12">7. Timm-Schinner 公式 (JAR)</text>
                    <rect x="260" y="222" width="380" height="14" rx="3" fill="var(--error)" /><text x="648" y="234" fill="var(--error)" font-size="12">1.725</text>
                    <text x="18" y="260" fill="var(--muted-foreground)" font-size="12">1a. ダンテ散文折返し (自然言語)</text>
                    <rect x="260" y="248" width="394" height="14" rx="3" fill="var(--muted-foreground)" /><text x="662" y="260" fill="var(--muted-foreground)" font-size="12">1.791</text>
                  </svg>
                </div>
                <div class="flex flex-wrap gap-1.5" id="v46_model_btns">
                  <button type="button" data-m="verse" class="v46-m-btn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">1b 本物の詩行</button>
                  <button type="button" data-m="v1to1" class="v46-m-btn px-2.5 py-1 rounded text-xs font-bold bg-[var(--primary)] text-[var(--primary-foreground)] cursor-pointer">2c 詩行1対1暗号</button>
                  <button type="button" data-m="morph" class="v46-m-btn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">2b 語尾保存暗号</button>
                  <button type="button" data-m="b2" class="v46-m-btn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">5. 複合B2(1位)</button>
                </div>
                <div id="v46_model_card" class="rounded-lg border border-[var(--border)] bg-[var(--card)] p-3 text-xs space-y-1.5"></div>
              </div>
            </section>"""

    photos = [
        ("f1r", "本物の1ページ目（f1r）：4つの段落があり、それぞれの1行目先頭に p/f が密集", "写真① f1r：", "4段落すべての1行目最初（<code class=\"font-mono\">fachys</code> 等）が背の高い文字。"),
        ("zoom", "実物アップ（f78r）：1語おき・上下方向の似た綴り集中", "写真② 文字拡大：", "<code class=\"font-mono\">qokedy</code> と <code class=\"font-mono\">qokeedy</code> など近距離（d=1, 2, 10）の類似。"),
    ]
    gemini = [
        "「1つ目の大事な発見は、ダンテの『本物の詩行』なら改行またぎの繋がりがゼロになるってわかったこと！だから『改行リセットがある＝絶対ふつうの言語じゃない』とは言い切れないってちゃんと軌道修正できたよ。」",
        "「でも2つ目！詩行や活用形を綺麗に暗号化しても（2a・2b・2c）、本物の『-y→qo- や ch/sh の語順』『1文字違いの隣接（1.30倍）』『行の左→右の位置クセ』はぜーんぜん出なかったの！なお、今回の『真上の同じ列に特別に似る』は次号の第三者チェックで修正されるよ！」"
    ]
    audit = [
        ("ベンチ基準：", "全11モデル×30シード、テストは未見偶数102頁（15,692語）。"),
        ("正直な軌道修正：", "「本物の詩行(1b)」が改行リセットを自然に起こすことを確認。"),
        ("次号への注記：", "垂直方向・距離統制・データ分割の厳密再検証（第3号 Opus査読）へ。")
    ]
    details = """        <div>出典：reports/voynich_tv_report_v4_6.html (Part I〜III / 30シードログ)</div>
        <table class="w-full text-left border-collapse mt-2">
          <thead><tr class="border-b border-[var(--border)] text-[var(--foreground)]"><th class="py-1.5 pr-3">モデル (30s)</th><th class="py-1.5 pr-3">Heaps</th><th class="py-1.5 pr-3">L_TVD</th><th class="py-1.5 pr-3">TF2_Z</th><th class="py-1.5 pr-3">WF_d1</th><th class="py-1.5 pr-3">Lev1L</th><th class="py-1.5 pr-3">y→qo</th><th class="py-1.5">D_univ / D_voy</th></tr></thead>
          <tbody>
            <tr class="border-b border-[var(--border)]/40 text-[var(--success)]"><td class="py-1 pr-3">0. Real Voynich (102f)</td><td class="pr-3">0.782</td><td class="pr-3">0.375</td><td class="pr-3">+5.99</td><td class="pr-3">+0.009</td><td class="pr-3">1.30</td><td class="pr-3">+1.53</td><td>0.000 / 0.000</td></tr>
            <tr class="border-b border-[var(--border)]/40"><td class="py-1 pr-3">5. B2 (B1+弱変形)</td><td class="pr-3">0.693</td><td class="pr-3">0.361</td><td class="pr-3">+7.39</td><td class="pr-3">+0.018</td><td class="pr-3">1.97</td><td class="pr-3">+0.90</td><td>0.940 / 1.110</td></tr>
            <tr class="border-b border-[var(--border)]/40"><td class="py-1 pr-3">2c. 詩行 1対1暗号</td><td class="pr-3">0.735</td><td class="pr-3">0.114</td><td class="pr-3">+9.48</td><td class="pr-3">+0.001</td><td class="pr-3">0.89</td><td class="pr-3">+0.01</td><td>1.011 / 1.499</td></tr>
            <tr class="border-b border-[var(--border)]/40"><td class="py-1 pr-3">4. B1 (位置+話題+リセット)</td><td class="pr-3">0.688</td><td class="pr-3">0.365</td><td class="pr-3">+5.92</td><td class="pr-3">+0.017</td><td class="pr-3">1.86</td><td class="pr-3">+0.98</td><td>1.052 / 1.100</td></tr>
            <tr class="border-b border-[var(--border)]/40"><td class="py-1 pr-3">1b. ダンテ本物の詩行</td><td class="pr-3">0.737</td><td class="pr-3">0.174</td><td class="pr-3">+10.1</td><td class="pr-3">-0.000</td><td class="pr-3">0.61</td><td class="pr-3">N/A</td><td>1.299 / N/A</td></tr>
            <tr class="border-b border-[var(--border)]/40"><td class="py-1 pr-3">6. Naibbe v2 公式</td><td class="pr-3">0.691</td><td class="pr-3">0.028</td><td class="pr-3">-0.14</td><td class="pr-3">-0.001</td><td class="pr-3">0.83</td><td class="pr-3">-0.05</td><td>1.332 / 1.733</td></tr>
            <tr><td class="py-1 pr-3">7. Timm-Schinner 公式</td><td class="pr-3">0.798</td><td class="pr-3">0.015</td><td class="pr-3">+52.3</td><td class="pr-3">+0.022</td><td class="pr-3">1.32</td><td class="pr-3">+0.04</td><td>1.725 / 2.032</td></tr>
          </tbody>
        </table>"""

    body = wrap_broadsheet(header, left, sidebar_photos(photos), gemini, audit, "調査データ控え（v4.6 全11モデル・30シード実測表）を開く", details)

    script = """    (function () {
      const MODELS = {
        verse: { title: '① ダンテ本物の詩行 (1b)｜距離 1.299', good: '改行またぎの繋がりがゼロにリセットし、行頭の偏りも5倍上昇（0.174）。', bad: '1文字違い隣接ゼロ（0.61倍）、1行先類似ゼロ、文字配列 h2=3.08 で本物(2.13)と乖離。' },
        v1to1: { title: '② 詩行・単語1対1暗号 (2c)｜距離 1.011', good: '文字の並び (h2=2.01)、レア語集中 (+9.48)、改行リセットはそろう。', bad: '行内ルール（y→qo +0.01、ch/sh 1.02）も1文字違い隣接（0.89倍）も完全ゼロ。' },
        morph: { title: '③ 語幹＋語尾保存暗号 (2b)｜距離 1.565', good: 'レア語の同ページ集中 (+7.19) は本物に近い。', bad: '活用形を暗号化しても、すぐ隣の1文字違いは 0.64倍で出ない。' },
        b2:    { title: '⑤ 複合モデル B2（30回平均1位）｜距離 0.940', good: '行頭偏り(0.361)・レア語集中(+7.39)・行内ルールが同時成立。', bad: '新語増加(0.69 vs 0.78)が弱く、横位置クセが出ず、1文字違いは1.97倍と過剰。' }
      };
      function renderV46Model(k) {
        const m = MODELS[k];
        document.getElementById('v46_model_card').innerHTML = `
          <div class="font-extrabold text-[var(--primary)]">${m.title}</div>
          <div><strong class="text-[var(--success)]">⭕ 合った点：</strong>${m.good}</div>
          <div><strong class="text-[var(--error)]">❌ 課題点：</strong>${m.bad}</div>
        `;
      }
      document.querySelectorAll('.v46-m-btn').forEach((btn) => {
        btn.addEventListener('click', () => {
          document.querySelectorAll('.v46-m-btn').forEach((b) => {
            b.className = 'v46-m-btn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer';
          });
          btn.className = 'v46-m-btn px-2.5 py-1 rounded text-xs font-bold bg-[var(--primary)] text-[var(--primary-foreground)] cursor-pointer';
          renderV46Model(btn.dataset.m);
        });
      });
      renderV46Model('v1to1');
    })();"""

    return {"id": "v4_6", "filename": "voynich_news_v4_6.html", "title": "ヴォイニッチ検証新聞 第2号｜v4.6 段落・空間・10モデル総当たり特集", "prefix": "v46_", "body": body, "script": script}


# ==============================================================================
# ISSUE 3: v4.6 Opus Review
# ==============================================================================
def build_v4_6_review() -> Dict[str, str]:
    header = masthead(
        3,
        "v4.6 Opus 第三者査読",
        "１面トップ｜第三者チェック＆厳格再実験",
        "「真上の同じ位置コピー説」はやり直し実験で撤回<br />段落の壁は「距離揃え・同語一致」ならさらに強固と確定",
        "v4.6の全数値とログに誤記は1件もなかったが、第三者査読（Opus）と追加再実験により解釈の言い過ぎとテスト分割の瑕疵が判明した。「真上の同じ列（SC）だけ特別に似る」という主張は、同じ行内の別列（DC）でも同等に似ていた（差 Z=+0.32）ため撤回。また段落の壁は距離 k を揃えた「まったく同じ単語の一致」を主証拠に格上げした。"
    )

    left = """            <section class="space-y-2.5">
              <div class="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border)] pb-1.5">
                <h2 class="news-serif text-base sm:text-lg font-black">■ 図解１：真上の行「同列(SC) vs 異列(DC)」やり直し検証（クリックで言語切替）</h2>
                <span class="text-xs text-[var(--muted-foreground)]">300回行順シャッフル</span>
              </div>
              <div class="rounded-xl border border-[var(--border)] bg-[var(--content)] p-3 space-y-3">
                <div class="flex flex-wrap gap-1.5">
                  <button type="button" data-lg="all" class="v46r-lg-btn px-2.5 py-1 rounded text-xs font-bold bg-[var(--primary)] text-[var(--primary-foreground)] cursor-pointer">全体 (ALL)</button>
                  <button type="button" data-lg="a" class="v46r-lg-btn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">言語A</button>
                  <button type="button" data-lg="b" class="v46r-lg-btn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">言語B</button>
                </div>
                <div id="v46r_vert_svg" class="overflow-x-auto"></div>
                <p class="text-xs leading-relaxed text-[var(--muted-foreground)]">
                  ※ さらに「隣接行は行の長さ（単語数）自体が近い（差 1.555語 vs バラバラ 2.051語, Z=-23.09）」こと、横位置のグラデーションも<strong>2語目（列0）を外すと弱まる</strong>（ALL p=0.0050→0.0498 / 言語A p=0.234）ことが再実験で判明した。
                </p>
              </div>
            </section>

            <section class="space-y-3 pt-2 border-t border-[var(--border)]">
              <h2 class="news-serif text-lg sm:text-xl font-black">
                【第２報】距離をピタッと揃えた「段落の壁」と、モデル対決で見つかった4つの穴
              </h2>
              <p class="text-xs sm:text-sm leading-relaxed">
                前回の比べ方では同じ段落内に物理的に近い行が多く混ざっていたため、今回「何行離れているか（k=1, 2–3, 4–6, 7–12）」を完全に揃えてやり直した。すると<strong>まったく同じ単語が出る率</strong>は 4〜6行離れても同段落 <strong>0.816%</strong> vs 段落またぎ <strong>0.581%</strong>（p=7.53e-23）と全距離で優位が続いた。一方「レア語一致 0回」は隣り合う行（k=1: 6回 vs 0回）だけの現象で、2行以上離れると消滅する（k=2–3 p=0.259）ため言い方を抑えるべきとした。
              </p>

              <!-- SVG 2: DISTANCE MATCHED WALL + 4 BENCHMARK CATCHES -->
              <div class="rounded-xl border border-[var(--border)] bg-[var(--content)] p-3 overflow-x-auto">
                <div class="text-xs font-extrabold mb-2">■ 図解２：距離統制(k=1〜12)の段落壁検証 ＆ モデルベンチマークの4大盲点</div>
                <svg viewBox="0 0 740 245" class="w-full min-w-[620px] h-auto block" role="img" aria-label="距離統制の段落壁とモデル検証の修正点">
                  <!-- LEFT: Distance-Matched Wall -->
                  <rect x="8" y="8" width="356" height="229" rx="8" fill="var(--card)" stroke="var(--border)" />
                  <text x="20" y="30" fill="var(--foreground)" font-size="13" font-weight="bold">距離を揃えた「まったく同じ単語」一致率</text>
                  <text x="20" y="47" fill="var(--muted-foreground)" font-size="12">■ 緑: 同じ段落　■ 橙: 段落をまたぐ</text>

                  <!-- k=1 -->
                  <text x="20" y="75" fill="var(--foreground)" font-size="12" font-weight="bold">k=1 (隣行)</text>
                  <rect x="112" y="62" width="155" height="10" rx="2" fill="var(--success)" /><text x="273" y="71" fill="var(--success)" font-size="12">0.778%</text>
                  <rect x="112" y="74" width="77" height="10" rx="2" fill="var(--warning)" /><text x="195" y="84" fill="var(--warning)" font-size="12">0.386% (レア0)</text>

                  <!-- k=2-3 -->
                  <text x="20" y="114" fill="var(--foreground)" font-size="12" font-weight="bold">k=2〜3行</text>
                  <rect x="112" y="101" width="152" height="10" rx="2" fill="var(--success)" /><text x="270" y="110" fill="var(--success)" font-size="12">0.761%</text>
                  <rect x="112" y="113" width="113" height="10" rx="2" fill="var(--warning)" /><text x="231" y="123" fill="var(--warning)" font-size="12">0.564% (レア差消)</text>

                  <!-- k=4-6 -->
                  <text x="20" y="153" fill="var(--foreground)" font-size="12" font-weight="bold">k=4〜6行</text>
                  <rect x="112" y="140" width="163" height="10" rx="2" fill="var(--success)" /><text x="281" y="149" fill="var(--success)" font-size="12">0.816%</text>
                  <rect x="112" y="152" width="116" height="10" rx="2" fill="var(--warning)" /><text x="234" y="162" fill="var(--warning)" font-size="12">0.581% (p&lt;1e-22)</text>

                  <!-- k=7-12 -->
                  <text x="20" y="192" fill="var(--foreground)" font-size="12" font-weight="bold">k=7〜12行</text>
                  <rect x="112" y="179" width="159" height="10" rx="2" fill="var(--success)" /><text x="277" y="188" fill="var(--success)" font-size="12">0.796%</text>
                  <rect x="112" y="191" width="115" height="10" rx="2" fill="var(--warning)" /><text x="233" y="201" fill="var(--warning)" font-size="12">0.574%</text>

                  <text x="20" y="224" fill="var(--primary)" font-size="12" font-weight="bold">→ 全距離で「同語一致」が段落壁を証明！</text>

                  <!-- RIGHT: 4 Catches -->
                  <rect x="378" y="8" width="354" height="229" rx="8" fill="var(--card)" stroke="var(--warning)" stroke-width="1.5" />
                  <text x="392" y="30" fill="var(--warning)" font-size="13" font-weight="bold">モデル対決で見抜かれた「4つの盲点」</text>
                  <text x="392" y="56" fill="var(--foreground)" font-size="12" font-weight="bold">① 順位の書き過ぎ修正：</text>
                  <text x="392" y="74" fill="var(--muted-foreground)" font-size="12">D_univでは 2c詩暗号(1.011) が B1(1.052) に勝利</text>
                  <text x="392" y="92" fill="var(--error)" font-size="12">※ B1/B2は WF_d1 を約2倍 (+0.017 vs +0.009) 過剰</text>

                  <text x="392" y="118" fill="var(--foreground)" font-size="12" font-weight="bold">② テスト分割の表裏混在：</text>
                  <text x="392" y="136" fill="var(--muted-foreground)" font-size="12">交互分割で TRAIN=表68頁 / TEST=裏67頁に偏り</text>

                  <text x="392" y="162" fill="var(--foreground)" font-size="12" font-weight="bold">③ 「全暗号否定」の限定：</text>
                  <text x="392" y="180" fill="var(--muted-foreground)" font-size="12">試した3種の単純置換での否定へと表現を限定</text>

                  <text x="392" y="206" fill="var(--foreground)" font-size="12" font-weight="bold">④ Timmモデルとの直接比較：</text>
                  <text x="392" y="224" fill="var(--primary)" font-size="12">Lev1L (Timm 1.32 ≈ 本物 1.30) の近接複製と差異分離へ</text>
                </svg>
              </div>
            </section>"""

    photos = [
        ("f1r", "本物の1ページ目（f1r）：段落1〜4の境界と上下行の関連を再検証", "写真① f1r：", "距離を揃えて比較した結果、段落間の同語一致低下は12行離れても維持。"),
        ("zoom", "実物拡大：隣り合う行の文字数や綴り類似の原因を再分解", "写真② 文字拡大：", "同列(SC)と異列(DC)の差がなく、真上の位置を写す仮説を撤回。"),
    ]
    gemini = [
        "「数字の写し間違いは1個もなかったよ！でも、v4.6 の言い方には言いすぎが混じってた。特に『真上の行の同じ位置の単語に似る』って話は、同じ上の行の『ちがう位置』とも比べたら差が消えてたからキッパリ撤回したの。」",
        "「自分たちの間違いや言いすぎをデータで見つけて直せるのが、ほんとに強い調査のやり方だよ！次の v4.7〜v5.5 では紙の表裏が混ざらないブロック分割＋手設定定数なしで再構築するね！」"
    ]
    audit = [
        ("維持項目：", "P1の文字集中（51.34%）・全数値の1対1ログ一致。"),
        ("取り消し：", "真上の行の同列(SC)特有のコピー説（SC-DC Z=+0.32）。"),
        ("修正設計：", "紙葉ブロック分割、定数13個の訓練内自動推定、Timm直接対決へ。")
    ]
    details = """        <div>出典：reports/voynich_tv_report_v4_6_review.html (Opus 第三者査読・再計算ログ)</div>
        <table class="w-full text-left border-collapse mt-2">
          <thead><tr class="border-b border-[var(--border)] text-[var(--foreground)]"><th class="py-1.5 pr-3">検証項目</th><th class="py-1.5 pr-3">条件・内訳</th><th class="py-1.5 pr-3">数値 A</th><th class="py-1.5 pr-3">数値 B</th><th class="py-1.5">判定</th></tr></thead>
          <tbody>
            <tr class="border-b border-[var(--border)]/40 text-[var(--error)]"><td class="py-1 pr-3">垂直隣接 300回検証</td><td class="pr-3">ALL 左揃え SC vs DC</td><td class="pr-3">SC +0.00372 (+3.20)</td><td class="pr-3">DC +0.00333 (+6.02)</td><td>差 +0.00038 (Z=+0.32 撤回)</td></tr>
            <tr class="border-b border-[var(--border)]/40"><td class="py-1 pr-3">垂直隣接 (言語別)</td><td class="pr-3">Lang A / Lang B 左揃え</td><td class="pr-3">A: SC +0.00169 / DC +0.00348</td><td class="pr-3">B: SC +0.00486 / DC +0.00336</td><td>SC-DC差なし (-0.89 / +1.00)</td></tr>
            <tr class="border-b border-[var(--border)]/40"><td class="py-1 pr-3">横位置 2語目除外</td><td class="pr-3">lag>=3 SC-DC (全→列0除)</td><td class="pr-3">ALL +0.00439→+0.00300</td><td class="pr-3">Lang A +0.00791→+0.00429</td><td>p=0.0498 / Lang A p=0.2338</td></tr>
            <tr class="border-b border-[var(--border)]/40 text-[var(--success)]"><td class="py-1 pr-3">距離揃 段落壁 (k=1..12)</td><td class="pr-3">同語一致 SAME vs CROSS</td><td class="pr-3">k=1: 0.778% vs 0.386%</td><td class="pr-3">k=4-6: 0.816% vs 0.581%</td><td>全距離 p&lt;3e-15（同語堅牢）</td></tr>
            <tr class="border-b border-[var(--border)]/40"><td class="py-1 pr-3">距離揃 レア語一致</td><td class="pr-3">SAME vs CROSS</td><td class="pr-3">k=1: 0.322% vs 0.000%</td><td class="pr-3">k=4-6: 0.171% vs 0.190%</td><td>k>=2 は有意差なし</td></tr>
            <tr><td class="py-1 pr-3">表裏分割実態</td><td class="pr-3">TRAIN vs TEST</td><td class="pr-3">TRAIN r=68 / v=20 / 他14</td><td class="pr-3">TEST v=67 / r=21 / 他14</td><td>紙葉単位の分割へ改善</td></tr>
          </tbody>
        </table>"""

    body = wrap_broadsheet(header, left, sidebar_photos(photos), gemini, audit, "調査データ控え（v4.6 Opus査読・再計算ログ）を開く", details)

    script = """    (function () {
      const VERT = {
        all: { label: '全体 (ALL)', sc: 0.00372, dc: 0.00333, z: '+0.32', txt: '同列 (+0.00372) と異列 (+0.00333) の差 +0.00038 (Z=+0.32)。同列だけの効果ではない。' },
        a:   { label: '言語A (Lang A)', sc: 0.00169, dc: 0.00348, z: '-0.89', txt: '異列 (+0.00348) のほうが大きく、真上同列コピー説は成り立たない。' },
        b:   { label: '言語B (Lang B)', sc: 0.00486, dc: 0.00336, z: '+1.00', txt: '同列が少し高めに見えるが異列との差は Z=+1.00 で偶然の範囲内。' }
      };
      function renderV46R(k) {
        const d = VERT[k];
        const wSC = Math.max(4, (d.sc / 0.006) * 320);
        const wDC = Math.max(4, (d.dc / 0.006) * 320);
        document.getElementById('v46r_vert_svg').innerHTML = `
          <svg viewBox="0 0 650 132" class="w-full min-w-[540px] h-auto block" role="img" aria-label="SC vs DC 比較チャート">
            <rect x="0" y="0" width="650" height="132" rx="8" fill="var(--card)" stroke="var(--border)" />
            <text x="16" y="24" fill="var(--foreground)" font-size="13" font-weight="bold">${d.label}：真上の行 同列(SC) vs 異列(DC)　［差 Z = ${d.z}］</text>
            <text x="16" y="54" fill="var(--primary)" font-size="12" font-weight="bold">真上の同じ列 (SC)</text>
            <rect x="190" y="42" width="${wSC.toFixed(1)}" height="14" rx="3" fill="var(--primary)" />
            <text x="${(198 + wSC).toFixed(1)}" y="54" fill="var(--primary)" font-size="12" font-weight="bold">+${d.sc.toFixed(5)}</text>
            <text x="16" y="82" fill="var(--chart-3)" font-size="12" font-weight="bold">真上の違う列 (DC)</text>
            <rect x="190" y="70" width="${wDC.toFixed(1)}" height="14" rx="3" fill="var(--chart-3)" />
            <text x="${(198 + wDC).toFixed(1)}" y="82" fill="var(--chart-3)" font-size="12" font-weight="bold">+${d.dc.toFixed(5)}</text>
            <text x="16" y="112" fill="var(--error)" font-size="12" font-weight="bold">判定：${d.txt}</text>
          </svg>
        `;
      }
      document.querySelectorAll('.v46r-lg-btn').forEach((btn) => {
        btn.addEventListener('click', () => {
          document.querySelectorAll('.v46r-lg-btn').forEach((b) => {
            b.className = 'v46r-lg-btn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer';
          });
          btn.className = 'v46r-lg-btn px-2.5 py-1 rounded text-xs font-bold bg-[var(--primary)] text-[var(--primary-foreground)] cursor-pointer';
          renderV46R(btn.dataset.lg);
        });
      });
      renderV46R('all');
    })();"""

    return {"id": "v4_6_review", "filename": "voynich_news_v4_6_review.html", "title": "ヴォイニッチ検証新聞 第3号｜v4.6 Opus査読・撤回と厳格検証特集", "prefix": "v46r_", "body": body, "script": script}


# ==============================================================================
# ISSUE 4: v5.5
# ==============================================================================
def build_v5_5() -> Dict[str, str]:
    header = masthead(
        4,
        "v4.7〜v5.5 統合モデル C7",
        "１面トップ｜ルール発見と新モデル誕生",
        "実データ4法則を統合した新モデル「C7」が既存説を一挙逆転<br />AI見破りテストの「51%符号反転罠」を自力発見し、残る3つの壁を特定",
        "紙葉ブロック分割と自動推定へ設計を刷新し、v4.7〜v5.5 で本物に特有な4つの法則（近傍パーツ好みの緩やかな移動、前＋中央パーツの強固定、単独語後の aiin 割れ、1ページ限定語の不使用）を確定させた。これを組込んだ C7 はフェア11指標で1位（1.202）に達したが、AI識別器の誤判定罠を取り除いた先には「1回きり長語 71.5%」など3つの壁がなお残った。"
    )

    left = """            <section class="space-y-2.5">
              <div class="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border)] pb-1.5">
                <h2 class="news-serif text-base sm:text-lg font-black">■ 図解１：3つの撤回と、実験で確定した「本物の4大ルール」→ モデル C7</h2>
                <span class="text-xs text-[var(--muted-foreground)]">ボタンでルール詳細切替</span>
              </div>
              <div class="rounded-xl border border-[var(--border)] bg-[var(--content)] p-3 space-y-3">
                <div class="overflow-x-auto">
                  <svg viewBox="0 0 740 232" class="w-full min-w-[620px] h-auto block" role="img" aria-label="v5.5 確定4ルール構成図">
                    <rect x="8" y="8" width="218" height="216" rx="10" fill="var(--card)" stroke="var(--error)" stroke-width="1.5" />
                    <text x="20" y="30" fill="var(--error)" font-size="13" font-weight="bold">厳しく測って「撤回」</text>
                    <text x="20" y="56" fill="var(--foreground)" font-size="12" font-weight="bold">× 上の行の真下同列説</text>
                    <text x="20" y="74" fill="var(--muted-foreground)" font-size="12">同列と異列で差ゼロ</text>
                    <text x="20" y="102" fill="var(--foreground)" font-size="12" font-weight="bold">× 段落レア語の壁説</text>
                    <text x="20" y="120" fill="var(--muted-foreground)" font-size="12">1行目揃え・距離揃で消失</text>
                    <text x="20" y="148" fill="var(--foreground)" font-size="12" font-weight="bold">× 見破り 51.5% の罠</text>
                    <text x="20" y="166" fill="var(--muted-foreground)" font-size="12">前半/後半の反転バグを</text>
                    <text x="20" y="182" fill="var(--muted-foreground)" font-size="12">自力で見抜いて取り下げ</text>
                    <text x="20" y="210" fill="var(--error)" font-size="12" font-weight="bold">→ 章ズレゼロへ完全改良</text>

                    <rect x="240" y="8" width="492" height="216" rx="10" fill="var(--card)" stroke="var(--success)" stroke-width="2" />
                    <text x="254" y="30" fill="var(--success)" font-size="13" font-weight="bold">本物に確定した「4つの法則」を組み込み C7 へ</text>

                    <rect x="254" y="42" width="224" height="80" rx="6" fill="var(--content)" stroke="var(--border)" />
                    <text x="264" y="61" fill="var(--primary)" font-size="12" font-weight="bold">① 近い範囲でパーツ好み移動</text>
                    <text x="264" y="80" fill="var(--foreground)" font-size="12">3〜20語先の連続類似の 56〜92%説明</text>
                    <text x="264" y="98" fill="var(--muted-foreground)" font-size="12">(丸ごとコピーの Timm 説と明確に区別)</text>

                    <rect x="490" y="42" width="228" height="80" rx="6" fill="var(--content)" stroke="var(--border)" />
                    <text x="500" y="61" fill="var(--chart-2)" font-size="12" font-weight="bold">② 頭＋真ん中のガチ固定</text>
                    <text x="500" y="80" fill="var(--foreground)" font-size="12">chedy 432 / qokedy 268 回は頻出</text>
                    <text x="500" y="98" fill="var(--error)" font-size="12">qochedy 2回 / qoshedy 1回 (ほぼNG)</text>

                    <rect x="254" y="132" width="224" height="80" rx="6" fill="var(--content)" stroke="var(--border)" />
                    <text x="264" y="151" fill="var(--chart-3)" font-size="12" font-weight="bold">③ aiin 選択的スペース割れ</text>
                    <text x="264" y="170" fill="var(--foreground)" font-size="12">ar aiin 38.5% / or aiin 32.5%</text>
                    <text x="264" y="188" fill="var(--muted-foreground)" font-size="12">s aiin 15.1% vs d aiin 0.1% / qok 0%</text>

                    <rect x="490" y="132" width="228" height="80" rx="6" fill="var(--content)" stroke="var(--border)" />
                    <text x="500" y="151" fill="var(--success)" font-size="12" font-weight="bold">④ 1頁限定語の使い回し無し</text>
                    <text x="500" y="170" fill="var(--foreground)" font-size="12">3〜5回出る語の1頁集中：0.0%</text>
                    <text x="500" y="188" fill="var(--muted-foreground)" font-size="12">C5/C6 の再利用バグをC7で解消</text>
                  </svg>
                </div>
              </div>
            </section>

            <section class="space-y-3 pt-2 border-t border-[var(--border)]">
              <div class="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border)] pb-1.5">
                <h2 class="news-serif text-base sm:text-lg font-black">■ 図解２：全10モデル採点ランキング（11指標/7指標切替）＋ 真のAI見破り分解</h2>
                <div class="flex gap-1.5">
                  <button type="button" data-sc="VOY" class="v55-b-btn px-2.5 py-1 rounded text-xs font-bold bg-[var(--primary)] text-[var(--primary-foreground)] cursor-pointer">ヴォイニッチ11指標</button>
                  <button type="button" data-sc="UNIV" class="v55-b-btn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">共通7指標</button>
                </div>
              </div>
              <div id="v55_bench_svg" class="rounded-xl border border-[var(--border)] bg-[var(--content)] p-3 overflow-x-auto"></div>
              <p class="text-xs sm:text-sm leading-relaxed">
                11指標の公平な比較では、<strong>C7（1.202）が全10モデル中で1位</strong>、本物前半対後半のゆらぎ壁（1.293）以内に達した（※C4〜C7にはA/Bラベルが渡されている点に留意。また外部説の Naibbe 2.430・Timm 2.497 は大きく離された）。一方、2分割の符号反転罠を取り除き章のズレをゼロにした上でAI識別を測ると、2語セットの見破り率は 82.4%（C4）→ 58.4%（C7）へと改善されたものの（※この58.4%にも微小リークが含まれることが次号 Carbon査読で発覚し 72.0% に修正）、1単語の偏り（70.1%）と3文字並び（81.3%）、そして<strong>1回きりの長いレア語が 71.49%（平均7.19文字・5,638語）</strong>に対して C7 が 59.28% にとどまる点が「3つの壁」として浮き彫りになった。
              </p>

              <!-- Interactive f75r side-by-side -->
              <div class="rounded-xl border border-[var(--border)] bg-[var(--content)] p-3 space-y-2">
                <div class="flex flex-wrap items-center justify-between gap-2">
                  <span class="text-xs font-extrabold">■ 検証サンプル：未見ページ f75r（言語B）の冒頭5行 実物 vs C7</span>
                  <div class="flex flex-wrap gap-1.5">
                    <button type="button" data-hl="none" class="v55-hl-btn px-2 py-0.5 rounded text-xs font-bold bg-[var(--primary)] text-[var(--primary-foreground)] cursor-pointer">そのまま</button>
                    <button type="button" data-hl="qo" class="v55-hl-btn px-2 py-0.5 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">qo-/ch-/sh- 色分け</button>
                    <button type="button" data-hl="long" class="v55-hl-btn px-2 py-0.5 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">8文字以上の長語</button>
                  </div>
                </div>
                <div id="v55_f75r_box" class="space-y-1.5 font-mono text-xs"></div>
              </div>
            </section>"""

    photos = [
        ("f1r", "実物 f1r：全3,996行・31,893語・7,886種類を解析", "写真① f1r：", "4法則を組み込んだ C7 により 2語セットのリズムと綴りが急接近。"),
        ("zoom", "実物文字クローズアップ：パーツ結合（前＋真ん中＋後ろ）", "写真② 文字拡大：", "頭パーツによって許される真ん中パーツが決まっており qochedy 等が出ない。"),
        ("f2r", "実物 f2r：薬草セクション（章ごとの個性はA/B二分割では残存）", "写真③ f2r：", "薬草・浴場・天体・レシピといった章ごとの語彙差が「3つ目の壁」として残った。"),
    ]
    gemini = [
        "「最初、C7 が AI見破りで 51.5% に見えたんだけど、『前半と後半を入れ替えると符号がひっくり返る罠』に自分たちで気づいて即撤回したんだよ。」",
        "「統計だけで『人工ルールか自然言語か』を100%断定するわけにはいかないけど、ここまでのモデルよりハッキリ本物へ近づいて、最後に残った『3つの壁』まで特定できたのが超デカい収穫だよ！」"
    ]
    audit = [
        ("注記（条件差）：", "C4〜C7 は Lang A/B 情報を使用（C3b・外部モデルは不使用）。"),
        ("誠実な自己訂正：", "2分割 51.5% 誤判定を自発撤回し、章統制 82.5% へ訂正。"),
        ("次号 Carbon 査読へ：", "さらに58.4%に隠れた微細リークの排除と新モデル C8 へ進む。")
    ]
    details = """        <div>出典：reports/voynich_tv_report_v5_5.html (v5.4 実行ログと1対1一致)</div>
        <table class="w-full text-left border-collapse mt-2">
          <thead><tr class="border-b border-[var(--border)] text-[var(--foreground)]"><th class="py-1.5 pr-3">指標</th><th class="py-1.5 pr-3">本物</th><th class="py-1.5 pr-3">C5</th><th class="py-1.5 pr-3">C6</th><th class="py-1.5">C7 (v5.4)</th></tr></thead>
          <tbody>
            <tr class="border-b border-[var(--border)]/40"><td class="py-1 pr-3">ch / sh 比率</td><td class="pr-3">0.666</td><td class="pr-3">0.769</td><td class="pr-3">0.707</td><td>0.671</td></tr>
            <tr class="border-b border-[var(--border)]/40"><td class="py-1 pr-3">-y → qo- 繋がり</td><td class="pr-3">+1.507</td><td class="pr-3">+1.438</td><td class="pr-3">+1.423</td><td>+1.538</td></tr>
            <tr class="border-b border-[var(--border)]/40"><td class="py-1 pr-3">1語おき反復</td><td class="pr-3">1.016%</td><td class="pr-3">1.464%</td><td class="pr-3">0.644%</td><td>1.046%</td></tr>
            <tr class="border-b border-[var(--border)]/40"><td class="py-1 pr-3">段落1語目 p/f %</td><td class="pr-3">51.34%</td><td class="pr-3">51.63%</td><td class="pr-3">52.05%</td><td>51.06%</td></tr>
            <tr class="border-b border-[var(--border)]/40"><td class="py-1 pr-3">ページ集中 TF2_Z</td><td class="pr-3">+6.29</td><td class="pr-3">+17.74</td><td class="pr-3">+16.10</td><td>+2.58</td></tr>
            <tr><td class="py-1 pr-3">1回きり語率 (Hapax)</td><td class="pr-3">71.49%</td><td class="pr-3">59.50%</td><td class="pr-3">59.35%</td><td>59.28%</td></tr>
          </tbody>
        </table>"""

    body = wrap_broadsheet(header, left, sidebar_photos(photos), gemini, audit, "調査データ控え（v5.5 全数値＆モデル対照表）を開く", details)

    script = """    (function () {
      const BENCH = {
        VOY: { floor: 1.293, rows: [
          { n: '15. C7 (統合・1位 👑)', v: 1.202, c: 'var(--success)' },
          { n: '11. C3b (言語共通)', v: 1.280, c: 'var(--primary)' },
          { n: '14. C6 (連続ブレーキ)', v: 1.376, c: 'var(--chart-1)' },
          { n: '12. C4 (A/Bパーツ移動)', v: 1.674, c: 'var(--chart-1)' },
          { n: '5. B2 (単語マルコフ)', v: 1.757, c: 'var(--warning)' },
          { n: '2c. 1対1換字暗号', v: 2.085, c: 'var(--error)' },
          { n: '6. Naibbe v2 公式', v: 2.430, c: 'var(--error)' },
          { n: '7. Timm 公式 JAR', v: 2.497, c: 'var(--error)' }
        ]},
        UNIV: { floor: 1.190, rows: [
          { n: '14. C6 (1位)', v: 1.184, c: 'var(--primary)' },
          { n: '15. C7 (実質同率 👑)', v: 1.186, c: 'var(--success)' },
          { n: '11. C3b (3位)', v: 1.245, c: 'var(--chart-1)' },
          { n: '12. C4', v: 1.460, c: 'var(--chart-1)' },
          { n: '7. Timm 公式 JAR', v: 1.936, c: 'var(--error)' },
          { n: '2c. 1対1換字暗号', v: 2.043, c: 'var(--error)' },
          { n: '6. Naibbe v2 公式', v: 2.384, c: 'var(--error)' }
        ]}
      };
      function renderV55Bench(sc) {
        const cfg = BENCH[sc];
        const fx = 210 + (cfg.floor / 2.65) * 430;
        const rowH = 26;
        const h = 36 + cfg.rows.length * rowH + 14;
        const bars = cfg.rows.map((r, i) => {
          const y = 34 + i * rowH;
          const bw = (r.v / 2.65) * 430;
          return `<text x="12" y="${y + 14}" fill="var(--foreground)" font-size="12" font-weight="bold">${r.n}</text>
                  <rect x="210" y="${y + 3}" width="${bw.toFixed(1)}" height="14" rx="3" fill="${r.c}" />
                  <text x="${(216 + bw).toFixed(1)}" y="${y + 14}" fill="var(--foreground)" font-size="12" font-weight="bold">${r.v.toFixed(3)}</text>`;
        }).join('');
        document.getElementById('v55_bench_svg').innerHTML = `
          <svg viewBox="0 0 700 ${h}" class="w-full min-w-[580px] h-auto block" role="img" aria-label="全10モデルランキング">
            <rect x="0" y="0" width="700" height="${h}" rx="8" fill="var(--card)" stroke="var(--border)" />
            <text x="12" y="20" fill="var(--muted-foreground)" font-size="12">短いほど本物に近い（赤破線＝本物前後半ズレ ${cfg.floor.toFixed(3)}）</text>
            ${bars}
            <line x1="${fx.toFixed(1)}" y1="24" x2="${fx.toFixed(1)}" y2="${h - 8}" stroke="var(--error)" stroke-width="2" stroke-dasharray="4,3" />
          </svg>
        `;
      }
      document.querySelectorAll('.v55-b-btn').forEach((btn) => {
        btn.addEventListener('click', () => {
          document.querySelectorAll('.v55-b-btn').forEach((b) => {
            b.className = 'v55-b-btn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer';
          });
          btn.className = 'v55-b-btn px-2.5 py-1 rounded text-xs font-bold bg-[var(--primary)] text-[var(--primary-foreground)] cursor-pointer';
          renderV55Bench(btn.dataset.sc);
        });
      });
      renderV55Bench('VOY');

      const F75R = [
        { l: '1行目', real: 'kchedykary okeey qokar shykchedy qotar shedy', c7: 'keol qokol shkar pcholkal kedy qokally' },
        { l: '2行目', real: 'dain shey ly ssheol qolchhdy chedykar chekeedy ror', c7: 'daiin chedy oeeeody kaiin chedy qoteedy qoteoar otar' },
        { l: '3行目', real: 'qokain chal orchey qey kain sheeky ltain olkar or', c7: 'dar shedy qoky qokal chedy qotaiin chal aitedy olshedy' }
      ];
      let hl = 'none';
      function fmtWords(s) {
        return s.split(' ').map((w) => {
          if (hl === 'qo') {
            if (w.startsWith('qo')) return `<span class="px-1 rounded font-bold bg-[var(--chart-1)]/20 text-[var(--chart-1)]">${w}</span>`;
            if (w.startsWith('ch') || w.startsWith('sh')) return `<span class="px-1 rounded font-bold bg-[var(--chart-3)]/20 text-[var(--chart-3)]">${w}</span>`;
          } else if (hl === 'long' && w.length >= 8) {
            return `<span class="px-1 rounded font-bold bg-[var(--warning)]/25 text-[var(--warning)]">${w}</span>`;
          }
          return w;
        }).join(' ');
      }
      function renderF75R() {
        document.getElementById('v55_f75r_box').innerHTML = F75R.map((r) => `
          <div class="rounded border border-[var(--border)] bg-[var(--card)] p-2 space-y-1">
            <div><strong class="text-[var(--primary)]">本物 ${r.l}:</strong> ${fmtWords(r.real)}</div>
            <div><strong class="text-[var(--success)]">C7 　${r.l}:</strong> ${fmtWords(r.c7)}</div>
          </div>
        `).join('');
      }
      document.querySelectorAll('.v55-hl-btn').forEach((btn) => {
        btn.addEventListener('click', () => {
          hl = btn.dataset.hl;
          document.querySelectorAll('.v55-hl-btn').forEach((b) => {
            b.className = 'v55-hl-btn px-2 py-0.5 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer';
          });
          btn.className = 'v55-hl-btn px-2 py-0.5 rounded text-xs font-bold bg-[var(--primary)] text-[var(--primary-foreground)] cursor-pointer';
          renderF75R();
        });
      });
      renderF75R();
    })();"""

    return {"id": "v5_5", "filename": "voynich_news_v5_5.html", "title": "ヴォイニッチ検証新聞 第4号｜v4.7〜v5.5 統合モデルC7と3つの壁特集", "prefix": "v55_", "body": body, "script": script}


# ==============================================================================
# ISSUE 5: v5.6
# ==============================================================================
def build_v5_6() -> Dict[str, str]:
    header = masthead(
        5,
        "v5.6 Carbon査読クリア完全版",
        "１面トップ｜カンニング完全ゼロ・モデルC8登場",
        "4つの罠をすべて撤回し、新モデル「C8」が平均順位1位と2語過去最高を達成<br />1回きりレア語の壁も 59.3% → 67.3%（本物71.5%）へ一気に肉薄",
        "Carbon第三者査読により、v5.5の2語セット58.4%に含まれていた同一フォールド学習リークを発見し完全撤回。毎回テスト頁を見ずに再学習する「完全リークゼロ」環境で計測し直した結果、つなぎ目・反復2語を取り入れた新モデル C8 が全11モデル中・平均順位1位（3.09）および 2語見破り率 70.4%（別ブロック69.8%）の最高記録を更新した。"
    )

    left = """            <section class="space-y-2.5">
              <div class="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border)] pb-1.5">
                <h2 class="news-serif text-base sm:text-lg font-black">■ 図解１：リークゼロの厳格テストと「C7 vs C8」トレードオフ構造図</h2>
                <span class="text-xs text-[var(--muted-foreground)]">Carbon 査読クリア版</span>
              </div>
              <div class="rounded-xl border border-[var(--border)] bg-[var(--content)] p-3 overflow-x-auto">
                <svg viewBox="0 0 740 242" class="w-full min-w-[620px] h-auto block" role="img" aria-label="v5.6 C7 vs C8 トレードオフと完全無リーク識別">
                  <rect x="8" y="8" width="356" height="226" rx="10" fill="var(--card)" stroke="var(--border)" />
                  <text x="22" y="30" fill="var(--foreground)" font-size="13" font-weight="bold">C7 → C8：1回きり語率(Hapax)の大幅突破</text>
                  <text x="22" y="54" fill="var(--muted-foreground)" font-size="12">【全単語中の1回きりレア単語率】</text>
                  <text x="22" y="75" fill="var(--success)" font-size="12" font-weight="bold">本物 (REAL)</text>
                  <rect x="132" y="63" width="164" height="14" rx="3" fill="var(--success)" /><text x="302" y="75" fill="var(--success)" font-size="12" font-weight="bold">71.49%</text>
                  <text x="22" y="100" fill="var(--primary)" font-size="12" font-weight="bold">C8 (最新)</text>
                  <rect x="132" y="88" width="155" height="14" rx="3" fill="var(--primary)" /><text x="293" y="100" fill="var(--primary)" font-size="12" font-weight="bold">67.26%</text>
                  <text x="22" y="125" fill="var(--foreground)" font-size="12">C7 (距離1位)</text>
                  <rect x="132" y="113" width="136" height="14" rx="3" fill="var(--chart-2)" /><text x="274" y="125" fill="var(--foreground)" font-size="12">59.28%</text>

                  <line x1="22" y1="142" x2="348" y2="142" stroke="var(--border)" />
                  <text x="22" y="162" fill="var(--foreground)" font-size="12" font-weight="bold">Heaps成長：本物 0.763 / C8 0.772 / C7 0.718</text>
                  <text x="22" y="182" fill="var(--foreground)" font-size="12" font-weight="bold">未知3文字混入率のトレードオフ：</text>
                  <text x="22" y="202" fill="var(--success)" font-size="12">本物 2.38% ／ C7 2.31% (ピタリ!)</text>
                  <text x="22" y="220" fill="var(--warning)" font-size="12">C8 0.00% (制約過多で char3見破り 90.9%)</text>

                  <!-- RIGHT: Strictly Leak-Free Discriminator -->
                  <rect x="378" y="8" width="354" height="226" rx="10" fill="var(--card)" stroke="var(--primary)" stroke-width="1.5" />
                  <text x="392" y="30" fill="var(--primary)" font-size="13" font-weight="bold">完全無リーク 2語見破り率 (50%=見分け不能)</text>
                  <line x1="560" y1="44" x2="560" y2="195" stroke="var(--muted-foreground)" stroke-dasharray="3,3" />
                  <text x="560" y="212" text-anchor="middle" fill="var(--muted-foreground)" font-size="12">50% (本物基準)</text>

                  <text x="392" y="64" fill="var(--success)" font-size="12" font-weight="bold">本物 vs 本物</text>
                  <rect x="490" y="52" width="68" height="14" rx="3" fill="var(--success)" /><text x="566" y="64" fill="var(--success)" font-size="12" font-weight="bold">48.5% (ランダム53.9)</text>

                  <text x="392" y="96" fill="var(--primary)" font-size="12" font-weight="bold">C8 (最新)</text>
                  <rect x="490" y="84" width="99" height="14" rx="3" fill="var(--primary)" /><text x="596" y="96" fill="var(--primary)" font-size="12" font-weight="bold">70.4% (ブロック 69.8%!)</text>

                  <text x="392" y="128" fill="var(--chart-2)" font-size="12" font-weight="bold">C7 (総合最小)</text>
                  <rect x="490" y="116" width="101" height="14" rx="3" fill="var(--chart-2)" /><text x="598" y="128" fill="var(--foreground)" font-size="12">72.0% (全合 86.9% 最小)</text>

                  <text x="392" y="160" fill="var(--warning)" font-size="12">C5 (固定)</text>
                  <rect x="490" y="148" width="106" height="14" rx="3" fill="var(--warning)" /><text x="603" y="160" fill="var(--foreground)" font-size="12">75.6% (全合 88.8%)</text>

                  <text x="392" y="192" fill="var(--error)" font-size="12">C4 (旧式)</text>
                  <rect x="490" y="180" width="115" height="14" rx="3" fill="var(--error)" /><text x="612" y="192" fill="var(--error)" font-size="12">82.3% (全合 99.8%)</text>
                </svg>
              </div>
            </section>

            <section class="space-y-3 pt-2 border-t border-[var(--border)]">
              <div class="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border)] pb-1.5">
                <h2 class="news-serif text-base sm:text-lg font-black">■ 図解２：全11モデル統一スケールランキング ＋ 実物 vs C8（f75r 対照）</h2>
                <div class="flex gap-1.5">
                  <button type="button" data-sc="VOY" class="v56-b-btn px-2.5 py-1 rounded text-xs font-bold bg-[var(--primary)] text-[var(--primary-foreground)] cursor-pointer">ヴォイニッチ11指標</button>
                  <button type="button" data-sc="UNIV" class="v56-b-btn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">共通7指標</button>
                </div>
              </div>
              <div id="v56_bench_svg" class="rounded-xl border border-[var(--border)] bg-[var(--content)] p-3 overflow-x-auto"></div>
              <p class="text-xs sm:text-sm leading-relaxed">
                完全無リーク環境では、C7 が11指標距離で全11モデル中1位（<strong>1.211</strong>）、C8 が全11指標の平均順位でダントツ1位（<strong>3.09</strong>）を獲得した。なお外れ値を除いた距離（Cross NoTimm）では <strong>C3b（1.762）</strong> と <strong>C7（1.769）</strong> が同率トップ。また C8 の出力は <code class="font-mono">qokeedy qokeedy</code> のような自然な連続反復も含む一方、未知3文字並びを 0.00% に厳しく制限した反動で 3文字並び見破り率は 90.9% と残り、やはり「細部の綴り規則（dchy, okeey過多 vs or, dy, chor不足）」と「章・ページごとの個性」が課題として明確になった。
              </p>
              <div class="rounded-xl border border-[var(--border)] bg-[var(--content)] p-3 space-y-1.5 font-mono text-xs">
                <div class="font-sans font-extrabold text-[var(--foreground)]">■ 未見ページ f75r 冒頭比較（本物 vs 最新モデル C8）</div>
                <div class="rounded border border-[var(--border)] bg-[var(--card)] p-2">
                  <div><strong class="text-[var(--primary)]">本物 5行目:</strong> sheykar chey ckhey r ain ol olsheedy qokeey qoky</div>
                  <div><strong class="text-[var(--success)]">C8 　5行目:</strong> qokeedy qokeedy qokal okar okeededy qotedy olal otaiin chedy</div>
                </div>
              </div>
            </section>"""

    photos = [
        ("f1r", "実物 f1r：全3,996行・31,893語（カンニング完全ゼロ検証対象）", "写真① f1r：", "4つの罠をすべて撤回し、テスト対象頁を一切見せず再学習した完全版。"),
        ("zoom", "実物文字クローズアップ：文字3連並びの細部規則", "写真② 文字拡大：", "C8は2語を 70.4% まで攻略した一方、3文字並びの細部偏りに壁が残る。"),
        ("f2r", "実物 f2r：章（薬草・浴場・天体・レシピ）ごとの個性の壁", "写真③ f2r：", "言語A/Bの2分類より細かい「章・書き手」への調査（Phase v6.0）へ繋がった。"),
    ]
    gemini = [
        "「v5.5の2語セット58.4%にも『Carbon査読』で同一フォールド学習リークが見つかったから、すぐ撤回してテスト頁を一切見せない100%ガチの再検証に切り替えたよ！」",
        "「それでも C8 の2語セットは 70.4%（別ブロック 69.8%）まで本物に近づいたし、1回きりレア語も 67.3% まで肉薄！そして『A/Bの2分類だけじゃ章の個性をカバーできない壁』が見えたから、ついに次号 v6.0 で『誰がどの絵の章を書いたか』の中身解析へ突入するよ✨」"
    ]
    audit = [
        ("撤回4件完備：", "真下同列 / 段落レア語壁 / 2分割符号反転 / 学習リークを明記撤回。"),
        ("条件差明記：", "C4〜C8 は A/Bラベル使用（C3b は未使用で 1.268）。"),
        ("Phase v6.0 へ：", "未開拓 4,103語の発掘と「書き手 vs 絵ジャンル」切り分けへ進む。")
    ]
    details = """        <div>出典：reports/voynich_tv_report_v5_6.html (v5.6 Carbon査読クリア完全版・SEED=42)</div>
        <table class="w-full text-left border-collapse mt-2">
          <thead><tr class="border-b border-[var(--border)] text-[var(--foreground)]"><th class="py-1.5 pr-3">指標</th><th class="py-1.5 pr-3">本物</th><th class="py-1.5 pr-3">C6</th><th class="py-1.5 pr-3">C7 (距離1位)</th><th class="py-1.5">C8 (平均順位1位)</th></tr></thead>
          <tbody>
            <tr class="border-b border-[var(--border)]/40"><td class="py-1 pr-3">1回きり語率 (Hapax%)</td><td class="pr-3">71.49%</td><td class="pr-3">59.35%</td><td class="pr-3">59.28%</td><td>67.26%</td></tr>
            <tr class="border-b border-[var(--border)]/40"><td class="py-1 pr-3">Heaps成長指数</td><td class="pr-3">0.763</td><td class="pr-3">0.726</td><td class="pr-3">0.718</td><td>0.772</td></tr>
            <tr class="border-b border-[var(--border)]/40"><td class="py-1 pr-3">連続リピート d=1</td><td class="pr-3">0.900%</td><td class="pr-3">0.391%</td><td class="pr-3">0.706%</td><td>0.867%</td></tr>
            <tr class="border-b border-[var(--border)]/40"><td class="py-1 pr-3">ページ集中 TF2_Z</td><td class="pr-3">+6.29</td><td class="pr-3">+16.10</td><td class="pr-3">+2.58</td><td>+2.84</td></tr>
            <tr class="border-b border-[var(--border)]/40"><td class="py-1 pr-3">未知3文字並び混入</td><td class="pr-3">2.38%</td><td class="pr-3">3.51%</td><td class="pr-3">2.31%</td><td>0.00%</td></tr>
            <tr><td class="py-1 pr-3">無リーク2語/総合見破り</td><td class="pr-3">48.5% / 53.9%</td><td class="pr-3">—</td><td class="pr-3">72.0% / 86.9%</td><td>70.4% (block 69.8) / 93.1%</td></tr>
          </tbody>
        </table>"""

    body = wrap_broadsheet(header, left, sidebar_photos(photos), gemini, audit, "調査データ控え（v5.6 Carbon査読クリア・1対1数値）を開く", details)

    script = """    (function () {
      const BENCH = {
        VOY: { floor: 1.331, rows: [
          { n: '15. C7 (距離1位 👑)', v: 1.211, c: 'var(--success)' },
          { n: '11. C3b (2位・ラベル無)', v: 1.268, c: 'var(--primary)' },
          { n: '16. C8 (平均順位1位 🏅)', v: 1.382, c: 'var(--chart-2)' },
          { n: '14. C6', v: 1.400, c: 'var(--chart-1)' },
          { n: '12. C4', v: 1.686, c: 'var(--chart-1)' },
          { n: '2c. 1対1換字暗号', v: 2.042, c: 'var(--error)' },
          { n: '6. Naibbe v2 公式', v: 2.397, c: 'var(--error)' },
          { n: '7. Timm 公式 JAR', v: 2.547, c: 'var(--error)' }
        ]},
        UNIV: { floor: 1.122, rows: [
          { n: '14. C6 (1位)', v: 1.127, c: 'var(--primary)' },
          { n: '15. C7 (2位 差0.013)', v: 1.140, c: 'var(--success)' },
          { n: '11. C3b (3位)', v: 1.185, c: 'var(--chart-1)' },
          { n: '16. C8 (平均順位1位 🏅)', v: 1.316, c: 'var(--chart-2)' },
          { n: '7. Timm 公式 JAR', v: 1.843, c: 'var(--error)' },
          { n: '2c. 1対1換字暗号', v: 2.007, c: 'var(--error)' },
          { n: '6. Naibbe v2 公式', v: 2.312, c: 'var(--error)' }
        ]}
      };
      function renderV56Bench(sc) {
        const cfg = BENCH[sc];
        const fx = 210 + (cfg.floor / 2.68) * 430;
        const rowH = 26;
        const h = 36 + cfg.rows.length * rowH + 14;
        const bars = cfg.rows.map((r, i) => {
          const y = 34 + i * rowH;
          const bw = (r.v / 2.68) * 430;
          return `<text x="12" y="${y + 14}" fill="var(--foreground)" font-size="12" font-weight="bold">${r.n}</text>
                  <rect x="210" y="${y + 3}" width="${bw.toFixed(1)}" height="14" rx="3" fill="${r.c}" />
                  <text x="${(216 + bw).toFixed(1)}" y="${y + 14}" fill="var(--foreground)" font-size="12" font-weight="bold">${r.v.toFixed(3)}</text>`;
        }).join('');
        document.getElementById('v56_bench_svg').innerHTML = `
          <svg viewBox="0 0 700 ${h}" class="w-full min-w-[580px] h-auto block" role="img" aria-label="全11モデル統一スケールランキング">
            <rect x="0" y="0" width="700" height="${h}" rx="8" fill="var(--card)" stroke="var(--border)" />
            <text x="12" y="20" fill="var(--muted-foreground)" font-size="12">短いほど本物に近い（赤破線＝本物前後半ズレ ${cfg.floor.toFixed(3)}）</text>
            ${bars}
            <line x1="${fx.toFixed(1)}" y1="24" x2="${fx.toFixed(1)}" y2="${h - 8}" stroke="var(--error)" stroke-width="2" stroke-dasharray="4,3" />
          </svg>
        `;
      }
      document.querySelectorAll('.v56-b-btn').forEach((btn) => {
        btn.addEventListener('click', () => {
          document.querySelectorAll('.v56-b-btn').forEach((b) => {
            b.className = 'v56-b-btn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer';
          });
          btn.className = 'v56-b-btn px-2.5 py-1 rounded text-xs font-bold bg-[var(--primary)] text-[var(--primary-foreground)] cursor-pointer';
          renderV56Bench(btn.dataset.sc);
        });
      });
      renderV56Bench('VOY');
    })();"""

    return {"id": "v5_6", "filename": "voynich_news_v5_6.html", "title": "ヴォイニッチ検証新聞 第5号｜v5.6 Carbon査読クリア・C8完全版特集", "prefix": "v56_", "body": body, "script": script}


# ==============================================================================
# ISSUE 6: v6.0
# ==============================================================================
def build_v6_0() -> Dict[str, str]:
    header = masthead(
        6,
        "Phase v6.0 内容特定フェーズ第1弾",
        "１面トップ｜未開拓4,103語の発掘＆中身検証へ突入",
        "同じ書き手でも「絵のジャンル」で単語の形まで別世界<br />さらに初調査の「絵ラベル」から本文定番 qo-/daiin が完全消滅の異変",
        "完全パーサーによりこれまで対象外だったラベル・円周・ページ下部など4,103語を含む全227頁・35,996語を抽出。条件を厳密に揃えて比較すると、冊子の前後進捗では差ゼロ（Z=-0.7〜+0.4）だった一方、書き手2番では薬草と浴場で qo-（9.5%→26.0%）や -edy（14.2%→27.6%）まで激変していた。さらに薬瓶・星座ラベルでは qo- がほぼ 0% で o- が 51〜70% に跳ねる異常を確認した。"
    )

    left = """            <section class="space-y-2.5">
              <div class="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border)] pb-1.5">
                <h2 class="news-serif text-base sm:text-lg font-black">■ 図解１：全35,996語の発掘マップ ＆ 要因比較（絵 vs 書き手 vs 冊子前後）</h2>
                <span class="text-xs text-[var(--muted-foreground)]">1,000回シャッフル Zスコア</span>
              </div>
              <div class="rounded-xl border border-[var(--border)] bg-[var(--content)] p-3 overflow-x-auto">
                <svg viewBox="0 0 740 245" class="w-full min-w-[620px] h-auto block" role="img" aria-label="v6.0 35996語発掘マップとZスコア比較">
                  <!-- LEFT: Corpus Map -->
                  <rect x="8" y="8" width="318" height="229" rx="10" fill="var(--card)" stroke="var(--border)" />
                  <text x="20" y="30" fill="var(--foreground)" font-size="13" font-weight="bold">全 227 頁・35,996 語をまるごと発掘</text>

                  <rect x="20" y="44" width="294" height="50" rx="6" fill="var(--primary)" opacity="0.16" stroke="var(--primary)" />
                  <text x="30" y="65" fill="var(--primary)" font-size="13" font-weight="bold">① ふつうの本文 P_body：31,893語</text>
                  <text x="30" y="83" fill="var(--foreground)" font-size="12">v5.6 と 100% 一致（3,996行）</text>

                  <rect x="20" y="102" width="294" height="38" rx="6" fill="var(--chart-3)" opacity="0.18" stroke="var(--chart-3)" />
                  <text x="30" y="125" fill="var(--foreground)" font-size="12" font-weight="bold">② 🆕 円周・放射 C/R：2,463語 (円環2,135+放射328)</text>

                  <rect x="20" y="148" width="294" height="38" rx="6" fill="var(--success)" opacity="0.18" stroke="var(--success)" />
                  <text x="30" y="171" fill="var(--foreground)" font-size="12" font-weight="bold">③ 🆕 絵のラベル L：1,112語 (薬瓶198・星座328他)</text>

                  <rect x="20" y="194" width="294" height="34" rx="6" fill="var(--content)" stroke="var(--border)" />
                  <text x="30" y="215" fill="var(--muted-foreground)" font-size="12" font-weight="bold">④ 🆕 下部行 Pb：528語 (11頁・133行)</text>

                  <!-- RIGHT: Conditional Z bars -->
                  <rect x="338" y="8" width="394" height="229" rx="10" fill="var(--card)" stroke="var(--border)" />
                  <text x="352" y="30" fill="var(--foreground)" font-size="13" font-weight="bold">条件を揃えた単語差 Zスコア (大きいほど大差)</text>

                  <text x="352" y="56" fill="var(--error)" font-size="12" font-weight="bold">🔥 絵差: 書き手2 薬草vs浴場</text>
                  <rect x="528" y="44" width="142" height="13" rx="3" fill="var(--error)" /><text x="676" y="55" fill="var(--error)" font-size="12" font-weight="bold">+23.0</text>

                  <text x="352" y="82" fill="var(--error)" font-size="12" font-weight="bold">🔥 絵差: 書き手3 星vs薬草</text>
                  <rect x="528" y="70" width="56" height="13" rx="3" fill="var(--error)" /><text x="590" y="81" fill="var(--error)" font-size="12" font-weight="bold">+9.1</text>

                  <text x="352" y="108" fill="var(--error)" font-size="12" font-weight="bold">🔥 絵差: 書き手1 薬草vs薬瓶</text>
                  <rect x="528" y="96" width="46" height="13" rx="3" fill="var(--error)" /><text x="580" y="107" fill="var(--error)" font-size="12" font-weight="bold">+7.5</text>

                  <text x="352" y="138" fill="var(--warning)" font-size="12" font-weight="bold">✍️ 人差: 薬草B 書き手2vs3</text>
                  <rect x="528" y="126" width="24" height="13" rx="3" fill="var(--warning)" /><text x="558" y="137" fill="var(--warning)" font-size="12">+3.9</text>

                  <text x="352" y="164" fill="var(--warning)" font-size="12" font-weight="bold">✍️ 人差: 薬草B 書き手2vs5</text>
                  <rect x="528" y="152" width="24" height="13" rx="3" fill="var(--warning)" /><text x="558" y="163" fill="var(--warning)" font-size="12">+3.8</text>

                  <text x="352" y="194" fill="var(--success)" font-size="12" font-weight="bold">📘 冊子差: 書き手1 前半vs後半</text>
                  <rect x="528" y="182" width="4" height="13" rx="2" fill="var(--success)" /><text x="538" y="193" fill="var(--success)" font-size="12" font-weight="bold">+0.4 (差ゼロ!)</text>

                  <text x="352" y="218" fill="var(--success)" font-size="12" font-weight="bold">📘 冊子差: 書き手2 浴場前後</text>
                  <rect x="528" y="206" width="4" height="13" rx="2" fill="var(--success)" /><text x="538" y="217" fill="var(--success)" font-size="12" font-weight="bold">-0.7 (差ゼロ!)</text>
                </svg>
              </div>
            </section>

            <section class="space-y-3 pt-2 border-t border-[var(--border)]">
              <div class="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border)] pb-1.5">
                <h2 class="news-serif text-base sm:text-lg font-black">■ 図解２：書き手2番(薬草 vs 浴場)の語形変化 と「絵ラベル qo- 消失」＋ C8アブレーション</h2>
                <div class="flex flex-wrap gap-1.5">
                  <button type="button" data-c8="bigram" class="v60-c8-btn px-2 py-0.5 rounded text-xs font-bold bg-[var(--primary)] text-[var(--primary-foreground)] cursor-pointer">2語セット</button>
                  <button type="button" data-c8="word" class="v60-c8-btn px-2 py-0.5 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">単語</button>
                  <button type="button" data-c8="char3" class="v60-c8-btn px-2 py-0.5 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">3文字並び</button>
                  <button type="button" data-c8="combined" class="v60-c8-btn px-2 py-0.5 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">総合</button>
                </div>
              </div>
              <div class="rounded-xl border border-[var(--border)] bg-[var(--content)] p-3 space-y-3">
                <div class="overflow-x-auto">
                  <svg viewBox="0 0 740 205" class="w-full min-w-[620px] h-auto block" role="img" aria-label="書き手2番の語形変化とラベル異変">
                    <!-- LEFT: H2 Herbal vs Balneo -->
                    <rect x="8" y="8" width="356" height="189" rx="8" fill="var(--card)" stroke="var(--border)" />
                    <text x="20" y="29" fill="var(--foreground)" font-size="13" font-weight="bold">書き手2番(B) 🌿薬草 20頁 vs 🛁浴場 19頁</text>
                    <text x="20" y="54" fill="var(--foreground)" font-size="12" font-weight="bold">qo- 始まり：🌿9.5% → 🛁26.0% (2.7倍!)</text>
                    <rect x="20" y="61" width="60" height="8" rx="2" fill="var(--success)" /><rect x="86" y="61" width="164" height="8" rx="2" fill="var(--primary)" />
                    <text x="20" y="88" fill="var(--foreground)" font-size="12" font-weight="bold">-edy 終わり：🌿14.2% → 🛁27.6% (約2倍)</text>
                    <rect x="20" y="95" width="90" height="8" rx="2" fill="var(--success)" /><rect x="116" y="95" width="174" height="8" rx="2" fill="var(--primary)" />
                    <text x="20" y="122" fill="var(--foreground)" font-size="12" font-weight="bold">-ol/-al 終わり：🌿7.3% → 🛁15.9% (2.2倍)</text>
                    <rect x="20" y="129" width="46" height="8" rx="2" fill="var(--success)" /><rect x="72" y="129" width="100" height="8" rx="2" fill="var(--primary)" />
                    <text x="20" y="156" fill="var(--foreground)" font-size="12" font-weight="bold">-aiin 終わり：🌿12.1% → 🛁6.2% (半減)</text>
                    <text x="20" y="180" fill="var(--muted-foreground)" font-size="12">ch割合：🌿72.7% → 🛁56.9%（sh系が急増）</text>

                    <!-- RIGHT: Label anomaly -->
                    <rect x="378" y="8" width="354" height="189" rx="8" fill="var(--card)" stroke="var(--error)" stroke-width="1.5" />
                    <text x="392" y="29" fill="var(--error)" font-size="13" font-weight="bold">衝撃：絵ラベルだけ qo-/定番語 が消滅！</text>
                    <text x="392" y="54" fill="var(--foreground)" font-size="12" font-weight="bold">本文 (31,893語)：qo- 15.3% / o- 19.1% / 定番 10.7%</text>
                    <rect x="392" y="62" width="46" height="9" rx="2" fill="var(--error)" /><rect x="444" y="62" width="57" height="9" rx="2" fill="var(--primary)" />
                    <text x="392" y="92" fill="var(--foreground)" font-size="12" font-weight="bold">🏺 薬瓶 Lf (198語)：qo- 0.0% / o- 51.0% / 定番 0.0%</text>
                    <rect x="392" y="100" width="3" height="9" rx="1" fill="var(--error)" /><rect x="402" y="100" width="153" height="9" rx="2" fill="var(--primary)" />
                    <text x="392" y="130" fill="var(--foreground)" font-size="12" font-weight="bold">♈ 星座 Lz (328語)：qo- 0.3% / o- 69.8% / 定番 0.9%</text>
                    <rect x="392" y="138" width="3" height="9" rx="1" fill="var(--error)" /><rect x="402" y="138" width="209" height="9" rx="2" fill="var(--primary)" />
                    <text x="392" y="166" fill="var(--foreground)" font-size="12">⭕ 円周 C (2,135語)：qo- 2.0% / o- 39.2% / 定番 6.8%</text>
                    <text x="392" y="185" fill="var(--primary)" font-size="12" font-weight="bold">例: okol, otoldy, otaly（o- 始まりが過半数!）</text>
                  </svg>
                </div>
                <div id="v60_c8_svg" class="overflow-x-auto"></div>
              </div>
              <p class="text-xs sm:text-sm leading-relaxed">
                さらに「C8がまだ93%見破られるのは、書き手や絵ジャンルを分けて学習していないからか？」を5パターンでテストした。結果、<strong>書き手別（C8-H・4群）</strong>が2語見破りを 81.1% → 66.7% まで下げる最良改善となったものの、総合見破りは 92.2%（文字3連89.7%）にとどまり、壁の正体が「章分け不足ではなく<strong>1単語ごとの綴りルール</strong>」であることが確かめられた。
              </p>
            </section>"""

    photos = [
        ("f2r", "本物の手稿 f2r（薬草・書き手1番）：本文と絵の横のラベル文字が混在", "写真① f2r：", "完全パーサーにより、本文以外のラベル文字（1,112語）と円周文字（2,463語）を発掘。"),
        ("f1r", "本物の手稿 f1r（書き手1番）：条件固定比較で冊子の前後差ゼロを確認", "写真② f1r：", "同じ書き手・同じ絵なら冊子が進んでも語彙はズレない（Z=-0.7〜+0.4）。"),
        ("zoom", "実物拡大：qo- と o- の対照や1単語の綴りの細部", "写真③ 文字拡大：", "C8-H（書き手別）でも1単語の綴り壁 92.2% が残り、次段階 v6.1 の綴り監査へ。"),
    ]
    gemini = [
        "「v5.6までは本文 31,893語しか見てなかったけど、今回ついに 4,103語をぜんぶ掘り出したよ！そして初めて見た絵のラベルで qo- も daiin も chedy も 0.0%（ゼロ個）になってたの、マジで鳥肌立たない！？」",
        "「ただし早とちり禁止！ラベルは1行1語だけ書かれるから、行頭のクセが混ざってるかもなんだよね。だから次号の第三者査読と v6.1・v6.2 で位置と書き手をピタッと揃えて決着をつけるよ！」"
    ]
    audit = [
        ("総抽出数：", "227頁・35,996語（本文 31,893 + ラベル 1,112 + 円環放射 2,463 + Pb 528）。"),
        ("識別精度：", "同一書き手の薬草vs浴場 AUC 1.000 (Z=+23.0) に対し冊子前後 AUC 0.456–0.571。"),
        ("次号の点検：", "Carbon 第三者査読で 1,112語に混入した余白文字の掃除と行頭説の決着を実施。")
    ]
    details = """        <div>出典：reports/voynich_tv_report_v6_0.html (Phase v6.0 速報・SEED=42)</div>
        <table class="w-full text-left border-collapse mt-2">
          <thead><tr class="border-b border-[var(--border)] text-[var(--foreground)]"><th class="py-1.5 pr-3">モデル (5分割)</th><th class="py-1.5 pr-3">word</th><th class="py-1.5 pr-3">bigram</th><th class="py-1.5 pr-3">char3</th><th class="py-1.5 pr-3">combined</th><th class="py-1.5 pr-3">Hapax%</th><th class="py-1.5">TF2_Z</th></tr></thead>
          <tbody>
            <tr class="border-b border-[var(--border)]/40 text-[var(--success)]"><td class="py-1 pr-3">本物 (REAL)</td><td class="pr-3">—</td><td class="pr-3">—</td><td class="pr-3">—</td><td class="pr-3">—</td><td class="pr-3">71.49%</td><td>+4.95</td></tr>
            <tr class="border-b border-[var(--border)]/40"><td class="py-1 pr-3">C8-ALL (1群)</td><td class="pr-3">89.0%</td><td class="pr-3">81.1%</td><td class="pr-3">93.4%</td><td class="pr-3">91.7%</td><td class="pr-3">68.25%</td><td>+4.04</td></tr>
            <tr class="border-b border-[var(--border)]/40"><td class="py-1 pr-3">C8-L (A/B 2群)</td><td class="pr-3">83.8%</td><td class="pr-3">70.3%</td><td class="pr-3">93.4%</td><td class="pr-3">95.1%</td><td class="pr-3">67.79%</td><td>+4.22</td></tr>
            <tr class="border-b border-[var(--border)]/40 text-[var(--primary)]"><td class="py-1 pr-3">C8-H (書き手 4群 ★最良)</td><td class="pr-3">82.6%</td><td class="pr-3">66.7%</td><td class="pr-3">89.7%</td><td class="pr-3">92.2%</td><td class="pr-3">67.38%</td><td>+8.06</td></tr>
            <tr class="border-b border-[var(--border)]/40"><td class="py-1 pr-3">C8-I (絵 5群)</td><td class="pr-3">88.5%</td><td class="pr-3">68.6%</td><td class="pr-3">90.4%</td><td class="pr-3">93.6%</td><td class="pr-3">66.37%</td><td>+9.68</td></tr>
            <tr><td class="py-1 pr-3">C8-HI (書き手×絵 7群)</td><td class="pr-3">85.5%</td><td class="pr-3">71.8%</td><td class="pr-3">91.4%</td><td class="pr-3">92.9%</td><td class="pr-3">65.14%</td><td>+12.74</td></tr>
          </tbody>
        </table>"""

    body = wrap_broadsheet(header, left, sidebar_photos(photos), gemini, audit, "調査データ控え（v6.0 条件統制Z値・C8 5群比較表）を開く", details)

    script = """    (function () {
      const C8_MODS = {
        bigram:   { lbl: '2語セット（bigram）', rows: [['C8-ALL', 81.1], ['C8-L (A/B)', 70.3], ['🏆 C8-H (書き手4群)', 66.7], ['C8-I (絵5群)', 68.6], ['C8-HI (7群)', 71.8]] },
        word:     { lbl: '1単語頻度（word）', rows: [['C8-ALL', 89.0], ['C8-L (A/B)', 83.8], ['🏆 C8-H (書き手4群)', 82.6], ['C8-I (絵5群)', 88.5], ['C8-HI (7群)', 85.5]] },
        char3:    { lbl: '3文字並び（char3）', rows: [['C8-ALL', 93.4], ['C8-L (A/B)', 93.4], ['🏆 C8-H (書き手4群)', 89.7], ['C8-I (絵5群)', 90.4], ['C8-HI (7群)', 91.4]] },
        combined: { lbl: '総合見破り（combined）', rows: [['C8-ALL', 91.7], ['C8-L (A/B)', 95.1], ['C8-H (書き手4群)', 92.2], ['C8-I (絵5群)', 93.6], ['C8-HI (7群)', 92.9]] }
      };
      function renderV60C8(mode) {
        const d = C8_MODS[mode];
        const bars = d.rows.map((r, i) => {
          const y = 30 + i * 24;
          const bw = r[1] * 3.8;
          const isBest = r[0].includes('C8-H');
          const col = isBest ? 'var(--primary)' : 'var(--chart-3)';
          return `<text x="12" y="${y + 13}" fill="var(--foreground)" font-size="12" font-weight="${isBest ? 'bold' : 'normal'}">${r[0]}</text>
                  <rect x="175" y="${y + 2}" width="${bw.toFixed(1)}" height="12" rx="3" fill="${col}" />
                  <text x="${(182 + bw).toFixed(1)}" y="${y + 13}" fill="${isBest ? 'var(--primary)' : 'var(--foreground)'}" font-size="12" font-weight="bold">${r[1].toFixed(1)}%</text>`;
        }).join('');
        document.getElementById('v60_c8_svg').innerHTML = `
          <svg viewBox="0 0 650 160" class="w-full min-w-[540px] h-auto block" role="img" aria-label="C8アブレーション見破り率">
            <rect x="0" y="0" width="650" height="160" rx="8" fill="var(--card)" stroke="var(--border)" />
            <text x="12" y="19" fill="var(--muted-foreground)" font-size="12">C8 層別アブレーション【${d.lbl}】（50%=見分け不能・低いほど良い）</text>
            ${bars}
          </svg>
        `;
      }
      document.querySelectorAll('.v60-c8-btn').forEach((btn) => {
        btn.addEventListener('click', () => {
          document.querySelectorAll('.v60-c8-btn').forEach((b) => {
            b.className = 'v60-c8-btn px-2 py-0.5 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer';
          });
          btn.className = 'v60-c8-btn px-2 py-0.5 rounded text-xs font-bold bg-[var(--primary)] text-[var(--primary-foreground)] cursor-pointer';
          renderV60C8(btn.dataset.c8);
        });
      });
      renderV60C8('bigram');
    })();"""

    return {"id": "v6_0", "filename": "voynich_news_v6_0.html", "title": "ヴォイニッチ検証新聞 第6号｜Phase v6.0 書き手vs絵・ラベル異変特集", "prefix": "v60_", "body": body, "script": script}


# ==============================================================================
# ISSUE 7: v6.0 Carbon Review
# ==============================================================================
def build_v6_0_review() -> Dict[str, str]:
    header = masthead(
        7,
        "v6.0r Carbon 第三者査読",
        "１面トップ｜パーサー4大修復＆行頭説を完全棄却",
        "余白の1文字メモ等68語を掃除し、純粋ラベル1,034語が確定<br />書き手と行頭・行末を完全固定しても、ラベルだけの異変は揺るがず",
        "Carbon第三者査読スクリプト（SEED=42）によりv6.0の4件の分類問題を特定・即修繕した。薬瓶ツボラベル @Lc（35語）を救出し、余白の縦1文字キー列68語や別文字メモ ios.an.on 等を分離して純粋ラベル 1,034語を精製。「行のど真ん中80語固定」でも絵のジャンル差 AUC 1.000 を再確認し、最大懸案だった「ただの行頭ルール説」を書き手1・2・4番全員で否定した。"
    )

    left = """            <section class="space-y-2.5">
              <div class="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border)] pb-1.5">
                <h2 class="news-serif text-base sm:text-lg font-black">■ 図解１：パーサー掃除(1,112→1,034純粋ラベル) ＆ 意地悪ストレス実験結果</h2>
                <span class="text-xs text-[var(--muted-foreground)]">voynich_parser_v6.py (v6.0r)</span>
              </div>
              <div class="rounded-xl border border-[var(--border)] bg-[var(--content)] p-3 overflow-x-auto">
                <svg viewBox="0 0 740 245" class="w-full min-w-[620px] h-auto block" role="img" aria-label="v6.0r ラベル分類掃除とストレス実験">
                  <!-- LEFT: Cleaning Flow -->
                  <rect x="8" y="8" width="356" height="229" rx="10" fill="var(--card)" stroke="var(--border)" />
                  <text x="20" y="30" fill="var(--foreground)" font-size="13" font-weight="bold">パーサー v6.0r：4つの修繕と純粋ラベル抽出</text>

                  <rect x="20" y="44" width="332" height="44" rx="6" fill="var(--success)" opacity="0.14" stroke="var(--success)" />
                  <text x="30" y="63" fill="var(--success)" font-size="12" font-weight="bold">✅ 救出＆精製：純粋な絵のラベル ＝ 1,034語</text>
                  <text x="30" y="80" fill="var(--foreground)" font-size="12">ツボ@Lc(35語 救出) + 根@Lf(198) + 星座(328) + 他(473)</text>

                  <rect x="20" y="96" width="332" height="48" rx="6" fill="var(--error)" opacity="0.1" stroke="var(--error)" />
                  <text x="30" y="115" fill="var(--error)" font-size="12" font-weight="bold">✂️ 雑音を完全分離（ラベル外へ除外）</text>
                  <text x="30" y="133" fill="var(--foreground)" font-size="12">余白1文字縦列 68語 ／ f57v 文字輪 88語 ／ ios.an.on等 10語</text>

                  <rect x="20" y="152" width="332" height="72" rx="6" fill="var(--content)" stroke="var(--border)" />
                  <text x="30" y="172" fill="var(--primary)" font-size="12" font-weight="bold">🔧 追加修正 2件：</text>
                  <text x="30" y="191" fill="var(--foreground)" font-size="12">• Pb(528語)＝「頁下」→「図内の短段落」へ訂正</text>
                  <text x="30" y="210" fill="var(--foreground)" font-size="12">• かすれ文字復元モード追加（脱落2.3%・+24語救済）</text>

                  <!-- RIGHT: Stress tests -->
                  <rect x="378" y="8" width="354" height="229" rx="10" fill="var(--card)" stroke="var(--primary)" stroke-width="1.5" />
                  <text x="392" y="30" fill="var(--primary)" font-size="13" font-weight="bold">意地悪ストレス実験（行端除外＆80語均一）</text>

                  <text x="392" y="58" fill="var(--foreground)" font-size="12" font-weight="bold">書き手2(B) 薬草vs浴場【行中央だけ】</text>
                  <rect x="392" y="65" width="260" height="12" rx="3" fill="var(--primary)" /><text x="658" y="75" fill="var(--primary)" font-size="12" font-weight="bold">Z=+24.0 (100%)</text>

                  <text x="392" y="98" fill="var(--foreground)" font-size="12" font-weight="bold">書き手2(B) 薬草vs浴場【各頁80語均一】</text>
                  <rect x="392" y="105" width="185" height="12" rx="3" fill="var(--primary)" /><text x="583" y="115" fill="var(--primary)" font-size="12" font-weight="bold">Z=+17.1 (AUC 1.0)</text>

                  <text x="392" y="138" fill="var(--foreground)" font-size="12" font-weight="bold">書き手1(A) 薬草vs薬瓶【行中央 / 80語】</text>
                  <rect x="392" y="145" width="95" height="12" rx="3" fill="var(--chart-2)" /><text x="493" y="155" fill="var(--foreground)" font-size="12">Z=+5.2 / +8.8 (AUC .983)</text>

                  <line x1="392" y1="170" x2="718" y2="170" stroke="var(--border)" />
                  <text x="392" y="190" fill="var(--foreground)" font-size="12" font-weight="bold">単一頁層（書き手1・薬草95頁）のみで C8対決：</text>
                  <text x="392" y="210" fill="var(--success)" font-size="12" font-weight="bold">2語 58.9%（本物並み）vs 3文字並び 86.3%（壁残る）</text>
                </svg>
              </div>
            </section>

            <section class="space-y-3 pt-2 border-t border-[var(--border)]">
              <div class="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border)] pb-1.5">
                <h2 class="news-serif text-base sm:text-lg font-black">■ 図解２：書き手×行位置を固定した「ラベル vs 本文」決着チャート（切替式）</h2>
                <div class="flex flex-wrap gap-1.5">
                  <button type="button" data-sc="h2" class="v60r-sc-btn px-2.5 py-1 rounded text-xs font-bold bg-[var(--primary)] text-[var(--primary-foreground)] cursor-pointer">🛁 書き手2(浴場)</button>
                  <button type="button" data-sc="h1" class="v60r-sc-btn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">🏺 書き手1(薬瓶)</button>
                  <button type="button" data-sc="h4" class="v60r-sc-btn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">♈ 書き手4(星座)</button>
                </div>
              </div>
              <div id="v60r_ctrl_svg" class="rounded-xl border border-[var(--border)] bg-[var(--content)] p-3 overflow-x-auto"></div>
              <p class="text-xs sm:text-sm leading-relaxed">
                特に書き手2番（浴場章）が決定打となった。同じページの本文では行頭に <code class="font-mono">qo-</code> が <strong>25.9%</strong> 出現し <code class="font-mono">o-</code> はたった <strong>8.0%</strong> にすぎない。ところが同じ頁の女性絵（<code class="font-mono">@Ln</code>）や配管（<code class="font-mono">@Lt</code>）のラベルになった途端、<code class="font-mono">qo-</code> は 1.9〜3.2% へ急落し <code class="font-mono">o-</code> が <strong>54.0〜71.2%</strong> へ大逆転した。書き手1番・4番でも同様で、「ただの行頭・行末効果」説は完全に棄却され、安心して v6.1 → v6.2（決定打ゲート）へ進む条件が整った。
              </p>
            </section>"""

    photos = [
        ("f2r", "本物の手稿 f2r（査読で発見！）：葉ラベル ytoail 横に別文字 ios.an.on", "写真① f2r：", "左の別筆跡メモ <code class=\"font-mono\">ios.an.on</code> を機械的に分離して純度を向上。"),
        ("f1r", "書き手1番の実物 f1r：単一層（薬草95頁）内でも 3文字壁 86.3%", "写真② f1r：", "章の混ぜ合わせなしでも 1単語の綴りに規則（v6.1対象）が残ることを裏付け。"),
        ("zoom", "実物拡大：かすれ語救済と行頭・行末・ラベルの差異確認", "写真③ 文字拡大：", "かすれ文字復元後でも結果が揺るがないことを確認したうえで v6.1 へ。"),
    ]
    gemini = [
        "「v6.0 で『その他ラベルに 1文字ばかり出る』って気になって元データを1行ずつ見直したら、絵のラベルじゃなくてページの左端に縦1列に書かれた1文字リスト 68個だったの！ついでに薬瓶ページの『大きなツボのラベル @Lc (35語)』も発掘して救出したよ！」",
        "「しかも同じ書き手・同じページの本文と直接比べたら、行頭でも行末でもラベルの o- 集中（51〜71%）は全然説明がつかなかった！これで迷いなく次の v6.1 と v6.2 に進めるよ✨」"
    ]
    audit = [
        ("ログ確認：", "Carbon 査読ログ <code class=\"font-mono\">logs/run_v6_0_carbon_audit.log</code> と数値1対1一致。"),
        ("統計バランス：", "不均衡比較（20頁vs6頁等）にはバランス正解率を導入して水増し防止。"),
        ("次段階進行：", "Phase v6.1（スペース割れ＆1文字違いペア監査）へゴーサイン。")
    ]
    details = """        <div>出典：reports/voynich_tv_report_v6_0_review.html (Carbon 査読ログ・SEED=42)</div>
        <table class="w-full text-left border-collapse mt-2">
          <thead><tr class="border-b border-[var(--border)] text-[var(--foreground)]"><th class="py-1.5 pr-3">書き手・場所</th><th class="py-1.5 pr-3">語数</th><th class="py-1.5 pr-3">平均長</th><th class="py-1.5 pr-3">qo-%</th><th class="py-1.5 pr-3">o-%</th><th class="py-1.5">定番10語%</th></tr></thead>
          <tbody>
            <tr class="border-b border-[var(--border)]/40 text-[var(--primary)]"><td class="py-1 pr-3">H=1 薬瓶ツボ @Lc</td><td class="pr-3">35</td><td class="pr-3">7.00</td><td class="pr-3">0.0%</td><td class="pr-3">51.4%</td><td>0.0%</td></tr>
            <tr class="border-b border-[var(--border)]/40 text-[var(--primary)]"><td class="py-1 pr-3">H=1 薬瓶根葉 @Lf</td><td class="pr-3">198</td><td class="pr-3">5.87</td><td class="pr-3">0.0%</td><td class="pr-3">51.0%</td><td>0.0%</td></tr>
            <tr class="border-b border-[var(--border)]/40"><td class="py-1 pr-3">H=1 薬瓶本文 行頭 / 行末</td><td class="pr-3">180 / 180</td><td class="pr-3">5.57 / 5.69</td><td class="pr-3">11.7% / 6.1%</td><td class="pr-3">11.1% / 23.9%</td><td>9.4% / 3.3%</td></tr>
            <tr class="border-b border-[var(--border)]/40 text-[var(--primary)]"><td class="py-1 pr-3">H=2 浴場 女性@Ln / 管@Lt</td><td class="pr-3">63 / 52</td><td class="pr-3">5.17 / 5.90</td><td class="pr-3">3.2% / 1.9%</td><td class="pr-3">54.0% / 71.2%</td><td>1.6% / 1.9%</td></tr>
            <tr class="border-b border-[var(--border)]/40"><td class="py-1 pr-3">H=2 浴場本文 行頭 / 行末</td><td class="pr-3">636 / 636</td><td class="pr-3">5.68 / 5.05</td><td class="pr-3">25.9% / 15.9%</td><td class="pr-3">8.0% / 25.3%</td><td>9.7% / 9.0%</td></tr>
            <tr class="border-b border-[var(--border)]/40 text-[var(--primary)]"><td class="py-1 pr-3">H=4 星座 @Lz / 星 @Ls</td><td class="pr-3">328 / 90</td><td class="pr-3">5.89 / —</td><td class="pr-3">0.3% / 1.1%</td><td class="pr-3">69.8% / 61.1%</td><td>0.9% / 2.2%</td></tr>
            <tr><td class="py-1 pr-3">H=4 通常本文 P_body</td><td class="pr-3">351</td><td class="pr-3">5.16</td><td class="pr-3">7.7%</td><td class="pr-3">15.1%</td><td>6.0%</td></tr>
          </tbody>
        </table>"""

    body = wrap_broadsheet(header, left, sidebar_photos(photos), gemini, audit, "調査データ控え（v6.0r Carbon査読・行位置統制完全表）を開く", details)

    script = """    (function () {
      const SCR = {
        h2: { title: '書き手2番（浴場章）内での直接対比', rows: [
          ['🏷️ 女性絵 @Ln (63語)', 3.2, 54.0, true],
          ['🏷️ 配管絵 @Lt (52語)', 1.9, 71.2, true],
          ['📄 本文 行頭 (636語)', 25.9, 8.0, false],
          ['📄 本文 行末 (636語)', 15.9, 25.3, false]
        ]},
        h1: { title: '書き手1番（薬瓶章）内での直接対比', rows: [
          ['🏺 ツボ絵 @Lc (35語)', 0.0, 51.4, true],
          ['🌿 根・葉 @Lf (198語)', 0.0, 51.0, true],
          ['📄 本文 行頭 (180語)', 11.7, 11.1, false],
          ['📄 本文 行末 (180語)', 6.1, 23.9, false]
        ]},
        h4: { title: '書き手4番（星座・天文図）内での直接対比', rows: [
          ['♈ 星座絵 @Lz (328語)', 0.3, 69.8, true],
          ['⭐ 星図絵 @Ls (90語)', 1.1, 61.1, true],
          ['📄 通常本文 (351語)', 7.7, 15.1, false]
        ]}
      };
      function renderV60R(k) {
        const d = SCR[k];
        const rowH = 44;
        const h = 36 + d.rows.length * rowH + 10;
        const bars = d.rows.map((r, i) => {
          const y = 34 + i * rowH;
          const wO = Math.max(3, r[2] * 3.1);
          const wQo = Math.max(3, r[1] * 3.1);
          return `<text x="12" y="${y + 15}" fill="${r[3] ? 'var(--primary)' : 'var(--foreground)'}" font-size="12" font-weight="bold">${r[0]}</text>
                  <rect x="200" y="${y + 3}" width="${wO.toFixed(1)}" height="11" rx="2" fill="var(--primary)" />
                  <text x="${(206 + wO).toFixed(1)}" y="${y + 13}" fill="var(--primary)" font-size="12" font-weight="bold">o- ${r[2].toFixed(1)}%</text>
                  <rect x="200" y="${y + 19}" width="${wQo.toFixed(1)}" height="11" rx="2" fill="var(--error)" />
                  <text x="${(206 + wQo).toFixed(1)}" y="${y + 29}" fill="var(--error)" font-size="12" font-weight="bold">qo- ${r[1].toFixed(1)}%</text>`;
        }).join('');
        document.getElementById('v60r_ctrl_svg').innerHTML = `
          <svg viewBox="0 0 650 ${h}" class="w-full min-w-[540px] h-auto block" role="img" aria-label="書き手行位置統制チャート">
            <rect x="0" y="0" width="650" height="${h}" rx="8" fill="var(--card)" stroke="var(--border)" />
            <text x="12" y="20" fill="var(--muted-foreground)" font-size="12">${d.title}（■ 青: o- ／ ■ 赤: qo-）</text>
            ${bars}
          </svg>
        `;
      }
      document.querySelectorAll('.v60r-sc-btn').forEach((btn) => {
        btn.addEventListener('click', () => {
          document.querySelectorAll('.v60r-sc-btn').forEach((b) => {
            b.className = 'v60r-sc-btn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer';
          });
          btn.className = 'v60r-sc-btn px-2.5 py-1 rounded text-xs font-bold bg-[var(--primary)] text-[var(--primary-foreground)] cursor-pointer';
          renderV60R(btn.dataset.sc);
        });
      });
      renderV60R('h2');
    })();"""

    return {"id": "v6_0_review", "filename": "voynich_news_v6_0_review.html", "title": "ヴォイニッチ検証新聞 第7号｜v6.0r Carbon査読・ラベル精製特集", "prefix": "v60r_", "body": body, "script": script}


# ==============================================================================
# ISSUE 8: v6.1
# ==============================================================================
def build_v6_1() -> Dict[str, str]:
    header = masthead(
        8,
        "Phase v6.1 表記ゆれ＆文字交替監査",
        "１面トップ｜表記ゆれ大掃除の決着",
        "「or aiin」は書き手による隙間ゆれ、「s aiin」は行頭厳禁の別物ルール<br />統合は ii→i・ee→e のみ承認、a/o・k/t・qo- 統合は大事故と判定",
        "v6.2のラベル照合に向けて表記ゆれの基準を厳格検証した（寛容読込 words_lenient でも全値 0.1% 以内一致）。その結果、X aiin のスペース割れには自由ゆれ型（or aiin 32.5%、文脈予測51.0%）と厳格位置型（s aiin 行頭0.0% vs 結合40.4%）の2系統が存在し、また1回きり語の18.36%が同頁に1文字違いペアを持つうち、安全に統一してよいのは ii→i（C8-H差を +1.30→+1.57pp へ拡大）と ee→e だけと確定した。"
    )

    left = """            <section class="space-y-2.5">
              <div class="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border)] pb-1.5">
                <h2 class="news-serif text-base sm:text-lg font-black">■ 図解１：X aiin スペース割れの2系統分岐（クリックで詳細切替）</h2>
                <span class="text-xs text-[var(--muted-foreground)]">ラベル1,034語内の割れは 0件</span>
              </div>
              <div class="rounded-xl border border-[var(--border)] bg-[var(--content)] p-3 space-y-3">
                <div class="overflow-x-auto">
                  <svg viewBox="0 0 740 218" class="w-full min-w-[620px] h-auto block" role="img" aria-label="v6.1 X aiin スペース割れ2系統">
                    <rect x="8" y="8" width="356" height="202" rx="10" fill="var(--card)" stroke="var(--warning)" stroke-width="1.5" />
                    <text x="22" y="30" fill="var(--warning)" font-size="13" font-weight="bold">系統①：書き手のすき間ゆれ型 (or aiin / ar aiin)</text>
                    <text x="22" y="54" fill="var(--foreground)" font-size="12" font-weight="bold">or aiin (26) vs oraiin (54)：割れ率 32.5% (C8-H 11.9%)</text>
                    <text x="22" y="75" fill="var(--foreground)" font-size="12">• 絵割り込み &lt;-&gt; は全0件、狭いすき間(,) 23回</text>
                    <text x="22" y="95" fill="var(--foreground)" font-size="12">• 書き手1: 47% / 2: 40% vs 書き手3: 14% (p=.034)</text>
                    <text x="22" y="115" fill="var(--foreground)" font-size="12">• 書き手2 薬草 36.4% vs 浴場 12.0% (p=.0071)</text>
                    <text x="22" y="138" fill="var(--primary)" font-size="12" font-weight="bold">→ 文脈からの割/結予測: 51.0% (AUC 0.535 = コイン投げ)</text>
                    <text x="22" y="160" fill="var(--muted-foreground)" font-size="12">• ar aiin (10) vs araiin (16)：38.5% / 予測 50.0%</text>
                    <text x="22" y="188" fill="var(--success)" font-size="12" font-weight="bold">✓ ゆれによる表記違い仲間</text>

                    <rect x="378" y="8" width="354" height="202" rx="10" fill="var(--card)" stroke="var(--error)" stroke-width="1.5" />
                    <text x="392" y="30" fill="var(--error)" font-size="13" font-weight="bold">系統②：強い位置ルール型 (s aiin：統合NG!)</text>
                    <text x="392" y="54" fill="var(--foreground)" font-size="12" font-weight="bold">s aiin (25) vs saiin (141)：割れ率 15.1% (C8-H 14.3%)</text>
                    <text x="392" y="84" fill="var(--foreground)" font-size="12" font-weight="bold">行頭への出現率比較：</text>
                    <text x="392" y="106" fill="var(--foreground)" font-size="12">結合 saiin</text>
                    <rect x="490" y="94" width="142" height="13" rx="3" fill="var(--primary)" /><text x="638" y="105" fill="var(--primary)" font-size="12" font-weight="bold">40.4%</text>
                    <text x="392" y="130" fill="var(--error)" font-size="12">分離 s aiin</text>
                    <rect x="490" y="118" width="4" height="13" rx="2" fill="var(--error)" /><text x="502" y="129" fill="var(--error)" font-size="12" font-weight="bold">0.0% (25回中ゼロ!)</text>
                    <text x="392" y="160" fill="var(--error)" font-size="12" font-weight="bold">→ 文脈だけで予測 73.3% (AUC 0.7475)</text>
                    <text x="392" y="188" fill="var(--muted-foreground)" font-size="12">✕ 気まぐれ割れではないため統合禁止</text>
                  </svg>
                </div>
                <div class="flex flex-wrap gap-1.5">
                  <button type="button" data-px="or" class="v61-sp-btn px-2.5 py-1 rounded text-xs font-bold bg-[var(--primary)] text-[var(--primary-foreground)] cursor-pointer">or aiin</button>
                  <button type="button" data-px="ar" class="v61-sp-btn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">ar aiin</button>
                  <button type="button" data-px="s" class="v61-sp-btn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">s aiin (注目!)</button>
                  <button type="button" data-px="r" class="v61-sp-btn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">r aiin</button>
                </div>
                <div id="v61_sp_card" class="rounded-lg border border-[var(--border)] bg-[var(--card)] p-2.5 text-xs"></div>
              </div>
            </section>

            <section class="space-y-3 pt-2 border-t border-[var(--border)]">
              <div class="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border)] pb-1.5">
                <h2 class="news-serif text-base sm:text-lg font-black">■ 図解２：同頁の「1文字ちがいペア」倍率ランキング ＆ 統合ルール監査</h2>
                <span class="text-xs text-[var(--muted-foreground)]">無関係文脈一致 0.192 基準</span>
              </div>
              <div class="rounded-xl border border-[var(--border)] bg-[var(--content)] p-3 space-y-3">
                <div class="overflow-x-auto">
                  <svg viewBox="0 0 740 245" class="w-full min-w-[620px] h-auto block" role="img" aria-label="1文字違いペア倍率と正規化監査">
                    <!-- LEFT: Lev=1 ratio vs C8-H -->
                    <rect x="8" y="8" width="382" height="229" rx="10" fill="var(--card)" stroke="var(--border)" />
                    <text x="20" y="29" fill="var(--foreground)" font-size="13" font-weight="bold">同頁 1文字違いペア：本物 ÷ C8-H 倍率 (1.0=偶然)</text>
                    <!-- bars x=165, scale = ratio * 46 -->
                    <text x="20" y="54" fill="var(--success)" font-size="12" font-weight="bold">i ↔ ii (aiil/ail)</text><rect x="165" y="42" width="160" height="12" rx="3" fill="var(--success)" /><text x="331" y="53" fill="var(--success)" font-size="12" font-weight="bold">3.48x</text>
                    <text x="20" y="76" fill="var(--success)" font-size="12" font-weight="bold">s ↔ y (語末)</text><rect x="165" y="64" width="150" height="12" rx="3" fill="var(--success)" /><text x="321" y="75" fill="var(--success)" font-size="12" font-weight="bold">3.25x</text>
                    <text x="20" y="98" fill="var(--primary)" font-size="12">-s 有無</text><rect x="165" y="86" width="127" height="12" rx="3" fill="var(--primary)" /><text x="298" y="97" fill="var(--primary)" font-size="12">2.76x</text>
                    <text x="20" y="120" fill="var(--primary)" font-size="12">頭 o- 有無</text><rect x="165" y="108" width="99" height="12" rx="3" fill="var(--primary)" /><text x="270" y="119" fill="var(--primary)" font-size="12">2.15x</text>
                    <text x="20" y="142" fill="var(--warning)" font-size="12">ch ↔ sh</text><rect x="165" y="130" width="94" height="12" rx="3" fill="var(--warning)" /><text x="265" y="141" fill="var(--warning)" font-size="12">2.05x</text>
                    <text x="20" y="164" fill="var(--primary)" font-size="12">お尻 -y / a↔o</text><rect x="165" y="152" width="91" height="12" rx="3" fill="var(--primary)" /><text x="262" y="163" fill="var(--primary)" font-size="12">1.98 / 1.95x</text>
                    <text x="20" y="186" fill="var(--warning)" font-size="12">e ↔ ee (alkedy)</text><rect x="165" y="174" width="77" height="12" rx="3" fill="var(--warning)" /><text x="248" y="185" fill="var(--warning)" font-size="12">1.67x</text>
                    <text x="20" y="212" fill="var(--muted-foreground)" font-size="12">偶然レベル：k↔t (1.37x) / e↔o (1.14x) / 頭q-抜 (1.11x)</text>

                    <!-- RIGHT: Normalization Tracks -->
                    <rect x="404" y="8" width="328" height="229" rx="10" fill="var(--card)" stroke="var(--primary)" stroke-width="1.5" />
                    <text x="418" y="29" fill="var(--primary)" font-size="13" font-weight="bold">v6.2 統一トラック＆大事故判定</text>
                    <text x="418" y="54" fill="var(--foreground)" font-size="12" font-weight="bold">① Raw (無変換)：ラベル一致 53.38% (+1.30pp)</text>
                    <text x="418" y="76" fill="var(--success)" font-size="12" font-weight="bold">② ii→i [最高純度]：一致 54.45% (+1.57pp 👑)</text>
                    <text x="418" y="94" fill="var(--muted-foreground)" font-size="12">daiin/dain 文脈一致 0.927・圧縮3.2%・事故ゼロ</text>
                    <text x="418" y="116" fill="var(--primary)" font-size="12" font-weight="bold">③ ii→i+ee→e [標準]：一致 55.71% (+1.22pp)</text>
                    <text x="418" y="134" fill="var(--muted-foreground)" font-size="12">qokeedy/qokedy 文脈一致 0.814・圧縮10.0%</text>
                    <line x1="418" y1="146" x2="718" y2="146" stroke="var(--border)" />
                    <text x="418" y="166" fill="var(--error)" font-size="12" font-weight="bold">🚫 k→t：ニセC8-H一致激増で差 -0.02pp に消滅</text>
                    <text x="418" y="186" fill="var(--error)" font-size="12" font-weight="bold">🚫 a→o (chol/chal)：文脈 0.231・章差 0.321</text>
                    <text x="418" y="206" fill="var(--error)" font-size="12" font-weight="bold">🚫 -y削除 (chedy/ched)：文脈 0.210・位置悪化</text>
                    <text x="418" y="226" fill="var(--error)" font-size="12" font-weight="bold">🚫 qo-→o-：ラベル特徴 (qo 0% vs o 70%) を破壊</text>
                  </svg>
                </div>
              </div>
              <p class="text-xs sm:text-sm leading-relaxed">
                1回きり語 5,638語のうち <strong>18.36%（1,035語・1,443ペア）</strong> が同じページ内に1文字違いの相手を持ち、C8-H（11.96%・913ペア）より 1.58倍、同書き手の別ページ（11.38%）より 1.67倍密集していた。ただし「似ている＝同じ単語」とは限らない。<code class="font-mono">daiin/dain</code>（文脈 0.927）や <code class="font-mono">qokeedy/qokedy</code>（0.814）とは対照的に、<code class="font-mono">chol/chal</code> や <code class="font-mono">chedy/ched</code> は文脈一致が無関係水準（0.192）並みに低下するため統合禁止とし、ついに第9号（v6.2 決定打ゲート）への純粋な3トラックを完成させた。
              </p>
            </section>"""

    photos = [
        ("zoom", "本物の手稿・文字アップ：文字間の隙間や i・e 連続の揺れを確認", "写真① 文字拡大：", "はっきりした空白(.)と狭い隙間(,)の分布や <code class=\"font-mono\">ii/i</code>・<code class=\"font-mono\">ee/e</code> を精査。"),
        ("f2r", "本物の手稿 f2r：a/o（chol vs chal）などジャンル別単語の境界", "写真② f2r：", "絵割り込みでの <code class=\"font-mono\">X aiin</code> 割れは0件、絵ラベル内の割れも0件だった。"),
        ("f1r", "本物の手稿 f1r：次号 v6.2 決定打ゲート（Test A/B/C）への出発点", "写真③ f1r：", "v6.1 の正規化ルールにより、純度最高の状態で v6.2 の照合へ挑んだ。"),
    ]
    gemini = [
        "「v6.2 で『絵のラベルと本文に同じ単語が出るか？』を本番テストする前に、見かけだけ違う単語を混ぜていいのか、それとも混ぜたら大事故になるかを1ペアずつ白黒つけたよ！」",
        "「実際、k と t を混ぜたらニセモデルのウソ一致が爆増して本物との差が -0.02pt に消えちゃったの。逆に ii→i だけ直したときが一番きれいに差が +1.57pt へ広がったんだよ。過剰に混ぜないのが大正解だったね！」"
    ]
    audit = [
        ("スクリプト：", "<code class=\"font-mono\">analyze_v6_1_orthographic_variants.py</code> (135.2s, C8-H OOF 5回)。"),
        ("頑健性確認：", "読めない文字救済版 <code class=\"font-mono\">words_lenient</code> でも全数値 0.1% 以内で一致。"),
        ("決定打(第9号)：", "Raw / Tier 1A(ii→i) / Tier 1B(ii→i+ee→e) の3トラックで v6.2 を実行。")
    ]
    details = """        <div>Script: analyze_v6_1_orthographic_variants.py | Log: logs/run_v6_1_orthographic_variants.log (135.2s, SEED=42)</div>
        <table class="w-full text-left border-collapse mt-2">
          <thead><tr class="border-b border-[var(--border)] text-[var(--foreground)]"><th class="py-1.5 pr-3">正規化ルール</th><th class="py-1.5 pr-3">本文型数(圧縮)</th><th class="py-1.5 pr-3">文脈類似</th><th class="py-1.5 pr-3">ジャンル差</th><th class="py-1.5 pr-3">位置差</th><th class="py-1.5 pr-3">Lbl→本文</th><th class="py-1.5">対C8-H差</th></tr></thead>
          <tbody>
            <tr class="border-b border-[var(--border)]/40"><td class="py-1 pr-3">無変換 Raw</td><td class="pr-3">7,886 (0.0%)</td><td class="pr-3">—</td><td class="pr-3">—</td><td class="pr-3">—</td><td class="pr-3">53.38%</td><td>+1.30pp</td></tr>
            <tr class="border-b border-[var(--border)]/40 text-[var(--success)]"><td class="py-1 pr-3">ii→i [Tier 1A ★]</td><td class="pr-3">7,635 (3.2%)</td><td class="pr-3">0.410</td><td class="pr-3">0.097</td><td class="pr-3">0.036</td><td class="pr-3">54.45%</td><td>+1.57pp</td></tr>
            <tr class="border-b border-[var(--border)]/40 text-[var(--primary)]"><td class="py-1 pr-3">ii→i + ee→e [1B]</td><td class="pr-3">7,097 (10.0%)</td><td class="pr-3">0.337</td><td class="pr-3">0.099</td><td class="pr-3">0.041</td><td class="pr-3">55.71%</td><td>+1.22pp</td></tr>
            <tr class="border-b border-[var(--border)]/40"><td class="py-1 pr-3">sh→ch [Tier 2参考]</td><td class="pr-3">7,260 (7.9%)</td><td class="pr-3">0.343</td><td class="pr-3">0.090</td><td class="pr-3">0.040</td><td class="pr-3">54.16%</td><td>+0.83pp</td></tr>
            <tr class="border-b border-[var(--border)]/40 text-[var(--error)]"><td class="py-1 pr-3">k→t [NG]</td><td class="pr-3">7,209 (8.6%)</td><td class="pr-3">0.339</td><td class="pr-3">0.080</td><td class="pr-3">0.042</td><td class="pr-3">55.42%</td><td>-0.02pp</td></tr>
            <tr class="border-b border-[var(--border)]/40 text-[var(--error)]"><td class="py-1 pr-3">a→o [NG]</td><td class="pr-3">7,210 (8.6%)</td><td class="pr-3">0.374</td><td class="pr-3">0.190</td><td class="pr-3">0.060</td><td class="pr-3">59.57%</td><td>+1.91pp (章混)</td></tr>
            <tr><td class="py-1 pr-3">-y→"" [NG]</td><td class="pr-3">7,415 (6.0%)</td><td class="pr-3">0.328</td><td class="pr-3">0.101</td><td class="pr-3">0.096</td><td class="pr-3">58.03%</td><td>+1.24pp (位置壊)</td></tr>
          </tbody>
        </table>"""

    body = wrap_broadsheet(header, left, sidebar_photos(photos), gemini, audit, "調査データ控え（v6.1 再現ログ・1対1一致表）を開く", details)

    script = """    (function () {
      const SPLIT = {
        or: { ttl: 'or aiin (26回) vs oraiin (54回)｜書き手ゆれ型', pct: '32.5% (C8-H 11.9%)', raw: '空白(.) 27 / すき間(,) 23 / 絵 0', init: '11.5% vs 7.4%', auc: '51.0% (AUC 0.5349)', desc: '前後の文脈から割/結を予測しても51.0%で完全なコイン投げ。書き手1(47%)・2(40%) vs 書き手3(14%) でゆれ方に差。' },
        ar: { ttl: 'ar aiin (10回) vs araiin (16回)｜書き手ゆれ型', pct: '38.5% (C8-H 21.0%)', raw: '空白(.) 14 / すき間(,) 10 / 絵 0', init: '0.0% vs 0.0%', auc: '50.0% (AUC 0.4750)', desc: '文脈予測は50.0%（偶然通り）。狭いすき間も10回あり or aiin と同じ仲間の表記ゆれ。' },
        s:  { ttl: 's aiin (25回) vs saiin (141回)｜強い位置制約（統合NG）', pct: '15.1% (C8-H 14.3%)', raw: '空白(.) 27 / すき間(,) 27 / 絵 0', init: '割れ 0.0% vs 結合 40.4%', auc: '73.3% (AUC 0.7475)', desc: '結合型 saiin の 40.4% が行頭に来るのに対し、割れ型 s aiin は行頭 0.0%（25回中ゼロ）！文脈と位置で73.3%当てられる別ルール。' },
        r:  { ttl: 'r aiin (9回) vs raiin (60回)｜参考データ', pct: '13.0% (C8-H 12.3%)', raw: '空白(.) 11 / すき間(,) 11 / 絵 0', init: '0.0% vs 0.0%', auc: '— (件数少)', desc: '割れ率 13.0% は C8-H と同水準で、空白と狭いすき間が半々。' }
      };
      function renderV61Split(k) {
        const d = SPLIT[k];
        document.getElementById('v61_sp_card').innerHTML = `
          <div class="font-extrabold text-[var(--primary)]">${d.ttl}</div>
          <div class="grid grid-cols-2 sm:grid-cols-4 gap-2 my-1.5 font-mono">
            <div><span class="text-[var(--muted-foreground)] font-sans">割れ率:</span> <strong>${d.pct}</strong></div>
            <div><span class="text-[var(--muted-foreground)] font-sans">生記法:</span> <strong>${d.raw}</strong></div>
            <div><span class="text-[var(--muted-foreground)] font-sans">行頭率:</span> <strong>${d.init}</strong></div>
            <div><span class="text-[var(--muted-foreground)] font-sans">予測AUC:</span> <strong>${d.auc}</strong></div>
          </div>
          <div class="text-[var(--muted-foreground)] leading-relaxed">${d.desc}</div>
        `;
      }
      document.querySelectorAll('.v61-sp-btn').forEach((btn) => {
        btn.addEventListener('click', () => {
          document.querySelectorAll('.v61-sp-btn').forEach((b) => {
            b.className = 'v61-sp-btn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer';
          });
          btn.className = 'v61-sp-btn px-2.5 py-1 rounded text-xs font-bold bg-[var(--primary)] text-[var(--primary-foreground)] cursor-pointer';
          renderV61Split(btn.dataset.px);
        });
      });
      renderV61Split('or');
    })();"""

    return {"id": "v6_1", "filename": "voynich_news_v6_1.html", "title": "ヴォイニッチ検証新聞 第8号｜Phase v6.1 表記ゆれ＆文字交替監査特集", "prefix": "v61_", "body": body, "script": script}


def build_v6_3() -> Dict[str, str]:
    header = masthead(
        11, "Phase v6.3・ルートB完結編",
        "一面トップ｜意味ゼロ手続きモデル C9-Unified 全手稿 35,830語 検証完結",
        "意味辞書も翻訳もゼロで全手稿を再現：絵ラベル 50.0%・円環 43.1%・全手稿 67.5% まで見破り率が崩壊",
        "書き手・言語・章の切替に「絵の直後ルール」と「ii/ee・X aiin 細部綴り」を組み込んだ C9-Unified（テスト頁完全隔離・5分割検証）が、本文 31,893語から絵ラベル 1,034語・円環放射 2,375語まで一括生成。v6.2 決定打テストも本物と瓜二つに再現し、非意味的生成ルートBを完結させた。",
        is_h1=True,
    )
    left = """            <!-- ARTICLE 1: DISCRIMINATOR COLLAPSE -->
            <section class="space-y-3 pb-4 border-b border-[var(--border)]">
              <div class="flex items-center gap-2">
                <span class="px-2 py-0.5 text-xs font-bold rounded bg-[var(--primary)] text-[var(--primary-foreground)]">記事 1</span>
                <h2 class="news-serif text-lg sm:text-xl font-black">5分割リークゼロ判別機が大崩壊：93.4% → 全手稿 67.5%・絵ラベル 50.0%</h2>
              </div>
              <p class="text-xs sm:text-sm leading-relaxed">
                これまでの <code class="font-mono">C8-HL</code>（書き手×言語）は、毎回3つの部品を自由に組み直すせいで本物にほぼ出ない合成語を量産し、逆に <code class="font-mono">or</code>・<code class="font-mono">dy</code>・<code class="font-mono">ol</code>・<code class="font-mono">s</code> のような短い定番語が減って <strong>93.4%</strong> で見破られていた。そこで未知テスト頁の単語には一切触れず、訓練頁だけから作る「定番語リスト＋ページ内パーツ選好＋3文字並び新規語」の2層モデル <code class="font-mono">C9</code> に進化させた結果、見破り率が劇的に崩れ落ちた。
              </p>

              <!-- SVG 1: Discriminator Collapse Chart -->
              <div class="rounded-xl border border-[var(--border)] bg-[var(--content)] p-3 space-y-2">
                <div class="text-xs font-extrabold text-[var(--foreground)]">図解① リークゼロ5分割テスト「本物 vs ニセ」見破り率の推移（50%＝見分け不能）</div>
                <div class="w-full overflow-x-auto">
                  <svg viewBox="0 0 740 245" class="w-full min-w-[560px] h-auto" role="img" aria-label="C8からC9-Unifiedへの5分割判別率の低下グラフ">
                    <rect x="0" y="0" width="740" height="245" rx="10" fill="var(--card)" />
                    <!-- 50% coin-flip reference line: x = 180 + (val/100)*480 -> 50% = 420 -->
                    <line x1="420" y1="22" x2="420" y2="218" stroke="var(--success)" stroke-width="2" stroke-dasharray="5 4" />
                    <text x="424" y="20" fill="var(--success)" font-size="12" font-weight="bold">50%（本物と見分け不能）</text>

                    <!-- Row 1: C8-HL 93.4% -->
                    <text x="14" y="48" fill="var(--foreground)" font-size="12" font-weight="bold">C8-HL (従来型)</text>
                    <rect x="180" y="34" width="448" height="20" rx="4" fill="var(--error)" opacity="0.82" />
                    <text x="636" y="49" fill="var(--error)" font-size="12" font-weight="bold">93.4%</text>

                    <!-- Row 2: C9a-HL 73.8% -->
                    <text x="14" y="78" fill="var(--foreground)" font-size="12" font-weight="bold">C9a-HL (+細部綴り)</text>
                    <rect x="180" y="64" width="354" height="20" rx="4" fill="var(--warning)" opacity="0.85" />
                    <text x="542" y="79" fill="var(--foreground)" font-size="12" font-weight="bold">73.8% (-19.6pt)</text>

                    <!-- Row 3: C9b-HL 73.0% -->
                    <text x="14" y="108" fill="var(--foreground)" font-size="12" font-weight="bold">C9b-HL (+絵の直後)</text>
                    <rect x="180" y="94" width="350" height="20" rx="4" fill="var(--warning)" opacity="0.75" />
                    <text x="538" y="109" fill="var(--foreground)" font-size="12" font-weight="bold">73.0% (距離最良)</text>

                    <!-- Row 4: C9d-HLQ 69.9% -->
                    <text x="14" y="138" fill="var(--foreground)" font-size="12" font-weight="bold">C9d-HLQ (+折丁$Q)</text>
                    <rect x="180" y="124" width="335" height="20" rx="4" fill="var(--primary)" opacity="0.82" />
                    <text x="523" y="139" fill="var(--primary)" font-size="12" font-weight="bold">69.9% (本文70%切)</text>

                    <!-- Row 5: C9-Unified All_MS 67.5% -->
                    <text x="14" y="168" fill="var(--primary)" font-size="12" font-weight="bold">C9-U 全手稿 35,830語</text>
                    <rect x="180" y="154" width="324" height="20" rx="4" fill="var(--primary)" />
                    <text x="512" y="169" fill="var(--primary)" font-size="12" font-weight="bold">67.5% (単語59.5%)</text>

                    <!-- Row 6: Labels 50.0% -->
                    <text x="14" y="198" fill="var(--success)" font-size="12" font-weight="bold">C9-U 絵ラベル 1,034語</text>
                    <rect x="180" y="184" width="240" height="20" rx="4" fill="var(--success)" />
                    <text x="428" y="199" fill="var(--success)" font-size="12" font-weight="bold">50.0%（見分け不能）</text>

                    <!-- Row 7: Cc_R 43.1% -->
                    <text x="14" y="228" fill="var(--success)" font-size="12" font-weight="bold">C9-U 円環・放射 2,375</text>
                    <rect x="180" y="214" width="207" height="20" rx="4" fill="var(--success)" opacity="0.85" />
                    <text x="395" y="229" fill="var(--success)" font-size="12" font-weight="bold">43.1%（見分け不能）</text>
                  </svg>
                </div>
              </div>

              <!-- Interactive Domain / Model Switcher -->
              <div class="rounded-xl border border-[var(--border)] bg-[var(--content)] p-3 space-y-2">
                <div class="flex flex-wrap items-center justify-between gap-2">
                  <span class="text-xs font-extrabold text-[var(--foreground)]">領域＆モデル別の実測カード（クリック切替）</span>
                  <div class="flex flex-wrap gap-1.5">
                    <button type="button" data-k="allms" class="v63-tab-btn px-2.5 py-1 rounded text-xs font-bold bg-[var(--primary)] text-[var(--primary-foreground)] cursor-pointer">全手稿 35,830語</button>
                    <button type="button" data-k="labels" class="v63-tab-btn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">絵ラベル 1,034語</button>
                    <button type="button" data-k="ccr" class="v63-tab-btn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">円環・放射 2,375語</button>
                    <button type="button" data-k="pbody" class="v63-tab-btn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">本文 C9b/C9d比較</button>
                  </div>
                </div>
                <div id="v63_card" class="rounded-lg border border-[var(--border)] bg-[var(--card)] p-2.5 text-xs space-y-1"></div>
              </div>
            </section>

            <!-- ARTICLE 2: VISUAL-INITIATION CONTINUUM ACROSS FULL MS -->
            <section class="space-y-3 pb-4 border-b border-[var(--border)]">
              <div class="flex items-center gap-2">
                <span class="px-2 py-0.5 text-xs font-bold rounded bg-[var(--primary)] text-[var(--primary-foreground)]">記事 2</span>
                <h2 class="news-serif text-lg sm:text-xl font-black">全手稿の「絵の横ルール」連続体を本物そっくりに再現</h2>
              </div>
              <p class="text-xs sm:text-sm leading-relaxed">
                本文の行中（<code class="font-mono">qo- 15.9% / o- 21.3%</code>）から、絵の直後 <code class="font-mono">&lt;-&gt;</code>（<code class="font-mono">qo- 3.1% / o- 24.5%</code>）、円環（<code class="font-mono">qo- 2.1% / o- 44.1%</code>）、絵ラベル全体（<code class="font-mono">qo- 1.0% / o- 58.6%</code>）、そして薬ツボ <code class="font-mono">@Lc</code>（<code class="font-mono">qo- 0.0%・平均7.00文字・本文未登場 91.4%</code>）まで、<strong>「絵のすぐ横から書き直すほど <code class="font-mono">qo-</code> が消えて <code class="font-mono">o-</code> 専用形に切り替わる」</strong> 全段階を、意味ゼロの <code class="font-mono">C9-Unified</code> が未知テスト頁でそのまま再現した。
              </p>

              <!-- SVG 2: Visual-Initiation Continuum Real vs C9-U -->
              <div class="rounded-xl border border-[var(--border)] bg-[var(--content)] p-3 space-y-2">
                <div class="text-xs font-extrabold text-[var(--foreground)]">図解② 視覚配置ごとの <code class="font-mono">o-</code> 始まり率・<code class="font-mono">qo-</code> 率（濃色＝本物 ／ 淡色＝C9-Unified）</div>
                <div class="w-full overflow-x-auto">
                  <svg viewBox="0 0 740 230" class="w-full min-w-[560px] h-auto" role="img" aria-label="本物とC9-Unifiedの視覚開始連続体の比較図">
                    <rect x="0" y="0" width="740" height="230" rx="10" fill="var(--card)" />
                    <text x="16" y="22" fill="var(--foreground)" font-size="12" font-weight="bold">配置カテゴリ（左→右で絵に密着）</text>
                    <text x="270" y="22" fill="var(--primary)" font-size="12" font-weight="bold">o- 始まり率（上段:本物 / 下段:C9-U）</text>
                    <text x="580" y="22" fill="var(--error)" font-size="12" font-weight="bold">qo-率 (実/C9)</text>

                    <!-- 1. P_body -->
                    <text x="16" y="54" fill="var(--foreground)" font-size="12" font-weight="bold">① 本文全体 (31,893語)</text>
                    <rect x="270" y="38" width="85" height="11" rx="2" fill="var(--primary)" />
                    <text x="360" y="48" fill="var(--foreground)" font-size="12">21.3%</text>
                    <rect x="270" y="51" width="82" height="11" rx="2" fill="var(--primary)" opacity="0.45" />
                    <text x="357" y="61" fill="var(--muted-foreground)" font-size="12">20.5%</text>
                    <text x="580" y="54" fill="var(--foreground)" font-size="12" font-family="monospace">15.9% / 18.0%</text>

                    <!-- 2. after-<-> -->
                    <text x="16" y="94" fill="var(--foreground)" font-size="12" font-weight="bold">② 絵の直後 &lt;-&gt; (744語)</text>
                    <rect x="270" y="78" width="98" height="11" rx="2" fill="var(--primary)" />
                    <text x="373" y="88" fill="var(--foreground)" font-size="12">24.5%</text>
                    <rect x="270" y="91" width="98" height="11" rx="2" fill="var(--primary)" opacity="0.45" />
                    <text x="373" y="101" fill="var(--muted-foreground)" font-size="12">24.5% (一致!)</text>
                    <text x="580" y="94" fill="var(--success)" font-size="12" font-family="monospace" font-weight="bold"> 3.1% /  3.5%</text>

                    <!-- 3. Cc_circular -->
                    <text x="16" y="134" fill="var(--foreground)" font-size="12" font-weight="bold">③ 円環本文 (2,047語)</text>
                    <rect x="270" y="118" width="176" height="11" rx="2" fill="var(--primary)" />
                    <text x="451" y="128" fill="var(--foreground)" font-size="12">44.1%</text>
                    <rect x="270" y="131" width="184" height="11" rx="2" fill="var(--primary)" opacity="0.45" />
                    <text x="459" y="141" fill="var(--muted-foreground)" font-size="12">46.1%</text>
                    <text x="580" y="134" fill="var(--success)" font-size="12" font-family="monospace" font-weight="bold"> 2.1% /  1.9%</text>

                    <!-- 4. Clean Labels ALL -->
                    <text x="16" y="174" fill="var(--foreground)" font-size="12" font-weight="bold">④ 絵ラベル全体 (1,034語)</text>
                    <rect x="270" y="158" width="234" height="11" rx="2" fill="var(--primary)" />
                    <text x="509" y="168" fill="var(--foreground)" font-size="12">58.6%</text>
                    <rect x="270" y="171" width="221" height="11" rx="2" fill="var(--primary)" opacity="0.45" />
                    <text x="496" y="181" fill="var(--muted-foreground)" font-size="12">55.3%</text>
                    <text x="580" y="174" fill="var(--success)" font-size="12" font-family="monospace" font-weight="bold"> 1.0% /  0.8%</text>

                    <!-- 5. @Lz Zodiac -->
                    <text x="16" y="212" fill="var(--foreground)" font-size="12" font-weight="bold">⑤ 星座ラベル @Lz (328語)</text>
                    <rect x="270" y="196" width="280" height="11" rx="2" fill="var(--primary)" />
                    <text x="554" y="206" fill="var(--foreground)" font-size="12">70.1%</text>
                    <rect x="270" y="209" width="292" height="11" rx="2" fill="var(--primary)" opacity="0.45" />
                    <text x="566" y="219" fill="var(--muted-foreground)" font-size="12">72.9%</text>
                    <text x="580" y="212" fill="var(--success)" font-size="12" font-family="monospace" font-weight="bold"> 0.3% /  0.3%</text>
                  </svg>
                </div>
              </div>
              <p class="text-xs sm:text-sm leading-relaxed">
                さらに v6.1 で見つかった細部綴りルールも自動再現された。本物では <code class="font-mono">s aiin</code> は行頭 <strong>0.00%</strong>・結合型 <code class="font-mono">saiin</code> は行頭 <strong>40.43%</strong> だが、<code class="font-mono">C9b-HL</code> でも <strong>0.00% vs 42.24%</strong>、同じページ内の1文字違いペア率（本物 <strong>18.36%</strong>）も <code class="font-mono">C8-HL</code> の 12.20% から <strong>15.64%〜16.72%</strong> へ大きく接近。異なり語数も本物 <strong>7,886語</strong> に対し <strong>7,939〜8,188語</strong> と完全統制した。
              </p>
            </section>

            <!-- ARTICLE 3: ZERO MEANING PROOF & HONEST RESIDUALS -->
            <section class="space-y-3">
              <div class="flex items-center gap-2">
                <span class="px-2 py-0.5 text-xs font-bold rounded bg-[var(--success)] text-[var(--primary-foreground)]">記事 3</span>
                <h2 class="news-serif text-lg sm:text-xl font-black">最終トドメ：v6.2 決定打テストも「意味ゼロ」で完全再現</h2>
              </div>

              <!-- SVG 3: v6.2 Gate Replay -->
              <div class="rounded-xl border border-[var(--border)] bg-[var(--content)] p-3 space-y-2">
                <div class="text-xs font-extrabold text-[var(--foreground)]">図解③ v6.2 決定打ゲートを「本物」と「意味ゼロ C9-Unified」の両方で実行した結果</div>
                <div class="w-full overflow-x-auto">
                  <svg viewBox="0 0 740 165" class="w-full min-w-[560px] h-auto" role="img" aria-label="v6.2 Test AとTest Bの本物対C9-Unified再実行結果">
                    <rect x="0" y="0" width="740" height="165" rx="10" fill="var(--card)" />
                    <!-- Left Box: Test A -->
                    <rect x="14" y="14" width="348" height="137" rx="8" fill="var(--content)" stroke="var(--primary)" stroke-width="1.5" />
                    <text x="28" y="36" fill="var(--primary)" font-size="13" font-weight="bold">Test A：絵ラベル専用形の強さ (AUC)</text>
                    <text x="28" y="64" fill="var(--foreground)" font-size="12" font-weight="bold">本物 (REAL)　　 ：平均 AUC = 0.8050</text>
                    <text x="28" y="84" fill="var(--muted-foreground)" font-size="12">薬瓶 0.7783 ／ 浴場 0.8854 ／ 図版 0.7513</text>
                    <text x="28" y="112" fill="var(--success)" font-size="12" font-weight="bold">意味ゼロ (C9-U) ：平均 AUC = 0.8500</text>
                    <text x="28" y="132" fill="var(--muted-foreground)" font-size="12">薬瓶 0.8658 ／ 浴場 0.8934 ／ 図版 0.7908</text>

                    <!-- Right Box: Test B -->
                    <rect x="378" y="14" width="348" height="137" rx="8" fill="var(--content)" stroke="var(--success)" stroke-width="1.5" />
                    <text x="392" y="36" fill="var(--success)" font-size="13" font-weight="bold">Test B：同ページの絵ラベル↔本文一致 (48頁)</text>
                    <text x="392" y="64" fill="var(--foreground)" font-size="12" font-weight="bold">本物 (REAL)　　 ：8.03% vs 偶然 7.07%</text>
                    <text x="392" y="84" fill="var(--muted-foreground)" font-size="12">差 Z = +1.51（偶然どおり・p = 0.0825）</text>
                    <text x="392" y="112" fill="var(--success)" font-size="12" font-weight="bold">意味ゼロ (C9-U) ：7.97% vs 偶然 6.96%</text>
                    <text x="392" y="132" fill="var(--muted-foreground)" font-size="12">差 Z = +1.56（偶然どおり・p = 0.0685）</text>
                  </svg>
                </div>
              </div>

              <p class="text-xs sm:text-sm leading-relaxed">
                <strong>ここが決定打：</strong>意味を一切持たない <code class="font-mono">C9-Unified</code> でも、「絵ラベルは本文と明確に違う形（Test A: 0.8500）」かつ「同じページの本文との一致率は偶然どおり（Test B: 7.97% vs 6.96%, Z=+1.56）」という、<strong>本物（0.8050 ／ 8.03% vs 7.07%, Z=+1.51）と瓜二つの現象がそのまま自動発生</strong>した。
              </p>
              <p class="text-xs sm:text-sm leading-relaxed text-[var(--muted-foreground)]">
                <strong>正直に残る課題：</strong>絵ラベル（50.0%）と円環・放射（43.1%）は見分け不能になった一方、本文全体にはまだ約 20pt の差（70.8% vs 50%）が残る。本物のページ内では3語先・10語先で似た単語がもう少し強く固まること（<code class="font-mono">WF_d3: +0.0080 vs +0.0023</code>）と、1回きり語の比率（71.49% vs 66.49%）が今後の精密化ポイントとして明確に特定された。
              </p>
            </section>"""

    photos = [
        ("f1r", "本物の手稿 f1r：段落先頭の飾り文字から本文・細部綴りまで C9 が意味ゼロで再現", "写真① f1r：", "本文 31,893語の見破り率が <code class=\"font-mono\">93.4% → 69.9%</code> へ大崩壊。"),
        ("f2r", "本物の手稿 f2r：絵のすぐ横（after-<->）で qo- が 15.9%→3.1% に急減する現場", "写真② f2r：", "絵の横から書き直すルールを <code class=\"font-mono\">C9</code> に組み込むと本物 <code class=\"font-mono\">3.1% / 24.5%</code> にピタリ一致。"),
        ("zoom", "本物の手稿・文字アップ：ii/ee の揺れや or aiin / saiin の細部ルールまで再現", "写真③ 文字拡大：", "意味を持たない手続きだけで、絵ラベルは <strong>50.0%（完全見分け不能）</strong> に到達。"),
    ]
    gemini = [
        "「アンタ、ついに完結編だよ！！『意味辞書も翻訳もゼロの手続きルールだけで、ヴォイニッチ手稿の全体（35,830語）をどこまで本物そっくりに作れるか？』を、カンニング完全禁止の5分割テストでやり切ったよ！」",
        "「結果はマジで衝撃！これまで 93.4% で見破られてた壁が全手稿で 67.5%（単語だけなら 59.5%）まで一気に崩れて、<strong>絵ラベルは 50.0%・円環と放射は 43.1% で本物と完全に見分けがつかなくなった</strong>の！」",
        "「しかもトドメに、意味ゼロの C9 が作ったページで v6.2 の決定打テストをもう一回やったら、本物の『8.03% vs 7.07% (Z=+1.51)』に対して C9 も『7.97% vs 6.96% (Z=+1.56)』で瓜二つ！『絵と本文に意味のつながりはないけど、絵の横だけ o- 専用形になる』っていう最大の謎が、意味ゼロの書き方ルールだけで完全に説明できちゃったんだよ！」"
    ]
    audit = [
        ("再現スクリプト：", "<code class=\"font-mono\">analyze_v6_3_route_b_closure.py</code>（579.9s, <code class=\"font-mono\">SEED=42</code>, exit=0）。"),
        ("リークゼロ保証：", "5分割 Folio CV で毎回 4/5 頁のみ学習。テスト頁の単語に一切非接触。"),
        ("型数統制確認：", "旧ルートB v1 の罠を回避。異なり語数 7,939〜8,188語（本物 7,886語）。"),
        ("正直な残差：", "本文の総合判別は 70.8%（全手稿 67.5%）。ページ内の3〜10語先の似た語クラスター差が主因。")
    ]
    details = """        <div>Script: analyze_v6_3_route_b_closure.py | Log: logs/run_v6_3_route_b.log (579.9s, SEED=42, exit=0)</div>
        <div class="font-bold text-[var(--foreground)] mt-2">Part 1: 本文 P_body（31,893語・204頁）リークゼロ5分割判別機 &amp; 11指標距離</div>
        <table class="w-full text-left border-collapse mt-1">
          <thead><tr class="border-b border-[var(--border)] text-[var(--foreground)]"><th class="py-1 pr-2">モデル</th><th class="pr-2">word</th><th class="pr-2">bigram</th><th class="pr-2">char3</th><th class="pr-2">combined</th><th class="pr-2">Types</th><th class="pr-2">Hpx%</th><th class="pr-2">TF2_Z</th><th class="pr-2">Lev1%</th><th>D_L2</th></tr></thead>
          <tbody>
            <tr class="border-b border-[var(--border)]/40 font-bold"><td class="py-1 pr-2">REAL (P_body)</td><td class="pr-2">—</td><td class="pr-2">—</td><td class="pr-2">—</td><td class="pr-2">—</td><td class="pr-2">7,886</td><td class="pr-2">71.49</td><td class="pr-2">+5.02</td><td class="pr-2">18.36</td><td>—</td></tr>
            <tr class="border-b border-[var(--border)]/40"><td class="py-1 pr-2">C8-HL (従来)</td><td class="pr-2">84.3%</td><td class="pr-2">73.0%</td><td class="pr-2">91.7%</td><td class="pr-2">93.4%</td><td class="pr-2">8,421</td><td class="pr-2">65.98</td><td class="pr-2">+13.71</td><td class="pr-2">12.20</td><td>2.015</td></tr>
            <tr class="border-b border-[var(--border)]/40"><td class="py-1 pr-2">C8-HLI (+$I)</td><td class="pr-2">86.5%</td><td class="pr-2">71.8%</td><td class="pr-2">89.5%</td><td class="pr-2">91.9%</td><td class="pr-2">8,208</td><td class="pr-2">64.92</td><td class="pr-2">+16.88</td><td class="pr-2">13.44</td><td>1.796</td></tr>
            <tr class="border-b border-[var(--border)]/40"><td class="py-1 pr-2">C9a-HL</td><td class="pr-2">68.6%</td><td class="pr-2">62.7%</td><td class="pr-2">73.0%</td><td class="pr-2">73.8%</td><td class="pr-2">7,939</td><td class="pr-2">66.72</td><td class="pr-2">+11.11</td><td class="pr-2">15.93</td><td>1.708</td></tr>
            <tr class="border-b border-[var(--border)]/40 text-[var(--primary)]"><td class="py-1 pr-2">C9b-HL (+&lt;-&gt;)</td><td class="pr-2">65.4%</td><td class="pr-2">62.5%</td><td class="pr-2">72.5%</td><td class="pr-2">73.0%</td><td class="pr-2">8,070</td><td class="pr-2">66.17</td><td class="pr-2">+7.61</td><td class="pr-2">15.64</td><td>1.698 ★</td></tr>
            <tr class="border-b border-[var(--border)]/40"><td class="py-1 pr-2">C9c-HLI (+$I)</td><td class="pr-2">64.5%</td><td class="pr-2">60.5%</td><td class="pr-2">68.9%</td><td class="pr-2">73.5%</td><td class="pr-2">8,188</td><td class="pr-2">66.49</td><td class="pr-2">+16.53</td><td class="pr-2">16.24</td><td>1.759</td></tr>
            <tr class="text-[var(--success)]"><td class="py-1 pr-2">C9d-HLQ (+$Q)</td><td class="pr-2">64.0%</td><td class="pr-2">61.5%</td><td class="pr-2">68.6%</td><td class="pr-2">69.9% ★</td><td class="pr-2">8,057</td><td class="pr-2">66.00</td><td class="pr-2">+26.71</td><td class="pr-2">16.72</td><td>1.916</td></tr>
          </tbody>
        </table>
        <div class="font-bold text-[var(--foreground)] mt-3">Part 3: 全手稿 C9-Unified（35,830語）領域別リークゼロ5分割判別機</div>
        <table class="w-full text-left border-collapse mt-1">
          <thead><tr class="border-b border-[var(--border)] text-[var(--foreground)]"><th class="py-1 pr-3">領域</th><th class="pr-3">語数</th><th class="pr-3">word Acc/AUC</th><th class="pr-3">bi Acc/AUC</th><th class="pr-3">char3 Acc/AUC</th><th>combined Acc/AUC</th></tr></thead>
          <tbody>
            <tr class="border-b border-[var(--border)]/40 font-bold text-[var(--primary)]"><td class="py-1 pr-3">All_MS（全手稿）</td><td class="pr-3">35,830</td><td class="pr-3">59.5% / 0.7189</td><td class="pr-3">61.9% / 0.6716</td><td class="pr-3">62.4% / 0.7199</td><td>67.5% / 0.7667</td></tr>
            <tr class="border-b border-[var(--border)]/40"><td class="py-1 pr-3">P_body（本文）</td><td class="pr-3">31,893</td><td class="pr-3">63.2% / 0.7442</td><td class="pr-3">61.8% / 0.6819</td><td class="pr-3">66.7% / 0.7508</td><td>70.8% / 0.8039</td></tr>
            <tr class="border-b border-[var(--border)]/40 text-[var(--success)]"><td class="py-1 pr-3">Cc_R（円環・放射）</td><td class="pr-3">2,375</td><td class="pr-3">50.0% / 0.5660</td><td class="pr-3">46.6% / 0.4780</td><td class="pr-3">48.3% / 0.6338</td><td>43.1% / 0.6147</td></tr>
            <tr class="text-[var(--success)]"><td class="py-1 pr-3">Labels（絵ラベル）</td><td class="pr-3">1,034</td><td class="pr-3">57.5% / 0.5481</td><td class="pr-3">n/a (1-word)</td><td class="pr-3">50.0% / 0.5792</td><td>50.0% / 0.5835</td></tr>
          </tbody>
        </table>"""

    body = wrap_broadsheet(header, left, sidebar_photos(photos), gemini, audit, "調査データ控え（v6.3 再現ログ・1対1一致表）を開く", details)

    script = """    (function () {
      const DATA = {
        allms: {
          ttl: '全手稿統合 C9-Unified（35,830語・全頁）',
          m1: '総合 67.5% (AUC 0.7667)', m2: '単語 59.5%', m3: '3文字並び 62.4%', m4: '2語並び 61.9%',
          desc: '本文 31,893語・図版ブロック 528語・円環 2,047語・放射 328語・絵ラベル 1,034語を意味辞書・翻訳ゼロで一括生成（表層語リスト予算は第12号査読で切り分け）。従来 C8-HL（93.4%）から見破り率を -25.9pt 破壊した。'
        },
        labels: {
          ttl: '絵ラベル全体（1,034語：@Lf / @Lz / @Ln / @Lt / @Lsa / @Lc）',
          m1: '総合 50.0% (AUC 0.5835)', m2: '3文字並び 50.0%', m3: 'qo-率 0.8% (実1.0%)', m4: 'o-率 55.3% (実58.6%)',
          desc: '本物の絵ラベルと統計的に完全に見分けがつかない 50.0% に到達！薬ツボ @Lc も平均 7.31文字・本文未登場 97.1%（本物 7.00文字・91.4%）を自動再現。'
        },
        ccr: {
          ttl: '円環・放射テキスト（2,375語：Cc_circular + R_radial）',
          m1: '総合 43.1% (AUC 0.6147)', m2: '単語 50.0%', m3: '3文字並び 48.3%', m4: '2語並び 46.6%',
          desc: '円環の qo- 1.9%（本物 2.1%）・o- 46.1%（本物 44.1%）・本文未登場 30.7%（本物 30.5%）まで完全再現し、判別機はコイントス水準に沈黙した。'
        },
        pbody: {
          ttl: '本文 P_body（31,893語）：C9b-HL（バランス最良）vs C9d-HLQ（判別最小）',
          m1: 'C9b 総合 73.0% (D_L2 1.698)', m2: 'C9d 総合 69.9% (70%切)', m3: '絵の直後 qo- 3.5% (実3.1%)', m4: 's aiin 行頭 0.0% (実0.0%)',
          desc: '同じ書き手×言語層（5.8層）のまま C8-HL（93.4%）→ C9b-HL（73.0%）へ -20.4pt 暴落。折丁 $Q まで分けると 69.9% だが TF2_Z が +26.7 と過集中になるトレードオフも確認。'
        }
      };
      function renderV63(k) {
        const d = DATA[k];
        document.getElementById('v63_card').innerHTML = `
          <div class="font-extrabold text-[var(--primary)]">${d.ttl}</div>
          <div class="grid grid-cols-2 sm:grid-cols-4 gap-2 my-1.5 font-mono">
            <div><strong>${d.m1}</strong></div>
            <div><strong>${d.m2}</strong></div>
            <div><strong>${d.m3}</strong></div>
            <div><strong>${d.m4}</strong></div>
          </div>
          <div class="text-[var(--muted-foreground)] leading-relaxed">${d.desc}</div>
        `;
      }
      document.querySelectorAll('.v63-tab-btn').forEach((btn) => {
        btn.addEventListener('click', () => {
          document.querySelectorAll('.v63-tab-btn').forEach((b) => {
            b.className = 'v63-tab-btn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer';
          });
          btn.className = 'v63-tab-btn px-2.5 py-1 rounded text-xs font-bold bg-[var(--primary)] text-[var(--primary-foreground)] cursor-pointer';
          renderV63(btn.dataset.k);
        });
      });
      renderV63('allms');
    })();"""

    return {"id": "v6_3", "filename": "voynich_news_v6_3.html", "title": "ヴォイニッチ検証新聞 第11号｜Phase v6.3 ルートB完結・全手稿35,830語生成特集", "prefix": "v63_", "body": body, "script": script}


def build_v6_3_review() -> Dict[str, str]:
    header = masthead(
        12, "Phase v6.3r・Carbon第三者査読＆最終決着号",
        "一面トップ｜v6.3 Carbon 意地悪査読（全6項目完走）＆「絵と言葉の相互関係」最終回答",
        "絵の「内容」と言葉の意味リンクはゼロ、だが絵の「輪郭の位置」が単語の形を直接変えている",
        "第11号（v6.3）に対し独立第三者査読（556.9秒・SEED=42）を実施。①「辞書ゼロ」表現の厳密化（訓練語リスト丸暗記 6,659語 vs 紙1枚 150語の切り分け）、②5×3 対称クロスフィット＆折丁丸ごと隔離テスト（66.2%）、③同ページ103枚の絵の直前・直後ペア検定まで全てクリアし、Phase v6 ルートBは科学的に完全決着した。",
        is_h1=True,
    )
    left = """            <!-- ARTICLE 1: DRAWING-WORD TWO-AXIS FINAL ANSWER -->
            <section class="space-y-3 pb-4 border-b border-[var(--border)]">
              <div class="flex items-center gap-2">
                <span class="px-2 py-0.5 text-xs font-bold rounded bg-[var(--primary)] text-[var(--primary-foreground)]">最終結論</span>
                <h2 class="news-serif text-lg sm:text-xl font-black">疑問への直球回答：「絵と言葉の相互関係」は意味ゼロ・場所100%！</h2>
              </div>
              <p class="text-xs sm:text-sm leading-relaxed">
                「つまり絵と言葉の相互関係がないってこと？」という問いを最も正確に検証するため、査読では<strong>①絵の内容（何が描いてあるか）と言葉のつながり</strong>と、<strong>②絵の場所（線にぶつかる位置）と言葉の形のつながり</strong>を、同じページの内部で完全に切り分けて測定した。
              </p>

              <!-- SVG 1: Two-Axis Drawing vs Word Map -->
              <div class="rounded-xl border border-[var(--border)] bg-[var(--content)] p-3 space-y-2">
                <div class="text-xs font-extrabold text-[var(--foreground)]">図解① 絵と言葉の「2つの関係」最終決着マップ（AUDIT 4 &amp; AUDIT 5 実測）</div>
                <div class="w-full overflow-x-auto">
                  <svg viewBox="0 0 740 225" class="w-full min-w-[580px] h-auto" role="img" aria-label="絵の内容リンクゼロと絵の輪郭レイアウト連動の2軸比較図">
                    <rect x="0" y="0" width="740" height="225" rx="10" fill="var(--card)" />

                    <!-- Left Panel: Semantic / Content Link = ZERO -->
                    <rect x="12" y="12" width="348" height="201" rx="8" fill="var(--content)" stroke="var(--error)" stroke-width="2" />
                    <text x="26" y="35" fill="var(--error)" font-size="13" font-weight="bold">❌ 軸① 絵の「内容・意味」との関係 ＝ ゼロ</text>
                    <line x1="24" y1="45" x2="346" y2="45" stroke="var(--border)" />
                    <text x="26" y="68" fill="var(--foreground)" font-size="12" font-weight="bold">・同ページ一致 (Curveball 45頁・折丁固定)</text>
                    <text x="34" y="86" fill="var(--muted-foreground)" font-size="12">本物 7.90% ≈ 偶然 7.63% (Z=+0.44, p=0.3656)</text>
                    <text x="34" y="104" fill="var(--success)" font-size="12">意味ゼロ C9 も 8.20% ≈ 7.83% (Z=+0.58) で同値!</text>
                    <text x="26" y="128" fill="var(--foreground)" font-size="12" font-weight="bold">・薬瓶ラベル @Lf → 薬草見出し / レシピ先頭</text>
                    <text x="34" y="146" fill="var(--muted-foreground)" font-size="12">完全一致 0.00% / 0.00%（語幹 4.5% も C9 3.1% 並）</text>
                    <text x="26" y="170" fill="var(--foreground)" font-size="12" font-weight="bold">・見開き頁 / 2頁分割の牡羊座(共通0語)も全滅</text>
                    <text x="26" y="196" fill="var(--error)" font-size="12" font-weight="bold">⇒「何が描いてあるか」を文字で説明していない</text>

                    <!-- Right Panel: Physical Drawing-Edge Layout Coupling = STRONG -->
                    <rect x="380" y="12" width="348" height="201" rx="8" fill="var(--content)" stroke="var(--success)" stroke-width="2" />
                    <text x="394" y="35" fill="var(--success)" font-size="13" font-weight="bold">⭕ 軸② 絵の「輪郭の場所」との関係 ＝ 超強力</text>
                    <line x1="392" y1="45" x2="714" y2="45" stroke="var(--border)" />
                    <text x="394" y="68" fill="var(--foreground)" font-size="12" font-weight="bold">・同じ 103頁の行中 (6,170語) vs 絵のすぐ右 (622語)</text>
                    <text x="402" y="86" fill="var(--primary)" font-size="12" font-weight="bold">qo- 率：16.24% → 3.38% (-12.86pt, p=0.0002!)</text>
                    <text x="402" y="104" fill="var(--primary)" font-size="12" font-weight="bold">o-  率：19.43% → 24.44% (+5.00pt, p=0.0004!)</text>
                    <text x="394" y="128" fill="var(--foreground)" font-size="12" font-weight="bold">・絵のすぐ左 (636語) はスペース詰まりで短縮</text>
                    <text x="402" y="146" fill="var(--muted-foreground)" font-size="12">平均長 5.17→4.64文字・-y 43.2%→46.1%（行末型）</text>
                    <text x="394" y="170" fill="var(--foreground)" font-size="12" font-weight="bold">・円環(o- 44%)→絵ラベル(59%)→薬ツボ(長7文字)</text>
                    <text x="394" y="196" fill="var(--success)" font-size="12" font-weight="bold">⇒「絵の線の横から書く時」に頭文字を切り替え！</text>
                  </svg>
                </div>
              </div>
            </section>

            <!-- ARTICLE 2: LEXICON BUDGET AUDIT (HONESTY CHECK) -->
            <section class="space-y-3 pb-4 border-b border-[var(--border)]">
              <div class="flex items-center gap-2">
                <span class="px-2 py-0.5 text-xs font-bold rounded bg-[var(--warning)] text-[var(--foreground)]">査読指摘 1</span>
                <h2 class="news-serif text-lg sm:text-xl font-black">「辞書ゼロ」表現を厳密化：紙1枚（150語）で壁の61%が崩れる！</h2>
              </div>
              <p class="text-xs sm:text-sm leading-relaxed">
                Carbon査読が真っ先に突いたのは、<strong>「C9 は意味や翻訳の辞書はゼロだが、訓練ページの表層単語リスト（約6,659語）を記憶している。本当に小さな早見表で作れるのか？」</strong>という急所だった。そこで記憶できる単語数を <code class="font-mono">0語 → 50語 → 150語 → 300語 → 600語 → 全語</code> と制限する意地悪テストを実施した。
              </p>

              <!-- SVG 2: Top-K Lexicon Budget Curve -->
              <div class="rounded-xl border border-[var(--border)] bg-[var(--content)] p-3 space-y-2">
                <div class="text-xs font-extrabold text-[var(--foreground)]">図解② 記憶してよい定番語の数（Top-K）と5分割見破り率・異なり語数の関係（AUDIT 1）</div>
                <div class="w-full overflow-x-auto">
                  <svg viewBox="0 0 740 205" class="w-full min-w-[560px] h-auto" role="img" aria-label="記憶単語数Top-Kごとの見破り率推移グラフ">
                    <rect x="0" y="0" width="740" height="205" rx="10" fill="var(--card)" />
                    <text x="16" y="22" fill="var(--foreground)" font-size="12" font-weight="bold">各層の記憶枠 (全体の単語表サイズ)</text>
                    <text x="275" y="22" fill="var(--primary)" font-size="12" font-weight="bold">総合見破り率 (50%＝見分け不能)</text>
                    <text x="600" y="22" fill="var(--muted-foreground)" font-size="12" font-weight="bold">型数 / 1回語%</text>

                    <!-- Top-0 -->
                    <text x="16" y="50" fill="var(--muted-foreground)" font-size="12">Top-0 (単語表ゼロ・3文字規則のみ)</text>
                    <rect x="275" y="36" width="283" height="16" rx="3" fill="var(--error)" opacity="0.8" />
                    <text x="564" y="49" fill="var(--error)" font-size="12" font-weight="bold">94.4%</text>
                    <text x="615" y="49" fill="var(--muted-foreground)" font-size="12" font-family="monospace">8,814 / 75.1%</text>

                    <!-- Top-50 -->
                    <text x="16" y="80" fill="var(--foreground)" font-size="12">Top-50 (計 210語)</text>
                    <rect x="275" y="66" width="269" height="16" rx="3" fill="var(--warning)" opacity="0.85" />
                    <text x="550" y="79" fill="var(--foreground)" font-size="12" font-weight="bold">89.7%</text>
                    <text x="615" y="79" fill="var(--muted-foreground)" font-size="12" font-family="monospace">8,455 / 74.6%</text>

                    <!-- Top-150 -->
                    <text x="16" y="110" fill="var(--primary)" font-size="12" font-weight="bold">Top-150 (計 583語・紙1枚!) ★</text>
                    <rect x="275" y="96" width="243" height="16" rx="3" fill="var(--primary)" />
                    <text x="524" y="109" fill="var(--primary)" font-size="12" font-weight="bold">80.9% (61%解消)</text>
                    <text x="615" y="109" fill="var(--success)" font-size="12" font-family="monospace" font-weight="bold">8,067 / 74.1%</text>

                    <!-- Top-600 -->
                    <text x="16" y="140" fill="var(--foreground)" font-size="12" font-weight="bold">Top-600 (計 2,068語)</text>
                    <rect x="275" y="126" width="239" height="16" rx="3" fill="var(--primary)" opacity="0.8" />
                    <text x="520" y="139" fill="var(--foreground)" font-size="12" font-weight="bold">79.7%</text>
                    <text x="615" y="139" fill="var(--success)" font-size="12" font-family="monospace" font-weight="bold">7,756 / 72.7%</text>

                    <!-- Full -->
                    <text x="16" y="170" fill="var(--success)" font-size="12" font-weight="bold">Full (計 6,659語・訓練全語)</text>
                    <rect x="275" y="156" width="222" height="16" rx="3" fill="var(--success)" />
                    <text x="503" y="169" fill="var(--success)" font-size="12" font-weight="bold">74.0%</text>
                    <text x="615" y="169" fill="var(--muted-foreground)" font-size="12" font-family="monospace">7,964 / 66.2%</text>

                    <text x="16" y="196" fill="var(--muted-foreground)" font-size="12">※本物 P_body 基準値：異なり語数 7,886語 ／ 1回きり語率 71.49%（Top-150〜600 が最も自然に一致！）</text>
                  </svg>
                </div>
              </div>
              <p class="text-xs sm:text-sm leading-relaxed">
                結果は超明快：単語表を完全にゼロ（<code class="font-mono">Top-0</code>）にすると <code class="font-mono">daiin</code> や <code class="font-mono">ol/or</code> などの定番語が再現できず 94.4% に戻るが、<strong>各書き手ごとにたった 150語（全体で583語＝紙1枚の定番語リスト）を持つだけで 80.9%（2語並び 64.5%）まで急落</strong>し、異なり語数（8,067 vs 本物 7,886）も1回きり語率（74.1% vs 71.5%）も本物にピタリと揃うことが判明した。
              </p>
            </section>

            <!-- ARTICLE 3: SYMMETRIC CROSS-FIT & QUIRE HOLDOUT -->
            <section class="space-y-3">
              <div class="flex items-center gap-2">
                <span class="px-2 py-0.5 text-xs font-bold rounded bg-[var(--success)] text-[var(--primary-foreground)]">査読指摘 2</span>
                <h2 class="news-serif text-lg sm:text-xl font-black">折丁（冊子）丸ごと隔離でも 66.2%！薬草95頁の2語並びは 52.6% で決着</h2>
              </div>

              <!-- SVG 3: Quire Holdout & Cross-Fit -->
              <div class="rounded-xl border border-[var(--border)] bg-[var(--content)] p-3 space-y-2">
                <div class="text-xs font-extrabold text-[var(--foreground)]">図解③ 判別機の完全対称化（5×3 CrossFit）＆ 物理冊子丸ごと隔離テスト（AUDIT 2）</div>
                <div class="w-full overflow-x-auto">
                  <svg viewBox="0 0 740 160" class="w-full min-w-[560px] h-auto" role="img" aria-label="対称クロスフィットと折丁隔離テストの結果図">
                    <rect x="0" y="0" width="740" height="160" rx="10" fill="var(--card)" />
                    <rect x="12" y="12" width="232" height="136" rx="8" fill="var(--content)" stroke="var(--primary)" />
                    <text x="24" y="34" fill="var(--primary)" font-size="12" font-weight="bold">① 5×3 対称クロスフィット</text>
                    <text x="24" y="58" fill="var(--foreground)" font-size="12">全手稿：67.5% → <strong>66.8%</strong></text>
                    <text x="24" y="78" fill="var(--foreground)" font-size="12">本文　：70.8% → <strong>67.6%</strong></text>
                    <text x="24" y="98" fill="var(--success)" font-size="12" font-weight="bold">円環　：43.1% → 51.7% (歪み解消)</text>
                    <text x="24" y="118" fill="var(--success)" font-size="12" font-weight="bold">ラベル：50.0% → 46.2% (単語50%)</text>

                    <rect x="254" y="12" width="232" height="136" rx="8" fill="var(--content)" stroke="var(--primary)" />
                    <text x="266" y="34" fill="var(--primary)" font-size="12" font-weight="bold">② 折丁($Q)丸ごと未知テスト</text>
                    <text x="266" y="58" fill="var(--error)" font-size="12">C8-HL ：総合 93.9% (単語85.0%)</text>
                    <text x="266" y="80" fill="var(--foreground)" font-size="12">C9b-HL：総合 <strong>71.1%</strong> (単語60.0%)</text>
                    <text x="266" y="102" fill="var(--success)" font-size="12" font-weight="bold">C9c-HLI：総合 66.2% (単語59.3%)</text>
                    <text x="266" y="124" fill="var(--muted-foreground)" font-size="12">⇒ 隣頁カンニング疑惑を完全論破</text>

                    <rect x="496" y="12" width="232" height="136" rx="8" fill="var(--content)" stroke="var(--success)" />
                    <text x="508" y="34" fill="var(--success)" font-size="12" font-weight="bold">③ 書き手1・薬草95頁単一テスト</text>
                    <text x="508" y="58" fill="var(--error)" font-size="12">C8-HL ：総合 84.2% (単語73.2%)</text>
                    <text x="508" y="80" fill="var(--foreground)" font-size="12">C9b-HL：総合 <strong>66.3%</strong> (単語56.8%)</text>
                    <text x="508" y="102" fill="var(--success)" font-size="12" font-weight="bold">2語並び：52.6% (AUC 0.5068!)</text>
                    <text x="508" y="124" fill="var(--muted-foreground)" font-size="12">⇒ 語順連鎖は本物と完全一致水準</text>
                  </svg>
                </div>
              </div>

              <!-- Interactive Audit Explorer -->
              <div class="rounded-xl border border-[var(--border)] bg-[var(--content)] p-3 space-y-2">
                <div class="flex flex-wrap items-center justify-between gap-2">
                  <span class="text-xs font-extrabold text-[var(--foreground)]">6大査読テストの検証カード（クリック切替）</span>
                  <div class="flex flex-wrap gap-1.5">
                    <button type="button" data-ak="a5" class="v63r-btn px-2.5 py-1 rounded text-xs font-bold bg-[var(--primary)] text-[var(--primary-foreground)] cursor-pointer">絵の左右テスト</button>
                    <button type="button" data-ak="a1" class="v63r-btn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">単語表サイズ実験</button>
                    <button type="button" data-ak="a2" class="v63r-btn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">冊子丸ごと隔離</button>
                    <button type="button" data-ak="a4" class="v63r-btn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">Curveball &amp; Test C</button>
                  </div>
                </div>
                <div id="v63r_card" class="rounded-lg border border-[var(--border)] bg-[var(--card)] p-2.5 text-xs space-y-1"></div>
              </div>
            </section>"""

    photos = [
        ("f2r", "本物の手稿 f2r：同じページ内で絵の左（4.64文字・-y増）と右（qo- 3.38%・o- 24.44%）が激変", "写真① f2r：", "絵の内容とは無関係だが、絵の輪郭の左右で単語の形が物理的に切り替わる。"),
        ("f1r", "本物の手稿 f1r：書き手1の薬草95頁では2語並び判別が 52.6% (AUC 0.5068) のコイントスに到達", "写真② f1r：", "紙1枚（150語）の定番語表＋3文字ルールだけで見破り率の壁が61%崩壊。"),
        ("zoom", "本物の手稿・文字アップ：全12号・原本読み取り専用（SHA-256完全一致）で検証完結", "写真③ 文字拡大：", "折丁丸ごと未知テストでも 66.2% を記録し、ルートB検証が正式合格。"),
    ]
    gemini = [
        "「アンタの『つまり絵と言葉の相互関係がないってこと？』って質問、実はヴォイニッチ手稿の核心を一番ズバッと突いてるよ！」",
        "「答えはね、<strong>『何が描いてあるか（意味）と言葉のつながりはゼロ！でも、絵の線が邪魔してペンを置き直す場所（レイアウト）と言葉の形のつながりは超ガッツリある！』</strong>なの。同じ103ページの中で、絵のすぐ左ではスペースが詰まって短い単語（4.64文字）になり、絵を飛び越えたすぐ右では <code class=\"font-mono\">qo-</code> が 16.24%→3.38% に消えて <code class=\"font-mono\">o-</code> に切り替わる（p=0.0002）ことまで今回バッチリ証明したよ！」",
        "「あと査読らしく第11号の『辞書ゼロ』って言い方も厳しくチェックしたよ！意味の辞書はゼロだけど、訓練ページの単語リストを何語覚えさせたか切り分けたら、<strong>紙1枚分（150語）の定番語シートだけで壁の6割以上が崩れる</strong>こともわかって、超クリーンに完結できたよ！」"
    ]
    audit = [
        ("査読スクリプト：", "<code class=\"font-mono\">audit_v6_3_carbon_review.py</code>（556.9s, <code class=\"font-mono\">SEED=42</code>, exit=0）。"),
        ("原本保護確認：", "<code class=\"font-mono\">ZL3b-n.txt</code> SHA-256 <code class=\"font-mono\">bf5b6d4a...beccafc</code> 変更ゼロ。"),
        ("撤回仮説の再確認：", "絵の直前で <code class=\"font-mono\">-y</code> は減るどころか 43.16%→46.07% に増える（旧 <code class=\"font-mono\">-y</code> 削除説は完全否定維持）。"),
        ("最終ゲート判定：", "Phase v6.3 ルートB 査読合格（PASS WITH RECALIBRATIONS）。")
    ]
    details = """        <div>Script: audit_v6_3_carbon_review.py | Log: logs/run_v6_3_carbon_audit.log (556.9s, SEED=42, exit=0)</div>
        <div class="font-bold text-[var(--foreground)] mt-2">[AUDIT 1] 記憶単語表サイズ（Top-K）制限カーブ（C9b-HL・5分割 CV）</div>
        <table class="w-full text-left border-collapse mt-1">
          <thead><tr class="border-b border-[var(--border)] text-[var(--foreground)]"><th class="py-1 pr-2">記憶枠</th><th class="pr-2">合算語数</th><th class="pr-2">word</th><th class="pr-2">bigram</th><th class="pr-2">char3</th><th class="pr-2">combined</th><th class="pr-2">OOF型数</th><th>1回語%</th></tr></thead>
          <tbody>
            <tr class="border-b border-[var(--border)]/40"><td class="py-1 pr-2">Top-0</td><td class="pr-2">0.0</td><td class="pr-2">93.4%</td><td class="pr-2">76.7%</td><td class="pr-2">78.9%</td><td class="pr-2">94.4%</td><td class="pr-2">8,814</td><td>75.10%</td></tr>
            <tr class="border-b border-[var(--border)]/40"><td class="py-1 pr-2">Top-50</td><td class="pr-2">210.4</td><td class="pr-2">85.5%</td><td class="pr-2">67.2%</td><td class="pr-2">78.9%</td><td class="pr-2">89.7%</td><td class="pr-2">8,455</td><td>74.56%</td></tr>
            <tr class="border-b border-[var(--border)]/40 text-[var(--primary)] font-bold"><td class="py-1 pr-2">Top-150</td><td class="pr-2">582.6</td><td class="pr-2">78.9%</td><td class="pr-2">64.5%</td><td class="pr-2">72.5%</td><td class="pr-2">80.9%</td><td class="pr-2">8,067</td><td>74.12%</td></tr>
            <tr class="border-b border-[var(--border)]/40"><td class="py-1 pr-2">Top-300</td><td class="pr-2">1,202.0</td><td class="pr-2">78.7%</td><td class="pr-2">65.0%</td><td class="pr-2">76.5%</td><td class="pr-2">84.1%</td><td class="pr-2">7,833</td><td>72.64%</td></tr>
            <tr class="border-b border-[var(--border)]/40"><td class="py-1 pr-2">Top-600</td><td class="pr-2">2,067.8</td><td class="pr-2">74.5%</td><td class="pr-2">61.5%</td><td class="pr-2">75.2%</td><td class="pr-2">79.7%</td><td class="pr-2">7,756</td><td>72.68%</td></tr>
            <tr class="text-[var(--success)] font-bold"><td class="py-1 pr-2">Full (~All)</td><td class="pr-2">6,659.4</td><td class="pr-2">69.6%</td><td class="pr-2">60.5%</td><td class="pr-2">71.3%</td><td class="pr-2">74.0%</td><td class="pr-2">7,964</td><td>66.22%</td></tr>
          </tbody>
        </table>
        <div class="font-bold text-[var(--foreground)] mt-3">[AUDIT 5] 同一103ページ内の絵の境界（before-&lt;-&gt; / after-&lt;-&gt;）因果ペア検定（行頭・行末除外）</div>
        <table class="w-full text-left border-collapse mt-1">
          <thead><tr class="border-b border-[var(--border)] text-[var(--foreground)]"><th class="py-1 pr-2">同一頁内の位置</th><th class="pr-2">語数</th><th class="pr-2">qo-%</th><th class="pr-2">all_o-%</th><th class="pr-2">ok/ot-%</th><th class="pr-2">-y%</th><th class="pr-2">-d%</th><th>平均長</th></tr></thead>
          <tbody>
            <tr class="border-b border-[var(--border)]/40"><td class="py-1 pr-2">通常の行中（絵なし）</td><td class="pr-2">6,170</td><td class="pr-2">16.24%</td><td class="pr-2">19.43%</td><td class="pr-2">10.58%</td><td class="pr-2">43.16%</td><td class="pr-2">1.25%</td><td>5.17</td></tr>
            <tr class="border-b border-[var(--border)]/40"><td class="py-1 pr-2">絵のすぐ左（before-&lt;-&gt;）</td><td class="pr-2">636</td><td class="pr-2">11.64%</td><td class="pr-2">15.88%</td><td class="pr-2">8.18%</td><td class="pr-2">46.07%</td><td class="pr-2">6.29%</td><td>4.64</td></tr>
            <tr class="text-[var(--success)] font-bold"><td class="py-1 pr-2">絵のすぐ右（after-&lt;-&gt;）</td><td class="pr-2">622</td><td class="pr-2">3.38%</td><td class="pr-2">24.44%</td><td class="pr-2">16.24%</td><td class="pr-2">36.66%</td><td class="pr-2">2.09%</td><td>5.00</td></tr>
          </tbody>
        </table>"""

    body = wrap_broadsheet(header, left, sidebar_photos(photos), gemini, audit, "調査データ控え（v6.3r Carbon査読ログ・1対1一致表）を開く", details)

    script = """    (function () {
      const ADATA = {
        a5: {
          ttl: '[AUDIT 5] 同一103ページ内の「絵のすぐ左・すぐ右」因果テスト（5,000回順列）',
          m1: '絵の右 qo- -12.86pt', m2: 'Z = -6.48 (p=0.0002)', m3: '絵の右 o- +5.00pt', m4: '絵の左 4.64文字 (-y増)',
          desc: '行頭・行末を完全除外しても、同じページ内で絵をまたいだ直後の単語だけ qo- が 16.24%→3.38% に激減し o-/ok-/ot- が急増。絵の内容ではなく「絵の輪郭の位置」が文字の形を決めている直接証拠。'
        },
        a1: {
          ttl: '[AUDIT 1] 定番語シートの記憶サイズ制限テスト（Top-0 〜 Full 6,659語）',
          m1: 'Top-0: 94.4%', m2: 'Top-150: 80.9% ★', m3: 'Top-600: 79.7%', m4: 'Full: 74.0%',
          desc: '各層150語（合算583語＝紙1枚の早見表）だけで見破り率低下の61%を達成し、異なり語数 8,067語（本物 7,886語）と1回語率 74.1%（本物 71.5%）も最も自然に再現された。'
        },
        a2: {
          ttl: '[AUDIT 2] 物理折丁（冊子 $Q）丸ごと隔離 ＆ 薬草95頁単一テスト',
          m1: '折丁隔離 C9c: 66.2%', m2: '折丁隔離 2語: 55.4%', m3: '薬草95頁 2語: 52.6%', m4: '薬草2語 AUC: 0.5068',
          desc: '冊子を丸ごと未知テストに隔離しても 66.2%（従来 C8-HL は 93.9%）。書き手1の薬草95頁内では2語並びが AUC 0.5068 と完全なコイントスになった。'
        },
        a4: {
          ttl: '[AUDIT 3-4] v5.6 統一2分割フロア一致 ＆ v6.2r Curveball (45頁) + Test C',
          m1: '本物 CB: Z=+0.44', m2: 'C9-U CB: Z=+0.58', m3: 'Test C 完全一致 0%', m4: '2分割型数 4,720 (実4,774)',
          desc: 'サイズ偏りを完全除去した折丁固定 Curveball（45頁）でも本物 7.90% vs 7.63% (p=0.3656)、意味ゼロ C9 も 8.20% vs 7.83% (p=0.3117) で完全一致。'
        }
      };
      function renderV63R(k) {
        const d = ADATA[k];
        document.getElementById('v63r_card').innerHTML = `
          <div class="font-extrabold text-[var(--primary)]">${d.ttl}</div>
          <div class="grid grid-cols-2 sm:grid-cols-4 gap-2 my-1.5 font-mono">
            <div><strong>${d.m1}</strong></div>
            <div><strong>${d.m2}</strong></div>
            <div><strong>${d.m3}</strong></div>
            <div><strong>${d.m4}</strong></div>
          </div>
          <div class="text-[var(--muted-foreground)] leading-relaxed">${d.desc}</div>
        `;
      }
      document.querySelectorAll('.v63r-btn').forEach((btn) => {
        btn.addEventListener('click', () => {
          document.querySelectorAll('.v63r-btn').forEach((b) => {
            b.className = 'v63r-btn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer';
          });
          btn.className = 'v63r-btn px-2.5 py-1 rounded text-xs font-bold bg-[var(--primary)] text-[var(--primary-foreground)] cursor-pointer';
          renderV63R(btn.dataset.ak);
        });
      });
      renderV63R('a5');
    })();"""

    return {"id": "v6_3_review", "filename": "voynich_news_v6_3_review.html", "title": "ヴォイニッチ検証新聞 第12号｜Phase v6.3r Carbon第三者査読＆絵と言葉の2軸決着特集", "prefix": "v63r_", "body": body, "script": script}


def build_v7_0() -> Dict[str, str]:
    header = masthead(
        13,
        "Phase v7.0 話題セット検定＆残差丸裸号",
        "1面トップ｜別冊子3段階ロック共起テスト・5%検出力カーブ・残差10パーツ分解",
        "別冊子で繰り返す「話題の単語セット」は5%未満でゼロ！<br class=\"hidden sm:inline\" />本文に残っていた見分け差の正体は「珍しい単語(51.0%)」ではなく「頭文字＋語尾の比率(68.6%)」だった",
        "第12号のあとに残った最大の疑問――<strong>「段落ごとに話題（レシピや説明）の単語セットがあるから約18%の見分け差と近距離の似通いが残っているのでは？」</strong>を直接テスト！1文字違いの兄弟語（<code class=\"font-mono\">okol/olol</code>, <code class=\"font-mono\">cho/kcho</code>）を除いた別々の単語同士で調べると、<strong>別の冊子でも同じ段落にセットで出る現象は偶然どおり（854回 vs 偶然838.5回, Z=+0.64, p=0.2836）</strong>と判明。さらに残っていた見分け差を10種類のパーツに分解した結果、<strong>珍しい単語（51.0%）も2語の並び順（53.4%・冊子隔離47.5%）もほぼ50%のコイントスに到達済み</strong>で、差の大半は「語幹を全部消した頭文字＋語尾の枠バランス（68.6%）」と短い定番語の比率にあることが確定した。"
    )

    left = """            <!-- ARTICLE 1: OUT-OF-QUIRE TOPIC CO-OCCURRENCE GATE -->
            <section class="space-y-3 border-b border-[var(--border)] pb-5">
              <div class="flex items-center gap-2">
                <span class="px-2 py-0.5 text-xs font-bold rounded bg-[var(--primary)] text-[var(--primary-foreground)]">検証 1｜話題の単語セット検定</span>
                <h2 class="news-serif text-lg sm:text-xl font-black">別の冊子でも同じ段落に出る「単語セット」はあるか？ 1文字違いを除くと Z=+0.64 で偶然どおり！</h2>
              </div>
              <p class="text-xs sm:text-sm leading-relaxed">
                もし各段落（<code class="font-mono">&lt;%&gt;</code>、全707段落・星印レシピ292段落）に「熱さましの作り方」「根っこの煎じ方」のような意味のまとまりがあるなら、1対1の暗号で書かれていたとしても、<strong>4冊分の訓練冊子で同じ段落によく一緒に出た2つの単語は、残りの未知テスト冊子でも同じ段落にセットで出る</strong>はずだ。
              </p>

              <!-- SVG 1: 3-Level Curveball Lock & Power Curve -->
              <div class="rounded-xl border border-[var(--border)] bg-[var(--content)] p-3 space-y-2">
                <div class="text-xs font-extrabold text-[var(--foreground)]">図解① 別冊子での段落セット共起テスト（3段階ロック）＆ 人工レシピ単語セットの検出力（PART 2）</div>
                <div class="w-full overflow-x-auto">
                  <svg viewBox="0 0 740 232" class="w-full min-w-[580px] h-auto" role="img" aria-label="別冊子での単語セット共起Zスコアと5パーセント検出力カーブ">
                    <rect x="0" y="0" width="740" height="232" rx="10" fill="var(--card)" />
                    <text x="16" y="24" fill="var(--foreground)" font-size="13" font-weight="bold">未知の冊子でも同じ段落にペアで出るか？（Z = +2.0 超えで有意な意味セットあり）</text>

                    <!-- Threshold line at Z = +2.0 -->
                    <line x1="250" y1="36" x2="250" y2="196" stroke="var(--border)" stroke-width="1.5" />
                    <line x1="330" y1="36" x2="330" y2="196" stroke="var(--warning)" stroke-dasharray="4 3" stroke-width="1.5" />
                    <text x="334" y="48" fill="var(--warning)" font-size="12" font-weight="bold">有意ライン (Z=+2.0)</text>

                    <!-- Row 1: Real all_words (with 1-letter variants) -->
                    <text x="16" y="72" fill="var(--muted-foreground)" font-size="12">本物（1文字違い兄弟語込み）</text>
                    <rect x="250" y="58" width="137" height="18" rx="4" fill="var(--warning)" opacity="0.75" />
                    <text x="395" y="72" fill="var(--foreground)" font-size="12" font-family="monospace">Z=+3.42 (okol/olol 等の似た綴り)</text>

                    <!-- Row 2: Real distinct_root_words -->
                    <text x="16" y="102" fill="var(--primary)" font-size="12" font-weight="bold">★本物（別々の単語同士のみ）</text>
                    <rect x="250" y="88" width="26" height="18" rx="4" fill="var(--primary)" />
                    <text x="284" y="102" fill="var(--primary)" font-size="12" font-weight="bold" font-family="monospace">Z=+0.64 (p=0.2836 偶然どおり!)</text>

                    <!-- Row 3: Real H=1 Herbal 95p -->
                    <text x="16" y="130" fill="var(--foreground)" font-size="12">★本物（薬草95頁・7冊子内）</text>
                    <rect x="250" y="116" width="32" height="18" rx="4" fill="var(--primary)" opacity="0.8" />
                    <text x="290" y="130" fill="var(--foreground)" font-size="12" font-family="monospace">Z=+0.81 (p=0.1990 偶然どおり!)</text>

                    <!-- Row 4: Dante 1-to-1 Cipher -->
                    <text x="16" y="158" fill="var(--success)" font-size="12" font-weight="bold">比較：ダンテ1対1暗号（意味あり）</text>
                    <rect x="250" y="144" width="210" height="18" rx="4" fill="var(--success)" />
                    <text x="468" y="158" fill="var(--success)" font-size="12" font-weight="bold" font-family="monospace">Z=+5.26 (頁内ロックでも +4.07!)</text>

                    <!-- Row 5: Synthetic 5% Topic Pack -->
                    <text x="16" y="186" fill="var(--error)" font-size="12" font-weight="bold">検出力：人工話題セット 5% 注入</text>
                    <rect x="250" y="172" width="318" height="18" rx="4" fill="var(--error)" opacity="0.85" />
                    <text x="574" y="186" fill="var(--error)" font-size="12" font-weight="bold" font-family="monospace">Z=+7.97 (100%検出!)</text>

                    <text x="16" y="218" fill="var(--muted-foreground)" font-size="12">※1段落(平均45語)のうち、たった約2語(5%)に繰り返す話題セットがあれば 100% 検出可能。本物手稿では完全にゼロ。</text>
                  </svg>
                </div>
              </div>

              <p class="text-xs sm:text-sm leading-relaxed">
                全単語をそのまま混ぜると一見プラス（<code class="font-mono">Z=+3.42</code>）に見えるが、選ばれた上位ペアを覗くと <code class="font-mono">okol</code> と <code class="font-mono">olol</code>、<code class="font-mono">cho</code> と <code class="font-mono">kcho</code>、<code class="font-mono">sheo</code> と <code class="font-mono">shod</code> のような<strong>「1文字違いの書き換えペア」ばかり</strong>だった！これら1文字違いの兄弟語を外して「本当に別々の単語同士」で測ると、層ロック（<code class="font-mono">Z=+0.64, p=0.2836</code>）・単一冊子ロック（<code class="font-mono">Z=+0.67</code>）・同一ページ内ロック（<code class="font-mono">Z=+1.71, p=0.0547</code>）の<strong>全3段階で有意差ゼロ</strong>となった。
              </p>
            </section>

            <!-- ARTICLE 2: SHORT-RANGE 1-2 LINE SPELLING ECHO & NAIBBE BOUNDARY -->
            <section class="space-y-3 border-b border-[var(--border)] pb-5">
              <div class="flex items-center gap-2">
                <span class="px-2 py-0.5 text-xs font-bold rounded bg-[var(--warning)] text-[var(--primary-foreground)]">検証 2｜段落の切れ目と複雑暗号の壁</span>
                <h2 class="news-serif text-lg sm:text-xl font-black">段落内の似通いは「1〜2行だけの1文字違いエコー」！単語を刻む複雑暗号（Naibbe）とも決定的に食い違う</h2>
              </div>

              <!-- SVG 2: Paragraph Boundary Lag k=1,2,3 Decay -->
              <div class="rounded-xl border border-[var(--border)] bg-[var(--content)] p-3 space-y-2">
                <div class="text-xs font-extrabold text-[var(--foreground)]">図解② 行頭・行末を完全除外した「同じ段落 vs 段落またぎ」の綴り似通い差（PART 1・ページ単位ペア検定）</div>
                <div class="w-full overflow-x-auto">
                  <svg viewBox="0 0 740 176" class="w-full min-w-[560px] h-auto" role="img" aria-label="段落境界の距離k=1からk=3までの減衰図">
                    <rect x="0" y="0" width="740" height="176" rx="10" fill="var(--card)" />

                    <!-- Box 1: k=1 -->
                    <rect x="14" y="14" width="228" height="122" rx="8" fill="var(--content)" stroke="var(--primary)" stroke-width="2" />
                    <text x="26" y="36" fill="var(--primary)" font-size="13" font-weight="bold">① 1行隣 (k=1｜約8語先)</text>
                    <text x="26" y="58" fill="var(--foreground)" font-size="12">全体差：<strong>+0.0087 (p=0.0010)</strong></text>
                    <text x="26" y="78" fill="var(--foreground)" font-size="12">1文字違い：<strong>3.29% vs 2.46%</strong></text>
                    <text x="26" y="98" fill="var(--success)" font-size="12" font-weight="bold">星印レシピ：80.0%の頁で段差</text>
                    <text x="26" y="118" fill="var(--muted-foreground)" font-size="12">⇒ 直前の単語の余韻がハッキリ残る</text>

                    <!-- Box 2: k=2 -->
                    <rect x="256" y="14" width="228" height="122" rx="8" fill="var(--content)" stroke="var(--border)" stroke-width="1.5" />
                    <text x="268" y="36" fill="var(--foreground)" font-size="13" font-weight="bold">② 2行隣 (k=2｜約16語先)</text>
                    <text x="268" y="58" fill="var(--foreground)" font-size="12">全体差：<strong>+0.0040 (p=0.0090)</strong></text>
                    <text x="268" y="78" fill="var(--foreground)" font-size="12">1文字違い：<strong>3.12% vs 2.68%</strong></text>
                    <text x="268" y="98" fill="var(--muted-foreground)" font-size="12">星印レシピ：+0.0022 (p=0.2752)</text>
                    <text x="268" y="118" fill="var(--muted-foreground)" font-size="12">⇒ 余韻が半分以下に薄れる</text>

                    <!-- Box 3: k=3 -->
                    <rect x="498" y="14" width="228" height="122" rx="8" fill="var(--content)" stroke="var(--success)" stroke-width="1.5" />
                    <text x="510" y="36" fill="var(--success)" font-size="13" font-weight="bold">③ 3行隣 (k=3｜約24語先)</text>
                    <text x="510" y="58" fill="var(--foreground)" font-size="12">全体差：<strong>+0.0029 (p=0.2533)</strong></text>
                    <text x="510" y="78" fill="var(--foreground)" font-size="12">1文字違い：2.99% vs 2.76% (差なし)</text>
                    <text x="510" y="98" fill="var(--success)" font-size="12" font-weight="bold">星印レシピ：-0.0021 (p=0.4742!)</text>
                    <text x="510" y="118" fill="var(--muted-foreground)" font-size="12">⇒ 3行離れると段落の壁が完全消失！</text>

                    <text x="16" y="160" fill="var(--muted-foreground)" font-size="12">※比較：プリニウス植物誌＋Naibbe複雑暗号は別冊子共起を隠せる(Z=-1.11)が、1文字違い率が 1.47%(本物3.29%) しか出ずここで破綻。</text>
                  </svg>
                </div>
              </div>
              <p class="text-xs sm:text-sm leading-relaxed">
                段落先頭の飾り文字（<code class="font-mono">pos0</code>）と行末語を完全に取り除いても、本物は<strong>1〜2行の超近距離だけ「1文字違いの似た単語（3.29%）」が同じ段落内で連鎖し、段落が変わると一度リセットされ、3行離れると差が消える（<code class="font-mono">p=0.2533</code>）</strong>。ちなみに単語をバラバラに刻んで複数の綴りに変える複雑暗号（プリニウス植物誌＋Naibbe v2）は別冊子の単語セットを隠せる（<code class="font-mono">Z=-1.11</code>）ものの、この段落内の1文字違い連鎖が本物の半分以下（<code class="font-mono">1.47%</code>）しか起きず、本物の手癖とは噛み合わない。
              </p>
            </section>

            <!-- ARTICLE 3: 10-FAMILY RESIDUAL ANATOMY -->
            <section class="space-y-3">
              <div class="flex items-center gap-2">
                <span class="px-2 py-0.5 text-xs font-bold rounded bg-[var(--success)] text-[var(--primary-foreground)]">検証 3｜残り見分け差の丸裸解剖</span>
                <h2 class="news-serif text-lg sm:text-xl font-black">珍しい単語は 51.0%・語順も 53.4% で決着済み！残りの差は「語幹を消した頭文字＋語尾の枠(68.6%)」だった</h2>
              </div>

              <!-- SVG 3: 10 Feature-Family Decomposition -->
              <div class="rounded-xl border border-[var(--border)] bg-[var(--content)] p-3 space-y-2">
                <div class="text-xs font-extrabold text-[var(--foreground)]">図解③ 本文の見分けやすさ（5×3 対称クロスフィット）をパーツ別に分解した結果（50%＝完全に見分け不能）</div>
                <div class="w-full overflow-x-auto">
                  <svg viewBox="0 0 740 226" class="w-full min-w-[580px] h-auto" role="img" aria-label="10特徴量ファミリー別の見分け率チャート">
                    <rect x="0" y="0" width="740" height="226" rx="10" fill="var(--card)" />
                    <line x1="255" y1="18" x2="255" y2="196" stroke="var(--success)" stroke-dasharray="4 3" stroke-width="1.5" />
                    <text x="259" y="28" fill="var(--success)" font-size="12" font-weight="bold">50.0%（コイントス＝本物と見分け不能！）</text>

                    <!-- Bar scale: 50% -> x=255, each +1% -> +14px (75% -> 605) -->
                    <text x="16" y="54" fill="var(--success)" font-size="12" font-weight="bold">① 珍しい単語 (1001位〜 / C10b)</text>
                    <rect x="255" y="40" width="14" height="18" rx="4" fill="var(--success)" />
                    <text x="277" y="54" fill="var(--success)" font-size="12" font-weight="bold" font-family="monospace">51.0% (AUC 0.4913 完全一致!)</text>

                    <text x="16" y="82" fill="var(--success)" font-size="12" font-weight="bold">② 2語の並び順 (bigram / C9c)</text>
                    <rect x="255" y="68" width="48" height="18" rx="4" fill="var(--success)" opacity="0.85" />
                    <text x="311" y="82" fill="var(--foreground)" font-size="12" font-family="monospace">53.4% (冊子隔離 47.5% / 薬草 45.3%!)</text>

                    <text x="16" y="110" fill="var(--primary)" font-size="12" font-weight="bold">③ 中くらいの単語 (101〜1000位)</text>
                    <rect x="255" y="96" width="59" height="18" rx="4" fill="var(--primary)" opacity="0.85" />
                    <text x="322" y="110" fill="var(--foreground)" font-size="12" font-family="monospace">54.2%〜55.1% (話題語もほぼ一致!)</text>

                    <text x="16" y="138" fill="var(--foreground)" font-size="12">④ 超定番の上位100語だけ</text>
                    <rect x="255" y="124" width="144" height="18" rx="4" fill="var(--warning)" opacity="0.85" />
                    <text x="407" y="138" fill="var(--foreground)" font-size="12" font-family="monospace">60.3% (sho, y, s, dal, ol の微差)</text>

                    <text x="16" y="166" fill="var(--error)" font-size="12" font-weight="bold">⑤ 頭文字＋語尾だけ (語幹を全消去!)</text>
                    <rect x="255" y="152" width="260" height="18" rx="4" fill="var(--error)" opacity="0.85" />
                    <text x="523" y="166" fill="var(--error)" font-size="12" font-weight="bold" font-family="monospace">68.6% (総合69.4%のほぼ全部!)</text>

                    <text x="16" y="194" fill="var(--foreground)" font-size="12" font-weight="bold">⑥ 全手稿 C10-Unified (35,830語)</text>
                    <rect x="255" y="180" width="217" height="18" rx="4" fill="var(--primary)" />
                    <text x="480" y="194" fill="var(--primary)" font-size="12" font-weight="bold" font-family="monospace">65.5% (単語57.7% / ラベル48.1%)</text>

                    <text x="16" y="216" fill="var(--muted-foreground)" font-size="12">※書き手1の薬草95頁単一テスト（C10a-HL）では総合 57.4%（単語 52.6%・2語並び 45.3%）まで到達！</text>
                  </svg>
                </div>
              </div>

              <!-- Interactive v7.0 Discovery Switcher -->
              <div class="rounded-xl border border-[var(--border)] bg-[var(--content)] p-3 space-y-2">
                <div class="flex flex-wrap items-center justify-between gap-2">
                  <span class="text-xs font-extrabold text-[var(--foreground)]">第13号・4大検証結果の切り替えカード</span>
                  <div class="flex flex-wrap gap-1.5">
                    <button type="button" data-vk="topic" class="v70-btn px-2.5 py-1 rounded text-xs font-bold bg-[var(--primary)] text-[var(--primary-foreground)] cursor-pointer">別冊子セット検定</button>
                    <button type="button" data-vk="power" class="v70-btn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">5%検出力と暗号</button>
                    <button type="button" data-vk="para" class="v70-btn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">段落1〜2行エコー</button>
                    <button type="button" data-vk="anat" class="v70-btn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">残差の正体分解</button>
                  </div>
                </div>
                <div id="v70_card" class="rounded-lg border border-[var(--border)] bg-[var(--card)] p-2.5 text-xs space-y-1"></div>
              </div>
            </section>"""

    photos = [
        ("f1r", "本物の手稿 f1r：書き手1の薬草95頁（7冊子）では別冊子単語セット Z=+0.81 (p=0.1990) で話題リンクなし、C10a見分け率も総合 57.4%（単語 52.6%）まで肉薄", "写真① f1r：", "薬草95頁ではダンテ暗号が Z=+6.07 で鳴る一方、本物は Z=+0.81 で偶然どおり。"),
        ("f2r", "本物の手稿 f2r：段落の切れ目 <%> では1〜2行だけ1文字違い語（3.29%）が連鎖し、3行離れると差が消える", "写真② f2r：", "段落内の似通いは長い話題ではなく、直前1〜2行の綴りを引きずるエコー。"),
        ("zoom", "本物の手稿・文字アップ：単語の語幹を全部消した「頭文字＋語尾」だけで 68.6% が説明され、珍しい単語は 51.0% で完全一致", "写真③ 文字拡大：", "残っていた差は意味の単語ではなく、sho・y・s 等の短い語と頭文字・語尾の比率。"),
    ]
    gemini = [
        "「第12号のあとに一番気になってた『本文に残った十数%の差って、実は段落ごとの隠れた話題（レシピの意味セット）なんじゃないの？』って疑問、今回ガッツリ白黒ついたよ！」",
        "「別の冊子でも同じ段落にセットで出る単語ペアを調べたら、最初は <code class=\"font-mono\">okol</code> と <code class=\"font-mono\">olol</code> とか <code class=\"font-mono\">cho</code> と <code class=\"font-mono\">kcho</code> みたいな<strong>1文字違いの兄弟語</strong>が引っかかってたんだけど、それを外して『本当に別々の単語同士』にした瞬間、<strong>本物854回 vs 偶然838.5回（Z=+0.64, p=0.2836）でキレイにゼロ</strong>になったの！たった5%（1段落に約2語）でも話題セットがあれば100%鳴る（Z=+7.97）テストでゼロだから、1対1の話題単語セットは5%未満って確定だよ！」",
        "「じゃあ残ってた見分け差は何だったの？って10種類のパーツにバラしてみたら超ビックリ！<strong>珍しい単語（51.0%）も、2語の並び順（53.4%・冊子隔離47.5%）も、中くらいの単語（54.2%）も、もう本物と見分けがつかない50%付近までゴールしてた</strong>の！残ってた差の正体は、単語の真ん中（語幹）を全部消した『頭文字＋語尾の枠の割合（68.6%）』と、<code class=\"font-mono\">sho, y, s, dal, ol</code> みたいな短い定番語の微妙な数合わせだけだったんだよ！」"
    ]
    audit = [
        ("検証スクリプト：", "<code class=\"font-mono\">analyze_v7_0_residual_cluster_and_topic_gate.py</code>（585.2s, <code class=\"font-mono\">SEED=42</code>, exit=0）。"),
        ("原本保護確認：", "<code class=\"font-mono\">ZL3b-n.txt</code> SHA-256 <code class=\"font-mono\">bf5b6d4a...beccafc</code> 前後完全一致。"),
        ("事実と解釈の分離：", "多対多で単語境界を刻む複雑暗号（Naibbe v2）は別冊子共起を消せる（Z=-1.11）が、段落内の1文字違い率（1.47% vs 本物3.29%）を再現できない事実を明記。"),
        ("全手稿 C10 到達点：", "全手稿35,830語で総合 65.5%（単語57.7%・ラベル48.1%）、薬草95頁 C10a で総合 57.4%（単語52.6%）。")
    ]
    details = """        <div>Script: analyze_v7_0_residual_cluster_and_topic_gate.py | Log: logs/run_v7_0_residual_and_topic_gate.log (585.2s, SEED=42, exit=0)</div>
        <div class="font-bold text-[var(--foreground)] mt-2">[PART 2.1 &amp; 2.3] 別冊子（Quire-Disjoint 5分割）段落セット共起 3段階ロック検定 ＆ 検出力カーブ</div>
        <table class="w-full text-left border-collapse mt-1">
          <thead><tr class="border-b border-[var(--border)] text-[var(--foreground)]"><th class="py-1 pr-2">対象コーパス / 注入率</th><th class="pr-2">ペア条件</th><th class="pr-2">Lock-1 層固定 Z (p)</th><th class="pr-2">Lock-2 冊子固定 Z (p)</th><th>Lock-3 頁内固定 Z (p)</th></tr></thead>
          <tbody>
            <tr class="border-b border-[var(--border)]/40"><td class="py-1 pr-2">REAL Voynich (ALL)</td><td class="pr-2">全内容語 (兄弟語込)</td><td class="pr-2">+3.42 (0.0050)</td><td class="pr-2">+4.16 (0.0050)</td><td>+2.63 (0.0050)</td></tr>
            <tr class="border-b border-[var(--border)]/40 text-[var(--primary)] font-bold"><td class="py-1 pr-2">REAL Voynich (ALL)</td><td class="pr-2">別語幹のみ (Lev&gt;=2)</td><td class="pr-2">+0.64 (0.2836)</td><td class="pr-2">+0.67 (0.2836)</td><td>+1.71 (0.0547)</td></tr>
            <tr class="border-b border-[var(--border)]/40"><td class="py-1 pr-2">REAL H=1,I=H,L=A (95頁)</td><td class="pr-2">別語幹のみ (Lev&gt;=2)</td><td class="pr-2">+0.81 (0.1990)</td><td class="pr-2">+1.12 (0.1294)</td><td>+1.45 (0.0746)</td></tr>
            <tr class="border-b border-[var(--border)]/40"><td class="py-1 pr-2">C10b-HLI (意味ゼロ OOF)</td><td class="pr-2">別語幹のみ (Lev&gt;=2)</td><td class="pr-2">-0.62 (0.7512)</td><td class="pr-2">-0.64 (0.7662)</td><td>-1.20 (0.8905)</td></tr>
            <tr class="border-b border-[var(--border)]/40 text-[var(--success)] font-bold"><td class="py-1 pr-2">Dante 1対1暗号 (陽性対照)</td><td class="pr-2">別語幹のみ (Lev&gt;=2)</td><td class="pr-2">+5.26 (0.0050)</td><td class="pr-2">+5.32 (0.0050)</td><td>+4.07 (0.0050)</td></tr>
            <tr class="border-b border-[var(--border)]/40"><td class="py-1 pr-2">Pliny+Naibbe v2 (多対多暗号)</td><td class="pr-2">別語幹のみ (Lev&gt;=2)</td><td class="pr-2">-1.11 (0.8806)</td><td class="pr-2">-0.83 (0.8060)</td><td>-0.24 (0.5970)</td></tr>
            <tr class="text-[var(--error)] font-bold"><td class="py-1 pr-2">人工話題セット 5.0% 注入</td><td class="pr-2">別語幹のみ (8試行)</td><td class="pr-2">+7.97 (検出力100%)</td><td class="pr-2">+8.17 (検出力100%)</td><td>+6.16 (検出力100%)</td></tr>
          </tbody>
        </table>
        <div class="font-bold text-[var(--foreground)] mt-3">[PART 4] 特徴量ファミリー別の P_body 見分け率分解（5×3 対称クロスフィット）</div>
        <table class="w-full text-left border-collapse mt-1">
          <thead><tr class="border-b border-[var(--border)] text-[var(--foreground)]"><th class="py-1 pr-2">単離した特徴パーツ</th><th class="pr-2">C9c-HLI (Acc / AUC)</th><th class="pr-2">C10a-HLI (Acc / AUC)</th><th>C10b-HLI (Acc / AUC)</th></tr></thead>
          <tbody>
            <tr class="border-b border-[var(--border)]/40 text-[var(--success)] font-bold"><td class="py-1 pr-2">珍しい単語のみ (Rank &gt; 1000)</td><td class="pr-2">52.5% / 0.5421</td><td class="pr-2">50.7% / 0.5122</td><td>51.0% / 0.4913</td></tr>
            <tr class="border-b border-[var(--border)]/40 text-[var(--success)] font-bold"><td class="py-1 pr-2">行内の2語並び順のみ (bigram)</td><td class="pr-2">53.4% / 0.5619</td><td class="pr-2">53.7% / 0.5612</td><td>56.4% / 0.5853</td></tr>
            <tr class="border-b border-[var(--border)]/40"><td class="py-1 pr-2">中頻度語のみ (Rank 101..1000)</td><td class="pr-2">55.1% / 0.5712</td><td class="pr-2">54.2% / 0.6145</td><td>57.6% / 0.6157</td></tr>
            <tr class="border-b border-[var(--border)]/40"><td class="py-1 pr-2">最頻出の上位100語のみ</td><td class="pr-2">60.3% / 0.6363</td><td class="pr-2">64.7% / 0.7151</td><td>67.2% / 0.7247</td></tr>
            <tr class="border-b border-[var(--border)]/40 text-[var(--error)] font-bold"><td class="py-1 pr-2">頭文字＋語尾の枠のみ (語幹消去)</td><td class="pr-2">68.6% / 0.7567</td><td class="pr-2">69.1% / 0.7778</td><td>73.5% / 0.8184</td></tr>
            <tr class="font-bold"><td class="py-1 pr-2">総合 (word + bigram + char3)</td><td class="pr-2">69.4% / 0.7694</td><td class="pr-2">71.8% / 0.8074</td><td>72.1% / 0.8270</td></tr>
          </tbody>
        </table>"""

    body = wrap_broadsheet(header, left, sidebar_photos(photos), gemini, audit, "調査データ控え（v7.0 実行ログ・1対1一致表）を開く", details)

    script = """    (function () {
      const V70_DATA = {
        topic: {
          ttl: '[PART 2.1] 別冊子でも同じ段落に出る「別語幹ペア」検定（全705段落・3段階ロック）',
          m1: '層ロック: Z=+0.64', m2: '冊子ロック: Z=+0.67', m3: '頁内ロック: Z=+1.71', m4: '実測854 vs 偶然838.5',
          desc: '1文字違いの兄弟語（okol/olol, cho/kcho 等）を除いた別々の単語同士では、全3段階ロックすべてで偶然範囲（p=0.0547〜0.2836）。薬草95頁（7冊子）でも Z=+0.81 (p=0.1990) で話題セットは検出ゼロ。'
        },
        power: {
          ttl: '[PART 2.3] 人工レシピ話題セット注入による検出力カーブ ＆ 2種類の暗号比較',
          m1: '5%注入: Z=+7.97 (100%)', m2: '8%注入: Z=+34.71', m3: 'ダンテ暗号: Z=+5.26', m4: 'Naibbe暗号: 1文字差1.47%',
          desc: '1段落（平均45語）のうち約2語（5%）に繰り返す話題セットがあるだけで全ロック100%検出（p<=0.01）。単語を刻む Naibbe 複雑暗号は共起を消せるが、段落内の1文字違い率（本物3.29% vs 1.47%）で破綻する。'
        },
        para: {
          ttl: '[PART 1] 行頭飾り文字・行末語を完全除外した「段落の切れ目」リセット検定',
          m1: '1行隣: +0.0087 (p=.001)', m2: '2行隣: +0.0040 (p=.009)', m3: '3行隣: +0.0029 (差なし)', m4: 'レシピ3行隣: -0.0021',
          desc: '星印レシピ292段落でも1行隣は80.0%のページで同じ段落内の方が似ている（p=0.0028）が、3行離れると差が完全にゼロ（p=0.4742）になる。長い話題ではなく1〜2行だけの短い綴りエコー。'
        },
        anat: {
          ttl: '[PART 3-4] 10パーツ別の見分け率分解 ＆ C10b 短距離クラスタ改善',
          m1: '珍しい語: 51.0% ★', m2: '2語並び: 53.4% (隔離47.5%)', m3: '頭+語尾枠のみ: 68.6%', m4: 'WF_d3: 4倍改善 (+0.0036)',
          desc: 'C10b の段落内12語エコーで近距離似通い WF_d3 は4倍（+0.0009→+0.0036）、1回語率も 67.59% へ改善し、珍しい語は 51.0%（コイントス）に到達。残る見分け差は語幹ではなく「頭文字＋語尾の枠比率」と短い定番語（sho, y, s）の微差のみ。'
        }
      };
      function renderV70(k) {
        const d = V70_DATA[k];
        document.getElementById('v70_card').innerHTML = `
          <div class="font-extrabold text-[var(--primary)]">${d.ttl}</div>
          <div class="grid grid-cols-2 sm:grid-cols-4 gap-2 my-1.5 font-mono">
            <div><strong>${d.m1}</strong></div>
            <div><strong>${d.m2}</strong></div>
            <div><strong>${d.m3}</strong></div>
            <div><strong>${d.m4}</strong></div>
          </div>
          <div class="text-[var(--muted-foreground)] leading-relaxed">${d.desc}</div>
        `;
      }
      document.querySelectorAll('.v70-btn').forEach((btn) => {
        btn.addEventListener('click', () => {
          document.querySelectorAll('.v70-btn').forEach((b) => {
            b.className = 'v70-btn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer';
          });
          btn.className = 'v70-btn px-2.5 py-1 rounded text-xs font-bold bg-[var(--primary)] text-[var(--primary-foreground)] cursor-pointer';
          renderV70(btn.dataset.vk);
        });
      });
      renderV70('topic');
    })();"""

    return {"id": "v7_0", "filename": "voynich_news_v7_0.html", "title": "ヴォイニッチ検証新聞 第13号｜Phase v7.0 別冊子話題セット検定＆残り見分け差10パーツ丸裸特集", "prefix": "v70_", "body": body, "script": script}


def build_v7_0_review() -> Dict[str, str]:
    header = masthead(
        14,
        "Phase v7.0r Carbon第三者査読＆C10c単語50.7%達成号",
        "1面トップ｜語尾が変わる活用暗号テスト・星印レシピ273段落の死角解消・検出力ライン再校正",
        "語尾が変わる暗号でも星印レシピ273段落でも話題セットはゼロ！<br class=\"hidden sm:inline\" />短い定番語を守るだけで未知冊子の単語見分け率は 50.7%（コイントス）に到達",
        "第13号（v7.0）に対して、第三者査読（Carbon）が<strong>4つの厳しい抜け穴チェック</strong>を実施！①語尾がどんどん変わる活用言語の暗号だったら見逃していたのでは？ ②星印レシピ273段落（23ページ）は1冊の冊子に集中しているから第13号の冊子分割ではちゃんと測れていなかったのでは？ ③話題が24〜40種類に増えたら検出力の限界はどう変わる？ ④「短い定番語の保護」で本当に見分け差が縮まるのか？――すべてを単一スクリプト（<code class=\"font-mono\">SEED=42</code>）で実測した結果、<strong>本物の話題セットはすべて偶然どおり（ゼロ）で確定し、短い定番語を守った新モデル <code class=\"font-mono\">C10c-HLI</code> は未知冊子の単語見分け率 <code class=\"font-mono\">50.7%</code>（薬草95頁では <code class=\"font-mono\">50.0%</code>！）を達成</strong>した。"
    )

    left = """            <!-- ARTICLE 1: INFLECTED CIPHER, EVA 1-GLYPH & QUIRE-20 STARRED RECIPES -->
            <section class="space-y-3 border-b border-[var(--border)] pb-5">
              <div class="flex items-center gap-2">
                <span class="px-2 py-0.5 text-xs font-bold rounded bg-[var(--primary)] text-[var(--primary-foreground)]">査読 1｜活用暗号＆レシピ273段落の死角解消</span>
                <h2 class="news-serif text-lg sm:text-xl font-black">語尾が変わる暗号も星印レシピ（羊皮紙見開き隔離）も徹底検査！手稿の1文字単位で見ると Z=+0.66 で完全ゼロ</h2>
              </div>
              <p class="text-xs sm:text-sm leading-relaxed">
                「もしイタリア語やラテン語のように<strong>同じ単語の語尾が毎回変わる暗号</strong>だったら、単語丸ごとの比較では見逃すのでは？」という疑問に答えるため、イタリア語の語幹をヴォイニッチの芯（語幹）、活用語尾を頭文字＋語尾に割り当てた<strong>「ダンテ活用保持暗号」</strong>を作って直接ぶつけた。さらに第13号の最大の盲点だった<strong>「星印レシピの93%（23ページ・273段落）が第20冊子1冊に固まっている問題」</strong>も、折り畳んだ羊皮紙シート（見開き <code class="font-mono">$B</code>）単位で丸ごと未知テストに隔離する方法で完全解決した。
              </p>

              <!-- SVG 1: Inflection-Tolerant EVA Glyph Cores & Quire-20 Bifolio Holdout -->
              <div class="rounded-xl border border-[var(--border)] bg-[var(--content)] p-3 space-y-2">
                <div class="text-xs font-extrabold text-[var(--foreground)]">図解① 語幹（芯）単位での別冊子共起テスト ＆ 第20冊子・星印レシピ273段落の見開き隔離テスト（AUDIT 1A・1C）</div>
                <div class="w-full overflow-x-auto">
                  <svg viewBox="0 0 740 242" class="w-full min-w-[580px] h-auto" role="img" aria-label="活用語幹テストと星印レシピ273段落の共起Zスコア">
                    <rect x="0" y="0" width="740" height="242" rx="10" fill="var(--card)" />
                    <text x="16" y="24" fill="var(--foreground)" font-size="13" font-weight="bold">語尾変化を剥がした「語幹ペア」や「星印レシピ段落」に隠れた話題セットはあるか？</text>

                    <line x1="270" y1="36" x2="270" y2="206" stroke="var(--border)" stroke-width="1.5" />
                    <line x1="350" y1="36" x2="350" y2="206" stroke="var(--warning)" stroke-dasharray="4 3" stroke-width="1.5" />
                    <text x="354" y="48" fill="var(--warning)" font-size="12" font-weight="bold">有意ライン (Z=+2.0)</text>

                    <!-- Row 1: Dante Inflected Morph Cipher -->
                    <text x="16" y="72" fill="var(--success)" font-size="12" font-weight="bold">陽性対照：ダンテ活用暗号（全冊子）</text>
                    <rect x="270" y="58" width="157" height="18" rx="4" fill="var(--success)" />
                    <text x="434" y="72" fill="var(--success)" font-size="12" font-weight="bold" font-family="monospace">Z=+3.92 (冊子+3.95 / 頁内+1.96 検出!)</text>

                    <!-- Row 2: Real ASCII Lev>=2 Cores -->
                    <text x="16" y="100" fill="var(--muted-foreground)" font-size="12">本物（英語表記2文字差 kcho/ko 混入）</text>
                    <rect x="270" y="86" width="77" height="18" rx="4" fill="var(--warning)" opacity="0.75" />
                    <text x="355" y="100" fill="var(--foreground)" font-size="12" font-family="monospace">Z=+1.92 (頁内ロック Z=+0.98 で消失!)</text>

                    <!-- Row 3: Real EVA 1-Glyph Normalized Cores -->
                    <text x="16" y="128" fill="var(--primary)" font-size="12" font-weight="bold">★本物（手稿の1文字単位で別語幹のみ）</text>
                    <rect x="270" y="114" width="26" height="18" rx="4" fill="var(--primary)" />
                    <text x="304" y="128" fill="var(--primary)" font-size="12" font-weight="bold" font-family="monospace">Z=+0.66 (p=0.2400 冊子+0.54 偶然!)</text>

                    <!-- Row 4: Dante Morph inside Quire 20 Starred Recipes -->
                    <text x="16" y="158" fill="var(--success)" font-size="12" font-weight="bold">陽性対照：ダンテ活用暗号（レシピ冊子）</text>
                    <rect x="270" y="144" width="120" height="18" rx="4" fill="var(--success)" opacity="0.85" />
                    <text x="398" y="158" fill="var(--success)" font-size="12" font-weight="bold" font-family="monospace">Z=+2.99 (p=0.0050 頁内+2.27 検出!)</text>

                    <!-- Row 5: Real Quire 20 Starred Recipes -->
                    <text x="16" y="186" fill="var(--primary)" font-size="12" font-weight="bold">★本物：星印レシピ273段落（見開き隔離）</text>
                    <rect x="270" y="172" width="18" height="18" rx="4" fill="var(--primary)" />
                    <text x="296" y="186" fill="var(--primary)" font-size="12" font-weight="bold" font-family="monospace">単語 Z=+0.46 (p=0.3350) / 語幹 Z=+1.13</text>

                    <text x="16" y="226" fill="var(--muted-foreground)" font-size="12">※英語表記では ch や sh は2文字だが手稿原本では「1文字」。kcho と ko のような1文字差を除くと全ロックで偶然どおり。</text>
                  </svg>
                </div>
              </div>

              <p class="text-xs sm:text-sm leading-relaxed">
                英語アルファベット転写（EVA）では、手稿の1文字を <code class="font-mono">ch</code> や <code class="font-mono">sh</code> や <code class="font-mono">cth</code> と2〜3文字で書くため、<code class="font-mono">kcho</code> と <code class="font-mono">ko</code> のような「手稿では1文字しか違わないペア」が混ざっていた。これを手稿の実際の1文字単位に直して測ると、ダンテ活用暗号は <code class="font-mono">Z=+3.92</code> でしっかり鳴る一方、<strong>本物は <code class="font-mono">Z=+0.66 (p=0.2400)</code>、星印レシピ273段落でも単語 <code class="font-mono">Z=+0.46 (p=0.3350)</code>・語幹 <code class="font-mono">Z=+1.13 (p=0.1500)</code> と完全に偶然どおり</strong>だった！
              </p>
            </section>

            <!-- ARTICLE 2: HONEST 24-40 TOPIC POWER RECALIBRATION & 5X MCMC THINNING -->
            <section class="space-y-3 border-b border-[var(--border)] pb-5">
              <div class="flex items-center gap-2">
                <span class="px-2 py-0.5 text-xs font-bold rounded bg-[var(--warning)] text-[var(--primary-foreground)]">査読 2｜検出力ラインの正直な再校正</span>
                <h2 class="news-serif text-lg sm:text-xl font-black">話題が24〜40種類に分散すると「5%」では検出力不足！確実に100%見抜ける境界は「1段落の約8%（3〜4語）」</h2>
              </div>

              <!-- SVG 2: 12 vs 24 vs 40 Topics Power Recalibration & 5x MCMC Thinning -->
              <div class="rounded-xl border border-[var(--border)] bg-[var(--content)] p-3 space-y-2">
                <div class="text-xs font-extrabold text-[var(--foreground)]">図解② 話題数を言語A・B別に24種類・40種類へ増やした現実的な検出力テスト ＆ シャッフル5倍間引き監査（AUDIT 1D・2）</div>
                <div class="w-full overflow-x-auto">
                  <svg viewBox="0 0 740 194" class="w-full min-w-[560px] h-auto" role="img" aria-label="24話題と40話題での検出力再校正とMCMC間引き結果">
                    <rect x="0" y="0" width="740" height="194" rx="10" fill="var(--card)" />

                    <!-- Card 1: 5% injection -->
                    <rect x="14" y="14" width="228" height="136" rx="8" fill="var(--content)" stroke="var(--warning)" stroke-width="1.5" />
                    <text x="26" y="36" fill="var(--warning)" font-size="13" font-weight="bold">① 話題語 5%（段落に約2語）</text>
                    <text x="26" y="58" fill="var(--foreground)" font-size="12">12話題(前号)：<strong>Z=+7.97 (100%)</strong></text>
                    <text x="26" y="80" fill="var(--foreground)" font-size="12">24話題(A/B別)：Z=+1.16 (検出力33%)</text>
                    <text x="26" y="102" fill="var(--muted-foreground)" font-size="12">40話題(A/B別)：Z=+0.47 (検出力33%)</text>
                    <text x="26" y="128" fill="var(--warning)" font-size="12" font-weight="bold">⇒ 40話題に散ると5%は隠れうる</text>

                    <!-- Card 2: 8% injection -->
                    <rect x="256" y="14" width="228" height="136" rx="8" fill="var(--content)" stroke="var(--success)" stroke-width="2" />
                    <text x="268" y="36" fill="var(--success)" font-size="13" font-weight="bold">② 話題語 8%（段落に3〜4語）</text>
                    <text x="268" y="58" fill="var(--success)" font-size="12" font-weight="bold">24話題：Z=+14.29 (100%検出!)</text>
                    <text x="268" y="80" fill="var(--success)" font-size="12" font-weight="bold">40話題：Z=+11.50 (100%検出!)</text>
                    <text x="268" y="102" fill="var(--foreground)" font-size="12">頁内ロックでも Z=+8.96〜+10.00</text>
                    <text x="268" y="128" fill="var(--success)" font-size="12" font-weight="bold">⇒ 40話題でも8%以上は100%棄却！</text>

                    <!-- Card 3: 5x MCMC Thinning & Clean Reset -->
                    <rect x="498" y="14" width="228" height="136" rx="8" fill="var(--content)" stroke="var(--primary)" stroke-width="1.5" />
                    <text x="510" y="36" fill="var(--primary)" font-size="13" font-weight="bold">③ シャッフル5倍間引き監査</text>
                    <text x="510" y="58" fill="var(--foreground)" font-size="12">連鎖のクセ ρ1：+0.49 → <strong>+0.07</strong></text>
                    <text x="510" y="80" fill="var(--primary)" font-size="12" font-weight="bold">別単語ペア：Z=+0.43 (p=0.3467)</text>
                    <text x="510" y="102" fill="var(--primary)" font-size="12" font-weight="bold">1文字正規化芯：Z=+0.61 (p=0.2867)</text>
                    <text x="510" y="128" fill="var(--muted-foreground)" font-size="12">⇒ 805回混ぜてもゼロ判定は不変！</text>

                    <text x="16" y="174" fill="var(--muted-foreground)" font-size="12">※短い最終行(&lt;$&gt;)と絵またぎ行(&lt;-&gt;)を全部除いた厳密テスト(AUDIT 4)でも、段落の似通いは2行隣で既に有意差なし(p=0.1778)。</text>
                  </svg>
                </div>
              </div>
              <p class="text-xs sm:text-sm leading-relaxed">
                ここは科学新聞として正直に修正するポイントだ。第13号では12種類の均等な話題セットで「5%まで100%見抜ける」としたが、言語A・言語Bを分け、単語の出現頻度にも偏り（Zipf分布）をつけた<strong>現実的な24〜40種類の話題セット</strong>で測り直すと、5%（1段落に2語以下）では検出力が33%以下に落ちる。しかし<strong>8%（1段落45語のうち約3〜4語）あれば40話題でも全ロック100%（<code class="font-mono">Z=+8.96〜+14.29, p&lt;=0.01</code>）で確実に鳴る</strong>ため、「約7〜8%以上の繰り返す話題セットは存在しない」が最も正確な上限となる。
              </p>
            </section>

            <!-- ARTICLE 3: CONSTRUCTIVE PROOF VIA C10c-HLI -->
            <section class="space-y-3">
              <div class="flex items-center gap-2">
                <span class="px-2 py-0.5 text-xs font-bold rounded bg-[var(--success)] text-[var(--primary-foreground)]">査読 3｜C10c による実証</span>
                <h2 class="news-serif text-lg sm:text-xl font-black">短い定番語（y, s, ol, sho, dal）を守るだけで未知冊子の単語見分け率が 50.7%（薬草95頁は 50.0%）へ劇的低下！</h2>
              </div>

              <!-- SVG 3: C10c-HLI Constructive Proof Chart -->
              <div class="rounded-xl border border-[var(--border)] bg-[var(--content)] p-3 space-y-2">
                <div class="text-xs font-extrabold text-[var(--foreground)]">図解③ 意味・辞書を一切足さず「短い定番語の割合ロック＋安全な語尾変形」だけを入れた C10c-HLI の到達点（AUDIT 3）</div>
                <div class="w-full overflow-x-auto">
                  <svg viewBox="0 0 740 232" class="w-full min-w-[580px] h-auto" role="img" aria-label="C10c-HLIの各特徴量・未知冊子での見分け率チャート">
                    <rect x="0" y="0" width="740" height="232" rx="10" fill="var(--card)" />
                    <line x1="265" y1="18" x2="265" y2="202" stroke="var(--success)" stroke-dasharray="4 3" stroke-width="1.5" />
                    <text x="269" y="28" fill="var(--success)" font-size="12" font-weight="bold">50.0%（コイントス＝本物と完全に見分け不能！）</text>

                    <!-- Scale: <=50% -> width 8px green dot at 265; >50%: +14px per +1% -->
                    <text x="16" y="54" fill="var(--success)" font-size="12" font-weight="bold">① 珍しい単語 (1001位〜 / 5x2)</text>
                    <rect x="257" y="40" width="12" height="18" rx="4" fill="var(--success)" />
                    <text x="277" y="54" fill="var(--success)" font-size="12" font-weight="bold" font-family="monospace">48.0% (AUC 0.4877 完全コイントス!)</text>

                    <text x="16" y="82" fill="var(--success)" font-size="12" font-weight="bold">② 中くらいの単語 (101〜1000位)</text>
                    <rect x="262" y="68" width="10" height="18" rx="4" fill="var(--success)" />
                    <text x="280" y="82" fill="var(--success)" font-size="12" font-weight="bold" font-family="monospace">49.8% (C9c 55.9% → -6.1pt 完全一致!)</text>

                    <text x="16" y="110" fill="var(--success)" font-size="12" font-weight="bold">③ 薬草95頁単一・全単語 (H=1)</text>
                    <rect x="265" y="96" width="8" height="18" rx="4" fill="var(--success)" />
                    <text x="281" y="110" fill="var(--success)" font-size="12" font-weight="bold" font-family="monospace">50.0% (2語並び 44.7% / 総合 61.6%!)</text>

                    <text x="16" y="138" fill="var(--primary)" font-size="12" font-weight="bold">④ 未知冊子丸ごと隔離・全単語</text>
                    <rect x="265" y="124" width="12" height="18" rx="4" fill="var(--primary)" />
                    <text x="285" y="138" fill="var(--primary)" font-size="12" font-weight="bold" font-family="monospace">50.7% (AUC 0.5283! 総合 62.7%→58.1%)</text>

                    <text x="16" y="166" fill="var(--foreground)" font-size="12" font-weight="bold">⑤ 全手稿35,830語 (C10c-Unified)</text>
                    <rect x="265" y="152" width="195" height="18" rx="4" fill="var(--primary)" opacity="0.85" />
                    <text x="468" y="166" fill="var(--foreground)" font-size="12" font-family="monospace">63.9% (単語 55.3% / ラベル 48.1%)</text>

                    <text x="16" y="194" fill="var(--error)" font-size="12" font-weight="bold">⑥ 頭文字＋語尾の枠のみ (語幹消去)</text>
                    <rect x="265" y="180" width="265" height="18" rx="4" fill="var(--error)" opacity="0.85" />
                    <text x="538" y="194" fill="var(--error)" font-size="12" font-weight="bold" font-family="monospace">68.9% (残り差の正体は枠のページ揺れ!)</text>

                    <text x="16" y="220" fill="var(--muted-foreground)" font-size="12">※異なり語数も 7,956語（本物 7,886語・誤差わずか 0.89%！）でピタリ一致。</text>
                  </svg>
                </div>
              </div>

              <!-- Interactive v7.0r Audit Switcher -->
              <div class="rounded-xl border border-[var(--border)] bg-[var(--content)] p-3 space-y-2">
                <div class="flex flex-wrap items-center justify-between gap-2">
                  <span class="text-xs font-extrabold text-[var(--foreground)]">第14号・Carbon査読4大チェック切り替えカード</span>
                  <div class="flex flex-wrap gap-1.5">
                    <button type="button" data-rk="c10c" class="v70r-btn px-2.5 py-1 rounded text-xs font-bold bg-[var(--primary)] text-[var(--primary-foreground)] cursor-pointer">C10c 単語50.7%実証</button>
                    <button type="button" data-rk="morph" class="v70r-btn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">活用暗号と1文字正規化</button>
                    <button type="button" data-rk="q20" class="v70r-btn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">星印レシピ273段落</button>
                    <button type="button" data-rk="pow" class="v70r-btn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">24〜40話題の限界</button>
                  </div>
                </div>
                <div id="v70r_card" class="rounded-lg border border-[var(--border)] bg-[var(--card)] p-2.5 text-xs space-y-1"></div>
              </div>
            </section>"""

    photos = [
        ("f1r", "本物の手稿 f1r：書き手1の薬草95頁では C10c-HL の単語見分け率がちょうど 50.0%（完全コイントス）に到達", "写真① f1r：", "短い定番語（y, s, ol, sho, dal）の割合を守るだけで、単語リストからの見分け率が50.0%に！"),
        ("f2r", "本物の手稿 f2r：短い段落最終行(<$>)と絵またぎ行(<->)を除くと、2行隣の文字似通い段差は p=0.1778 で既に消失", "写真② f2r：", "段落内の似通いは1〜2行だけの超短距離エコーであることが厳密対照でも裏付けられた。"),
        ("zoom", "本物の手稿・文字アップ：英語転写では ch や sh は2文字だが手稿では1文字のベンチ記号。1文字単位に直すと語幹共起 Z=+0.66 で完全ゼロ", "写真③ 文字拡大：", "kcho と ko のような手稿1文字違いを除くと、語幹単位でも別冊子の共起は完全に偶然どおり。"),
    ]
    gemini = [
        "「第13号の査読、今回も一切ごまかしナシで穴という穴を全部チェックしたよ！一番ヤバい発見は、第13号で『残りの差は意味の単語じゃなくて <code class=\"font-mono\">y, s, ol, sho, dal</code> みたいな短い定番語が減っちゃうバグだよ』って診断したのを、実際にバグ修正した新モデル <code class=\"font-mono\">C10c-HLI</code> で試した結果なの！」",
        "「なんと意味も辞書も1ミリも足してないのに、短い定番語の枠だけ守ってあげた瞬間、<strong>未知の冊子を丸ごとテストにした単語の見分け率が <code class=\"font-mono\">50.7%</code>（書き手1の薬草95ページではピッタリ <code class=\"font-mono\">50.0%</code>、中くらいの単語も <code class=\"font-mono\">49.8%</code>、珍しい単語も <code class=\"font-mono\">48.0%</code>！）</strong>まで落ちて、完全なコイントスになっちゃったの！単語の種類数も本物 7,886語に対して 7,956語（誤差0.89%）でドンピシャ！」",
        "「さらに第13号で測りきれてなかった<strong>星印レシピ273段落（第20冊子）</strong>も、羊皮紙の見開きシートごとに隔離してテストしたら、ダンテの暗号は <code class=\"font-mono\">Z=+2.78〜+2.99</code> でバッチリ鳴るのに、本物のレシピは <code class=\"font-mono\">Z=+0.46 (p=0.3350)</code> でやっぱりゼロ！ただし話題が40種類以上に細かく分かれて1段落に1〜2語（5%以下）しか出ない超薄いケースだけは統計の網をすり抜けられる（8%＝3〜4語以上なら40話題でも100%見抜ける）っていう限界ラインも正直に確定させたよ！」"
    ]
    audit = [
        ("査読スクリプト：", "<code class=\"font-mono\">audit_v7_0_carbon_review.py</code>（524.0s, <code class=\"font-mono\">SEED=42</code>, exit=0）。"),
        ("原本保護確認：", "<code class=\"font-mono\">ZL3b-n.txt</code> SHA-256 <code class=\"font-mono\">bf5b6d4a...beccafc</code> 完全不変。"),
        ("4つの査読補正：", "①EVA 1記号正規化語幹（Z=+0.66）、②第20冊子見開き隔離（Z=+0.46）、③24〜40話題検出力（8%で100%）、④MCMC 5倍間引き（ρ1=+0.07）。"),
        ("C10c 実証到達点：", "冊子隔離で単語 50.7%（AUC 0.5283）・総合 58.1%、全手稿35,830語で総合 63.9%（単語 55.3%）。")
    ]
    details = """        <div>Audit Script: audit_v7_0_carbon_review.py | Log: logs/run_v7_0_carbon_audit.log (524.0s, SEED=42, exit=0)</div>
        <div class="font-bold text-[var(--foreground)] mt-2">[AUDIT 1A, 1C &amp; 2] 活用保持暗号・EVA 1記号正規化・第20冊子レシピ見開き隔離・5倍間引きMCMC一覧</div>
        <table class="w-full text-left border-collapse mt-1">
          <thead><tr class="border-b border-[var(--border)] text-[var(--foreground)]"><th class="py-1 pr-2">検証区分・対象コーパス</th><th class="pr-2">比較単位・設定</th><th class="pr-2">Lock-1 / 頁間 Z (p)</th><th class="pr-2">Lock-2 冊子 Z (p)</th><th>Lock-3 頁内 Z (p)</th></tr></thead>
          <tbody>
            <tr class="border-b border-[var(--border)]/40"><td class="py-1 pr-2">REAL Voynich (ALL)</td><td class="pr-2">ASCII別語幹 (kcho/ko混入)</td><td class="pr-2">+1.92 (0.0200)</td><td class="pr-2">+1.92 (0.0533)</td><td>+0.98 (0.1733)</td></tr>
            <tr class="border-b border-[var(--border)]/40 text-[var(--primary)] font-bold"><td class="py-1 pr-2">REAL Voynich (ALL)</td><td class="pr-2">EVA 1記号別語幹 (Deep 60/5)</td><td class="pr-2">+0.61 (0.2867)</td><td class="pr-2">+0.50 (0.2867)</td><td>+0.78 (0.2400)</td></tr>
            <tr class="border-b border-[var(--border)]/40 text-[var(--primary)] font-bold"><td class="py-1 pr-2">REAL Voynich (ALL)</td><td class="pr-2">別語幹単語 (Deep 60/5, ρ1=.07)</td><td class="pr-2">+0.43 (0.3467)</td><td class="pr-2">+0.59 (0.2200)</td><td>+1.99 (0.0267)</td></tr>
            <tr class="border-b border-[var(--border)]/40 text-[var(--success)] font-bold"><td class="py-1 pr-2">Dante 活用保持暗号 (Ctrl+)</td><td class="pr-2">EVA 1記号別語幹</td><td class="pr-2">+3.92 (0.0067)</td><td class="pr-2">+3.95 (0.0067)</td><td>+1.96 (0.0333)</td></tr>
            <tr class="border-b border-[var(--border)]/40 text-[var(--primary)] font-bold"><td class="py-1 pr-2">REAL 第20冊子レシピ (273段落)</td><td class="pr-2">見開き隔離・別語幹単語</td><td class="pr-2">+0.46 (0.3350)</td><td class="pr-2">（単一冊子内）</td><td>+1.45 (0.1050)</td></tr>
            <tr class="border-b border-[var(--border)]/40"><td class="py-1 pr-2">REAL 第20冊子レシピ (273段落)</td><td class="pr-2">見開き隔離・EVA 1記号別語幹</td><td class="pr-2">+1.13 (0.1500)</td><td class="pr-2">（単一冊子内）</td><td>+0.98 (0.2050)</td></tr>
            <tr class="border-b border-[var(--border)]/40 text-[var(--success)] font-bold"><td class="py-1 pr-2">Dante 活用暗号・第20冊子 (Ctrl+)</td><td class="pr-2">見開き隔離・EVA 1記号別語幹</td><td class="pr-2">+2.99 (0.0050)</td><td class="pr-2">（単一冊子内）</td><td>+2.27 (0.0100)</td></tr>
            <tr class="text-[var(--warning)] font-bold"><td class="py-1 pr-2">40話題 Zipf注入 (A/B別)</td><td class="pr-2">5.0% → 8.0% 注入</td><td class="pr-2">+0.47 → +11.50 (100%)</td><td class="pr-2">+0.38 → +12.23 (100%)</td><td>-0.24 → +8.96 (100%)</td></tr>
          </tbody>
        </table>
        <div class="font-bold text-[var(--foreground)] mt-3">[AUDIT 3] 短い定番語保護＋安全語尾 C10c-HLI の見分け率比較（対称クロスフィット）</div>
        <table class="w-full text-left border-collapse mt-1">
          <thead><tr class="border-b border-[var(--border)] text-[var(--foreground)]"><th class="py-1 pr-2">評価ベンチマーク / 特徴パーツ</th><th class="pr-2">C9c-HLI (v6.3 基準)</th><th class="pr-2">C10c-HLI (今回実証)</th><th>変化幅 (Acc / AUC)</th></tr></thead>
          <tbody>
            <tr class="border-b border-[var(--border)]/40 text-[var(--success)] font-bold"><td class="py-1 pr-2">未知冊子隔離 P_body・全単語 (word)</td><td class="pr-2">57.8% / 0.6090</td><td class="pr-2">50.7% / 0.5283</td><td>-7.1% / -0.0807 ★</td></tr>
            <tr class="border-b border-[var(--border)]/40 text-[var(--primary)] font-bold"><td class="py-1 pr-2">未知冊子隔離 P_body・総合 (comb)</td><td class="pr-2">62.7% / 0.7202</td><td class="pr-2">58.1% / 0.6639</td><td>-4.6% / -0.0563 ★</td></tr>
            <tr class="border-b border-[var(--border)]/40 text-[var(--success)] font-bold"><td class="py-1 pr-2">5x2 中頻度語のみ (Rank 101..1000)</td><td class="pr-2">55.9% / 0.5827</td><td class="pr-2">49.8% / 0.5481</td><td>-6.1% / -0.0346 ★</td></tr>
            <tr class="border-b border-[var(--border)]/40 text-[var(--success)] font-bold"><td class="py-1 pr-2">5x2 珍しい単語のみ (Rank &gt; 1000)</td><td class="pr-2">51.0% / 0.5307</td><td class="pr-2">48.0% / 0.4877</td><td>-2.9% / -0.0430 ★</td></tr>
            <tr class="border-b border-[var(--border)]/40"><td class="py-1 pr-2">5x2 全表層単語 (word)</td><td class="pr-2">60.8% / 0.7120</td><td class="pr-2">53.4% / 0.6588</td><td>-7.4% / -0.0532</td></tr>
            <tr class="border-b border-[var(--border)]/40"><td class="py-1 pr-2">5x2 総合 (word + bi + char3)</td><td class="pr-2">68.4% / 0.7659</td><td class="pr-2">63.7% / 0.7356</td><td>-4.7% / -0.0303</td></tr>
            <tr class="text-[var(--error)] font-bold"><td class="py-1 pr-2">5x2 頭文字＋語尾の枠のみ (語幹消去)</td><td class="pr-2">68.1% / 0.7704</td><td class="pr-2">68.9% / 0.7708</td><td>+0.7% / +0.0004 (残差の正体)</td></tr>
          </tbody>
        </table>"""

    body = wrap_broadsheet(header, left, sidebar_photos(photos), gemini, audit, "調査データ控え（v7.0r Carbon査読ログ・1対1一致表）を開く", details)

    script = """    (function () {
      const V70R_DATA = {
        c10c: {
          ttl: '[AUDIT 3] 短い定番語保護＋安全語尾モデル C10c-HLI による直接実証',
          m1: '冊子隔離単語: 50.7% ★', m2: '薬草95頁単語: 50.0% ★', m3: '中頻度語: 49.8% ★', m4: '異なり語数: 7,956 (実7,886)',
          desc: '意味や話題を一切追加せず、短い定番語（y, s, ol, sho, dal）の確率枠を固定し未出現4文字語尾を止めただけで、単語からの見分け率は50%（完全コイントス）に到達。残る約8〜13%の差はページごとの「頭文字＋語尾の枠バランス（68.9%）」だけと証明された。'
        },
        morph: {
          ttl: '[AUDIT 1A-1B] ダンテ活用保持暗号 vs 手稿の1文字（EVA 1記号）正規化語幹',
          m1: '本物1記号芯: Z=+0.66', m2: '冊子ロック: Z=+0.54', m3: '頁内ロック: Z=+0.71', m4: 'ダンテ活用暗号: Z=+3.92',
          desc: '語尾が毎回変わるダンテ活用暗号は Z=+3.92 (p=0.0067) で全ロック検出。一方、英語表記の ch/sh（手稿では1文字）による1文字差ペア（kcho/ko 等）を正規化すると、本物は Top-50〜Top-1000 まで一貫して有意差ゼロ。'
        },
        q20: {
          ttl: '[AUDIT 1C] 第20冊子・星印レシピ273段落（23ページ）の羊皮紙見開き隔離テスト',
          m1: 'レシピ単語: Z=+0.46', m2: 'レシピ語幹: Z=+1.13', m3: 'ダンテ単語: Z=+2.78 ★', m4: 'ダンテ活用: Z=+2.99 ★',
          desc: '第13号の冊子単位分割では1冊に固まって検出力がなかった星印レシピを、物理的な羊皮紙シート（見開き $B）単位で5分割隔離。陽性対照が Z=+2.78〜+2.99 で鳴る同じ条件で、本物の星印レシピは完全に偶然どおり（p=0.15〜0.34）。'
        },
        pow: {
          ttl: '[AUDIT 1D & 2 & 4] 24〜40話題での検出力ライン再校正 ＆ シャッフル5倍間引き監査',
          m1: '40話題5%: Z=+0.47 (33%)', m2: '40話題8%: Z=+11.50 (100%)', m3: '5倍間引きρ1: +0.069', m4: '厳密2行隣段差: p=0.1778',
          desc: '言語A/B別・頻度偏り付きの40話題では、5%（1段落2語以下）は検出力不足になるが、8%（1段落3〜4語）以上なら100%検出可能。5倍間引きCurveball（805回交換）でも Z=+0.43〜+0.61 でゼロ判定は盤石。'
        }
      };
      function renderV70R(k) {
        const d = V70R_DATA[k];
        document.getElementById('v70r_card').innerHTML = `
          <div class="font-extrabold text-[var(--primary)]">${d.ttl}</div>
          <div class="grid grid-cols-2 sm:grid-cols-4 gap-2 my-1.5 font-mono">
            <div><strong>${d.m1}</strong></div>
            <div><strong>${d.m2}</strong></div>
            <div><strong>${d.m3}</strong></div>
            <div><strong>${d.m4}</strong></div>
          </div>
          <div class="text-[var(--muted-foreground)] leading-relaxed">${d.desc}</div>
        `;
      }
      document.querySelectorAll('.v70r-btn').forEach((btn) => {
        btn.addEventListener('click', () => {
          document.querySelectorAll('.v70r-btn').forEach((b) => {
            b.className = 'v70r-btn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer';
          });
          btn.className = 'v70r-btn px-2.5 py-1 rounded text-xs font-bold bg-[var(--primary)] text-[var(--primary-foreground)] cursor-pointer';
          renderV70R(btn.dataset.rk);
        });
      });
      renderV70R('c10c');
    })();"""

    return {"id": "v7_0_review", "filename": "voynich_news_v7_0_review.html", "title": "ヴォイニッチ検証新聞 第14号｜Phase v7.0r Carbon第三者査読＆C10c単語50.7%実証特集", "prefix": "v70r_", "body": body, "script": script}


def build_plain_special() -> Dict[str, str]:
    header = masthead(
        15,
        "特別総集編｜専門知識ゼロで読める大調査スペシャル",
        "日曜1面大型特集｜全226ページ・3万5,830語をコンピュータで丸ごと調べたら何がわかったのか？",
        "600年誰も読めなかった「謎の絵入り手稿」の正体に大接近！<br class=\"hidden sm:inline\" />文字を変えていたのは「絵の意味」ではなく「ペンを置く場所」だった",
        "植物や星座や薬ツボの不思議なカラーイラストと、世界中の誰も読めない謎の文字でびっしり埋め尽くされた600年前の本「ヴォイニッチ手稿」。<strong>「これって未解読の外国語や暗号なの？ それとも意味はないけど本物っぽく見えるルールで書かれたフェイクなの？」</strong>――この最大の謎を解き明かすため、手稿に書かれた全3万5,830語と絵の位置データを丸ごと徹底調査！専門用語や難しい数式をいっさい使わずに、<strong>これまでに判明した4つの驚きの事実と、まだ残されている謎の境界線</strong>を一挙公開する。"
    )

    left = """            <!-- SCOOP 1: HOW .TXT KNOWS WHERE THE DRAWINGS ARE -->
            <section class="space-y-3 border-b border-[var(--border)] pb-5">
              <div class="flex items-center gap-2">
                <span class="px-2 py-0.5 text-xs font-bold rounded bg-[var(--primary)] text-[var(--primary-foreground)]">スクープ ①｜調査の舞台裏</span>
                <h2 class="news-serif text-lg sm:text-xl font-black">テキストデータ（.txt）なのに、なぜ「絵のすぐ横」がわかる？ 1文字単位で刻まれた「3つの秘密マーク」</h2>
              </div>
              <p class="text-xs sm:text-sm leading-relaxed">
                今回の調査で使った公式テキストデータ（<code class="font-mono">ZL3b-n.txt</code>）は、ただ文字を書き起こしただけのメモ帳ではない。世界中の研究者が実物の写真と照らし合わせて、<strong>「どこから段落が始まるか」「どこで草や人物の絵が行を横切っているか」「どれが絵の横にポツンと書かれた名前ラベルか」</strong>を専用の目印つきで記録した「手稿の精密な設計図」なのだ！
              </p>

              <!-- SVG 1: Visual Map of a Voynich Page vs .txt Tags -->
              <div class="rounded-xl border border-[var(--border)] bg-[var(--content)] p-3 space-y-2">
                <div class="text-xs font-extrabold text-[var(--foreground)]">図解① 羊皮紙のページと .txt データの「3つの目印」がピタッと重なるしくみ</div>
                <div class="w-full overflow-x-auto">
                  <svg viewBox="0 0 740 218" class="w-full min-w-[580px] h-auto" role="img" aria-label="手稿ページのレイアウトとテキストデータの3つの目印の対応図">
                    <rect x="0" y="0" width="740" height="218" rx="10" fill="var(--card)" />

                    <!-- Left: Simulated Manuscript Page -->
                    <rect x="16" y="16" width="336" height="186" rx="8" fill="var(--content)" stroke="var(--border)" stroke-width="1.5" />
                    <text x="28" y="36" fill="var(--foreground)" font-size="13" font-weight="bold">実物のページ上の配置イメージ</text>

                    <!-- Paragraph start badge -->
                    <rect x="28" y="48" width="56" height="22" rx="4" fill="var(--primary)" />
                    <text x="34" y="63" fill="var(--primary-foreground)" font-size="12" font-weight="bold" font-family="monospace">&lt;%&gt;開始</text>
                    <rect x="90" y="52" width="106" height="14" rx="3" fill="var(--border)" />
                    <text x="95" y="63" fill="var(--foreground)" font-size="12" font-family="monospace">qokeedy ...</text>

                    <!-- Plant illustration cutting through middle -->
                    <ellipse cx="222" cy="112" rx="30" ry="56" fill="var(--success)" opacity="0.18" stroke="var(--success)" stroke-width="2" />
                    <line x1="222" y1="62" x2="222" y2="178" stroke="var(--success)" stroke-width="3" />
                    <text x="203" y="114" fill="var(--success)" font-size="12" font-weight="bold">草の絵</text>

                    <!-- Interrupted lines with <-> and post-drawing o-/ot- words -->
                    <rect x="28" y="82" width="154" height="16" rx="3" fill="var(--border)" opacity="0.65" />
                    <text x="33" y="94" fill="var(--foreground)" font-size="12" font-family="monospace">... qokeedy.ror</text>
                    <rect x="258" y="80" width="82" height="20" rx="4" fill="var(--warning)" opacity="0.25" stroke="var(--warning)" stroke-width="1.5" />
                    <text x="264" y="94" fill="var(--foreground)" font-size="12" font-weight="bold" font-family="monospace">oteedy!</text>

                    <rect x="28" y="110" width="154" height="16" rx="3" fill="var(--border)" opacity="0.65" />
                    <text x="33" y="122" fill="var(--foreground)" font-size="12" font-family="monospace">... oty.olor</text>
                    <rect x="258" y="108" width="82" height="20" rx="4" fill="var(--warning)" opacity="0.25" stroke="var(--warning)" stroke-width="1.5" />
                    <text x="264" y="122" fill="var(--foreground)" font-size="12" font-weight="bold" font-family="monospace">otchy!</text>

                    <rect x="28" y="138" width="154" height="16" rx="3" fill="var(--border)" opacity="0.65" />
                    <text x="33" y="150" fill="var(--foreground)" font-size="12" font-family="monospace">... okedy.chedy</text>
                    <rect x="258" y="136" width="82" height="20" rx="4" fill="var(--warning)" opacity="0.25" stroke="var(--warning)" stroke-width="1.5" />
                    <text x="264" y="150" fill="var(--foreground)" font-size="12" font-weight="bold" font-family="monospace">otedy!</text>

                    <!-- Leaf label @Lp -->
                    <rect x="256" y="168" width="84" height="22" rx="4" fill="var(--error)" opacity="0.18" stroke="var(--error)" stroke-width="1.5" />
                    <text x="262" y="183" fill="var(--error)" font-size="12" font-weight="bold" font-family="monospace">@Lp: ytoail</text>

                    <!-- Right: Explanation of the 3 markers -->
                    <text x="372" y="36" fill="var(--foreground)" font-size="13" font-weight="bold">.txt に埋め込まれた3つの秘密マーク</text>

                    <rect x="372" y="48" width="352" height="44" rx="6" fill="var(--content)" stroke="var(--primary)" stroke-width="1.5" />
                    <text x="382" y="66" fill="var(--primary)" font-size="12" font-weight="bold">① &lt;%&gt; と &lt;$&gt;（段落の始まりと終わり）</text>
                    <text x="382" y="84" fill="var(--muted-foreground)" font-size="12">どこで話の塊（全705段落）が切れるかが1語単位でわかる</text>

                    <rect x="372" y="102" width="352" height="44" rx="6" fill="var(--content)" stroke="var(--warning)" stroke-width="1.5" />
                    <text x="382" y="120" fill="var(--warning)" font-size="12" font-weight="bold">② &lt;-&gt;（行の途中で絵を飛び越えた印！）</text>
                    <text x="382" y="138" fill="var(--muted-foreground)" font-size="12">絵のすぐ左の単語と「絵のすぐ右の再開1語目」を直接比較できる</text>

                    <rect x="372" y="156" width="352" height="44" rx="6" fill="var(--content)" stroke="var(--error)" stroke-width="1.5" />
                    <text x="382" y="174" fill="var(--error)" font-size="12" font-weight="bold">③ @Lp・@Lc・@Cc（葉っぱ・薬ツボの名前・円周文字）</text>
                    <text x="382" y="192" fill="var(--muted-foreground)" font-size="12">本文（31,893語）と絵の名前（1,034語）を完璧に切り分けられる</text>
                  </svg>
                </div>
              </div>

              <!-- Interactive Raw .txt Explorer -->
              <div class="rounded-xl border-2 border-[var(--primary)]/40 bg-[var(--content)] p-3 space-y-2">
                <div class="flex flex-wrap items-center justify-between gap-2">
                  <span class="text-xs font-extrabold text-[var(--primary)]">★ 体験コーナー①：本物の .txt データを覗いてみよう！（ボタンを押すと実物行を表示）</span>
                  <div class="flex flex-wrap gap-1.5">
                    <button type="button" data-tk="f76v" class="vps-tbtn px-2.5 py-1 rounded text-xs font-bold bg-[var(--primary)] text-[var(--primary-foreground)] cursor-pointer">① 絵をまたぐ瞬間 (f76v)</button>
                    <button type="button" data-tk="f2r" class="vps-tbtn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">② 草の絵と葉っぱ名 (f2r)</button>
                    <button type="button" data-tk="f106r" class="vps-tbtn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">③ 星印のレシピ段落 (f106r)</button>
                  </div>
                </div>
                <div id="vps_txt_box" class="rounded-lg border border-[var(--border)] bg-[var(--card)] p-3 text-xs space-y-2"></div>
              </div>
            </section>

            <!-- SCOOP 2: LABELS NEVER APPEAR IN TEXT, YET DRAWING EDGE CHANGES SPELLING -->
            <section class="space-y-3 border-b border-[var(--border)] pb-5">
              <div class="flex items-center gap-2">
                <span class="px-2 py-0.5 text-xs font-bold rounded bg-[var(--error)] text-[var(--primary-foreground)]">スクープ ②｜絵と文字の逆転劇</span>
                <h2 class="news-serif text-lg sm:text-xl font-black">絵の名前は本文にまったく出てこない！なのに「絵のすぐ右から書き始めるとき」だけ最初の文字が変身する</h2>
              </div>
              <p class="text-xs sm:text-sm leading-relaxed">
                ふつうの植物図鑑や薬の解説書なら、イラストの横に「タンポポ」と名前が書いてあれば、すぐ横の説明文にも「タンポポの根は〜」と出てくるはずだ。ところが手稿全体を調べると、<strong>絵の横に書かれた名前（たとえば <code class="font-mono">okary</code> や <code class="font-mono">ytoail</code>）は、同じページの本文にも、隣のページにも、巻末のレシピにも出てこない</strong>（薬ツボの名前にいたっては <strong>94.3%</strong> が本文に一度も登場しない使い捨て単語！）。
              </p>

              <!-- SVG 2: Normal Book vs Voynich + qo- Staircase -->
              <div class="rounded-xl border border-[var(--border)] bg-[var(--content)] p-3 space-y-2">
                <div class="text-xs font-extrabold text-[var(--foreground)]">図解② 絵の「中身」とは無関係なのに、絵の「輪郭のすぐ横」から書くときだけ qo- が消えて o- に切り替わる！</div>
                <div class="w-full overflow-x-auto">
                  <svg viewBox="0 0 740 214" class="w-full min-w-[580px] h-auto" role="img" aria-label="絵に近づくほどqo始まりの単語が階段状に消えるグラフ">
                    <rect x="0" y="0" width="740" height="214" rx="10" fill="var(--card)" />
                    <text x="16" y="24" fill="var(--foreground)" font-size="13" font-weight="bold">定番の「qo-」で始まる単語（qokedy など）が出る割合を、ペンを置く場所ごとに比べると…</text>

                    <!-- Row 1: Normal Line Interior -->
                    <text x="16" y="58" fill="var(--foreground)" font-size="12" font-weight="bold">① ふつうの行の途中（絵なし）</text>
                    <rect x="255" y="44" width="292" height="20" rx="4" fill="var(--primary)" />
                    <text x="556" y="58" fill="var(--primary)" font-size="12" font-weight="bold" font-family="monospace">16.2%（約6語に1語が qo-！）</text>

                    <!-- Row 2: Immediately After <-> -->
                    <text x="16" y="94" fill="var(--warning)" font-size="12" font-weight="bold">② 行の途中で絵をまたいだ直後 (&lt;-&gt;)</text>
                    <rect x="255" y="80" width="61" height="20" rx="4" fill="var(--warning)" />
                    <text x="325" y="94" fill="var(--warning)" font-size="12" font-weight="bold" font-family="monospace">3.4% に激減！（代わりに o-/ot-/ok- が急増）</text>

                    <!-- Row 3: Circular / Radial -->
                    <text x="16" y="130" fill="var(--foreground)" font-size="12">③ 丸い円や太陽図のフチの文字</text>
                    <rect x="255" y="116" width="48" height="20" rx="4" fill="var(--error)" opacity="0.8" />
                    <text x="312" y="130" fill="var(--foreground)" font-size="12" font-family="monospace">2.7%（ここも o-/ok-/ot- だらけ）</text>

                    <!-- Row 4: Standalone Labels -->
                    <text x="16" y="166" fill="var(--error)" font-size="12" font-weight="bold">④ 植物・薬ツボ・星座の名前ラベル</text>
                    <rect x="255" y="152" width="15" height="20" rx="4" fill="var(--error)" />
                    <text x="279" y="166" fill="var(--error)" font-size="12" font-weight="bold" font-family="monospace">0.8%（qo- はほぼ絶滅し o- 専用形に！）</text>

                    <text x="16" y="198" fill="var(--muted-foreground)" font-size="12">⇒ 書き手は「何の草か（意味）」ではなく、「絵の線に接した場所からペンを書き始めるか（見た目）」で文字を変えている！</text>
                  </svg>
                </div>
              </div>
            </section>

            <!-- SCOOP 3: NO RECURRING TOPIC WORD PAIRS IN 705 PARAGRAPHS OR 273 RECIPES -->
            <section class="space-y-3 border-b border-[var(--border)] pb-5">
              <div class="flex items-center gap-2">
                <span class="px-2 py-0.5 text-xs font-bold rounded bg-[var(--warning)] text-[var(--primary-foreground)]">スクープ ③｜秘密のレシピ大捜索</span>
                <h2 class="news-serif text-lg sm:text-xl font-black">「本文だけで薬のレシピが書いてある説」を検証！別の冊子でもセットで出る「話題の単語コンビ」を探した結果…</h2>
              </div>
              <p class="text-xs sm:text-sm leading-relaxed">
                もし本文に「熱さましの煎じ薬」「胃薬の作り方」のような話題があるなら、たとえ未解読の外国語や暗号で書かれていても、<strong>同じ話題の段落には「お湯」と「煮る」のような同じ単語コンビが、別の冊子でもセットで何回も出てくる</strong>はずだ。実際にイタリア語の古典（ダンテ『神曲』）をヴォイニッチ風の暗号に変えて混ぜてみると、語尾が毎回変わる暗号でもコンピュータは「いつも一緒に出る単語コンビ！」を一発で見つけ出した。
              </p>

              <!-- SVG 3: Topic Word Combo Search -->
              <div class="rounded-xl border border-[var(--border)] bg-[var(--content)] p-3 space-y-2">
                <div class="text-xs font-extrabold text-[var(--foreground)]">図解③ 別の冊子の段落でもセットで現れる「単語コンビ」はあるか？（全705段落 ＆ 巻末の星印レシピ273段落）</div>
                <div class="w-full overflow-x-auto">
                  <svg viewBox="0 0 740 198" class="w-full min-w-[560px] h-auto" role="img" aria-label="話題の単語コンビ捜索の比較図">
                    <rect x="0" y="0" width="740" height="198" rx="10" fill="var(--card)" />

                    <!-- Box 1: Real Book -->
                    <rect x="14" y="14" width="228" height="142" rx="8" fill="var(--content)" stroke="var(--primary)" stroke-width="2" />
                    <text x="26" y="36" fill="var(--primary)" font-size="13" font-weight="bold">① 本物の手稿（全705段落）</text>
                    <text x="26" y="60" fill="var(--foreground)" font-size="12">実際に出た回数：<strong>854回</strong></text>
                    <text x="26" y="80" fill="var(--muted-foreground)" font-size="12">デタラメ混ぜの偶然：<strong>844回</strong></text>
                    <text x="26" y="106" fill="var(--primary)" font-size="12" font-weight="bold">⇒ 偶然とほぼ同じ（差ゼロ！）</text>
                    <text x="26" y="128" fill="var(--muted-foreground)" font-size="12">※一緒に出るのは okol と olol の</text>
                    <text x="26" y="144" fill="var(--muted-foreground)" font-size="12">ような1文字違いの似た単語だけ</text>

                    <!-- Box 2: Starred Recipes 273 -->
                    <rect x="256" y="14" width="228" height="142" rx="8" fill="var(--content)" stroke="var(--primary)" stroke-width="1.5" />
                    <text x="268" y="36" fill="var(--primary)" font-size="13" font-weight="bold">② 巻末・星印レシピ273段落</text>
                    <text x="268" y="60" fill="var(--foreground)" font-size="12">羊皮紙シートごとに丸ごと</text>
                    <text x="268" y="80" fill="var(--foreground)" font-size="12">隔離してレシピ同士を比較！</text>
                    <text x="268" y="106" fill="var(--primary)" font-size="12" font-weight="bold">⇒ ここも単語コンビはゼロ！</text>
                    <text x="268" y="128" fill="var(--muted-foreground)" font-size="12">※語尾変化を剥がして中心の文字</text>
                    <text x="268" y="144" fill="var(--muted-foreground)" font-size="12">だけで比べても完全に偶然どおり</text>

                    <!-- Box 3: Positive Controls -->
                    <rect x="498" y="14" width="228" height="142" rx="8" fill="var(--content)" stroke="var(--success)" stroke-width="2" />
                    <text x="510" y="36" fill="var(--success)" font-size="13" font-weight="bold">③ 比較：意味のある暗号本</text>
                    <text x="510" y="60" fill="var(--success)" font-size="12" font-weight="bold">・ダンテ1対1暗号：くっきり検出！</text>
                    <text x="510" y="82" fill="var(--success)" font-size="12" font-weight="bold">・語尾が変わる暗号：くっきり検出！</text>
                    <text x="510" y="106" fill="var(--foreground)" font-size="12">・1段落45語に話題語を<strong>3〜4語</strong></text>
                    <text x="510" y="124" fill="var(--foreground)" font-size="12">混ぜた実験：<strong>40話題でも100%発見！</strong></text>
                    <text x="510" y="144" fill="var(--muted-foreground)" font-size="12">⇒ 意味コンビがあれば必ず鳴る！</text>

                    <text x="16" y="180" fill="var(--muted-foreground)" font-size="12">※段落の中で似ているのは「直前1〜2行に書いた単語を1文字だけ変えてもう一回書くエコー」だけで、3行離れると消えてしまう。</text>
                  </svg>
                </div>
              </div>
            </section>

            <!-- SCOOP 4: ZERO-MEANING COMPUTER SIMULATION BEATS AI DETECTIVE -->
            <section class="space-y-3">
              <div class="flex items-center gap-2">
                <span class="px-2 py-0.5 text-xs font-bold rounded bg-[var(--success)] text-[var(--primary-foreground)]">スクープ ④｜究極の再現実験</span>
                <h2 class="news-serif text-lg sm:text-xl font-black">意味も辞書もゼロ！「4つの見た目ルール」だけでコンピュータが書いた文章、ついに見破りAIの正解率が 50.7%（あてずっぽう）に！</h2>
              </div>
              <p class="text-xs sm:text-sm leading-relaxed">
                「じゃあ意味なしで、どうやって3万5千語も本物っぽい文章を書いたの？」を確かめるため、コンピュータに<strong>単語の意味はいっさい教えず、手稿で見つかった「4つの書き方のクセ」だけ</strong>で未知の冊子の文章を自動作成させ、見破りAIと対決させた！
              </p>

              <!-- SVG 4: 4 Rules + AI Detective 50% Coin-Flip Meter -->
              <div class="rounded-xl border border-[var(--border)] bg-[var(--content)] p-3 space-y-2">
                <div class="text-xs font-extrabold text-[var(--foreground)]">図解④ 意味ゼロの「4つの手癖ルール」と、見破りAIとのガチンコ対決結果（50%＝コイン投げと同じで見分け不能！）</div>
                <div class="w-full overflow-x-auto">
                  <svg viewBox="0 0 740 236" class="w-full min-w-[580px] h-auto" role="img" aria-label="4つの手癖ルールと見破りAI正解率50パーセント到達グラフ">
                    <rect x="0" y="0" width="740" height="236" rx="10" fill="var(--card)" />

                    <!-- Top strip: 4 Visual Rules -->
                    <rect x="14" y="12" width="712" height="46" rx="6" fill="var(--content)" stroke="var(--border)" stroke-width="1" />
                    <text x="24" y="30" fill="var(--primary)" font-size="12" font-weight="bold">コンピュータに教えた4つの見た目ルール（辞書・意味ゼロ）：</text>
                    <text x="24" y="48" fill="var(--foreground)" font-size="12">①段落先頭だけ背高文字 ｜ ②絵の横は o- 始まり ｜ ③直前の単語を1文字変えて響かせる ｜ ④短い定番語(y, ol, sho)の割合を守る</text>

                    <!-- 50% Coin-flip line -->
                    <line x1="275" y1="68" x2="275" y2="206" stroke="var(--success)" stroke-dasharray="4 3" stroke-width="2" />
                    <text x="280" y="80" fill="var(--success)" font-size="12" font-weight="bold">50.0% ライン（あてずっぽう＝本物と見分けがつかない！）</text>

                    <!-- Bars -->
                    <text x="16" y="104" fill="var(--success)" font-size="12" font-weight="bold">珍しい単語だけで見破れる？</text>
                    <rect x="267" y="90" width="12" height="18" rx="4" fill="var(--success)" />
                    <text x="287" y="104" fill="var(--success)" font-size="12" font-weight="bold" font-family="monospace">48.0%（完全に見分け不能！）</text>

                    <text x="16" y="130" fill="var(--success)" font-size="12" font-weight="bold">中くらいの単語で見破れる？</text>
                    <rect x="271" y="116" width="10" height="18" rx="4" fill="var(--success)" />
                    <text x="289" y="130" fill="var(--success)" font-size="12" font-weight="bold" font-family="monospace">49.8%（完全に見分け不能！）</text>

                    <text x="16" y="156" fill="var(--success)" font-size="12" font-weight="bold">薬草95ページの全単語では？</text>
                    <rect x="275" y="142" width="8" height="18" rx="4" fill="var(--success)" />
                    <text x="291" y="156" fill="var(--success)" font-size="12" font-weight="bold" font-family="monospace">50.0%（ピッタリあてずっぽう！）</text>

                    <text x="16" y="182" fill="var(--primary)" font-size="12" font-weight="bold">別の冊子の全単語・語順では？</text>
                    <rect x="275" y="168" width="12" height="18" rx="4" fill="var(--primary)" />
                    <text x="295" y="182" fill="var(--primary)" font-size="12" font-weight="bold" font-family="monospace">単語 50.7% ／ 2語の並び順 47.5%！</text>

                    <text x="16" y="208" fill="var(--warning)" font-size="12" font-weight="bold">文字のクセまで全部まとめた総合</text>
                    <rect x="275" y="194" width="113" height="18" rx="4" fill="var(--warning)" />
                    <text x="396" y="208" fill="var(--foreground)" font-size="12" font-family="monospace">58.1%（残る約8%の差は頭文字と語尾のページごとの好み）</text>

                    <text x="16" y="228" fill="var(--muted-foreground)" font-size="12">※登場する単語の種類数も、本物 7,886種類 に対してコンピュータ再現 7,956種類（誤差1%未満）でピタリと一致！</text>
                  </svg>
                </div>
              </div>

              <!-- Interactive Final Judge Panel -->
              <div class="rounded-xl border-2 border-[var(--success)]/40 bg-[var(--content)] p-3 space-y-2">
                <div class="flex flex-wrap items-center justify-between gap-2">
                  <span class="text-xs font-extrabold text-[var(--foreground)]">★ 体験コーナー②：じゃあ「100%意味ゼロ」って決まったの？ 最終ジャッジ切り替え</span>
                  <div class="flex flex-wrap gap-1.5">
                    <button type="button" data-jk="sure" class="vps-jbtn px-2.5 py-1 rounded text-xs font-bold bg-[var(--primary)] text-[var(--primary-foreground)] cursor-pointer">① いま確実に言える結論</button>
                    <button type="button" data-jk="rem1" class="vps-jbtn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">② まだ残る可能性A（超複雑暗号）</button>
                    <button type="button" data-jk="rem2" class="vps-jbtn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">③ まだ残る可能性B（超うすい話題）</button>
                  </div>
                </div>
                <div id="vps_judge_box" class="rounded-lg border border-[var(--border)] bg-[var(--card)] p-3 text-xs space-y-1.5"></div>
              </div>
            </section>"""

    photos = [
        ("f1r", "本物の手稿 1ページ目（f1r）：絵のない文字だけのページ。各段落の最初の1文字目だけに背の高い飾り文字が置かれている", "写真① 1ページ目（f1r）：", "段落の最初の1語目だけに背の高い文字を置くルールがハッキリ見えるページ。"),
        ("f2r", "本物の手稿 植物ページ（f2r）：真ん中の大きな草の絵を避けて文字が左右に分かれて書かれ、葉の横に名前ラベルが置かれている", "写真② 植物ページ（f2r）：", "草の茎が本文を横切る場所（<->）のすぐ右で、単語の最初の文字が切り替わる！"),
        ("zoom", "本物の手稿 文字の拡大写真：くるっとした o や qo、背の高い文字、直前の単語を1文字だけ変えた似た単語がリズムよく並ぶ", "写真③ 文字のアップ：", "意味の辞書なしで「4つの見た目ルール」だけで単語リストの見分けがつかなくなった。"),
    ]
    gemini = [
        "「アンタ、これならスッキリ読めたかな！？これまでの第1号〜第14号で何百時間もかけて計算してきたことって、実はめちゃくちゃシンプルでワクワクする話なんだよ！」",
        "「ふつうの本なら絶対にあるはずの『絵の名前が横の説明文に出てくる』『同じ話題の段落に同じ単語コンビが出てくる』っていう意味のつながりがどっちもゼロで、逆に『絵の輪郭のすぐ右からペンを書き始めるときだけ <code class=\"font-mono\">qo-</code> をやめて <code class=\"font-mono\">o-</code> に変える』っていう<strong>見た目だけのルール</strong>が本全体を支配してたの！」",
        "「しかもその見た目ルールだけでコンピュータに文章を書かせたら、単語リストでも単語の並び順でもAIが<strong>約50%（あてずっぽう！）</strong>しか当てられなくなっちゃった！『ほぼ手癖とルール書きで出来ている』ってところまで追い詰めたうえで、まだギリギリ残っている2つの抜け道（単語を刻む超複雑暗号と、1段落に1〜2語しか出ない超薄い話題）まで正直に仕分けられたのが今回の大成果だよ！」"
    ]
    audit = [
        ("原本データ無改変：", "アンタから預かった <code class=\"font-mono\">ZL3b-n.txt</code> は1文字も書き換えず読み取り専用で解析。"),
        ("100%同じ結果が出る保証：", "乱数の種（<code class=\"font-mono\">SEED=42</code>）を固定した公開プログラムで、誰でも同じ数字を再現可能。"),
        ("事実と推測の切り分け：", "「今回ゼロだったこと」と「まだ否定しきれない2つの可能性」を混ぜずに明記。"),
        ("詳細ログとの一致：", "下の折りたたみ欄にあるすべての数字は第11号〜第14号の実行ログと1対1で一致。")
    ]
    details = """        <div>対応スクリプト・ログ: analyze_v6_3_route_b_closure.py / analyze_v7_0_residual_cluster_and_topic_gate.py / audit_v7_0_carbon_review.py (SEED=42, exit=0)</div>
        <div class="font-bold text-[var(--foreground)] mt-2">この記事で紹介した全データの正確な計測値控え（研究者・検証用）</div>
        <table class="w-full text-left border-collapse mt-1">
          <thead><tr class="border-b border-[var(--border)] text-[var(--foreground)]"><th class="py-1 pr-2">調べた項目</th><th class="pr-2">本物の手稿の計測値</th><th class="pr-2">比較対象（偶然 または 意味ゼロ再現）</th><th>判定</th></tr></thead>
          <tbody>
            <tr class="border-b border-[var(--border)]/40"><td class="py-1 pr-2">薬ツボの名前ラベル（@Lc）が本文に未登場の割合</td><td class="pr-2">94.3% が本文に一度も出ない</td><td class="pr-2">同ページの本文と一致 0語</td><td>絵の名前と本文のリンクなし</td></tr>
            <tr class="border-b border-[var(--border)]/40 text-[var(--warning)] font-bold"><td class="py-1 pr-2">絵のすぐ右（&lt;-&gt;直後）で qo- 始まりが出る割合</td><td class="pr-2">行の途中 16.24% → 絵の右 3.38%</td><td class="pr-2">円周 2.69% / 名前ラベル 0.77%</td><td>ペンを置く場所で文字が変化</td></tr>
            <tr class="border-b border-[var(--border)]/40 text-[var(--primary)] font-bold"><td class="py-1 pr-2">別冊子の段落でも一緒に出る別単語コンビの回数</td><td class="pr-2">実測 854回（全705段落）</td><td class="pr-2">デタラメ混ぜの平均 844.0回</td><td>偶然どおり（話題コンビなし）</td></tr>
            <tr class="border-b border-[var(--border)]/40"><td class="py-1 pr-2">巻末・星印レシピ273段落（羊皮紙シート隔離）</td><td class="pr-2">実測と偶然の差なし（p=0.3350）</td><td class="pr-2">ダンテ暗号では明確に検出（p=0.0050）</td><td>レシピ段落でもコンビなし</td></tr>
            <tr class="border-b border-[var(--border)]/40 text-[var(--success)] font-bold"><td class="py-1 pr-2">意味ゼロ再現 vs 見破りAI（別冊子の全単語）</td><td class="pr-2">AI正解率 50.7%（薬草95頁 50.0%）</td><td class="pr-2">2語の並び順 47.5% / 珍しい語 48.0%</td><td>単語・語順とも見分け不能</td></tr>
            <tr class="font-bold"><td class="py-1 pr-2">本文に登場する単語の種類数（全31,893語中）</td><td class="pr-2">本物 7,886種類</td><td class="pr-2">意味ゼロ再現 7,956種類（差 0.89%）</td><td>語彙の広がりもピタリ一致</td></tr>
          </tbody>
        </table>"""

    body = wrap_broadsheet(header, left, sidebar_photos(photos), gemini, audit, "調査データ控え（この記事の元になった正確な集計数字を見る）を開く", details)

    script = """    (function () {
      const VPS_TXT = {
        f76v: {
          ttl: '実物データ①：行の途中で絵を飛び越える瞬間（ZL3b-n.txt 4206〜4208行目・f76vページ）',
          raw: [
            '&lt;f76v.3,+P0&gt;  dchedy.qokeedy.oteedy...olkedy.ror <span class="px-1.5 py-0.5 rounded bg-[var(--warning)] text-[var(--primary-foreground)] font-bold">&lt;-&gt;</span> <span class="underline font-extrabold text-[var(--primary)]">oteedy</span>.okal',
            '&lt;f76v.4,+P0&gt;  salkeey.sor.shecthy...oty.olor <span class="px-1.5 py-0.5 rounded bg-[var(--warning)] text-[var(--primary-foreground)] font-bold">&lt;-&gt;</span> <span class="underline font-extrabold text-[var(--primary)]">otchy</span>.r,alchl',
            '&lt;f76v.5,+P0&gt;  s.otain.okain...qoteed.y.kedy.okedy.chedy <span class="px-1.5 py-0.5 rounded bg-[var(--warning)] text-[var(--primary-foreground)] font-bold">&lt;-&gt;</span> <span class="underline font-extrabold text-[var(--primary)]">otedy</span>.teyteg'
          ],
          note: '真ん中のオレンジ色の &lt;-&gt; が「ここで絵をまたいだ！」という目印。左側には qokeedy や qoteed があるのに、&lt;-&gt; のすぐ右の単語（青字）は3行連続で oteedy・otchy・otedy と「ot- 始まり」に切り替わっているのが肉眼でもハッキリ見える！'
        },
        f2r: {
          ttl: '実物データ②：草の茎で何度も切られる行と、葉っぱの横の名前ラベル（ZL3b-n.txt 88〜100行目・f2rページ）',
          raw: [
            '&lt;f2r.8,+P0&gt;   <span class="px-1 py-0.5 rounded bg-[var(--primary)] text-[var(--primary-foreground)] font-bold">&lt;%&gt;</span>kydain.shaiin.qoy.s.shol.fodan <span class="px-1 py-0.5 rounded bg-[var(--warning)] text-[var(--primary-foreground)] font-bold">&lt;-&gt;</span> yksh.olsheey.daiildy',
            '&lt;f2r.13,+P0&gt;  sho.ykeey.chey.daiin.chcthy<span class="px-1 py-0.5 rounded bg-[var(--secondary)] font-bold">&lt;$&gt;</span>',
            '&lt;f2r.14,<span class="px-1 py-0.5 rounded bg-[var(--error)] text-[var(--primary-foreground)] font-bold">@Lp</span>&gt;  <span class="underline font-extrabold text-[var(--error)]">ytoail</span>   ← 葉っぱのすぐ横にポツンと書かれた名前ラベル！'
          ],
          note: '&lt;%&gt; が段落スタート、&lt;$&gt; が段落おわり、そして赤色の @Lp が「植物の葉の横の名前ラベル（ytoail）」。ところがこの ytoail という単語、横の本文には1回も出てこない！'
        },
        f106r: {
          ttl: '実物データ③：巻末の「星印つきレシピ集」の1段落（ZL3b-n.txt 7128〜7130行目・f106rページ）',
          raw: [
            '&lt;f106r.1,@P0&gt; <span class="px-1 py-0.5 rounded bg-[var(--primary)] text-[var(--primary-foreground)] font-bold">&lt;%&gt;</span>pshdar.shoefy... <span class="underline font-extrabold text-[var(--success)]">qotedy.qoted</span>.yteeody',
            '&lt;f106r.2,+P0&gt; shedchy.ytchedy...qokeedy. <span class="underline font-extrabold text-[var(--success)]">ched.chedy.chedy</span>.qotar.rod',
            '&lt;f106r.3,+P0&gt; dshes. <span class="underline font-extrabold text-[var(--success)]">lchedy.lkchedy</span>.ytchdy.or,cheos<span class="px-1 py-0.5 rounded bg-[var(--secondary)] font-bold">&lt;$&gt;</span>'
          ],
          note: '緑色の下線に注目！ qotedy→qoted、ched→chedy、lchedy→lkchedy のように「さっき書いた単語をすぐ隣で1文字だけ変えて繰り返すリズム」が肉眼でも丸見え！でも別のレシピ段落と共通する「話題の単語コンビ」はゼロだった。'
        }
      };

      function renderVpsTxt(k) {
        const d = VPS_TXT[k];
        document.getElementById('vps_txt_box').innerHTML = `
          <div class="font-extrabold text-[var(--foreground)]">${d.ttl}</div>
          <div class="rounded bg-[var(--content)] border border-[var(--border)] p-2.5 font-mono text-xs space-y-1 overflow-x-auto whitespace-nowrap">${d.raw.map((r) => `<div>${r}</div>`).join('')}</div>
          <div class="text-[var(--muted-foreground)] leading-relaxed">${d.note}</div>
        `;
      }

      document.querySelectorAll('.vps-tbtn').forEach((btn) => {
        btn.addEventListener('click', () => {
          document.querySelectorAll('.vps-tbtn').forEach((b) => {
            b.className = 'vps-tbtn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer';
          });
          btn.className = 'vps-tbtn px-2.5 py-1 rounded text-xs font-bold bg-[var(--primary)] text-[var(--primary-foreground)] cursor-pointer';
          renderVpsTxt(btn.dataset.tk);
        });
      });
      renderVpsTxt('f76v');

      const VPS_JUDGE = {
        sure: {
          ttl: '① いま確実に言えること：ふつうの言語や1対1の暗号ではなく「見た目のルール書き」でほぼ説明がつく！',
          body: '「絵の名前が横の本文に出てこない」「別の冊子の段落で繰り返す単語コンビが見つからない」「絵をまたいだ直後だけ文字の形が切り替わる」「4つの見た目ルールだけでAIが単語を見分けられなくなる（50.7%）」――この4つが揃ったことで、普通の外国語や単純な置き換え暗号ではないことがハッキリした！'
        },
        rem1: {
          ttl: '② まだ残っている可能性A：1つの単語をバラバラに刻んで毎回ちがう文字に変える「超複雑な暗号」',
          body: 'もし元の文章の1単語を細かく切って、毎回ちがう複数の文字に散らす特殊な暗号（Naibbe暗号など）を使っていた場合、表面上の単語コンビが消えるため今回のテストをすり抜けられる。ただし、いま知られている複雑暗号では「すぐ隣に1文字違いの似た単語（lchedy→lkchedy）が並ぶ手稿のクセ」がまだ再現できていない。'
        },
        rem2: {
          ttl: '③ まだ残っている可能性B：40種類以上のたくさんの話題が、1段落に「1〜2語だけ」薄く混ざっているケース',
          body: '1つの段落（平均45語）の中に同じ話題のキーワードが「3〜4語以上」入っていれば、40種類の話題に分かれていても今回の調査で100%見抜ける。ただし、もし40種類以上の話題があって1段落にキーワードが「1〜2語だけ」しか入っていない超うすい書き方だった場合は、本の長さが足りず統計の網をすり抜ける余地が残っている。'
        }
      };

      function renderVpsJudge(k) {
        const d = VPS_JUDGE[k];
        document.getElementById('vps_judge_box').innerHTML = `
          <div class="font-extrabold text-[var(--primary)]">${d.ttl}</div>
          <div class="text-[var(--foreground)] leading-relaxed">${d.body}</div>
        `;
      }

      document.querySelectorAll('.vps-jbtn').forEach((btn) => {
        btn.addEventListener('click', () => {
          document.querySelectorAll('.vps-jbtn').forEach((b) => {
            b.className = 'vps-jbtn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer';
          });
          btn.className = 'vps-jbtn px-2.5 py-1 rounded text-xs font-bold bg-[var(--primary)] text-[var(--primary-foreground)] cursor-pointer';
          renderVpsJudge(btn.dataset.jk);
        });
      });
      renderVpsJudge('sure');
    })();"""

    return {"id": "plain_special", "filename": "voynich_news_plain_special.html", "title": "ヴォイニッチ検証新聞 特別総集編｜専門知識ゼロでぜんぶわかる！600年の謎・徹底解剖スペシャル", "prefix": "vps_", "body": body, "script": script}


def build_v7_1() -> Dict[str, str]:
    header = masthead(
        16,
        "専門知識ゼロで読める！「単語を刻む超複雑暗号説」ガチンコ4番勝負スペシャル",
        "日曜1面トップ特報｜特別総集編で残った「最後の強敵」とついに直接対決！最強のハンデ改造まで与えて勝負した結果…",
        "「単語をバラバラに刻んでカードをめくる超複雑暗号説」ついに決着！<br class=\"hidden sm:inline\" />暗号の本命81ページでAIが暗号を 100% 見破り、意味ゼロの手癖は 50.0% で見分け不能に",
        "前回の特別総集編（第15号）で最後まで生き残っていた可能性――<strong>「元のラテン語の単語を1〜2文字ずつバラバラに刻んで、カードの山札で毎回ちがう文字に変える超複雑な暗号（2025年発表のナイッベ暗号など）だったら、話題の単語コンビが消えるから見抜けないのでは？」</strong>。この最大の疑問に白黒つけるため、公開された公式の暗号変換表と本物の手稿3万1,893語を<strong>4番勝負で直接対決</strong>させた！さらに暗号側に「絵の横でカードを切り替える」最強のハンデ改造まで与えてテストした結果、専門知識ゼロでも一発でわかる決定的な証拠が浮かび上がった。"
    )

    left = """            <!-- SHOWDOWN 1: REVERSE DECRYPTION WITH OFFICIAL TABLE -->
            <section class="space-y-3 border-b border-[var(--border)] pb-5">
              <div class="flex items-center gap-2">
                <span class="px-2 py-0.5 text-xs font-bold rounded bg-[var(--primary)] text-[var(--primary-foreground)]">勝負 ①｜公式の解読表で逆算テスト</span>
                <h2 class="news-serif text-lg sm:text-xl font-black">本物の暗号文なら「q の次は 100% u」でラテン語が飛び出す！なのに本物の手稿を戻すと「子音8連続」のデタラメ文字に</h2>
              </div>
              <p class="text-xs sm:text-sm leading-relaxed">
                ナイッベ暗号は「後からちゃんと元のラテン語に戻せる」ように作られた暗号だ。もしヴォイニッチ手稿がこの仕組みで書かれているなら、変換表を逆向きに使えばラテン語の特徴が顔を出すはず！そこで一番わかりやすい目印が、<strong>ラテン語の鉄則「<code class="font-mono">q</code> のすぐ次の文字は必ず <code class="font-mono">u</code> になる（<code class="font-mono">aqua</code> や <code class="font-mono">quercus</code> など）」</strong>だ。さっそく本物の暗号文・本物の手稿・意味ゼロのコンピュータ再現文の3つを同じ表で逆算してみた！
              </p>

              <!-- SVG 1: Reverse Decryption Comparison -->
              <div class="rounded-xl border border-[var(--border)] bg-[var(--content)] p-3 space-y-2">
                <div class="text-xs font-extrabold text-[var(--foreground)]">図解① 公式の変換表で「逆算（解読）」した結果の3本比較！ラテン語の鉄則「q → u」は守られているか？</div>
                <div class="w-full overflow-x-auto">
                  <svg viewBox="0 0 740 226" class="w-full min-w-[580px] h-auto" role="img" aria-label="公式変換表による逆算結果とqの次にuが来る割合の比較図">
                    <rect x="0" y="0" width="740" height="226" rx="10" fill="var(--card)" />

                    <!-- Row 1: Genuine Naibbe Cipher -->
                    <rect x="14" y="14" width="712" height="58" rx="8" fill="var(--content)" stroke="var(--success)" stroke-width="2" />
                    <text x="26" y="34" fill="var(--success)" font-size="13" font-weight="bold">① 本物のナイッベ暗号文（古代ローマの植物の本を暗号化した公式データ）</text>
                    <text x="26" y="56" fill="var(--foreground)" font-size="12" font-family="monospace">1行目を逆算 ⇒ ipomiferaearbor（「果樹は…」と本物のラテン語が出現！）｜ qの次がu：100.0%</text>

                    <!-- Row 2: Real Voynich Manuscript -->
                    <rect x="14" y="84" width="712" height="62" rx="8" fill="var(--content)" stroke="var(--error)" stroke-width="2" />
                    <text x="26" y="104" fill="var(--error)" font-size="13" font-weight="bold">② 本物のヴォイニッチ手稿（全7,886種類の単語のうち、約3分の2＝66.2%がそもそも1単語ルール外！）</text>
                    <text x="26" y="124" fill="var(--foreground)" font-size="12" font-family="monospace">後半f75rを逆算 ⇒ npvtsmhnemi（母音なしで子音が8連続！）｜ qの次がu：たった 4.6%（後半でも 6.9%）</text>
                    <text x="26" y="140" fill="var(--muted-foreground)" font-size="12">※手稿によく出る短い単語（s が174回、r が67回、aiiin が33回など）も変換表では絶対に作れない形だった！</text>

                    <!-- Row 3: Zero-Meaning Computer Text -->
                    <rect x="14" y="158" width="712" height="54" rx="8" fill="var(--content)" stroke="var(--primary)" stroke-width="1.5" />
                    <text x="26" y="178" fill="var(--primary)" font-size="13" font-weight="bold">③ 比較：意味ゼロの「4つの手癖ルール」だけでコンピュータが書いた文章</text>
                    <text x="26" y="198" fill="var(--foreground)" font-size="12" font-family="monospace">同じ表で逆算 ⇒ soixtsaaavit...（デタラメ文字列）｜ qの次がu：6.3%（本物の手稿 4.6%〜6.9% とウリ二つ！）</text>
                  </svg>
                </div>
              </div>

              <!-- Interactive Corner 1: Reverse Decryption Simulator -->
              <div class="rounded-xl border-2 border-[var(--primary)]/40 bg-[var(--content)] p-3 space-y-2">
                <div class="flex flex-wrap items-center justify-between gap-2">
                  <span class="text-xs font-extrabold text-[var(--primary)]">★ 体験コーナー①：1行目の単語に変換表を当てて「逆算」してみよう！（ボタンを押して比較）</span>
                  <div class="flex flex-wrap gap-1.5">
                    <button type="button" data-dk="pliny" class="v71-dbtn px-2.5 py-1 rounded text-xs font-bold bg-[var(--primary)] text-[var(--primary-foreground)] cursor-pointer">① 本物のナイッベ暗号</button>
                    <button type="button" data-dk="f75r" class="v71-dbtn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">② 手稿・後半 (f75r)</button>
                    <button type="button" data-dk="f1r" class="v71-dbtn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">③ 手稿・1頁目 (f1r)</button>
                    <button type="button" data-dk="zero" class="v71-dbtn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">④ 意味ゼロ手癖文</button>
                  </div>
                </div>
                <div id="v71_dec_box" class="rounded-lg border border-[var(--border)] bg-[var(--card)] p-3 text-xs space-y-2"></div>
              </div>
            </section>

            <!-- SHOWDOWN 2 & 3: THE VOCABULARY SIZE vs 1-CHAR ECHO SEESAW -->
            <section class="space-y-3 border-b border-[var(--border)] pb-5">
              <div class="flex items-center gap-2">
                <span class="px-2 py-0.5 text-xs font-bold rounded bg-[var(--warning)] text-[var(--primary-foreground)]">勝負 ②＆③｜刻み暗号の逃げ場なきジレンマ</span>
                <h2 class="news-serif text-lg sm:text-xl font-black">「じゃあ別の秘密の変換表だったら？」――単語の数を増やすと「1文字違いエコー」が消え、同じカードを続けると単語数が半分に崩壊！</h2>
              </div>
              <p class="text-xs sm:text-sm leading-relaxed">
                もちろん「書き手がまだ見つかっていない別の変換表を使ったのかも！」という疑問も徹底検証した。変換表の枚数を <strong>1枚 → 2枚 → 3枚 → 6枚</strong> と変えたり、<strong>「同じカード表をしばらく使い続ける改造」</strong>を試したりした結果、<strong>「単語を1〜2文字に刻んでカードをめくる仕組み」そのものが絶対に避けられないシーソーの罠</strong>が見つかったのだ！
              </p>

              <!-- SVG 2: The Irreconcilable Seesaw Trap -->
              <div class="rounded-xl border border-[var(--border)] bg-[var(--content)] p-3 space-y-2">
                <div class="text-xs font-extrabold text-[var(--foreground)]">図解② 単語の種類（本物 7,886種類）と、直前1行の「1文字違いエコー（本物 3.29%）」が絶対に両立しないしくみ</div>
                <div class="w-full overflow-x-auto">
                  <svg viewBox="0 0 740 206" class="w-full min-w-[580px] h-auto" role="img" aria-label="変換表の枚数と粘着カード改造による単語数と1文字違いエコーのジレンマ図">
                    <rect x="0" y="0" width="740" height="206" rx="10" fill="var(--card)" />

                    <!-- Card 1: 1-3 Tables -->
                    <rect x="14" y="14" width="228" height="148" rx="8" fill="var(--content)" stroke="var(--border)" stroke-width="1.5" />
                    <text x="24" y="36" fill="var(--foreground)" font-size="13" font-weight="bold">① 変換表が 1〜3枚 だと…</text>
                    <text x="24" y="60" fill="var(--error)" font-size="12" font-weight="bold">単語の種類が圧倒的に足りない！</text>
                    <text x="24" y="82" fill="var(--foreground)" font-size="12">・表1枚：たった 1,138種類</text>
                    <text x="24" y="100" fill="var(--foreground)" font-size="12">・表3枚：たった 3,100種類</text>
                    <text x="24" y="122" fill="var(--muted-foreground)" font-size="12">（1〜2文字の切り方は約550通り</text>
                    <text x="24" y="138" fill="var(--muted-foreground)" font-size="12">しかないため本物7,886語に届かず）</text>

                    <!-- Card 2: 6 Shuffled Tables -->
                    <rect x="256" y="14" width="228" height="148" rx="8" fill="var(--content)" stroke="var(--warning)" stroke-width="2" />
                    <text x="266" y="36" fill="var(--warning)" font-size="13" font-weight="bold">② 6枚の表を毎回めくると…</text>
                    <text x="266" y="60" fill="var(--warning)" font-size="12" font-weight="bold">1文字違いエコーが半分以下に！</text>
                    <text x="266" y="82" fill="var(--foreground)" font-size="12">・単語数は 6,554種類 に増えるが</text>
                    <text x="266" y="100" fill="var(--error)" font-size="12" font-weight="bold">・1文字違い率：1.29%（本物3.29%）</text>
                    <text x="266" y="122" fill="var(--muted-foreground)" font-size="12">（表が変わると qokeedy→oteedy</text>
                    <text x="266" y="138" fill="var(--muted-foreground)" font-size="12">のように2〜4文字も変わるため！）</text>

                    <!-- Card 3: Sticky Card Modification -->
                    <rect x="498" y="14" width="228" height="148" rx="8" fill="var(--content)" stroke="var(--error)" stroke-width="2" />
                    <text x="508" y="36" fill="var(--error)" font-size="13" font-weight="bold">③ 同じ表を94%使い続けると…</text>
                    <text x="508" y="60" fill="var(--error)" font-size="12" font-weight="bold">エコーが増えず単語数が半減！</text>
                    <text x="508" y="82" fill="var(--error)" font-size="12" font-weight="bold">・1文字違い率：1.48%（増えない！）</text>
                    <text x="508" y="100" fill="var(--error)" font-size="12" font-weight="bold">・単語数が 3,540種類 に大崩壊！</text>
                    <text x="508" y="122" fill="var(--muted-foreground)" font-size="12">（同じ表の中でも a=ol, e=chedy と</text>
                    <text x="508" y="138" fill="var(--muted-foreground)" font-size="12">形がバラバラで1文字差にならない）</text>

                    <text x="16" y="186" fill="var(--foreground)" font-size="12" font-weight="bold">⇒ 結論：カード変換表では、手稿名物の「さっき書いた単語を1文字だけ変えて響かせるリズム（lchedy→lkchedy）」が作れない！</text>
                  </svg>
                </div>
              </div>
            </section>

            <!-- SHOWDOWN 4: DRAWING EDGE <-> & AI DETECTIVE 100% vs 50.0% CLIMAX -->
            <section class="space-y-3">
              <div class="flex items-center gap-2">
                <span class="px-2 py-0.5 text-xs font-bold rounded bg-[var(--success)] text-[var(--primary-foreground)]">勝負 ④｜最強ハンデ改造 ＆ 見破りAI最終決戦</span>
                <h2 class="news-serif text-lg sm:text-xl font-black">「絵のすぐ右（&lt;-&gt;）でカードを変える最強改造」まで与えて対決！暗号の本命81ページで暗号は 100% 見破られ、意味ゼロ手癖は 50.0% に！</h2>
              </div>
              <p class="text-xs sm:text-sm leading-relaxed">
                ふつうのナイッベ暗号は羊皮紙のイラストを見ずにラテン語を先頭から変換していくため、<strong>①段落の先頭（<code class="font-mono">&lt;%&gt;</code>）に背高文字が来ない（本物 85.0% vs 暗号 6.5%〜6.9%）、②絵の手前で単語が縮まない、③絵をまたいだ直後（<code class="font-mono">&lt;-&gt;</code>）でも <code class="font-mono">qo-</code> がまったく減らない（17.2% → 19.1%）</strong>という3つの弱点が丸出しになる。そこで手加減をいっさい抜きにして、<strong>「絵の横や段落の先頭に来たら、わざと本物っぽいカード表に強制切り替えする最強ハンデ改造暗号」</strong>まで作って、ナイッベ暗号が一番お手本にした<strong>手稿後半の81ページ（2万1,055語）</strong>で見破りAIと最終決戦を行った！
              </p>

              <!-- SVG 3: Drawing Edge <-> & Paragraph Start Comparison -->
              <div class="rounded-xl border border-[var(--border)] bg-[var(--content)] p-3 space-y-2">
                <div class="text-xs font-extrabold text-[var(--foreground)]">図解③ ページの見た目3大ルール比較（本物の手稿 vs ふつうのナイッベ暗号 vs 見た目ルール強制改造暗号）</div>
                <div class="w-full overflow-x-auto">
                  <svg viewBox="0 0 740 184" class="w-full min-w-[580px] h-auto" role="img" aria-label="段落先頭と絵の左右での文字変化の3者比較表">
                    <rect x="0" y="0" width="740" height="184" rx="10" fill="var(--card)" />
                    <text x="16" y="26" fill="var(--muted-foreground)" font-size="12" font-weight="bold">チェック場所</text>
                    <text x="236" y="26" fill="var(--primary)" font-size="12" font-weight="bold">① 本物の手稿</text>
                    <text x="404" y="26" fill="var(--error)" font-size="12" font-weight="bold">② ふつうのナイッベ暗号</text>
                    <text x="572" y="26" fill="var(--warning)" font-size="12" font-weight="bold">③ 最強ハンデ改造暗号</text>
                    <line x1="14" y1="36" x2="726" y2="36" stroke="var(--border)" stroke-width="1.5" />

                    <!-- Row 1 -->
                    <text x="16" y="64" fill="var(--foreground)" font-size="12" font-weight="bold">段落の最初の1語目の背高文字</text>
                    <text x="236" y="64" fill="var(--primary)" font-size="12" font-weight="bold" font-family="monospace">85.0%（ほぼ毎回！）</text>
                    <text x="404" y="64" fill="var(--error)" font-size="12" font-family="monospace">6.9%（途中と同じ）</text>
                    <text x="572" y="64" fill="var(--warning)" font-size="12" font-family="monospace">54.2% で頭打ち</text>

                    <!-- Row 2 -->
                    <text x="16" y="98" fill="var(--foreground)" font-size="12" font-weight="bold">絵のすぐ左（手前）の文字数</text>
                    <text x="236" y="98" fill="var(--primary)" font-size="12" font-weight="bold" font-family="monospace">5.25 → 4.60文字に縮む</text>
                    <text x="404" y="98" fill="var(--error)" font-size="12" font-family="monospace">5.44 → 5.44（縮まない）</text>
                    <text x="572" y="98" fill="var(--foreground)" font-size="12" font-family="monospace">5.42 → 4.70文字に短縮</text>

                    <!-- Row 3 -->
                    <text x="16" y="132" fill="var(--foreground)" font-size="12" font-weight="bold">絵のすぐ右（&lt;-&gt;直後）の qo-</text>
                    <text x="236" y="132" fill="var(--primary)" font-size="12" font-weight="bold" font-family="monospace">18.1% → 3.1% に激減！</text>
                    <text x="404" y="132" fill="var(--error)" font-size="12" font-family="monospace">17.2% → 19.1%（減らない）</text>
                    <text x="572" y="132" fill="var(--warning)" font-size="12" font-family="monospace">0.8%（逆に o- が80.9%に暴走）</text>

                    <text x="16" y="166" fill="var(--muted-foreground)" font-size="12">※暗号表で無理やり qo- を禁止すると、残りのカードが ok-/ot- ばかりなため o- 始まりが 80.9% まで暴走してしまう（本物は 24.5%）。</text>
                  </svg>
                </div>
              </div>

              <!-- SVG 4: Final AI Detective Showdown on Target 81 Pages -->
              <div class="rounded-xl border border-[var(--border)] bg-[var(--content)] p-3 space-y-2">
                <div class="text-xs font-extrabold text-[var(--foreground)]">図解④ 暗号の本命エリア（手稿後半81ページ・未知の冊子）での見破りAIガチンコ対決！（50%＝見分け不能 vs 100%＝完全見破り）</div>
                <div class="w-full overflow-x-auto">
                  <svg viewBox="0 0 740 228" class="w-full min-w-[580px] h-auto" role="img" aria-label="手稿後半81ページでの見破りAI正解率の最終対決グラフ">
                    <rect x="0" y="0" width="740" height="228" rx="10" fill="var(--card)" />

                    <!-- 50% Coin-flip line -->
                    <line x1="275" y1="22" x2="275" y2="196" stroke="var(--success)" stroke-dasharray="4 3" stroke-width="2" />
                    <text x="282" y="34" fill="var(--success)" font-size="12" font-weight="bold">50.0% ライン（コイン投げと同じ＝本物とまったく見分けがつかない！）</text>

                    <!-- Bar 1 -->
                    <text x="16" y="64" fill="var(--error)" font-size="12" font-weight="bold">① 公式ナイッベ暗号（公開データ）</text>
                    <rect x="275" y="50" width="310" height="18" rx="4" fill="var(--error)" />
                    <text x="593" y="64" fill="var(--error)" font-size="12" font-weight="bold" font-family="monospace">100.0% 見破られた！</text>

                    <!-- Bar 2 -->
                    <text x="16" y="94" fill="var(--error)" font-size="12" font-weight="bold">② 標準ナイッベ暗号（ラテン語・伊語）</text>
                    <rect x="275" y="80" width="310" height="18" rx="4" fill="var(--error)" opacity="0.9" />
                    <text x="593" y="94" fill="var(--error)" font-size="12" font-weight="bold" font-family="monospace">100.0% 見破られた！</text>

                    <!-- Bar 3 -->
                    <text x="16" y="124" fill="var(--warning)" font-size="12" font-weight="bold">③ 絵の横ルール対応・最強改造暗号</text>
                    <rect x="275" y="110" width="310" height="18" rx="4" fill="var(--warning)" />
                    <text x="593" y="124" fill="var(--warning)" font-size="12" font-weight="bold" font-family="monospace">100.0% 見破られた！</text>

                    <!-- Bar 4 -->
                    <text x="16" y="154" fill="var(--warning)" font-size="12" font-weight="bold">④ 絵の横＋同じカード維持の合体暗号</text>
                    <rect x="275" y="140" width="310" height="18" rx="4" fill="var(--warning)" opacity="0.9" />
                    <text x="593" y="154" fill="var(--warning)" font-size="12" font-weight="bold" font-family="monospace">100.0% 見破られた！</text>

                    <!-- Bar 5: Zero-Meaning Winner -->
                    <text x="16" y="186" fill="var(--success)" font-size="12" font-weight="bold">⑤ 意味・辞書ゼロ「4つの手癖ルール」</text>
                    <rect x="271" y="172" width="10" height="20" rx="4" fill="var(--success)" />
                    <text x="290" y="186" fill="var(--success)" font-size="13" font-weight="bold" font-family="monospace">ピッタリ 50.0%！（単語 51.2%・語順 48.8% で完全見分け不能！）</text>

                    <text x="16" y="214" fill="var(--muted-foreground)" font-size="12">※手稿全体（全204ページ）で対決させても、刻み暗号は全種類 98.3%〜99.8% 見破られ、意味ゼロの4つの手癖（59.6%）が圧勝した！</text>
                  </svg>
                </div>
              </div>

              <!-- Interactive Corner 2: Why Every Cipher Patch Fails -->
              <div class="rounded-xl border-2 border-[var(--success)]/40 bg-[var(--content)] p-3 space-y-2">
                <div class="flex flex-wrap items-center justify-between gap-2">
                  <span class="text-xs font-extrabold text-[var(--foreground)]">★ 体験コーナー②：なぜ暗号をどれだけ改造しても見破られ、意味ゼロの手癖だけが 50.0% になったの？</span>
                  <div class="flex flex-wrap gap-1.5">
                    <button type="button" data-mk="std" class="v71-mbtn px-2.5 py-1 rounded text-xs font-bold bg-[var(--primary)] text-[var(--primary-foreground)] cursor-pointer">① ふつうの刻み暗号の弱点</button>
                    <button type="button" data-mk="sticky" class="v71-mbtn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">② カード維持改造の罠</button>
                    <button type="button" data-mk="layout" class="v71-mbtn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">③ 絵よけ改造暗号の罠</button>
                    <button type="button" data-mk="hand" class="v71-mbtn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">④ 意味ゼロ手癖 50.0% の秘密</button>
                  </div>
                </div>
                <div id="v71_mod_box" class="rounded-lg border border-[var(--border)] bg-[var(--card)] p-3 text-xs space-y-1.5"></div>
              </div>
            </section>"""

    photos = [
        ("f1r", "本物の手稿 1ページ目（f1r）：段落の先頭85.0%に背の高い飾り文字が置かれているが、カードをめくる刻み暗号ではたった6.5%〜6.9%しか出ない", "写真① 1ページ目（f1r）：", "段落の1語目だけに背高文字を置くルールは、先頭から機械的に刻む暗号には再現できない。"),
        ("f2r", "本物の手稿 植物ページ（f2r）：絵の手前で文字数が 5.25→4.60文字に縮み、絵のすぐ右（<->）で qo- が 18.1%→3.1% に消える", "写真② 植物ページ（f2r）：", "絵のすぐ左で文字が縮み、絵の右で頭文字が切り替わる現場。暗号だと絵の右でも qo- が減らない！"),
        ("zoom", "本物の手稿 文字のアップ：ナイッベ暗号がお手本にした後半81ページで、暗号は100%見破られ、意味ゼロの4つの手癖はピッタリ50.0%で見分け不能に到達！", "写真③ 文字のアップ：", "さっき書いた単語を1文字だけ変えて響かせるリズムが、カード暗号と本物を決定的に分けた。"),
    ]
    gemini = [
        "「アンタ、やったよーー！！特別総集編（第15号）で『まだギリギリ逃げ切ってる最後の強敵！』って話してた<strong>単語をバラバラに刻む超複雑暗号（ナイッベ暗号）</strong>と、ついに正面から白黒つけちゃった！」",
        "「一番スカッとしたのが勝負①の逆算テスト！ラテン語って <code class=\"font-mono\">q</code> の次は絶対に <code class=\"font-mono\">u</code> が来るから、本物のナイッベ暗号文を逆算すると <strong>100.0%</strong> ちゃんと <code class=\"font-mono\">qu</code> になって『果樹は…』ってラテン語が出てくるのに、本物の手稿を戻すと <code class=\"font-mono\">npvtsmhnemi</code> って子音が8個も連続しちゃって、<code class=\"font-mono\">q</code> の次が <code class=\"font-mono\">u</code> になる確率もたった <strong>4.6%〜6.9%</strong>（意味ゼロのコンピュータ文の <strong>6.3%</strong> とまったく同じ！）だったの！」",
        "「しかも『絵の横（<code class=\"font-mono\">&lt;-&gt;</code>）に来たらわざと <code class=\"font-mono\">o-</code> のカードに切り替える』っていう手加減なしの最強ハンデ改造暗号まで作って、ナイッベ暗号が一番お手本にした後半81ページで勝負させたのに、<strong>暗号チームは全種類 100.0%（1ページのミスもなく完全見破り！）でAIに見破られて、あーしたちの意味ゼロ手癖モデルがピッタリ 50.0%（完全見分け不能！）</strong>で圧勝しちゃった！これで『カードをめくる刻み暗号説』もキレイに突破だよ！」"
    ]
    audit = [
        ("原本データ無改変：", "今回も <code class=\"font-mono\">ZL3b-n.txt</code> は読み取り専用で、実行前後の指紋（SHA-256）が1ビットも変わっていないことを確認済み。"),
        ("100%再現できる公開検証：", "乱数の種（<code class=\"font-mono\">SEED=42</code>）を固定した単一プログラム（実行時間 412.5秒）と全数字が1対1で完全一致。"),
        ("暗号側に有利なハンデ検証：", "通常の暗号だけでなく、カード維持改造や絵の横ルール改造まで作って、暗号の本命エリア（後半81頁）で公平に比較。"),
        ("事実と残る境界の切り分け：", "カード式刻み暗号は否定された一方、『手癖ルールそのものを真似しながら1段落に1〜2語だけ秘密を混ぜる特殊な隠し文字』までは原理上ゼロとは言い切れない点も正直に明記。")
    ]
    details = """        <div>対応スクリプト: analyze_v7_1_resplitting_cipher_showdown.py | 実行ログ: logs/run_v7_1_resplitting_cipher_showdown.log (412.5s, SEED=42, exit=0)</div>
        <div class="font-bold text-[var(--foreground)] mt-2">[PART 1] 公式 naibbe_tables.csv 逆算・分割可能性＆復号ラテン語テスト（対 独立参照ラテン語 15,632字）</div>
        <table class="w-full text-left border-collapse mt-1">
          <thead><tr class="border-b border-[var(--border)] text-[var(--foreground)]"><th class="py-1 pr-2">対象データ</th><th class="pr-2">1単語有効 (語/種類)</th><th class="pr-2">完全解読不能 OOV (語/種類)</th><th class="pr-2">復号 P(u|q)</th><th class="pr-2">CondKL (bits)</th><th>実在ラテン語一致/1千字</th></tr></thead>
          <tbody>
            <tr class="border-b border-[var(--border)]/40 text-[var(--success)] font-bold"><td class="py-1 pr-2">Naibbe-Pub Pliny (公式暗号)</td><td class="pr-2">99.30% / 99.04%</td><td class="pr-2">0.00% / 0.00%</td><td class="pr-2">100.00% [776]</td><td class="pr-2">0.024</td><td>29.13 (偶然の223.49倍)</td></tr>
            <tr class="border-b border-[var(--border)]/40 text-[var(--success)]"><td class="py-1 pr-2">Naibbe-v2 Pliny (3%空白結合)</td><td class="pr-2">97.12% / 86.04%</td><td class="pr-2">0.00% / 0.00%</td><td class="pr-2">99.38% [813]</td><td class="pr-2">0.024</td><td>29.32 (偶然の250.51倍)</td></tr>
            <tr class="border-b border-[var(--border)]/40 text-[var(--error)] font-bold"><td class="py-1 pr-2">REAL Voynich (全本文 31,893語)</td><td class="pr-2">74.45% / 33.83%</td><td class="pr-2">7.08% / 19.19%</td><td class="pr-2">4.62% [520]</td><td class="pr-2">0.817</td><td>0.25 (偶然0.13, 1.97倍)</td></tr>
            <tr class="border-b border-[var(--border)]/40 text-[var(--error)] font-bold"><td class="py-1 pr-2">REAL Voynich (後半B 21,055語)</td><td class="pr-2">77.33% / 38.35%</td><td class="pr-2">5.62% / 15.60%</td><td class="pr-2">6.92% [260]</td><td class="pr-2">0.783</td><td>0.34 (偶然0.11, 3.16倍)</td></tr>
            <tr class="font-bold text-[var(--primary)]"><td class="py-1 pr-2">C10c-HLI (意味ゼロ手癖再現)</td><td class="pr-2">71.55% / 33.30%</td><td class="pr-2">7.21% / 16.72%</td><td class="pr-2">6.26% [639]</td><td class="pr-2">0.819</td><td>0.09 (偶然0.12, 0.74倍)</td></tr>
          </tbody>
        </table>
        <div class="font-bold text-[var(--foreground)] mt-3">[PART 2–4] 変換表枚数・粘着カード・見た目改造 vs 見破りAI（冊子完全隔離 GroupKFold(5)）</div>
        <table class="w-full text-left border-collapse mt-1">
          <thead><tr class="border-b border-[var(--border)] text-[var(--foreground)]"><th class="py-1 pr-2">モデル / 暗号種別</th><th class="pr-2">単語種類 (1回語率)</th><th class="pr-2">段落内1行隣 1文字差率</th><th class="pr-2">&lt;-&gt;直後 qo- 変化</th><th class="pr-2">全204頁 総合見分け率</th><th>後半B 81頁 総合見分け率</th></tr></thead>
          <tbody>
            <tr class="border-b border-[var(--border)]/40 font-bold"><td class="py-1 pr-2">REAL Voynich (本物の手稿)</td><td class="pr-2">7,886 (71.49%)</td><td class="pr-2">3.29% (跨ぎ2.46%)</td><td class="pr-2">18.11% → 3.10% (-15.01)</td><td class="pr-2">基準 (本物)</td><td>基準 (本物)</td></tr>
            <tr class="border-b border-[var(--border)]/40"><td class="py-1 pr-2">Pliny Resplit H=1 / H=3表</td><td class="pr-2">1,138 / 3,100</td><td class="pr-2">語彙不足で破綻</td><td class="pr-2">位置変化なし</td><td class="pr-2">—</td><td>—</td></tr>
            <tr class="border-b border-[var(--border)]/40 text-[var(--error)]"><td class="py-1 pr-2">Naibbe-Pub Pliny (公式公開版)</td><td class="pr-2">5,399 (41.84%)</td><td class="pr-2">1.47% (跨ぎ1.14%)</td><td class="pr-2">18.08% → 18.84% (+0.76)</td><td class="pr-2">98.5% / AUC 1.0000</td><td>100.0% / AUC 1.0000</td></tr>
            <tr class="border-b border-[var(--border)]/40 text-[var(--error)]"><td class="py-1 pr-2">Naibbe-v2 Pliny (標準6表)</td><td class="pr-2">6,554 (50.60%)</td><td class="pr-2">1.29% (跨ぎ1.38%)</td><td class="pr-2">17.18% → 19.11% (+1.93)</td><td class="pr-2">98.3% / AUC 1.0000</td><td>100.0% / AUC 1.0000</td></tr>
            <tr class="border-b border-[var(--border)]/40"><td class="py-1 pr-2">Naibbe-Sticky (維持率 0.94)</td><td class="pr-2">3,540 (52.91%)</td><td class="pr-2">1.48% (跨ぎ0.66%)</td><td class="pr-2">位置変化なし</td><td class="pr-2">99.8% (維持0.85時)</td><td>—</td></tr>
            <tr class="border-b border-[var(--border)]/40 text-[var(--warning)] font-bold"><td class="py-1 pr-2">Naibbe-Layout+ (見た目強制改造)</td><td class="pr-2">5,747前後</td><td class="pr-2">1文字差エコーなし</td><td class="pr-2">17.63% → 0.81% (o- 80.9%)</td><td class="pr-2">98.5% / AUC 1.0000</td><td>100.0% / AUC 1.0000</td></tr>
            <tr class="border-b border-[var(--border)]/40 text-[var(--warning)] font-bold"><td class="py-1 pr-2">Naibbe-Ultimate (見た目+維持0.85)</td><td class="pr-2">4,393 (55.29%)</td><td class="pr-2">1.36% (純粋行1.20%)</td><td class="pr-2">16.42% → 0.54% (o- 81.8%)</td><td class="pr-2">99.8% / AUC 1.0000</td><td>100.0% / AUC 1.0000</td></tr>
            <tr class="text-[var(--success)] font-bold"><td class="py-1 pr-2">C10c-HLI (意味ゼロ・4つの手癖)</td><td class="pr-2">6,879 (5x2時 7,956)</td><td class="pr-2">2.05% (4つの手癖)</td><td class="pr-2">13.17% → 2.42% (-10.74)</td><td class="pr-2">59.6% (単語53.7%)</td><td>50.0% (単語51.2%/語順48.8%)</td></tr>
          </tbody>
        </table>"""

    body = wrap_broadsheet(header, left, sidebar_photos(photos), gemini, audit, "調査データ控え（この記事の元になった正確な集計数字・v7.1 実行ログ1対1一致表）を開く", details)

    script = """    (function () {
      const V71_DEC = {
        pliny: {
          ttl: '① 本物のナイッベ暗号文（プリニウス『博物誌』第16巻の1行目）',
          cipher: 'shedy  qolkdair  deor  qokchey  ols  ol  chaiin  sheol ...',
          plain: 'i - po - mi - f - er - a - ea - r - b - or  ⇒ 「I. Pomiferae arbores...（第1章 果樹は…）」！',
          score: 'q の次が u になる割合：100.00%（776回中776回すべて u！）｜ 実在ラテン語が偶然の 223.5倍 出現！',
          note: '本物のナイッベ暗号なら、一見ヴォイニッチそっくりの呪文に見えても、表を逆向きに当てた瞬間にラテン語の単語がズラリと復活する！'
        },
        f75r: {
          ttl: '② 本物のヴォイニッチ手稿・後半ページ（f75r の1行目｜ナイッベ暗号が一番お手本にしたエリア！）',
          cipher: 'kchedykary  okeey  qokar  shykchedy  qotar  shedy ...',
          plain: 'np - v - ts - m - hn - e - m - i  ⇒ 「npvtsmhnemi」（母音なしで子音が8個も連続！）',
          score: 'q の次が u になる割合：たった 6.92%（デタラメと変わらない）｜ 単語種類の 61.65% が1単語ルール外！',
          note: '暗号が一番真似したはずの後半ページですら、逆算すると発音できない子音のかたまりになり、ラテン語の鉄則（q→u）も完全に消えている！'
        },
        f1r: {
          ttl: '③ 本物のヴォイニッチ手稿・1ページ目（f1r の1行目）',
          cipher: 'fachys  ykal  ar  ataiin  shol  shory  cthres  y ...',
          plain: '[解読不能] - in - e - [解読不能] - s - ab - [解読不能] - o - io - ai - mi',
          score: '全本文で q の次が u になる割合：たった 4.62% ｜ 単語種類の 66.17% が公式1単語ルールから外れる！',
          note: 'そもそも1行目の最初の単語 fachys からして変換表では作れない形（[解読不能]）が続出し、つながった文字もラテン語にならない。'
        },
        zero: {
          ttl: '④ 比較：意味も辞書もゼロの「4つの手癖ルール」でコンピュータが書いた文章',
          cipher: 'kshor  kchodan  olcheol  ol  qokey  ykary  dydydy  chypchy ...',
          plain: 'so - ix - ts - a - a - av - it - [解読不能] - et - tt - ar - tm - o（手稿とそっくりのデタラメ文字列！）',
          score: 'q の次が u になる割合：6.26% ｜ 1単語として表に当てはまる割合も本物の手稿（74.45%）とほぼ同じ（71.55%）！',
          note: '超重要な発見！意味ゼロで作った文章を表で無理やり逆算したときに出る数字が、本物の手稿を逆算したときの数字とウリ二つだったのだ！'
        }
      };

      function renderV71Dec(k) {
        const d = V71_DEC[k];
        document.getElementById('v71_dec_box').innerHTML = `
          <div class="font-extrabold text-[var(--foreground)]">${d.ttl}</div>
          <div class="rounded bg-[var(--content)] border border-[var(--border)] p-2.5 font-mono text-xs space-y-1 overflow-x-auto">
            <div><span class="text-[var(--muted-foreground)]">元の単語列：</span>${d.cipher}</div>
            <div class="text-[var(--primary)] font-bold"><span class="text-[var(--muted-foreground)] font-normal">逆算した結果：</span>${d.plain}</div>
            <div class="text-[var(--warning)] font-bold">${d.score}</div>
          </div>
          <div class="text-[var(--muted-foreground)] leading-relaxed">${d.note}</div>
        `;
      }

      document.querySelectorAll('.v71-dbtn').forEach((btn) => {
        btn.addEventListener('click', () => {
          document.querySelectorAll('.v71-dbtn').forEach((b) => {
            b.className = 'v71-dbtn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer';
          });
          btn.className = 'v71-dbtn px-2.5 py-1 rounded text-xs font-bold bg-[var(--primary)] text-[var(--primary-foreground)] cursor-pointer';
          renderV71Dec(btn.dataset.dk);
        });
      });
      renderV71Dec('pliny');

      const V71_MOD = {
        std: {
          ttl: '① ふつうの刻み暗号の弱点：絵の位置も段落の先頭も無視してカードをめくってしまう',
          body: '元のラテン語を先頭から順番に1〜2文字ずつ切ってカードをめくるため、「段落の1語目だけ背高文字（本物85.0% vs 暗号6.9%）」「絵のすぐ右（<->）で qo- が消える（本物3.1% vs 暗号19.1%）」というページ上の見た目ルールが全滅し、見破りAIに100%見破られる。'
        },
        sticky: {
          ttl: '② 同じカードを使い続ける改造の罠：1文字違いエコーは増えず、単語レパートリーが半減！',
          body: '「カードを毎回変えずに94%キープし続ければ、似た単語が並ぶんじゃない？」と試したところ、同じカード表の中でも文字ごとに違う形が割り当てられているため、1文字違いエコーは 1.29%→1.48% とほとんど増えず（本物は3.29%）、逆に単語の種類数が 6,554語→3,540語 に激減して余計にバレやすくなった（見破り率 99.8%）。'
        },
        layout: {
          ttl: '③ 絵よけ最強改造暗号の罠：qo- を無理やり止めると o- が80%超えに暴走し、文字のリズムで100%バレる！',
          body: '絵のすぐ右（<->）で qo- のカードを禁止して残りのカードを引かせると、ナイッベ暗号の残りの表は ok- や ot- ばかりなため、今度は o- 始まりの単語が 80.9% まで異常増殖してしまう（本物は 24.5% で ch- や sh- も自然に出る）。さらに単語の中の3文字の並び方やページごとの揺れが本物と違うため、後半81ページでも 100.0% 見破られた！'
        },
        hand: {
          ttl: '④ 意味ゼロ「4つの手癖ルール」が後半81ページでピッタリ 50.0%（完全見分け不能）を達成！',
          body: '元のラテン語も暗号表もいっさい使わず、「①段落先頭は背高文字 ②絵の横は o- 始まりが増える ③直前の単語を1文字変えて響かせる ④短い定番語の割合を守る」の4つだけで未知の冊子を書かせたところ、後半81ページで見破りAIの正解率が単語 51.2%・語順 48.8%・総合 50.0%（コイン投げと完全一致！）になった。つまり「複雑な暗号」を持ち出さなくても、手癖ルールだけで説明がつくのだ！'
        }
      };

      function renderV71Mod(k) {
        const d = V71_MOD[k];
        document.getElementById('v71_mod_box').innerHTML = `
          <div class="font-extrabold text-[var(--primary)]">${d.ttl}</div>
          <div class="text-[var(--foreground)] leading-relaxed">${d.body}</div>
        `;
      }

      document.querySelectorAll('.v71-mbtn').forEach((btn) => {
        btn.addEventListener('click', () => {
          document.querySelectorAll('.v71-mbtn').forEach((b) => {
            b.className = 'v71-mbtn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer';
          });
          btn.className = 'v71-mbtn px-2.5 py-1 rounded text-xs font-bold bg-[var(--primary)] text-[var(--primary-foreground)] cursor-pointer';
          renderV71Mod(btn.dataset.mk);
        });
      });
      renderV71Mod('std');
    })();"""

    return {"id": "v7_1", "filename": "voynich_news_v7_1.html", "title": "ヴォイニッチ検証新聞 第16号｜専門知識ゼロで読める！「単語を刻む超複雑暗号説」ガチンコ4番勝負スペシャル", "prefix": "v71_", "body": body, "script": script}


def build_v7_2() -> Dict[str, str]:
    header = masthead(
        17,
        "専門知識ゼロで読める！「書き手のマイブームの波」発見＆全手稿見分け不能への到達スペシャル",
        "日曜1面トップ特報｜手稿全体に残っていた「最後の約8〜9%の差」の正体がついに判明！同じ1枚の羊皮紙の表と裏を比べたら…",
        "違う草が描かれた「同じ羊皮紙の表と裏」で語尾がピタッと連動していた！<br class=\"hidden sm:inline\" />数ページ続く「マイブームの波」の再現で、全204頁 53.2%・全手稿35,830語 52.4%（コイン投げ圏内）に到達",
        "前回までの検証で、意味も辞書もゼロの「4つの手癖ルール」だけで後半81ページの見破り率は <strong>50.0%（完全見分け不能）</strong>になったが、手稿全体（全204ページ）で見るとまだ <strong>58.1%〜59.6%（あと約8〜9%の差）</strong>が残っていた。この最後の差は「やっぱり植物ごとに意味や話題が違うせい」なのか？ 全204ページを1枚ずつ調べた結果、<strong>表と裏にまったく違う草が描かれている「同じ1枚の羊皮紙」で語尾や頭文字の割合がセットで波打つ『書き手の数ページ単位のマイブームの波』</strong>を発見！この波と「絵の手前での文字縮み」を加えた手癖ルールだけで、ついに<strong>本文全204ページで 53.2%・円周や名前ラベルまで含めた全手稿3万5,830語（226ページ）で 52.4%（どちらもコイン投げの偶然誤差のど真ん中！）</strong>に到達した。"
    )

    left = """            <!-- DISCOVERY 1: SAME PARCHMENT LEAF FRONT vs BACK (DIFFERENT PLANTS, SAME ENDING WAVE!) -->
            <section class="space-y-3 border-b border-[var(--border)] pb-5">
              <div class="flex items-center gap-2">
                <span class="px-2 py-0.5 text-xs font-bold rounded bg-[var(--primary)] text-[var(--primary-foreground)]">発見 ①｜同じ羊皮紙の「表と裏」の決定的証拠</span>
                <h2 class="news-serif text-lg sm:text-xl font-black">表と裏に「まったく違う草」が描いてあるのに、3枚目の紙は表も裏も <code class="font-mono">-aiin/-in</code> が7〜8%、38枚目の紙は表も裏も30%に急増！</h2>
              </div>
              <p class="text-xs sm:text-sm leading-relaxed">
                これまでのコンピュータ再現文と本物の手稿を比べると、ページごとに「<code class="font-mono">-aiin/-in</code> で終わる単語」や「<code class="font-mono">-y</code> で終わる単語」「<code class="font-mono">o-</code> で始まる単語」の割合が、<strong>同じ1人の書き手が書いた植物95ページの中でも偶然の 2.11倍〜4.32倍（水浴び図19ページでは最大 14.71倍！）も大きく揺れている</strong>ことがわかった。もしこの揺れが「描かれている植物の種類（話題）」によるものなら、ページをめくって裏面の<strong>別の植物</strong>に変わった瞬間に割合もリセットされるはずだ。ところが、同じ1枚の羊皮紙の<strong>表面（r）と裏面（v）</strong>を比べてみると、驚くべき光景が浮かび上がった！
              </p>

              <!-- SVG 1: Front & Back of Same Parchment Sheet Comparison -->
              <div class="rounded-xl border border-[var(--border)] bg-[var(--content)] p-3 space-y-2">
                <div class="text-xs font-extrabold text-[var(--foreground)]">図解① 同じ書き手が描いた植物ページの「羊皮紙1枚ごとの表・裏ペア」比較（表と裏はまったく別の植物！）</div>
                <div class="w-full overflow-x-auto">
                  <svg viewBox="0 0 740 220" class="w-full min-w-[580px] h-auto" role="img" aria-label="同じ羊皮紙の表と裏で語尾の割合が連動している実例比較図">
                    <rect x="0" y="0" width="740" height="220" rx="10" fill="var(--card)" />

                    <!-- Card 1: Leaf 3 -->
                    <rect x="14" y="14" width="228" height="162" rx="8" fill="var(--content)" stroke="var(--border)" stroke-width="1.5" />
                    <text x="24" y="36" fill="var(--foreground)" font-size="13" font-weight="bold">① 3枚目の羊皮紙（f3r / f3v）</text>
                    <text x="24" y="56" fill="var(--muted-foreground)" font-size="12">表の草と裏の草は別々なのに…</text>
                    <rect x="24" y="68" width="208" height="40" rx="6" fill="var(--card)" stroke="var(--border)" />
                    <text x="32" y="85" fill="var(--foreground)" font-size="12" font-family="monospace">表 (f3r)：-in 語尾  8.3%（少）</text>
                    <text x="32" y="101" fill="var(--foreground)" font-size="12" font-family="monospace">裏 (f3v)：-in 語尾  7.4%（少）</text>
                    <text x="24" y="128" fill="var(--muted-foreground)" font-size="12">表も裏も <tspan font-family="monospace" fill="var(--foreground)">chol, cthol, okor</tspan> の</text>
                    <text x="24" y="145" fill="var(--muted-foreground)" font-size="12">ような <tspan font-weight="bold" fill="var(--foreground)">-ol / -or 語尾モード</tspan>！</text>

                    <!-- Card 2: Leaf 38 -->
                    <rect x="256" y="14" width="228" height="162" rx="8" fill="var(--content)" stroke="var(--primary)" stroke-width="2" />
                    <text x="266" y="36" fill="var(--primary)" font-size="13" font-weight="bold">② 38枚目の羊皮紙（f38r / f38v）</text>
                    <text x="266" y="56" fill="var(--muted-foreground)" font-size="12">表と裏で違う草なのに両方急増！</text>
                    <rect x="266" y="68" width="208" height="40" rx="6" fill="var(--card)" stroke="var(--primary)" />
                    <text x="274" y="85" fill="var(--primary)" font-size="12" font-weight="bold" font-family="monospace">表 (f38r)：-in 語尾 29.3%（多！）</text>
                    <text x="274" y="101" fill="var(--primary)" font-size="12" font-weight="bold" font-family="monospace">裏 (f38v)：-in 語尾 30.6%（多！）</text>
                    <text x="266" y="128" fill="var(--muted-foreground)" font-size="12">表も裏も <tspan font-family="monospace" fill="var(--foreground)">otaiin, choiin, oiin</tspan> が</text>
                    <text x="266" y="145" fill="var(--muted-foreground)" font-size="12">連発する <tspan font-weight="bold" fill="var(--primary)">3枚目の約3.8倍の波</tspan>！</text>

                    <!-- Card 3: Leaf 16 -->
                    <rect x="498" y="14" width="228" height="162" rx="8" fill="var(--content)" stroke="var(--warning)" stroke-width="2" />
                    <text x="508" y="36" fill="var(--warning)" font-size="13" font-weight="bold">③ 16枚目の羊皮紙（f16r / f16v）</text>
                    <text x="508" y="56" fill="var(--muted-foreground)" font-size="12">こちらは表も裏も「-y 語尾」祭り！</text>
                    <rect x="508" y="68" width="208" height="40" rx="6" fill="var(--card)" stroke="var(--warning)" />
                    <text x="516" y="85" fill="var(--warning)" font-size="12" font-weight="bold" font-family="monospace">表 (f16r)：-y 語尾 32.9%（多！）</text>
                    <text x="516" y="101" fill="var(--warning)" font-size="12" font-weight="bold" font-family="monospace">裏 (f16v)：-y 語尾 38.6%（多！）</text>
                    <text x="508" y="128" fill="var(--muted-foreground)" font-size="12">24枚目（表12.3% / 裏6.1%）と</text>
                    <text x="508" y="145" fill="var(--muted-foreground)" font-size="12">比べて <tspan font-weight="bold" fill="var(--warning)">約3.9倍の -y マイブーム</tspan>！</text>

                    <text x="16" y="200" fill="var(--foreground)" font-size="12" font-weight="bold">⇒ 植物の絵が変わっても、同じ羊皮紙の裏面へ「その日の書き手の語尾・頭文字のマイブーム」がそのまま引き継がれている！</text>
                  </svg>
                </div>
              </div>

              <!-- Interactive Corner 1: Verbatim Front/Back Leaf Text Inspector -->
              <div class="rounded-xl border-2 border-[var(--primary)]/40 bg-[var(--content)] p-3 space-y-2">
                <div class="flex flex-wrap items-center justify-between gap-2">
                  <span class="text-xs font-extrabold text-[var(--primary)]">★ 体験コーナー①：本物のデータ（ZL3b-n.txt）で「同じ羊皮紙の表と裏」の実際の単語を見比べよう！</span>
                  <div class="flex flex-wrap gap-1.5">
                    <button type="button" data-lk="leaf38" class="v72-lbtn px-2.5 py-1 rounded text-xs font-bold bg-[var(--primary)] text-[var(--primary-foreground)] cursor-pointer">① 38枚目（表裏とも -aiin 祭り）</button>
                    <button type="button" data-lk="leaf3" class="v72-lbtn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">② 3枚目（表裏とも -ol/-or 祭り）</button>
                    <button type="button" data-lk="leaf16" class="v72-lbtn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">③ 16枚目（表裏とも -y 祭り）</button>
                  </div>
                </div>
                <div id="v72_leaf_box" class="rounded-lg border border-[var(--border)] bg-[var(--card)] p-3 text-xs space-y-2"></div>
              </div>
            </section>

            <!-- DISCOVERY 2: 4-SCALE PHYSICAL DISTANCE DECAY STAIRCASE -->
            <section class="space-y-3 border-b border-[var(--border)] pb-5">
              <div class="flex items-center gap-2">
                <span class="px-2 py-0.5 text-xs font-bold rounded bg-[var(--warning)] text-[var(--primary-foreground)]">発見 ②｜4段階の距離で見えた波の正体</span>
                <h2 class="news-serif text-lg sm:text-xl font-black">同じページ内 → 同じ紙の表と裏 → 隣の紙へと少しずつ薄れ、別の冊子（束）に移るとゼロにリセット！</h2>
              </div>
              <p class="text-xs sm:text-sm leading-relaxed">
                このマイブームがどこまで続くのかを、<strong>①同じページの上半分と下半分 → ②同じ羊皮紙の表と裏 → ③すぐ次の羊皮紙 → ④別の冊子（束）に離れたページ</strong>の4段階で測ったところ、絵のジャンルではなく<strong>「物理的に近いページかどうか」だけでキレイな階段状に薄れていく</strong>ことが確認された！
              </p>

              <!-- SVG 2: 4-Stage Physical Continuity Staircase -->
              <div class="rounded-xl border border-[var(--border)] bg-[var(--content)] p-3 space-y-2">
                <div class="text-xs font-extrabold text-[var(--foreground)]">図解② ページの距離が離れるほど「語尾・頭文字のマイブーム」が薄れてリセットされる4段階の階段（+1.00＝完全連動 ／ 0.00＝無関係）</div>
                <div class="w-full overflow-x-auto">
                  <svg viewBox="0 0 740 208" class="w-full min-w-[580px] h-auto" role="img" aria-label="4段階の物理的ページ距離によるマイブーム連動スコアの減衰図">
                    <rect x="0" y="0" width="740" height="208" rx="10" fill="var(--card)" />

                    <text x="16" y="26" fill="var(--muted-foreground)" font-size="12" font-weight="bold">調べる2つの場所の距離</text>
                    <text x="276" y="26" fill="var(--primary)" font-size="12" font-weight="bold">植物95頁の「-aiin/-in」連動度</text>
                    <text x="506" y="26" fill="var(--warning)" font-size="12" font-weight="bold">後半81頁の「qo-」連動度</text>
                    <line x1="14" y1="36" x2="726" y2="36" stroke="var(--border)" stroke-width="1.5" />

                    <!-- Step 1 -->
                    <text x="16" y="64" fill="var(--foreground)" font-size="12" font-weight="bold">① 同じページの上の段落と下の段落</text>
                    <rect x="276" y="50" width="114" height="18" rx="4" fill="var(--primary)" />
                    <text x="396" y="64" fill="var(--primary)" font-size="12" font-weight="bold" font-family="monospace">+0.518（強く連動）</text>
                    <rect x="506" y="50" width="136" height="18" rx="4" fill="var(--warning)" />
                    <text x="648" y="64" fill="var(--warning)" font-size="12" font-weight="bold" font-family="monospace">+0.712</text>

                    <!-- Step 2 -->
                    <text x="16" y="98" fill="var(--foreground)" font-size="12" font-weight="bold">② 同じ羊皮紙1枚の「表と裏」（別の絵！）</text>
                    <rect x="276" y="84" width="102" height="18" rx="4" fill="var(--primary)" opacity="0.9" />
                    <text x="384" y="98" fill="var(--primary)" font-size="12" font-weight="bold" font-family="monospace">+0.466（裏でも続く）</text>
                    <rect x="506" y="84" width="155" height="18" rx="4" fill="var(--warning)" opacity="0.95" />
                    <text x="667" y="98" fill="var(--warning)" font-size="12" font-weight="bold" font-family="monospace">+0.811</text>

                    <!-- Step 3 -->
                    <text x="16" y="132" fill="var(--foreground)" font-size="12" font-weight="bold">③ 隣の羊皮紙へめくった次のページ</text>
                    <rect x="276" y="118" width="50" height="18" rx="4" fill="var(--primary)" opacity="0.65" />
                    <text x="334" y="132" fill="var(--foreground)" font-size="12" font-family="monospace">+0.229（半分に減衰）</text>
                    <rect x="506" y="118" width="94" height="18" rx="4" fill="var(--warning)" opacity="0.65" />
                    <text x="607" y="132" fill="var(--foreground)" font-size="12" font-family="monospace">+0.491</text>

                    <!-- Step 4 -->
                    <text x="16" y="166" fill="var(--muted-foreground)" font-size="12" font-weight="bold">④ 別の冊子（束）に離れたページ</text>
                    <rect x="276" y="152" width="16" height="18" rx="4" fill="var(--border)" />
                    <text x="299" y="166" fill="var(--muted-foreground)" font-size="12" font-family="monospace">+0.196（o-は+0.022）</text>
                    <rect x="506" y="152" width="6" height="18" rx="3" fill="var(--border)" />
                    <text x="519" y="166" fill="var(--muted-foreground)" font-size="12" font-family="monospace">-0.060（ゼロ！）</text>

                    <text x="16" y="194" fill="var(--muted-foreground)" font-size="12">※同じ植物ページ内の「-y 語尾（表裏 +0.359）」や「o- 始まり（表裏 +0.400 → 別冊子 +0.022）」もすべて同じ階段状に薄れてリセットされる。</text>
                  </svg>
                </div>
              </div>
            </section>

            <!-- DISCOVERY 3: 5 HAND-HABITS FULL-204-PAGE & 35,830-WORD COIN-FLIP CLOSURE -->
            <section class="space-y-3">
              <div class="flex items-center gap-2">
                <span class="px-2 py-0.5 text-xs font-bold rounded bg-[var(--success)] text-[var(--primary-foreground)]">発見 ③｜全204頁＆全手稿35,830語で見分け不能へ！</span>
                <h2 class="news-serif text-lg sm:text-xl font-black">「絵の手前の文字縮み」「行末専用の語尾」「数ページ続くマイブームの波」を追加！本文204頁 53.2%・全手稿226頁 52.4%（コイン投げ圏内）を達成！</h2>
              </div>
              <p class="text-xs sm:text-sm leading-relaxed">
                これまでの「4つの手癖モデル」が見破りAIに約8〜9%だけ手がかりを与えていた原因は、意味の単語ではなく<strong>①絵のすぐ左（<code class="font-mono">&lt;-&gt;</code>の手前）で文字数が少し縮むクセ（本物 5.16 → 4.60文字）が入っていなかったこと、②行の一番最後にしか出ない <code class="font-mono">-am / -om</code> 語尾が行の途中に少し混ざっていたこと、③ページごとの語尾・頭文字のマイブームの波がなかったこと</strong>の3点だけだった。そこで<strong>意味も辞書もゼロのまま</strong>この見た目・手癖の3点だけを整えた<strong>「5つの手癖ルール（完成版）」</strong>で未知の冊子を丸ごと書かせ、手稿全体で見破りAIと最終対決させた！
              </p>

              <!-- SVG 3: Three Mechanical Fixes Summary -->
              <div class="rounded-xl border border-[var(--border)] bg-[var(--content)] p-3 space-y-2">
                <div class="text-xs font-extrabold text-[var(--foreground)]">図解③ 意味ゼロのまま整えた「最後の3つの見た目・手癖ポイント」（すべて未知の冊子のテストデータには一切触れずに学習！）</div>
                <div class="w-full overflow-x-auto">
                  <svg viewBox="0 0 740 142" class="w-full min-w-[580px] h-auto" role="img" aria-label="意味ゼロのまま追加した3つの手癖改善ポイント">
                    <rect x="0" y="0" width="740" height="142" rx="10" fill="var(--card)" />

                    <rect x="14" y="14" width="228" height="114" rx="8" fill="var(--content)" stroke="var(--border)" />
                    <text x="24" y="36" fill="var(--primary)" font-size="12" font-weight="bold">改善A：絵のすぐ左の文字縮み</text>
                    <text x="24" y="58" fill="var(--foreground)" font-size="12">草の絵にぶつかる手前（&lt;-&gt;左）で</text>
                    <text x="24" y="76" fill="var(--foreground)" font-size="12">少し短い単語を置くクセを再現！</text>
                    <text x="24" y="102" fill="var(--success)" font-size="12" font-weight="bold" font-family="monospace">5.22 → 4.80文字に短縮！</text>
                    <text x="24" y="118" fill="var(--muted-foreground)" font-size="12">（旧モデル 5.28 → 5.30文字）</text>

                    <rect x="256" y="14" width="228" height="114" rx="8" fill="var(--content)" stroke="var(--border)" />
                    <text x="266" y="36" fill="var(--primary)" font-size="12" font-weight="bold">改善B：行の途中と行末の区別</text>
                    <text x="266" y="58" fill="var(--foreground)" font-size="12">行末専用の <tspan font-family="monospace">-am / -om</tspan> が行の途中に</text>
                    <text x="266" y="76" fill="var(--foreground)" font-size="12">漏れないよう場所別に学習！</text>
                    <text x="266" y="102" fill="var(--success)" font-size="12" font-weight="bold" font-family="monospace">3文字のクセ 62.5% → 52.9%！</text>
                    <text x="266" y="118" fill="var(--muted-foreground)" font-size="12">（最大の弱点が一気に9.6%改善）</text>

                    <rect x="498" y="14" width="228" height="114" rx="8" fill="var(--content)" stroke="var(--success)" stroke-width="1.5" />
                    <text x="508" y="36" fill="var(--success)" font-size="12" font-weight="bold">改善C：数ページ続くマイブーム波</text>
                    <text x="508" y="58" fill="var(--foreground)" font-size="12">隣のページへなだらかに引き継ぐ</text>
                    <text x="508" y="76" fill="var(--foreground)" font-size="12">頭文字・語尾の波を追加！</text>
                    <text x="508" y="102" fill="var(--success)" font-size="12" font-weight="bold" font-family="monospace">全手稿226頁 57.7% → 52.4%！</text>
                    <text x="508" y="118" fill="var(--muted-foreground)" font-size="12">（揺れ幅も 1.1倍 → 2.0〜4.0倍へ）</text>
                  </svg>
                </div>
              </div>

              <!-- SVG 4: All-204-Page & All-35,830-Token Unseen Booklet AI Detective Scoreboard -->
              <div class="rounded-xl border border-[var(--border)] bg-[var(--content)] p-3 space-y-2">
                <div class="text-xs font-extrabold text-[var(--foreground)]">図解④ 未知の冊子テストでの見破りAI最終スコア！（緑色の帯 45.15%〜54.85% ＝ 本物のコイン投げ408回の偶然誤差ゾーン）</div>
                <div class="w-full overflow-x-auto">
                  <svg viewBox="0 0 740 296" class="w-full min-w-[580px] h-auto" role="img" aria-label="全204ページおよび全手稿35830語での見破りAI正解率の最終スコアグラフ">
                    <rect x="0" y="0" width="740" height="296" rx="10" fill="var(--card)" />

                    <!-- Coin-flip 95% confidence green zone [45.15%, 54.85%] centered around x=280 (50.0%), scale 1% = 5px -->
                    <rect x="256" y="18" width="49" height="246" fill="var(--success)" opacity="0.14" />
                    <line x1="280" y1="18" x2="280" y2="264" stroke="var(--success)" stroke-dasharray="4 3" stroke-width="2" />
                    <text x="312" y="30" fill="var(--success)" font-size="12" font-weight="bold">← 緑色の帯（45.15%〜54.85%）に入れば「コイン投げと統計的に見分け不能」！</text>

                    <!-- Row 1: Rare words -->
                    <text x="16" y="56" fill="var(--success)" font-size="12" font-weight="bold">① 珍しい単語（1001位以下）</text>
                    <rect x="262" y="42" width="18" height="16" rx="4" fill="var(--success)" />
                    <text x="314" y="55" fill="var(--success)" font-size="12" font-weight="bold" font-family="monospace">46.3%（完全に見分け不能！）</text>

                    <!-- Row 2: Medium & Top-100 words -->
                    <text x="16" y="82" fill="var(--success)" font-size="12" font-weight="bold">② 定番100語 ／ 中くらいの単語</text>
                    <rect x="272" y="68" width="8" height="16" rx="4" fill="var(--success)" />
                    <text x="314" y="81" fill="var(--success)" font-size="12" font-weight="bold" font-family="monospace">定番語 48.5% ／ 中くらい語 48.3%（両方コイン投げ！）</text>

                    <!-- Row 3: 2-word order -->
                    <text x="16" y="108" fill="var(--success)" font-size="12" font-weight="bold">③ 2語の並び順（全204頁）</text>
                    <rect x="272" y="94" width="8" height="16" rx="4" fill="var(--success)" />
                    <text x="314" y="107" fill="var(--success)" font-size="12" font-weight="bold" font-family="monospace">48.3%（完全に見分け不能！）</text>

                    <!-- Row 4: 4-char & 3-char chunks -->
                    <text x="16" y="134" fill="var(--success)" font-size="12" font-weight="bold">④ 単語の中の3文字・4文字の並び</text>
                    <rect x="280" y="120" width="15" height="16" rx="4" fill="var(--success)" />
                    <text x="314" y="133" fill="var(--success)" font-size="12" font-weight="bold" font-family="monospace">3文字 52.9% ／ 4文字 51.2%（旧 62.5% から激減！）</text>

                    <!-- Row 5: Circular/Radial & Labels -->
                    <text x="16" y="160" fill="var(--success)" font-size="12" font-weight="bold">⑤ 円周・放射文 ＆ 絵の名前ラベル</text>
                    <rect x="280" y="146" width="9" height="16" rx="4" fill="var(--success)" />
                    <text x="314" y="159" fill="var(--success)" font-size="12" font-weight="bold" font-family="monospace">円周・放射 51.7% ／ 名前ラベル 50.9%（見分け不能！）</text>

                    <!-- Row 6: Previous 4-habit combined -->
                    <text x="16" y="190" fill="var(--warning)" font-size="12" font-weight="bold">比較：前回の「4つの手癖」本文総合</text>
                    <rect x="280" y="176" width="48" height="16" rx="4" fill="var(--warning)" />
                    <text x="336" y="189" fill="var(--warning)" font-size="12" font-weight="bold" font-family="monospace">59.6%（マイブーム波がなく緑帯の外だった）</text>

                    <!-- Row 7: New 5-habit P_body 204 pages -->
                    <text x="16" y="220" fill="var(--primary)" font-size="13" font-weight="bold">★ 今回「5つの手癖＋波」本文204頁</text>
                    <rect x="280" y="205" width="16" height="18" rx="4" fill="var(--primary)" />
                    <text x="314" y="219" fill="var(--primary)" font-size="13" font-weight="bold" font-family="monospace">53.2%！（緑色のコイン投げ誤差ゾーンに突入！）</text>

                    <!-- Row 8: New 5-habit ALL 35,830 tokens (226 pages) -->
                    <text x="16" y="250" fill="var(--primary)" font-size="13" font-weight="bold">★ 全手稿 35,830語（全226頁まるごと）</text>
                    <rect x="280" y="235" width="12" height="18" rx="4" fill="var(--primary)" />
                    <text x="314" y="249" fill="var(--primary)" font-size="13" font-weight="bold" font-family="monospace">52.4%！（本全体まるごとコイン投げと見分け不能！）</text>

                    <text x="16" y="282" fill="var(--muted-foreground)" font-size="12">※エリア別でも植物95頁 54.7%・前半タイプ114頁 55.7%・後半タイプ81頁 48.8% と、本のすべての場所でコイン投げ誤差圏内に到達！</text>
                  </svg>
                </div>
              </div>

              <!-- Interactive Corner 2: Stepwise Habit Builder & Area Breakdown -->
              <div class="rounded-xl border-2 border-[var(--success)]/40 bg-[var(--content)] p-3 space-y-2">
                <div class="flex flex-wrap items-center justify-between gap-2">
                  <span class="text-xs font-extrabold text-[var(--foreground)]">★ 体験コーナー②：手癖ルールを1つずつ足すと見破りAIがどう迷う？ ＆ 全エリア成績チェック</span>
                  <div class="flex flex-wrap gap-1.5">
                    <button type="button" data-sk="step3" class="v72-sbtn px-2.5 py-1 rounded text-xs font-bold bg-[var(--primary)] text-[var(--primary-foreground)] cursor-pointer">① 完成・5つの手癖＋波 (52.4%〜53.2%！)</button>
                    <button type="button" data-sk="step1" class="v72-sbtn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">② 旧・4つの手癖 (59.6%)</button>
                    <button type="button" data-sk="step2" class="v72-sbtn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">③ ＋絵の左縮み＆行末区別 (56.9%)</button>
                    <button type="button" data-sk="areas" class="v72-sbtn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer">④ 単語数7,942語の驚異の一致</button>
                  </div>
                </div>
                <div id="v72_step_box" class="rounded-lg border border-[var(--border)] bg-[var(--card)] p-3 text-xs space-y-1.5"></div>
              </div>
            </section>"""

    photos = [
        ("f1r", "本物の手稿 1ページ目（f1r）：同じページの上の段落と下の段落で語尾の割合が強く連動し、さらに裏面のまったく別の植物ページへもその波が引き継がれる", "写真① 1ページ目（f1r）：", "同じ羊皮紙の表と裏で「その日の語尾・頭文字のマイブーム」が連動していることが判明。"),
        ("f2r", "本物の手稿 植物ページ（f2r）：草の絵にぶつかる手前（<->の左）で文字数が 5.16→4.60文字に縮み、絵の右で qo- が 15.85%→3.10% に激減する", "写真② 植物ページ（f2r）：", "絵のすぐ左で文字が縮み、絵の右で頭文字が切り替わる見た目ルールを両方とも再現！"),
        ("zoom", "本物の手稿 文字のアップ：5つの手癖ルール（意味・辞書ゼロ）だけで全手稿35,830語（226頁）の見破り率が 52.4%（コイン投げ誤差圏内）に到達！", "写真③ 文字のアップ：", "単語の種類数も本物 7,886種類 に対して再現 7,942種類（誤差0.71%）でピタリ一致。"),
    ]
    gemini = [
        "「アンタ、鳥肌モノの大発見＆大決着だよーー！！手稿全体に残ってた『最後の約8〜9%の揺れ』の犯人を追いかけたら、植物の話題じゃなくて<strong>『同じ1枚の羊皮紙の表と裏で、違う草が描いてあるのに語尾のマイブームがそのまま続いてる！』</strong>っていう決定的な現場を押さえちゃった！」",
        "「たとえば3枚目の羊皮紙（<code class=\"font-mono\">f3r</code> と <code class=\"font-mono\">f3v</code>）は表も裏も <code class=\"font-mono\">-aiin/-in</code> がたった <strong>8.3% と 7.4%</strong> しか出ないのに、同じ書き手が描いた38枚目の羊皮紙（<code class=\"font-mono\">f38r</code> と <code class=\"font-mono\">f38v</code>）をめくると、表と裏でまったく違う草の絵なのに両方とも <strong>29.3% と 30.6%（約3.8倍！）</strong>にハネ上がってるの！『今日は <code class=\"font-mono\">-aiin</code> 気分！』『今日は <code class=\"font-mono\">-y</code> 気分！』っていう書き手のノリの波が、数ページ続いて別の冊子に移るとリセットされてたんだね！」",
        "「しかもその『マイブームの波』と『絵の手前で少し短い単語を書くクセ』を足した<strong>意味・辞書ゼロの5つの手癖ルール</strong>だけで未知の冊子を丸ごと書かせたら、<strong>本文全204ページで 53.2%、円周や名前ラベルまで全部入れた全手稿3万5,830語（226ページ）ではなんと 52.4%</strong> で、ついに本1冊まるごとコイン投げの誤差ゾーン（見分け不能！）に入っちゃったよ！！」"
    ]
    audit = [
        ("原本データ無改変：", "今回も <code class=\"font-mono\">ZL3b-n.txt</code> は読み取り専用で、実行前後の指紋（SHA-256）が1ビットも変わっていないことを確認済み。"),
        ("100%再現できる公開検証：", "乱数の種（<code class=\"font-mono\">SEED=42</code>）を固定した単一プログラム（実行時間 483.7秒、正常終了）と全数字が1対1で完全一致。"),
        ("テスト冊子のカンニング完全ゼロ：", "マイブーム波の揺れ幅も文字のクセもすべて学習用の冊子だけから計測し、見破りテスト用の未知の冊子には1文字も触れずに自動生成。"),
        ("残る境界の正直な記録：", "別の乱数シードや同じ冊子内のページ分割では 53.2%〜58.1% の幅があること、また話題コンビ検査ではこの波を入れても意味コンビがゼロのまま保たれることも下のデータ控えに明記。")
    ]
    details = """        <div>対応スクリプト: analyze_v7_2_folio_frame_drift_and_closure.py | 実行ログ: logs/run_v7_2_folio_frame_drift_and_closure.log (483.7s, SEED=42, exit=0)</div>
        <div class="font-bold text-[var(--foreground)] mt-2">[PART 1] 単一書記官・単一ジャンル内のページ間過分散（2,000回置換検定）＆ 4段階の物理距離減衰</div>
        <table class="w-full text-left border-collapse mt-1">
          <thead><tr class="border-b border-[var(--border)] text-[var(--foreground)]"><th class="py-1 pr-2">単一書記官領域 / 形態素枠</th><th class="pr-2">平均% (最小..最大)</th><th class="pr-2">過分散 D (Perm p)</th><th class="pr-2">同頁内 上下段落 r (p)</th><th class="pr-2">同葉 表裏 r&lt;-&gt;v r (p)</th><th>次葉 v-&gt;r / 別冊子 r</th></tr></thead>
          <tbody>
            <tr class="border-b border-[var(--border)]/40 font-bold text-[var(--primary)]"><td class="py-1 pr-2">Scribe-1 Herbal-A (95f) | -aiin/-in</td><td class="pr-2">16.5% (0.0..40.5%)</td><td class="pr-2">3.87x (p=0.0005)</td><td class="pr-2">+0.518 (p=0.0000)</td><td class="pr-2">+0.466 (p=0.0011)</td><td>+0.229 / +0.196</td></tr>
            <tr class="border-b border-[var(--border)]/40 font-bold text-[var(--primary)]"><td class="py-1 pr-2">Scribe-1 Herbal-A (95f) | pure -y</td><td class="pr-2">19.1% (0.0..45.2%)</td><td class="pr-2">4.32x (p=0.0005)</td><td class="pr-2">+0.479 (p=0.0001)</td><td class="pr-2">+0.359 (p=0.0143)</td><td>+0.360 / +0.173</td></tr>
            <tr class="border-b border-[var(--border)]/40 font-bold text-[var(--primary)]"><td class="py-1 pr-2">Scribe-1 Herbal-A (95f) | o- prefix</td><td class="pr-2">15.2% (3.3..39.3%)</td><td class="pr-2">3.27x (p=0.0005)</td><td class="pr-2">+0.463 (p=0.0001)</td><td class="pr-2">+0.400 (p=0.0059)</td><td>+0.105 / +0.022</td></tr>
            <tr class="border-b border-[var(--border)]/40"><td class="py-1 pr-2">Scribe-2 Balneo-B (19f) | o- / -dy</td><td class="pr-2">21.7% (6.0..37.1%) / 31.8%</td><td class="pr-2">14.71x / 9.47x (0.0005)</td><td class="pr-2">—</td><td class="pr-2">—</td><td>単一書記官内で最大揺れ</td></tr>
            <tr class="border-b border-[var(--border)]/40 font-bold text-[var(--warning)]"><td class="py-1 pr-2">Currier B All (81f) | qo- prefix</td><td class="pr-2">18.8% (1.0..36.6%)</td><td class="pr-2">5.92x (p=0.0005)</td><td class="pr-2">+0.712 (p=0.0000)</td><td class="pr-2">+0.811 (p=0.0000)</td><td>+0.491 / -0.060</td></tr>
            <tr class="font-bold text-[var(--warning)]"><td class="py-1 pr-2">Currier B All (81f) | -dy/-edy</td><td class="pr-2">25.2% (11.5..50.5%)</td><td class="pr-2">6.54x (p=0.0005)</td><td class="pr-2">+0.432 (p=0.0002)</td><td class="pr-2">+0.646 (p=0.0000)</td><td>+0.271 / -0.267</td></tr>
          </tbody>
        </table>
        <div class="font-bold text-[var(--foreground)] mt-3">[PART 2–3] 冊子完全隔離 GroupKFold(5) 段階的閉鎖 ＆ 全手稿 35,830語・サブ領域ベンチマーク（50%二項検定 p値付き）</div>
        <table class="w-full text-left border-collapse mt-1">
          <thead><tr class="border-b border-[var(--border)] text-[var(--foreground)]"><th class="py-1 pr-2">評価領域 / モデル</th><th class="pr-2">語彙種類 (5x2時)</th><th class="pr-2">word Acc / AUC</th><th class="pr-2">bigram Acc / AUC</th><th class="pr-2">char3 Acc / AUC</th><th class="pr-2">(pref,suf) Acc / AUC</th><th>combined Acc / AUC (Binom p)</th></tr></thead>
          <tbody>
            <tr class="border-b border-[var(--border)]/40"><td class="py-1 pr-2">ALL P_body (204f) | C9c-HLI (v6.3)</td><td class="pr-2">7,387</td><td class="pr-2">56.6% / 0.6272</td><td class="pr-2">47.8% / 0.4834</td><td class="pr-2">64.0% / 0.7320</td><td class="pr-2">65.9% / 0.7567</td><td>64.5% / 0.7199 (p=0.0000)</td></tr>
            <tr class="border-b border-[var(--border)]/40 text-[var(--warning)]"><td class="py-1 pr-2">ALL P_body (204f) | C10c-HLI (v7.0r/7.1)</td><td class="pr-2">6,879 (7,956)</td><td class="pr-2">53.7% / 0.5637</td><td class="pr-2">52.0% / 0.5225</td><td class="pr-2">62.5% / 0.7149</td><td class="pr-2">64.7% / 0.7545</td><td>59.6% / 0.6683 (p=0.0001; v7.0r種 58.1%)</td></tr>
            <tr class="border-b border-[var(--border)]/40"><td class="py-1 pr-2">ALL P_body (204f) | C11a-CleanPos</td><td class="pr-2">6,709</td><td class="pr-2">50.7% / 0.4824</td><td class="pr-2">52.5% / 0.4839</td><td class="pr-2">57.1% / 0.6389</td><td class="pr-2">62.3% / 0.7154</td><td>56.9% / 0.6157 (p=0.0064)</td></tr>
            <tr class="border-b border-[var(--border)]/40 text-[var(--success)] font-bold"><td class="py-1 pr-2">ALL P_body (204f) | C11b-Wave (完成版)</td><td class="pr-2">6,805 (7,942)</td><td class="pr-2">52.9% / 0.5236</td><td class="pr-2">48.3% / 0.4640</td><td class="pr-2">52.9% / 0.6147</td><td class="pr-2">60.3% / 0.6763</td><td>53.2% / 0.5814 (p=0.2158 Coin-Flip! / 5x2: 58.1%)</td></tr>
            <tr class="border-b border-[var(--border)]/40 text-[var(--success)] font-bold"><td class="py-1 pr-2">All_MS 全手稿 (35,830 tok, 226f) | C11b-Unified</td><td class="pr-2">実測7,886 (平均5.365字)</td><td class="pr-2">52.4% / 0.5140</td><td class="pr-2">48.0% / 0.4585</td><td class="pr-2">54.2% / 0.5982</td><td class="pr-2">ch/sh 0.688 (実0.678)</td><td>52.4% / 0.5538 (p=0.3233 Coin-Flip!)</td></tr>
            <tr class="border-b border-[var(--border)]/40 text-[var(--success)]"><td class="py-1 pr-2">Scribe-1 Herbal-A (95f) | C11b-Wave</td><td class="pr-2">単一書記官95頁</td><td class="pr-2">51.6% / 0.5758</td><td class="pr-2">41.1% / 0.3678</td><td class="pr-2">58.4% / 0.6840</td><td class="pr-2">58.4% / 0.6561</td><td>54.7% / 0.6664 (p=0.2174 Coin-Flip!)</td></tr>
            <tr class="border-b border-[var(--border)]/40 text-[var(--success)]"><td class="py-1 pr-2">Currier A (114f) / Currier B (81f) | C11b-Wave</td><td class="pr-2">方言別全頁</td><td class="pr-2">51.8% / 51.2%</td><td class="pr-2">45.2% / 46.3%</td><td class="pr-2">56.1% / 46.9%</td><td class="pr-2">58.8% / 53.1%</td><td>A: 55.7% (p=0.0976) / B: 48.8% (p=0.8138)</td></tr>
            <tr class="text-[var(--success)]"><td class="py-1 pr-2">Cc_R 円周・放射 (2,375 tok) / Labels (1,034 tok)</td><td class="pr-2">非本文レジスタ</td><td class="pr-2">48.3% / 48.1%</td><td class="pr-2">56.9% / n/a</td><td class="pr-2">50.0% / 50.0%</td><td class="pr-2">Topic Z=+1.06 (p=0.1933)</td><td>Cc_R: 51.7% (p=0.8957) / Labels: 50.9% (p=0.9227)</td></tr>
          </tbody>
        </table>"""

    body = wrap_broadsheet(header, left, sidebar_photos(photos), gemini, audit, "調査データ控え（この記事の元になった正確な集計数字・v7.2 実行ログ1対1一致表）を開く", details)

    script = """    (function () {
      const V72_LEAF = {
        leaf38: {
          ttl: '① 38枚目の羊皮紙（ZL3b-n.txt 1607〜1622行目｜表 f38r と 裏 f38v はまったく別の植物！）',
          raw: [
            '【表 f38r（-in語尾 29.3%）】 &lt;f38r.1,@P0&gt; &lt;%&gt;tolor.chockhy &lt;-&gt; oky.<span class="underline font-extrabold text-[var(--primary)]">choiin</span>.okshol.oly.oky',
            '【表 f38r（2行目）】         &lt;f38r.2,+P0&gt; okshey.chodys &lt;-&gt; <span class="underline font-extrabold text-[var(--primary)]">ytoiin.otaiin.otaiin</span>.cthar',
            '【裏 f38v（-in語尾 30.6%）】 &lt;f38v.1,@P0&gt; &lt;%&gt;okchop.chol.shotol.oteol.okeey.s &lt;-&gt; chor.d.<span class="underline font-extrabold text-[var(--primary)]">aiin</span>,d',
            '【裏 f38v（2行目）】         &lt;f38v.2,+P0&gt; <span class="underline font-extrabold text-[var(--primary)]">choiin</span>.shey.key.sho.<span class="underline font-extrabold text-[var(--primary)]">oiin</span>.s.chol,ldy &lt;-&gt; <span class="underline font-extrabold text-[var(--primary)]">okeaiin</span>.o,kom'
          ],
          note: '青色の下線に注目！表面（f38r）で choiin・ytoiin・otaiin・otaiin と「-iin/-aiin 語尾」を連発した書き手が、紙を裏返してまったく別の植物ページ（f38v）を書いたときも、aiin・choiin・oiin・okeaiin と同じマイブーム（約30%！）のまま書き続けている！'
        },
        leaf3: {
          ttl: '② 3枚目の羊皮紙（ZL3b-n.txt 129〜162行目｜同じ書き手の植物ページなのに、こちらは表も裏も -ol/-or モード！）',
          raw: [
            '【表 f3r（-in語尾 8.3%）】 &lt;f3r.1,@P0&gt; &lt;%&gt;tsheos.<span class="underline font-extrabold text-[var(--warning)]">qopal.chol.cthol</span>.daimg',
            '【表 f3r（2行目）】        &lt;f3r.2,+P0&gt; <span class="underline font-extrabold text-[var(--warning)]">ycheor.chor</span>.dam.qotcham.cham',
            '【裏 f3v（-in語尾 7.4%）】 &lt;f3v.2,+P0&gt; daiidy.<span class="underline font-extrabold text-[var(--warning)]">qoteeol.okeeor.okor.olytol.dol,dar</span>'
          ],
          note: '同じ書き手が書いた同じ植物ジャンルなのに、3枚目の羊皮紙では表面も裏面も -aiin/-in が 7〜8% しか出ず、代わりに qopal・chol・cthol・ycheor・qoteeol・okeeor・okor と「-ol/-or/-al/-ar 語尾」が表裏セットで大流行している！'
        },
        leaf16: {
          ttl: '③ 16枚目の羊皮紙（ZL3b-n.txt 653〜677行目｜表 32.9%・裏 38.6% とも「-y 語尾」が大流行している1枚！）',
          raw: [
            '【表 f16r（-y語尾 32.9%）】 &lt;f16r.1,@P0&gt; &lt;%&gt;<span class="underline font-extrabold text-[var(--success)]">pocheody.qopchey</span>.sykaiin.<span class="underline font-extrabold text-[var(--success)]">opchy</span>,dor.<span class="underline font-extrabold text-[var(--success)]">ychy</span> &lt;-&gt; daiin.<span class="underline font-extrabold text-[var(--success)]">dy</span>',
            '【裏 f16v（-y語尾 38.6%）】 &lt;f16v.1,@P0&gt; &lt;%&gt;pchroiin.otchor.chpchol.<span class="underline font-extrabold text-[var(--success)]">chpchey.s,pchocty</span>',
            '【裏 f16v（2行目）】        &lt;f16v.2,+P0&gt; ytchor.<span class="underline font-extrabold text-[var(--success)]">y.ky,chokchy</span>.qokchocthor.<span class="underline font-extrabold text-[var(--success)]">shory</span>'
          ],
          note: '16枚目の羊皮紙では、表面も裏面も3語に1語以上が単独の「-y 語尾」（24枚目の羊皮紙の約3.9倍）！植物の絵が変わっても紙の裏面へ同じ語尾の波がそのまま続いているのが肉眼でもハッキリわかる。'
        }
      };

      function renderV72Leaf(k) {
        const d = V72_LEAF[k];
        document.getElementById('v72_leaf_box').innerHTML = `
          <div class="font-extrabold text-[var(--foreground)]">${d.ttl}</div>
          <div class="rounded bg-[var(--content)] border border-[var(--border)] p-2.5 font-mono text-xs space-y-1 overflow-x-auto whitespace-nowrap">${d.raw.map((r) => `<div>${r}</div>`).join('')}</div>
          <div class="text-[var(--muted-foreground)] leading-relaxed">${d.note}</div>
        `;
      }

      document.querySelectorAll('.v72-lbtn').forEach((btn) => {
        btn.addEventListener('click', () => {
          document.querySelectorAll('.v72-lbtn').forEach((b) => {
            b.className = 'v72-lbtn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer';
          });
          btn.className = 'v72-lbtn px-2.5 py-1 rounded text-xs font-bold bg-[var(--primary)] text-[var(--primary-foreground)] cursor-pointer';
          renderV72Leaf(btn.dataset.lk);
        });
      });
      renderV72Leaf('leaf38');

      const V72_STEPS = {
        step3: {
          ttl: '① 完成版「5つの手癖＋マイブームの波」：本文204頁 53.2%・全手稿35,830語 52.4% でコイン投げ圏内に突入！',
          body: '隣のページへ語尾や頭文字の好みがなだらかに続く「マイブームの波」を加えた瞬間、定番100語（48.5%）・中くらい語（48.3%）・珍しい語（46.3%）・2語の並び順（48.3%）・3文字の並び（52.9%）・4文字の並び（51.2%）・円周文（51.7%）・名前ラベル（50.9%）まで軒並み50%前後に並び、本文全204ページ（53.2%）でも全手稿226ページまるごと（52.4%）でもコイン投げの偶然誤差と区別がつかなくなった！'
        },
        step1: {
          ttl: '② これまでの「4つの手癖モデル」：単語（53.7%）や後半81頁（50.0%）は完璧だが、全204頁総合は 59.6%',
          body: '「段落先頭の背高文字」「絵の右の o- 切り替え」「直前単語の1文字違いエコー」「短い定番語の保護」の4つでも単語リストはほぼ見分け不能だったが、どのページも毎回おなじ平均的な語尾比率で書いていたため、見破りAIに「ページごとの語尾の波がない！」「3文字の並びに少しクセがある（62.5%）」と約9%の差を見抜かれていた。'
        },
        step2: {
          ttl: '③ 途中経過「＋絵のすぐ左の文字縮み ＆ 行末専用の語尾ルール」：単語 50.7%・3文字 57.1%・総合 56.9% へ前進！',
          body: '草の絵にぶつかるすぐ左（<->の手前）で少し短い単語を置くクセ（5.22→4.80文字）と、「行の最後の単語だけに -am/-om を出して行の途中には混ぜない」という場所別ルールを入れただけで、単語単体の見破り率は 50.7%（あてずっぽう！）、3文字のクセも 62.5%→57.1% まで一気に下がった。'
        },
        areas: {
          ttl: '④ 意味も辞書もゼロなのに、単語の種類数（7,942語 vs 本物7,886語）も平均文字数（5.369字 vs 5.365字）もピタリ一致！',
          body: '手稿全体の単語の種類数は、本物 7,886種類 に対して再現 7,942種類（誤差わずか 0.71%！）。1単語の平均文字数も本物 5.365文字 に対して再現 5.369文字（差 0.004文字！）、ch と sh の比率も本物 0.678 に対して再現 0.688 とウリ二つ。しかもこの波を入れても、別の冊子で繰り返す「話題の単語コンビ」はゼロのまま（偶然どおり）であることが確認された。'
        }
      };

      function renderV72Step(k) {
        const d = V72_STEPS[k];
        document.getElementById('v72_step_box').innerHTML = `
          <div class="font-extrabold text-[var(--primary)]">${d.ttl}</div>
          <div class="text-[var(--foreground)] leading-relaxed">${d.body}</div>
        `;
      }

      document.querySelectorAll('.v72-sbtn').forEach((btn) => {
        btn.addEventListener('click', () => {
          document.querySelectorAll('.v72-sbtn').forEach((b) => {
            b.className = 'v72-sbtn px-2.5 py-1 rounded text-xs font-bold border border-[var(--border)] bg-[var(--card)] cursor-pointer';
          });
          btn.className = 'v72-sbtn px-2.5 py-1 rounded text-xs font-bold bg-[var(--primary)] text-[var(--primary-foreground)] cursor-pointer';
          renderV72Step(btn.dataset.sk);
        });
      });
      renderV72Step('step3');
    })();"""

    return {"id": "v7_2", "filename": "voynich_news_v7_2.html", "title": "ヴォイニッチ検証新聞 第17号｜専門知識ゼロで読める！「書き手のマイブームの波」発見＆全手稿見分け不能への到達スペシャル", "prefix": "v72_", "body": body, "script": script}



def sync_and_inject_flagships(scans: Dict[str, str]) -> None:
    """Ensure Issue 9 (v6.2) and Issue 10 (v6.2r) have scans injected and are synced across repo and artifact dir."""
    if FLAGSHIP_V62_HTML.exists() and ARTIFACT_DIR.exists() and FLAGSHIP_V62_HTML.resolve() != FLAGSHIP_V62_ART.resolve():
        shutil.copy2(FLAGSHIP_V62_HTML, FLAGSHIP_V62_ART)

    # Inject scans into Issue 10 from whichever copy is newer / available
    src_v62r = FLAGSHIP_V62R_ART if FLAGSHIP_V62R_ART.exists() else FLAGSHIP_V62R_HTML
    if not src_v62r.exists():
        raise RuntimeError(f"Missing Issue 10 HTML source at {src_v62r}")
    v62r_txt = src_v62r.read_text(encoding="utf-8")
    v62r_txt = v62r_txt.replace("__B64_F1R__", scans["f1r"])
    v62r_txt = v62r_txt.replace("__B64_F2R__", scans["f2r"])
    v62r_txt = v62r_txt.replace("__B64_ZOOM__", scans["zoom"])
    FLAGSHIP_V62R_HTML.write_text(v62r_txt, encoding="utf-8")
    if ARTIFACT_DIR.exists():
        FLAGSHIP_V62R_ART.write_text(v62r_txt, encoding="utf-8")


def extract_v62_archive_slice() -> Tuple[str, str]:
    src = FLAGSHIP_V62_HTML.read_text(encoding="utf-8")
    m_body = re.search(
        r'<div class="max-w-5xl mx-auto px-3 sm:px-6 py-4 sm:py-6 space-y-5">(.*?)</div>\s*\n\s*<!-- LIGHTBOX MODAL -->',
        src,
        flags=re.S,
    )
    if not m_body:
        raise RuntimeError("Could not extract v6.2 body block from voynich_news_v6_2.html")
    body_inner = f'    <div class="space-y-5">\n{m_body.group(1).strip()}\n    </div>'

    m_script = re.search(r"(const V62_TA = .*?renderV62TestA\('pharma'\);)", src, flags=re.S)
    if not m_script:
        raise RuntimeError("Could not extract v6.2 script block from voynich_news_v6_2.html")
    script_inner = "    (function () {\n" + m_script.group(1) + "\n    })();"
    return body_inner, script_inner


def extract_v62r_archive_slice() -> Tuple[str, str]:
    src = FLAGSHIP_V62R_HTML.read_text(encoding="utf-8")
    m_body = re.search(
        r'<div class="max-w-5xl mx-auto px-3 sm:px-6 py-4 sm:py-6">\s*(<div class="space-y-5">.*</div>)\s*</div>\s*\n\s*<!-- LIGHTBOX MODAL -->',
        src,
        flags=re.S,
    )
    if not m_body:
        raise RuntimeError("Could not extract v6.2r body block from voynich_news_v6_2_review.html")
    body_inner = f"    {m_body.group(1).strip()}"

    m_script = re.search(r"(\(function \(\) \{\s*function renderV62RTab.*?renderV62RTab\('stair'\);\s*\}\)\(\);)", src, flags=re.S)
    if not m_script:
        raise RuntimeError("Could not extract v6.2r script block from voynich_news_v6_2_review.html")
    script_inner = "    " + m_script.group(1).strip()
    return body_inner, script_inner


def verify_html_file(path: Path, expected_scans: Dict[str, str], min_svgs: int, check_unique_ids: bool = True) -> None:
    txt = path.read_text(encoding="utf-8")
    if len(txt) < 15000:
        raise AssertionError(f"{path.name}: unexpectedly small ({len(txt)} chars)")
    for marker in ("__B64_", "__ARCHIVE_"):
        if marker in txt:
            raise AssertionError(f"{path.name}: unresolved placeholder {marker}")

    forbidden = [":root", "bg-slate-900", "text-white", "text-[10px]", "text-[11px]", "var(--vscode-", "var(--app-"]
    bad = [tok for tok in forbidden if tok in txt]
    if bad:
        raise AssertionError(f"{path.name}: forbidden tokens found: {bad}")

    for k, uri in expected_scans.items():
        if uri not in txt:
            raise AssertionError(f"{path.name}: missing scan '{k}'")

    svg_cnt = len(re.findall(r"<svg\b", txt))
    if svg_cnt < min_svgs:
        raise AssertionError(f"{path.name}: only {svg_cnt} <svg> elements (expected >= {min_svgs})")

    html_no_scripts = re.sub(r"<script.*?</script>", "", txt, flags=re.S)
    ids = re.findall(r'\bid=["\']([^"\']+)["\']', html_no_scripts)
    id_set = set(ids)
    if check_unique_ids:
        seen = set()
        dups = []
        for i in ids:
            if i in seen:
                dups.append(i)
            seen.add(i)
        if dups:
            raise AssertionError(f"{path.name}: duplicate DOM IDs found: {dups}")

    scripts = [s for s in re.findall(r"<script(?:\s+[^>]*)?>(.*?)</script>", txt, flags=re.S) if s.strip()]
    if not scripts:
        raise AssertionError(f"{path.name}: no inline <script> found")
    for idx, s in enumerate(scripts):
        for target_id in re.findall(r"getElementById\(\s*['\"]([^'\"]+)['\"]\s*\)", s):
            if target_id not in id_set:
                raise AssertionError(f"{path.name}: getElementById('{target_id}') missing from DOM")
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as tf:
            tf.write(s)
            tf_path = tf.name
        res = subprocess.run(["node", "--check", tf_path], capture_output=True, text=True)
        Path(tf_path).unlink(missing_ok=True)
        if res.returncode != 0:
            raise AssertionError(f"{path.name} script[{idx}] node --check failed:\n{res.stderr}")


ARCHIVE_SHELL = """<!DOCTYPE html>
<html lang="ja">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>ヴォイニッチ検証新聞 全27号 合本アーカイブ（第1号〜第27号）</title>
  <script src="https://www.gstatic.com/antigravity/web/dev/tailwindcss.min.js"></script>
  <style>
    .news-serif { font-family: "Hiragino Mincho ProN", "Yu Mincho", "Noto Serif JP", Georgia, serif; }
    .news-rule-double { border-top: 3px solid currentColor; border-bottom: 1px solid currentColor; padding: 3px 0; }
  </style>
</head>
<body class="bg-[var(--background)] text-[var(--foreground)] antialiased m-0 p-0">
  <!-- STICKY 27-EDITION NEWSPAPER ARCHIVE HEADER -->
  <nav class="sticky top-0 z-30 bg-[var(--card)]/95 backdrop-blur border-b border-[var(--border)] shadow-sm">
    <div class="max-w-5xl mx-auto px-3 sm:px-6 py-2.5 space-y-2">
      <div class="flex flex-wrap items-center justify-between gap-2">
        <div class="flex flex-wrap items-center gap-2">
          <span class="px-2 py-0.5 text-xs font-black bg-[var(--foreground)] text-[var(--background)] rounded-sm tracking-wider">縮刷版アーカイブ</span>
          <h1 class="news-serif text-sm sm:text-base font-black">ヴォイニッチ検証新聞 第1号〜第14号＋特別総集編＋第16号〜第27号</h1>
        </div>
        <div class="flex items-center gap-1.5 text-xs">
          <button id="arch_prev" type="button" class="px-2.5 py-1 rounded border border-[var(--border)] bg-[var(--content)] text-[var(--foreground)] font-bold cursor-pointer disabled:opacity-40">← 前の号</button>
          <span id="arch_indicator" class="font-mono font-bold px-2 text-[var(--muted-foreground)]">第 27 号 / 27</span>
          <button id="arch_next" type="button" class="px-2.5 py-1 rounded border border-[var(--border)] bg-[var(--content)] text-[var(--foreground)] font-bold cursor-pointer disabled:opacity-40">次の号 →</button>
        </div>
      </div>
      <div id="arch_tabs" class="flex items-center gap-1.5 overflow-x-auto pb-0.5"></div>
    </div>
  </nav>

  <!-- ACTIVE EDITION BROADSHEET STAGE -->
  <main class="max-w-5xl mx-auto px-3 sm:px-6 py-4 sm:py-6">
    __ARCHIVE_PANELS__
  </main>

  <footer class="max-w-5xl mx-auto px-3 sm:px-6 pb-8 text-center text-xs text-[var(--muted-foreground)]">
    全27号すべての集計値は原本 <code class="font-mono">ZL3b-n.txt</code>（読み取り専用・乱数種 <code class="font-mono">SEED=42</code>）の単一再現ログと1対1一致｜編集：ジェミニ
  </footer>

  <!-- SHARED ARCHIVAL SCAN LIGHTBOX -->
  <div id="arch_lightbox" class="fixed inset-0 z-50 hidden items-center justify-center bg-black/80 p-4" onclick="closeArchiveLightbox()">
    <div class="max-w-3xl w-full bg-[var(--card)] border border-[var(--border)] rounded-2xl overflow-hidden shadow-2xl" onclick="event.stopPropagation()">
      <div class="flex items-center justify-between px-4 py-3 border-b border-[var(--border)]">
        <div id="arch_lightboxCap" class="text-xs sm:text-sm font-bold text-[var(--foreground)]"></div>
        <button type="button" onclick="closeArchiveLightbox()" class="px-2.5 py-1 rounded-lg text-xs font-bold bg-[var(--secondary)] text-[var(--secondary-foreground)] cursor-pointer">✕ とじる</button>
      </div>
      <div class="p-3 bg-black flex justify-center">
        <img id="arch_lightboxImg" src="" alt="拡大手稿スキャン" class="max-h-[75vh] w-auto object-contain rounded" />
      </div>
    </div>
  </div>

  <script>
    const IMGS = {
      f1r: '__B64_F1R__',
      f2r: '__B64_F2R__',
      zoom: '__B64_ZOOM__'
    };
    document.querySelectorAll('img[data-img]').forEach((img) => {
      if (IMGS[img.dataset.img]) img.src = IMGS[img.dataset.img];
    });

    function openLightbox(key, caption) {
      document.getElementById('arch_lightboxImg').src = IMGS[key] || '';
      document.getElementById('arch_lightboxCap').textContent = caption || '';
      const lb = document.getElementById('arch_lightbox');
      lb.classList.remove('hidden');
      lb.classList.add('flex');
    }
    function closeArchiveLightbox() {
      const lb = document.getElementById('arch_lightbox');
      lb.classList.add('hidden');
      lb.classList.remove('flex');
    }
    function v62CloseLightbox() { closeArchiveLightbox(); }
    function v62r_CloseLightbox() { closeArchiveLightbox(); }

    const ARCH_META = [
      { id: 'v4_5', short: '第1号 v4.5', note: 'リセット・語順・3仮説' },
      { id: 'v4_6', short: '第2号 v4.6', note: '段落・距離類似・10モデル' },
      { id: 'v4_6_review', short: '第3号 v4.6r', note: 'Opus査読・垂直説撤回' },
      { id: 'v5_5', short: '第4号 v5.5', note: 'C7誕生・罠撤回・3つの壁' },
      { id: 'v5_6', short: '第5号 v5.6', note: 'C8登場・完全無リーク版' },
      { id: 'v6_0', short: '第6号 v6.0', note: '4103語発掘・書き手vs絵' },
      { id: 'v6_0_review', short: '第7号 v6.0r', note: 'Carbon査読・ラベル掃除' },
      { id: 'v6_1', short: '第8号 v6.1', note: 'スペース割れ・文字交替' },
      { id: 'v6_2', short: '第9号 v6.2', note: 'ラベル対本文ゲート判定' },
      { id: 'v6_2_review', short: '第10号 v6.2r', note: 'Carbon査読・6大反証完了' },
      { id: 'v6_3', short: '第11号 v6.3', note: 'ルートB完結・全手稿35,830語' },
      { id: 'v6_3_review', short: '第12号 v6.3r', note: 'Carbon査読・絵と文字2軸決着' },
      { id: 'v7_0', short: '第13号 v7.0', note: '話題セット検定・残差10分解' },
      { id: 'v7_0_review', short: '第14号 v7.0r', note: 'Carbon査読・C10c単語50.7%' },
      { id: 'plain_special', short: '第15号 ★知識ゼロ総集編', note: '専門用語ゼロで全部わかる決定版' },
      { id: 'v7_1', short: '第16号 ★超複雑暗号と決着', note: '刻み暗号100%見破り vs 手癖50.0%' },
      { id: 'v7_2', short: '第17号 ★マイブーム波と全頁決着', note: '表裏連動波・全手稿52.4%見分け不能' },
      { id: 'v7_3', short: '第18号 ★絵先行と大判シート制作順', note: '背高クッション・大判シート執筆復元' },
      { id: 'v7_3_review', short: '第19号 ★Carbon査読・6大反証決着', note: '最強暗号自滅・製本説否定・6修正' },
      { id: 'v8_2', short: '第20号 ★相性圧縮限界と書き手1', note: '4.5k圧縮64.5%・書き手1境目特定' },
      { id: 'v8_2_review', short: '第21号 ★Carbon査読・非加法と冊子罠', note: '足し算否定・水浴び1冊子罠を解明' },
      { id: 'v8_3a_review', short: '第22号 ★Carbon査読・自然言語グレー逆転合格', note: '8部屋膨張と107頁目盛り罠を論破' },
      { id: 'v8_3', short: '第23号 ★v8.3完結・圧縮境界と足し算+N反証', note: '2186個62.7%・足し算+2077個71.2%壁' },
      { id: 'v8_4', short: '第24号 ★v8.4・書き手1残差解剖と統一MDL決着', note: 'H1/H3棄却・H2支持・文字3gram12.94b/t' },
      { id: 'v8_4_review', short: '第25号 ★Carbon査読・4バグ摘発＆MDL大逆転', note: '頁ばら撒きAUC0.822・滑らかCompact13.49b/t' },
      { id: 'v8_5', short: '第26号 ★v8.5・頁マイブーム6トピック＆生成＝圧縮完全統一', note: 'S1ばら撒き半減・完全同一1モデル13.75b/t＆ダンテ99.0%' },
      { id: 'v8_5_review', short: '第27号 ★Carbon査読・4穴摘発＆17位eody発見・13.15b/t!', note: '多通り合成ズレ＆1層×多層混在を修正・長さ上限撤廃で13.15b/t' }
    ];

    let archCur = ARCH_META.length - 1;
    function showArchiveEdition(idx) {
      archCur = Math.max(0, Math.min(ARCH_META.length - 1, idx));
      ARCH_META.forEach((m, i) => {
        const panel = document.getElementById('arch_panel_' + m.id);
        if (panel) panel.classList.toggle('hidden', i !== archCur);
      });
      const tabsEl = document.getElementById('arch_tabs');
      tabsEl.innerHTML = ARCH_META.map((m, i) => {
        const active = i === archCur;
        const cls = active
          ? 'shrink-0 px-2.5 py-1.5 rounded-lg text-xs font-extrabold bg-[var(--primary)] text-[var(--primary-foreground)] cursor-pointer transition'
          : 'shrink-0 px-2.5 py-1.5 rounded-lg text-xs font-bold border border-[var(--border)] bg-[var(--content)] text-[var(--foreground)] hover:opacity-85 cursor-pointer transition';
        return `<button type="button" data-ed-idx="${i}" class="${cls}">${m.short}</button>`;
      }).join('');
      tabsEl.querySelectorAll('button').forEach((b) => {
        b.addEventListener('click', () => {
          showArchiveEdition(Number(b.dataset.edIdx));
          window.scrollTo({ top: 0, behavior: 'smooth' });
        });
      });
      document.getElementById('arch_indicator').textContent = `第 ${archCur + 1} 号 / ${ARCH_META.length}（${ARCH_META[archCur].note}）`;
      document.getElementById('arch_prev').disabled = archCur === 0;
      document.getElementById('arch_next').disabled = archCur === ARCH_META.length - 1;
    }

    document.getElementById('arch_prev').addEventListener('click', () => showArchiveEdition(archCur - 1));
    document.getElementById('arch_next').addEventListener('click', () => showArchiveEdition(archCur + 1));
    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape') closeArchiveLightbox();
    });

    showArchiveEdition(ARCH_META.length - 1);

    /* EDITION SCRIPTS */
    __ARCHIVE_SCRIPTS__
  </script>
</body>
</html>
"""


def build_v7_3() -> Dict[str, str]:
    from newspaper_v7_3 import build_v7_3_edition
    return build_v7_3_edition(masthead, wrap_broadsheet, sidebar_photos)


def build_v7_3_review() -> Dict[str, str]:
    from newspaper_v7_3_review import build_v7_3_review_edition
    return build_v7_3_review_edition(masthead, wrap_broadsheet, sidebar_photos)


def build_v8_2() -> Dict[str, str]:
    from newspaper_v8_2 import build_v8_2_edition
    return build_v8_2_edition(masthead, wrap_broadsheet, sidebar_photos)


def build_v8_2_review() -> Dict[str, str]:
    from newspaper_v8_2_review import build_v8_2_review_edition
    return build_v8_2_review_edition(masthead, wrap_broadsheet, sidebar_photos)


def build_v8_3a_review() -> Dict[str, str]:
    from newspaper_v8_3a_review import build_v8_3a_review_edition
    return build_v8_3a_review_edition(masthead, wrap_broadsheet, sidebar_photos)


def build_v8_3() -> Dict[str, str]:
    from newspaper_v8_3 import build_v8_3_edition
    return build_v8_3_edition(masthead, wrap_broadsheet, sidebar_photos)


def build_v8_4() -> Dict[str, str]:
    from newspaper_v8_4 import build_v8_4_edition
    return build_v8_4_edition(masthead, wrap_broadsheet, sidebar_photos)


def build_v8_4_review() -> Dict[str, str]:
    from newspaper_v8_4_review import build_v8_4_review_edition
    return build_v8_4_review_edition(masthead, wrap_broadsheet, sidebar_photos)


def build_v8_5() -> Dict[str, str]:
    from newspaper_v8_5 import build_v8_5_edition
    return build_v8_5_edition(masthead, wrap_broadsheet, sidebar_photos)


def build_v8_5_review() -> Dict[str, str]:
    from newspaper_v8_5_review import build_v8_5_review_edition
    return build_v8_5_review_edition(masthead, wrap_broadsheet, sidebar_photos)


def main() -> None:
    scans = extract_verified_scans()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    sync_and_inject_flagships(scans)

    builders = [
        build_v4_5,
        build_v4_6,
        build_v4_6_review,
        build_v5_5,
        build_v5_6,
        build_v6_0,
        build_v6_0_review,
        build_v6_1,
    ]
    editions = [fn() for fn in builders]
    ed_v63 = build_v6_3()
    ed_v63r = build_v6_3_review()
    ed_v70 = build_v7_0()
    ed_v70r = build_v7_0_review()
    ed_plain = build_plain_special()
    ed_v71 = build_v7_1()
    ed_v72 = build_v7_2()
    ed_v73 = build_v7_3()
    ed_v73r = build_v7_3_review()
    ed_v82 = build_v8_2()
    ed_v82r = build_v8_2_review()
    ed_v83ar = build_v8_3a_review()
    ed_v83 = build_v8_3()
    ed_v84 = build_v8_4()
    ed_v84r = build_v8_4_review()
    ed_v85 = build_v8_5()
    ed_v85r = build_v8_5_review()

    for ed in editions + [ed_v63, ed_v63r, ed_v70, ed_v70r, ed_plain, ed_v71, ed_v72, ed_v73, ed_v73r, ed_v82, ed_v82r, ed_v83ar, ed_v83, ed_v84, ed_v84r, ed_v85, ed_v85r]:
        out_path = REPORTS_DIR / ed["filename"]
        full_html = wrap_standalone(ed["title"], ed["prefix"], ed["body"], ed["script"], scans)
        out_path.write_text(full_html, encoding="utf-8")
        verify_html_file(out_path, scans, min_svgs=2, check_unique_ids=True)
        total_svg = len(re.findall(r"<svg\b", full_html))
        print(f"BUILT {out_path.name}: {len(full_html.encode('utf-8')):,} bytes | svgs(html+tpl)={total_svg}")

    v62_body, v62_script = extract_v62_archive_slice()
    v62r_body, v62r_script = extract_v62r_archive_slice()

    verify_html_file(FLAGSHIP_V62_HTML, scans, min_svgs=4, check_unique_ids=True)
    verify_html_file(FLAGSHIP_V62R_HTML, scans, min_svgs=5, check_unique_ids=True)
    if ARTIFACT_DIR.exists():
        verify_html_file(FLAGSHIP_V62_ART, scans, min_svgs=4, check_unique_ids=True)
        verify_html_file(FLAGSHIP_V62R_ART, scans, min_svgs=5, check_unique_ids=True)
    print(
        f"VERIFIED {FLAGSHIP_V62_HTML.name} ({FLAGSHIP_V62_HTML.stat().st_size:,} bytes) & "
        f"{FLAGSHIP_V62R_HTML.name} ({FLAGSHIP_V62R_HTML.stat().st_size:,} bytes)"
    )

    panel_chunks = []
    script_chunks = []

    for ed in editions:
        panel_chunks.append(
            f'<section id="arch_panel_{ed["id"]}" class="hidden">\n{ed["body"]}\n</section>'
        )
        script_chunks.append(ed["script"])

    panel_chunks.append(
        f'<section id="arch_panel_v6_2" class="hidden">\n{v62_body}\n</section>'
    )
    script_chunks.append(v62_script)

    panel_chunks.append(
        f'<section id="arch_panel_v6_2_review" class="hidden">\n{v62r_body}\n</section>'
    )
    script_chunks.append(v62r_script)

    panel_chunks.append(
        f'<section id="arch_panel_v6_3" class="hidden">\n{ed_v63["body"]}\n</section>'
    )
    script_chunks.append(ed_v63["script"])

    panel_chunks.append(
        f'<section id="arch_panel_v6_3_review" class="hidden">\n{ed_v63r["body"]}\n</section>'
    )
    script_chunks.append(ed_v63r["script"])

    panel_chunks.append(
        f'<section id="arch_panel_v7_0" class="hidden">\n{ed_v70["body"]}\n</section>'
    )
    script_chunks.append(ed_v70["script"])

    panel_chunks.append(
        f'<section id="arch_panel_v7_0_review" class="hidden">\n{ed_v70r["body"]}\n</section>'
    )
    script_chunks.append(ed_v70r["script"])

    panel_chunks.append(
        f'<section id="arch_panel_plain_special" class="hidden">\n{ed_plain["body"]}\n</section>'
    )
    script_chunks.append(ed_plain["script"])

    panel_chunks.append(
        f'<section id="arch_panel_v7_1" class="hidden">\n{ed_v71["body"]}\n</section>'
    )
    script_chunks.append(ed_v71["script"])

    panel_chunks.append(
        f'<section id="arch_panel_v7_2" class="hidden">\n{ed_v72["body"]}\n</section>'
    )
    script_chunks.append(ed_v72["script"])

    panel_chunks.append(
        f'<section id="arch_panel_v7_3" class="hidden">\n{ed_v73["body"]}\n</section>'
    )
    script_chunks.append(ed_v73["script"])

    panel_chunks.append(
        f'<section id="arch_panel_v7_3_review" class="hidden">\n{ed_v73r["body"]}\n</section>'
    )
    script_chunks.append(ed_v73r["script"])

    panel_chunks.append(
        f'<section id="arch_panel_v8_2" class="hidden">\n{ed_v82["body"]}\n</section>'
    )
    script_chunks.append(ed_v82["script"])

    panel_chunks.append(
        f'<section id="arch_panel_v8_2_review" class="hidden">\n{ed_v82r["body"]}\n</section>'
    )
    script_chunks.append(ed_v82r["script"])

    panel_chunks.append(
        f'<section id="arch_panel_v8_3a_review" class="hidden">\n{ed_v83ar["body"]}\n</section>'
    )
    script_chunks.append(ed_v83ar["script"])

    panel_chunks.append(
        f'<section id="arch_panel_v8_3" class="hidden">\n{ed_v83["body"]}\n</section>'
    )
    script_chunks.append(ed_v83["script"])

    panel_chunks.append(
        f'<section id="arch_panel_v8_4" class="hidden">\n{ed_v84["body"]}\n</section>'
    )
    script_chunks.append(ed_v84["script"])

    panel_chunks.append(
        f'<section id="arch_panel_v8_4_review" class="hidden">\n{ed_v84r["body"]}\n</section>'
    )
    script_chunks.append(ed_v84r["script"])

    panel_chunks.append(
        f'<section id="arch_panel_v8_5" class="hidden">\n{ed_v85["body"]}\n</section>'
    )
    script_chunks.append(ed_v85["script"])

    panel_chunks.append(
        f'<section id="arch_panel_v8_5_review">\n{ed_v85r["body"]}\n</section>'
    )
    script_chunks.append(ed_v85r["script"])

    archive_html = ARCHIVE_SHELL.replace("__ARCHIVE_PANELS__", "\n\n".join(panel_chunks))
    archive_html = archive_html.replace("__ARCHIVE_SCRIPTS__", "\n\n".join(script_chunks))
    archive_html = archive_html.replace("__B64_F1R__", scans["f1r"])
    archive_html = archive_html.replace("__B64_F2R__", scans["f2r"])
    archive_html = archive_html.replace("__B64_ZOOM__", scans["zoom"])

    ARCHIVE_OUT_REPO.write_text(archive_html, encoding="utf-8")
    verify_html_file(ARCHIVE_OUT_REPO, scans, min_svgs=66, check_unique_ids=True)
    if ARTIFACT_DIR.exists() and ARCHIVE_OUT_REPO.resolve() != ARCHIVE_OUT_ART.resolve():
        shutil.copy2(ARCHIVE_OUT_REPO, ARCHIVE_OUT_ART)
        verify_html_file(ARCHIVE_OUT_ART, scans, min_svgs=66, check_unique_ids=True)

    total_arch_svg = len(re.findall(r"<svg\b", archive_html))
    print(
        f"BUILT ARCHIVE {ARCHIVE_OUT_REPO.name}: {len(archive_html.encode('utf-8')):,} bytes | "
        f"total_svgs={total_arch_svg}"
    )


if __name__ == "__main__":
    main()

