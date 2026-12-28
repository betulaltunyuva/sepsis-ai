"""Builds print-ready PDFs of the paper (English and Turkish) for a preprint server.

Markdown → a self-contained academic HTML page (figures embedded, numbered figure captions, links to repository
files turned into GitHub links, the "note to the author" removed) → PDF with Microsoft Edge or Google Chrome in
headless mode. No TeX installation is needed; medRxiv accepts PDF, and arXiv accepts PDF-only submissions that were
not produced from TeX.

Output: paper/build/SepsisAI_paper.pdf, paper/build/SepsisAI_paper.tr.pdf, paper/build/TRIPOD_AI_checklist.pdf
        (and the HTML pages)
Run:  python paper/build_pdf.py
"""

import base64
import re
import shutil
import subprocess
import sys
from pathlib import Path

from markdown_it import MarkdownIt

PAPER = Path(__file__).resolve().parent
OUT = PAPER / "build"
REPO = "https://github.com/betulaltunyuva/sepsis-ai"
BROWSERS = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    "msedge", "google-chrome", "chromium", "chromium-browser",
]
VERSIONS = {
    "SepsisAI_paper.md": {"lang": "en", "figure": "Figure", "date": "Preprint · December 2026",
                          "code": "Code, data processing and all reports"},
    "SepsisAI_paper.tr.md": {"lang": "tr", "figure": "Şekil", "date": "Ön baskı · Aralık 2026",
                             "code": "Kod, veri işleme ve tüm raporlar"},
    "TRIPOD_AI_checklist.md": {"lang": "en", "figure": "Figure", "date": "", "code": "", "body": "checklist"},
}

CSS = """
@page { size: A4; margin: 22mm 20mm 22mm 20mm;
        @bottom-center { content: counter(page); font: 9pt Cambria, Georgia, serif; color: #555; } }
html { font: 10.5pt/1.45 Cambria, "Times New Roman", Georgia, serif; color: #111; }
body { margin: 0; text-align: justify; hyphens: auto; }
h1 { font-size: 17pt; line-height: 1.25; text-align: center; margin: 0 0 10pt; }
.author { text-align: center; font-size: 11.5pt; margin: 0 0 2pt; }
.date { text-align: center; font-size: 9.5pt; color: #555; margin: 0 0 14pt; }
.code { text-align: center; font-size: 9pt; color: #555; margin: -10pt 0 14pt; }
h2 { font-size: 12.5pt; margin: 16pt 0 6pt; break-after: avoid; }
h3 { font-size: 11pt; margin: 12pt 0 4pt; break-after: avoid; }
p { margin: 0 0 7pt; orphans: 3; widows: 3; }
.abstract { background: #f6f6f3; border-left: 3px solid #888; padding: 8pt 12pt 2pt; margin: 0 0 12pt; font-size: 10pt; }
ol, ul { margin: 0 0 7pt; padding-left: 20pt; }
li { margin: 0 0 3pt; }
figure { margin: 10pt 0 12pt; text-align: center; break-inside: avoid; }
figure img { max-width: 100%; max-height: 105mm; }
figcaption { font-size: 9pt; color: #333; margin-top: 4pt; text-align: center; }
table { border-collapse: collapse; margin: 4pt auto 12pt; font-size: 9pt; break-inside: avoid; }
th, td { padding: 2.5pt 7pt; border-bottom: 0.5pt solid #ccc; }
td:not(:first-child), th:not(:first-child) { white-space: nowrap; }
.checklist td, .checklist th { white-space: normal; }
.checklist table { width: 100%; break-inside: auto; }
.checklist td { text-align: left; }
.checklist tr { break-inside: avoid; }
ol.refs { font-size: 8.8pt; line-height: 1.35; }
thead th { border-top: 1pt solid #333; border-bottom: 0.8pt solid #333; }
tbody tr:last-child td { border-bottom: 1pt solid #333; }
p.caption { font-size: 9pt; text-align: center; margin: 10pt 0 2pt; break-after: avoid; }
code { font: 8.8pt Consolas, monospace; background: #f2f2ef; padding: 0 2pt; }
a { color: #1a4f8b; text-decoration: none; }
hr { display: none; }
"""


def find_browser() -> str:
    for b in BROWSERS:
        path = shutil.which(b) or (b if Path(b).exists() else None)
        if path:
            return path
    sys.exit("Microsoft Edge or Google Chrome is needed to print the PDF.")


def prepare(md: str, v: dict) -> str:
    lines = md.splitlines()
    # front matter: title, author, then replace the draft line; drop the note to the author
    out, skip_note = [], False
    for line in lines:
        if line.startswith("> **Note to the author") or line.startswith("> **Yazara not"):
            skip_note = True
            continue
        if skip_note and line.startswith(">"):
            continue
        skip_note = False
        if line.startswith("*Draft") or line.startswith("*Taslak"):
            out.append(f'<p class="date">{v["date"]}</p>')
            out.append(f'<p class="code">{v["code"]}: <a href="{REPO}">{REPO.removeprefix("https://")}</a></p>')
            continue
        if line.startswith("**") and line.rstrip().endswith("**") and len(out) < 4 and not line.startswith("**Table"):
            out.append(f'<p class="author">{line.strip("* ")}</p>')
            continue
        out.append(line)
    md = "\n".join(out)
    n = 0

    def figure(m: re.Match) -> str:  # images → embedded, numbered figures
        nonlocal n
        n += 1
        data = base64.b64encode((PAPER / m.group(2)).read_bytes()).decode()
        return (f'<figure><img src="data:image/png;base64,{data}" alt="{m.group(1)}">'
                f'<figcaption><b>{v["figure"]} {n}.</b> {m.group(1)}.</figcaption></figure>')

    md = re.sub(r"^!\[([^\]]*)\]\(([^)\s]+)\)$", figure, md, flags=re.M)

    def repo_link(m: re.Match) -> str:  # repository-relative links → GitHub links (the PDF leaves the repository)
        rel = (PAPER / m.group(1)).resolve().relative_to(PAPER.parent).as_posix()
        return f"]({REPO}/blob/main/{rel})"

    return re.sub(r"\]\((?!https?://|#)([^)\s]+)\)", repo_link, md)


def build(name: str, browser: str) -> Path:
    v = VERSIONS[name]
    md = prepare((PAPER / name).read_text(encoding="utf-8"), v)
    html = MarkdownIt("commonmark", {"html": True, "typographer": False}).enable("table").render(md)
    # table captions ("**Table 1.** ..." paragraphs right before a table)
    html = re.sub(r"<p><strong>((?:Table|Tablo) \d+\.)</strong>", r'<p class="caption"><strong>\1</strong>', html)
    # abstract: the paragraphs between the Abstract heading and the next heading
    html = re.sub(r"(<h2>(?:Abstract|Özet)</h2>)(.*?)(?=<h2>)", r'\1<div class="abstract">\2</div>', html, flags=re.S)
    html = re.sub(r"(<h2>(?:References|Kaynaklar)</h2>\s*)<ol>", r'\1<ol class="refs">', html)
    html = re.sub(r"<h2>(?=(?:Appendix|Ek) A)", '<h2 style="break-before: page">', html)  # appendix on a new page
    title = re.search(r"<h1>(.*?)</h1>", html).group(1)
    page = (f'<!DOCTYPE html><html lang="{v["lang"]}"><head><meta charset="utf-8"><title>{title}</title>'
            f"<style>{CSS}</style></head><body class=\"{v.get('body', '')}\">{html}</body></html>")
    OUT.mkdir(exist_ok=True)
    html_path = OUT / name.replace(".md", ".html")
    html_path.write_text(page, encoding="utf-8")
    pdf = OUT / name.replace(".md", ".pdf")
    subprocess.run([browser, "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={pdf}",
                    html_path.as_uri()], check=True, capture_output=True, timeout=120)
    return pdf


def main() -> None:
    browser = find_browser()
    for name in VERSIONS:
        pdf = build(name, browser)
        print(f"{pdf.relative_to(PAPER.parent)}: {pdf.stat().st_size / 1024:.0f} kB")


if __name__ == "__main__":
    main()
