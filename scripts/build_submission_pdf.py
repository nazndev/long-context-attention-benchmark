"""Render the submission Markdown reports to HTML and PDF with headless Chrome."""

from __future__ import annotations

import html
import os
import re
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
CHROME = Path(os.environ.get("CHROME") or shutil.which("google-chrome") or
              shutil.which("chromium") or "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")

CSS = """
@page {
  size: A4; margin: 17mm 18mm 18mm;
  @bottom-left { content: "CSE598.1   /   PROJECT 05                NORTH SOUTH UNIVERSITY";
    font: 8pt Arial, sans-serif; color: #496070; }
  @bottom-right { content: counter(page) "  /  " counter(pages); font: 9pt Arial, sans-serif; color: #263f53; }
}
body { margin: 0; font: 11.5pt/1.30 "Times New Roman", Times, serif; color: #17212b;
       print-color-adjust: exact; }
section + section { break-before: page; }
h1, h2, h3 { color: #12364d; break-after: avoid; line-height: 1.15; }
h1 { font-size: 20pt; text-align: center; margin: 0 0 11pt; text-wrap: balance; }
h2 { font-size: 15pt; margin: 12pt 0 6pt; border-bottom: .7pt solid #9eb3c1; padding-bottom: 3pt; }
h2:first-child { margin-top: 0; }
h3 { font-size: 12pt; margin: 10pt 0 4pt; }
p { margin: 0 0 6pt; text-align: justify; }
.byline { text-align: center; margin: 0 0 3pt; }
.subtitle { text-align: center; margin: -5pt 0 9pt; color: #25485e; font-size: 13pt;
            font-style: italic; text-wrap: balance; }
.equation { text-align: center; margin: 9pt 0; font: 11.5pt "Cambria Math", "Times New Roman", serif; }
.equation strong { font-weight: normal; }
.reference { font-size: 10pt; padding-left: 16pt; text-indent: -16pt; text-align: left; margin-bottom: 4pt; }
table { border-collapse: collapse; width: 100%; margin: 4pt 0 9pt; font-size: 10pt;
        border-top: 1pt solid #25485e; border-bottom: 1pt solid #25485e; break-inside: avoid; }
th, td { border-bottom: .45pt solid #ced8de; padding: 2.5pt 5pt; vertical-align: top; text-align: left; }
th { background: #e6eff4; color: #12364d; white-space: nowrap; }
td:first-child { white-space: nowrap; }
.num { text-align: right; font-variant-numeric: tabular-nums; }
figure { margin: 8pt 0; break-inside: avoid; text-align: center; }
img { max-width: 100%; max-height: 84mm; height: auto; }
img[alt^="Figure 1."] { max-height: 113mm; }
img[alt^="Figure 5."] { max-height: 72mm; }
figcaption, .tabletitle { font-size: 10pt; margin: 3pt 0; text-align: left; color: #223f53; }
.tabletitle { break-after: avoid; }
code, pre { font: 9.3pt Menlo, Consolas, monospace; overflow-wrap: anywhere; }
pre { background: #f2f6f8; padding: 6pt; margin: 6pt 0; }
a { color: #005881; text-decoration: underline; text-underline-offset: 1.5pt; }
"""


def inline(text: str) -> str:
    text = text.replace(r"\(", "").replace(r"\)", "")
    text = html.escape(text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"`([^`]+)`", r"<code>\1</code>", text)
    text = re.sub(
        r"\[([^\]]+)\]\((https://[^\s)]+)\)",
        r'<a href="\2">\1</a>',
        text,
    )
    return text


def markdown_to_html(markdown: str, base: Path) -> str:
    lines = markdown.splitlines()
    out: list[str] = ["<section>"]
    index = 0
    in_code = False
    code: list[str] = []
    in_list = False
    while index < len(lines):
        line = lines[index]
        if line.startswith("```"):
            if in_code:
                out.append("<pre>" + html.escape("\n".join(code)) + "</pre>")
                code = []
                in_code = False
            else:
                if in_list:
                    out.append("</ul>")
                    in_list = False
                in_code = True
            index += 1
            continue
        if in_code:
            code.append(line)
            index += 1
            continue
        if in_list and not line.startswith("- "):
            out.append("</ul>")
            in_list = False
        if line.strip() == "---":
            out.append("</section><section>")
            index += 1
            continue
        if not line.strip():
            index += 1
            continue
        image = re.fullmatch(r"!\[(.+)\]\((.+)\)", line.strip())
        if image:
            src = (base / image.group(2)).resolve().as_uri()
            caption = html.escape(image.group(1))
            out.append(f'<figure><img src="{src}" alt="{caption}"><figcaption>{caption}</figcaption></figure>')
            index += 1
            continue
        if line.startswith("# "):
            out.append(f"<h1>{inline(line[2:].strip())}</h1>")
            index += 1
            continue
        if line.startswith("## "):
            out.append(f"<h2>{inline(line[3:].strip())}</h2>")
            index += 1
            continue
        if line.startswith("### "):
            out.append(f"<h3>{inline(line[4:].strip())}</h3>")
            index += 1
            continue
        if line.startswith("|"):
            rows = []
            numeric = set()
            while index < len(lines) and lines[index].startswith("|"):
                raw = [cell.strip() for cell in lines[index].strip().strip("|").split("|")]
                if all(re.fullmatch(r":?-{3,}:?", cell.replace(" ", "")) for cell in raw):
                    numeric = {j for j, cell in enumerate(raw) if cell.endswith(":")}
                else:
                    rows.append(raw)
                index += 1
            out.append("<table>")
            for i, row in enumerate(rows):
                tag = "th" if i == 0 else "td"
                cells = [f'<{tag} class="{"num" if j in numeric else ""}">{inline(cell)}</{tag}>'
                         for j, cell in enumerate(row)]
                out.append("<tr>" + "".join(cells) + "</tr>")
            out.append("</table>")
            continue
        if line.startswith("- "):
            if not in_list:
                out.append("<ul>")
                in_list = True
            out.append(f"<li>{inline(line[2:].strip())}</li>")
            index += 1
            continue
        css = ""
        if re.fullmatch(r"\*[^*]+\*", line):
            css = "subtitle"
            line = line[1:-1]
        elif line.startswith(("**North", "Instructor", "Nazmul")):
            css = "byline"
        elif line.startswith("**Table "):
            css = "tabletitle"
        elif re.match(r"^\[\d+\]", line):
            css = "reference"
        elif re.search(r"\*\* \(\d+\)$", line):
            css = "equation"
        klass = f' class="{css}"' if css else ""
        out.append(f"<p{klass}>{inline(line.strip())}</p>")
        index += 1
    if in_list:
        out.append("</ul>")
    return (
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><title>"
        + html.escape(lines[0][2:]) + "</title><style>"
        + CSS
        + "</style></head><body>"
        + "\n".join(out)
        + "</section></body></html>"
    )


def write_pdf(html_path: Path, pdf_path: Path) -> None:
    subprocess.run(
        [
            str(CHROME),
            "--headless=new",
            f"--user-data-dir={html_path.parent / 'profile'}",
            "--disable-gpu",
            "--no-pdf-header-footer",
            f"--print-to-pdf={pdf_path}",
            html_path.resolve().as_uri(),
        ],
        check=True,
        capture_output=True,
        text=True,
    )


def build(stem: str) -> None:
    source = REPORTS / f"{stem}.md"
    pdf_path = REPORTS / f"{stem}.pdf"
    with TemporaryDirectory() as tmp:
        html_path = Path(tmp) / f"{stem}.html"
        html_path.write_text(markdown_to_html(source.read_text(encoding="utf-8"), REPORTS), encoding="utf-8")
        write_pdf(html_path, pdf_path)
    print(pdf_path, pdf_path.stat().st_size)


def main() -> int:
    if not CHROME.exists():
        raise SystemExit("Google Chrome is required to print the PDF")
    build("final_report")
    build("decision_guide")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
