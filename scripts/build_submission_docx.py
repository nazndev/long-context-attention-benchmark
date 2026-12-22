"""Build the submission DOCX files from the Markdown reports and figures."""

from __future__ import annotations

import re
import shutil
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def set_run_font(run, name: str = "Times New Roman", size: int = 12, bold: bool = False, italic: bool = False) -> None:
    run.font.name = name
    run._element.rPr.rFonts.set(qn("w:eastAsia"), name)
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    run.font.color.rgb = RGBColor(0x22, 0x22, 0x22)


def add_formatted_paragraph(document: Document, text: str, *, size: int = 11, space_after: int = 6, first_line: bool = False) -> None:
    paragraph = document.add_paragraph()
    paragraph.paragraph_format.space_after = Pt(space_after)
    paragraph.paragraph_format.space_before = Pt(0)
    paragraph.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    if first_line:
        paragraph.paragraph_format.first_line_indent = Cm(0.75)
    if re.fullmatch(r"\*[^*]+\*", text):
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        paragraph.paragraph_format.keep_with_next = True
        set_run_font(paragraph.add_run(text[1:-1]), size=13, italic=True)
        return
    equation = re.search(r"\*\* \(\d+\)$", text)
    if text.startswith(("Nazmul", "**North", "Instructor:")) or equation:
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    if text.startswith("**Table "):
        paragraph.paragraph_format.keep_with_next = True
        size = 10
    if re.match(r"^\[\d+\]", text):
        size = 10
        paragraph.paragraph_format.left_indent = Cm(0.6)
        paragraph.paragraph_format.first_line_indent = Cm(-0.6)
    parts = re.split(r"(\*\*[^*]+\*\*|`[^`]+`|\[[^\]]+\]\(https://[^\s)]+\))", text)
    for part in parts:
        if not part:
            continue
        link = re.fullmatch(r"\[([^\]]+)\]\((https://[^\s)]+)\)", part)
        if link:
            element = OxmlElement("w:hyperlink")
            element.set(qn("r:id"), paragraph.part.relate_to(link[2], RT.HYPERLINK, is_external=True))
            run = paragraph.add_run(link[1])
            set_run_font(run, size=size)
            run.font.color.rgb = RGBColor(0, 88, 129)
            run.underline = True
            element.append(run._r)
            paragraph._p.append(element)
        elif part.startswith("**") and part.endswith("**"):
            run = paragraph.add_run(part[2:-2])
            set_run_font(run, name="Cambria Math" if equation else "Times New Roman",
                         size=size, bold=not equation)
        elif part.startswith("`") and part.endswith("`"):
            run = paragraph.add_run(part[1:-1])
            set_run_font(run, name="Courier New", size=size - 1)
        else:
            run = paragraph.add_run(part)
            set_run_font(run, size=size)


def add_heading_styled(document: Document, text: str, level: int) -> None:
    paragraph = document.add_heading(level=level)
    paragraph.paragraph_format.space_before = Pt(9 if level == 1 else 6)
    paragraph.paragraph_format.space_after = Pt(6)
    paragraph.paragraph_format.first_line_indent = Cm(0)
    run = paragraph.add_run(text)
    set_run_font(run, size=15 if level == 1 else 12, bold=True)
    run.font.color.rgb = RGBColor(18, 54, 77)


def add_table(document: Document, rows: list[list[str]]) -> None:
    table = document.add_table(rows=len(rows), cols=len(rows[0]))
    table.style = "Table Grid"
    table.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
    sizes = [min(44, max(len(row[j]) for row in rows) + 3) for j in range(len(rows[0]))]
    for j, width in enumerate(sizes):
        table.columns[j].width = Cm(17.4 * width / sum(sizes))
    for i, row in enumerate(rows):
        table.rows[i]._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        for j, cell_text in enumerate(row):
            cell = table.rows[i].cells[j]
            cell.width = table.columns[j].width
            if i == 0:
                shade = OxmlElement("w:shd")
                shade.set(qn("w:fill"), "E6EFF4")
                cell._tc.get_or_add_tcPr().append(shade)
            cell.text = ""
            paragraph = cell.paragraphs[0]
            paragraph.paragraph_format.keep_with_next = i < len(rows) - 1
            if all(re.fullmatch(r"[\d.,]+", r[j]) for r in rows[1:]):
                paragraph.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            paragraph.paragraph_format.space_after = Pt(2)
            paragraph.paragraph_format.space_before = Pt(2)
            run = paragraph.add_run(cell_text.replace(r"\(", "").replace(r"\)", ""))
            set_run_font(run, size=9, bold=(i == 0))
    document.add_paragraph().paragraph_format.line_spacing = Pt(3)


def parse_table(lines: list[str], start: int) -> tuple[list[list[str]], int]:
    rows = []
    index = start
    while index < len(lines) and lines[index].startswith("|"):
        raw = [cell.strip() for cell in lines[index].strip().strip("|").split("|")]
        if not all(re.fullmatch(r":?-{3,}:?", cell.replace(" ", "")) for cell in raw):
            rows.append(raw)
        index += 1
    return rows, index


def add_image(document: Document, alt: str, relative: str) -> None:
    path = REPORTS / relative
    paragraph = document.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.first_line_indent = Cm(0)
    run = paragraph.add_run()
    paragraph.paragraph_format.keep_with_next = True
    picture = run.add_picture(str(path), width=Cm(17.3))
    max_height = Cm(11 if alt.startswith("Figure 1.") else 7.4)
    if picture.height > max_height:
        picture.width = int(picture.width * max_height / picture.height)
        picture.height = max_height
    caption = document.add_paragraph()
    caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
    caption.paragraph_format.space_after = Pt(10)
    caption.paragraph_format.first_line_indent = Cm(0)
    cap_run = caption.add_run(alt)
    set_run_font(cap_run, size=10, italic=True)


def render_markdown(document: Document, markdown: str, *, body_indent: bool = True) -> None:
    lines = markdown.splitlines()
    index = 0
    in_code = False
    new_page = False
    code_lines: list[str] = []
    while index < len(lines):
        line = lines[index]
        if line.startswith("```"):
            if in_code:
                paragraph = document.add_paragraph()
                paragraph.paragraph_format.first_line_indent = Cm(0)
                run = paragraph.add_run("\n".join(code_lines))
                set_run_font(run, name="Courier New", size=10)
                code_lines = []
                in_code = False
            else:
                in_code = True
            index += 1
            continue
        if in_code:
            code_lines.append(line)
            index += 1
            continue
        if line.strip() == "---":
            new_page = True
            index += 1
            continue
        if not line.strip():
            index += 1
            continue
        image = re.fullmatch(r"!\[(.+)\]\((.+)\)", line.strip())
        if image:
            add_image(document, image.group(1), image.group(2))
            index += 1
            continue
        if line.startswith("# "):
            paragraph = document.add_paragraph()
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            paragraph.paragraph_format.first_line_indent = Cm(0)
            run = paragraph.add_run(line[2:].strip())
            set_run_font(run, size=18, bold=True)
            index += 1
            continue
        if line.startswith("## "):
            add_heading_styled(document, line[3:].strip(), 1)
            if new_page:
                document.paragraphs[-1].paragraph_format.page_break_before = True
                new_page = False
            index += 1
            continue
        if line.startswith("### "):
            add_heading_styled(document, line[4:].strip(), 2)
            index += 1
            continue
        if line.startswith("|"):
            rows, index = parse_table(lines, index)
            add_table(document, rows)
            continue
        if line.startswith("- "):
            paragraph = document.add_paragraph()
            paragraph.paragraph_format.left_indent = Cm(1.0)
            paragraph.paragraph_format.first_line_indent = Cm(0)
            paragraph.paragraph_format.space_after = Pt(3)
            parts = re.split(r"(\*\*[^*]+\*\*|`[^`]+`)", line[2:].strip())
            bullet = paragraph.add_run("• ")
            set_run_font(bullet, size=12)
            for part in parts:
                if not part:
                    continue
                if part.startswith("**") and part.endswith("**"):
                    run = paragraph.add_run(part[2:-2])
                    set_run_font(run, size=12, bold=True)
                elif part.startswith("`") and part.endswith("`"):
                    run = paragraph.add_run(part[1:-1])
                    set_run_font(run, name="Courier New", size=11)
                else:
                    run = paragraph.add_run(part)
                    set_run_font(run, size=12)
            index += 1
            continue
        if re.match(r"\d+\. ", line):
            add_formatted_paragraph(document, line.strip(), first_line=False)
            index += 1
            continue
        add_formatted_paragraph(document, line.strip(), first_line=body_indent)
        index += 1


def configure(document: Document) -> None:
    section = document.sections[0]
    section.page_width, section.page_height = Cm(21), Cm(29.7)
    section.top_margin = section.bottom_margin = Cm(1.8)
    section.left_margin = section.right_margin = Cm(1.8)
    section.footer_distance = Cm(0.9)
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    set_run_font(footer.add_run("CSE598.1   /   PROJECT 05        •        "), size=9)
    for field in ("PAGE", "NUMPAGES"):
        if field == "NUMPAGES":
            footer.add_run(" / ")
        code = OxmlElement("w:fldSimple")
        code.set(qn("w:instr"), field)
        footer._p.append(code)
    style = document.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(11)
    style.paragraph_format.space_after = Pt(5)
    style.paragraph_format.line_spacing = 1.06


def build(source: Path, destination: Path, *, body_indent: bool = True) -> None:
    document = Document()
    configure(document)
    text = source.read_text(encoding="utf-8")
    document.core_properties.title = text.splitlines()[0][2:]
    version = re.search(r"Version (\d+\.\d+)", text)
    if version:
        document.core_properties.version = version[1]
    document.core_properties.author = "Nazmul Hasan Nazim and Shafim Bin Hassan"
    render_markdown(document, text, body_indent=body_indent)
    document.save(destination)
    print(destination)


def main() -> int:
    build(REPORTS / "final_report.md", REPORTS / "final_report.docx", body_indent=False)
    shutil.copyfile(REPORTS / "final_report.docx", REPORTS / "project_report.docx")
    build(REPORTS / "decision_guide.md", REPORTS / "decision_guide.docx", body_indent=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
