"""Build the local Greek thesis Markdown into a readable Word document."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parent
IMAGE_PATTERN = re.compile(r"^!\[(.+?)]\((.+?)\)$")
TABLE_SEPARATOR = re.compile(r"^\|(?:\s*:?-+:?\s*\|)+$")


def set_font(run, name: str, size: float | None = None,
             bold: bool | None = None) -> None:
    run.font.name = name
    run._element.get_or_add_rPr().rFonts.set(qn("w:ascii"), name)
    run._element.get_or_add_rPr().rFonts.set(qn("w:hAnsi"), name)
    run._element.get_or_add_rPr().rFonts.set(qn("w:cs"), name)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold


def set_cell_shading(cell, fill: str) -> None:
    properties = cell._tc.get_or_add_tcPr()
    shading = properties.find(qn("w:shd"))
    if shading is None:
        shading = OxmlElement("w:shd")
        properties.append(shading)
    shading.set(qn("w:fill"), fill)


def set_cell_margins(cell, top: int = 100, start: int = 120,
                     bottom: int = 100, end: int = 120) -> None:
    properties = cell._tc.get_or_add_tcPr()
    margins = properties.first_child_found_in("w:tcMar")
    if margins is None:
        margins = OxmlElement("w:tcMar")
        properties.append(margins)
    for edge, value in (("top", top), ("start", start),
                        ("bottom", bottom), ("end", end)):
        node = margins.find(qn(f"w:{edge}"))
        if node is None:
            node = OxmlElement(f"w:{edge}")
            margins.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def add_page_number(paragraph) -> None:
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run()
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instruction = OxmlElement("w:instrText")
    instruction.set(qn("xml:space"), "preserve")
    instruction.text = " PAGE "
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.extend((begin, instruction, end))


def add_inline(paragraph, text: str) -> None:
    """Apply the small inline Markdown subset used by the manuscript."""
    pieces = re.split(r"(`[^`]+`|\*\*[^*]+\*\*)", text)
    for piece in pieces:
        if not piece:
            continue
        if piece.startswith("`") and piece.endswith("`"):
            run = paragraph.add_run(piece[1:-1])
            set_font(run, "Consolas", 9.5)
        elif piece.startswith("**") and piece.endswith("**"):
            run = paragraph.add_run(piece[2:-2])
            set_font(run, "Aptos", bold=True)
        else:
            run = paragraph.add_run(piece)
            set_font(run, "Aptos")


def parse_table(lines: list[str]) -> list[list[str]]:
    return [[cell.strip() for cell in line.strip().strip("|").split("|")]
            for line in lines]


def add_table(document: Document, rows: list[list[str]]) -> None:
    table = document.add_table(rows=len(rows), cols=len(rows[0]))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True
    for row_index, values in enumerate(rows):
        row_properties = table.rows[row_index]._tr.get_or_add_trPr()
        row_properties.append(OxmlElement("w:cantSplit"))
        for column_index, value in enumerate(values):
            cell = table.cell(row_index, column_index)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            set_cell_margins(cell)
            if row_index == 0:
                set_cell_shading(cell, "1F4E78")
            elif row_index % 2 == 0:
                set_cell_shading(cell, "EAF2F8")
            paragraph = cell.paragraphs[0]
            # Keep compact result tables together. This prevents Word from
            # leaving half of a row or a detached row label on the next page.
            paragraph.paragraph_format.keep_with_next = row_index < len(rows) - 1
            paragraph.alignment = (WD_ALIGN_PARAGRAPH.LEFT if column_index == 0
                                   else WD_ALIGN_PARAGRAPH.CENTER)
            run = paragraph.add_run(value)
            set_font(run, "Aptos", 9.5, row_index == 0)
            if row_index == 0:
                run.font.color.rgb = RGBColor(255, 255, 255)
    document.add_paragraph()


def configure_document(document: Document) -> None:
    section = document.sections[0]
    section.top_margin = Inches(0.9)
    # Keep a clear print-safe band between body text and the page number.
    # The smaller margin let a final body line and a heading enter the footer
    # area on text-heavy pages when Word paginated the document.
    section.bottom_margin = Inches(1.0)
    section.left_margin = Inches(1.0)
    section.right_margin = Inches(1.0)
    section.footer_distance = Inches(0.4)

    normal = document.styles["Normal"]
    normal.font.name = "Aptos"
    normal.font.size = Pt(11)
    normal.paragraph_format.line_spacing = 1.25
    normal.paragraph_format.space_after = Pt(7)
    normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    title = document.styles["Title"]
    title.font.name = "Aptos Display"
    title.font.size = Pt(24)
    title.font.bold = True
    title.font.color.rgb = RGBColor(0, 0, 0)
    title_properties = title.element.get_or_add_pPr()
    borders = title_properties.find(qn("w:pBdr"))
    if borders is not None:
        title_properties.remove(borders)

    for name, size, before, after, keep_with_next in (
        ("Heading 1", 16, 18, 8, True),
        ("Heading 2", 13, 14, 6, True),
    ):
        style = document.styles[name]
        style.font.name = "Aptos Display"
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = RGBColor(0, 0, 0)
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        style.paragraph_format.keep_with_next = keep_with_next

    if "Caption" not in [style.name for style in document.styles]:
        document.styles.add_style("Caption", WD_STYLE_TYPE.PARAGRAPH)
    caption = document.styles["Caption"]
    caption.font.name = "Aptos"
    caption.font.size = Pt(9)
    caption.font.italic = True
    caption.font.color.rgb = RGBColor(70, 70, 70)
    caption.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER

    add_page_number(section.footer.paragraphs[0])


def build(source: Path, output: Path) -> None:
    lines = source.read_text(encoding="utf-8").splitlines()
    title_text = lines[0].removeprefix("# ").strip()
    try:
        body_start = next(index for index, line in enumerate(lines)
                          if line.strip() == "# Περίληψη")
    except StopIteration as error:
        raise ValueError("Manuscript has no Greek abstract") from error

    document = Document()
    configure_document(document)
    cover = document.add_paragraph(style="Title")
    cover.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cover.paragraph_format.space_before = Pt(150)
    add_inline(cover, title_text)
    subtitle = document.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle.paragraph_format.space_before = Pt(30)
    run = subtitle.add_run("Πτυχιακή εργασία\nΠροσχέδιο")
    set_font(run, "Aptos", 14)
    document.add_page_break()

    index = body_start
    chapter_count = 0
    in_bibliography = False
    while index < len(lines):
        line = lines[index].strip()
        if not line:
            index += 1
            continue
        if line.startswith("# "):
            if chapter_count:
                document.add_page_break()
            heading_text = line[2:].strip()
            document.add_heading(heading_text, level=1)
            in_bibliography = heading_text == "Βιβλιογραφία"
            chapter_count += 1
            index += 1
            continue
        if line.startswith("## "):
            document.add_heading(line[3:].strip(), level=2)
            # A small explicit spacer prevents Word's PDF layout engine from
            # placing the first body line on the heading baseline in a few
            # dense pages. Style spacing alone was not reliable there.
            spacer = document.add_paragraph()
            spacer.paragraph_format.line_spacing = Pt(6)
            spacer.paragraph_format.space_before = Pt(0)
            spacer.paragraph_format.space_after = Pt(0)
            spacer.paragraph_format.keep_with_next = True
            index += 1
            continue
        image_match = IMAGE_PATTERN.match(line)
        if image_match:
            image_path = (source.parent / image_match.group(2)).resolve()
            paragraph = document.add_paragraph()
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            paragraph.paragraph_format.keep_with_next = True
            paragraph.add_run().add_picture(str(image_path), width=Inches(6.0))
            caption = document.add_paragraph(style="Caption")
            caption.add_run(image_match.group(1))
            index += 1
            continue
        if line.startswith("|"):
            table_lines = []
            while index < len(lines) and lines[index].strip().startswith("|"):
                if not TABLE_SEPARATOR.match(lines[index].strip()):
                    table_lines.append(lines[index].strip())
                index += 1
            add_table(document, parse_table(table_lines))
            continue
        if line.startswith("- "):
            paragraph = document.add_paragraph(style="List Bullet")
            add_inline(paragraph, line[2:])
            index += 1
            continue

        paragraph_lines = [line]
        index += 1
        while index < len(lines) and lines[index].strip() and not (
            lines[index].startswith("#") or lines[index].lstrip().startswith("|")
            or lines[index].lstrip().startswith("- ")
            or IMAGE_PATTERN.match(lines[index].strip())
        ):
            paragraph_lines.append(lines[index].strip())
            index += 1
        paragraph = document.add_paragraph()
        if in_bibliography:
            paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
            paragraph.paragraph_format.left_indent = Inches(0.25)
            paragraph.paragraph_format.first_line_indent = Inches(-0.25)
            paragraph.paragraph_format.space_after = Pt(9)
        add_inline(paragraph, " ".join(paragraph_lines))
        if in_bibliography:
            # References are secondary material and include long URLs. A
            # modestly smaller size keeps individual entries readable while
            # avoiding a nearly empty spillover page.
            for run in paragraph.runs:
                set_font(run, "Aptos", 10)
        if not in_bibliography:
            # A real low-height paragraph is more reliable than style spacing
            # in Word's PDF exporter and prevents adjacent dense paragraphs
            # from sharing a baseline.
            spacer = document.add_paragraph()
            spacer_run = spacer.add_run("\u00a0")
            set_font(spacer_run, "Aptos", 1)
            spacer.paragraph_format.line_spacing = Pt(8)
            spacer.paragraph_format.space_before = Pt(0)
            spacer.paragraph_format.space_after = Pt(0)

    output.parent.mkdir(parents=True, exist_ok=True)
    document.core_properties.title = title_text
    document.core_properties.subject = "Μεταφορά γνώσης στην αναγνώριση ανθρώπινης δραστηριότητας"
    document.core_properties.author = "Rafail Andreou"
    document.save(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "thesis_el.md")
    parser.add_argument("--output", type=Path, default=ROOT / "thesis_el.docx")
    args = parser.parse_args()
    build(args.source.resolve(), args.output.resolve())
    print(f"Wrote {args.output.resolve()}")


if __name__ == "__main__":
    main()
