"""Convert emulator_smoke_report.md to DOCX."""
from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.shared import Pt


def strip_markdown_bold(text: str) -> str:
    return re.sub(r"\*\*(.+?)\*\*", r"\1", text)


def add_formatted_paragraph(document: Document, text: str, *, bold: bool = False) -> None:
    paragraph = document.add_paragraph()
    run = paragraph.add_run(strip_markdown_bold(text))
    run.bold = bold
    run.font.size = Pt(11)


def parse_table_row(line: str) -> list[str]:
    cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
    return cells


def markdown_to_docx(markdown_path: Path, docx_path: Path) -> None:
    markdown_text = markdown_path.read_text(encoding="utf-8")
    lines = markdown_text.splitlines()
    document = Document()
    in_code_block = False
    code_lines: list[str] = []
    table_rows: list[list[str]] | None = None

    for line in lines:
        if line.strip().startswith("```"):
            if in_code_block:
                code_paragraph = document.add_paragraph()
                code_run = code_paragraph.add_run("\n".join(code_lines))
                code_run.font.name = "Consolas"
                code_run.font.size = Pt(10)
                code_lines = []
                in_code_block = False
            else:
                in_code_block = True
            continue
        if in_code_block:
            code_lines.append(line)
            continue

        if line.startswith("|") and "|" in line[1:]:
            if table_rows is None:
                table_rows = []
            if re.match(r"^\|\s*-+", line):
                continue
            table_rows.append(parse_table_row(line))
            continue
        if table_rows is not None:
            table = document.add_table(rows=len(table_rows), cols=len(table_rows[0]))
            table.style = "Table Grid"
            for row_index, row_cells in enumerate(table_rows):
                for col_index, cell_text in enumerate(row_cells):
                    table.rows[row_index].cells[col_index].text = cell_text
            table_rows = None

        if line.startswith("# "):
            document.add_heading(strip_markdown_bold(line[2:].strip()), level=0)
        elif line.startswith("## "):
            document.add_heading(strip_markdown_bold(line[3:].strip()), level=1)
        elif line.startswith("- "):
            document.add_paragraph(strip_markdown_bold(line[2:].strip()), style="List Bullet")
        elif line.strip() == "":
            continue
        else:
            add_formatted_paragraph(document, line.strip())

    if table_rows is not None:
        table = document.add_table(rows=len(table_rows), cols=len(table_rows[0]))
        table.style = "Table Grid"
        for row_index, row_cells in enumerate(table_rows):
            for col_index, cell_text in enumerate(row_cells):
                table.rows[row_index].cells[col_index].text = cell_text

    docx_path.parent.mkdir(parents=True, exist_ok=True)
    document.save(str(docx_path))


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    markdown_file = project_root / "output" / "opkv_qasm" / "emulator_smoke_report.md"
    docx_file = project_root / "output" / "opkv_qasm" / "emulator_smoke_report.docx"
    markdown_to_docx(markdown_file, docx_file)
    print(f"Saved: {docx_file}")
