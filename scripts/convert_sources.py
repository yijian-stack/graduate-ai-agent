from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path


SUPPORTED = {".md", ".txt", ".csv", ".pdf", ".docx", ".xlsx"}


def read_text(path: Path) -> str:
    for encoding in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            return path.read_text(encoding=encoding)
        except UnicodeDecodeError:
            continue
    return path.read_text(encoding="utf-8", errors="replace")


def convert_csv(path: Path) -> str:
    rows: list[list[str]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        rows.extend(reader)
    lines = [f"# {path.stem}", ""]
    for row in rows:
        lines.append(" | ".join(cell.strip() for cell in row))
    return "\n".join(lines)


def convert_pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError("缺少 pypdf，请先运行 pip install -r requirements-optional.txt") from exc

    reader = PdfReader(str(path))
    lines = [f"# {path.stem}", ""]
    for page_index, page in enumerate(reader.pages, start=1):
        lines.append(f"## 第 {page_index} 页")
        lines.append(page.extract_text() or "")
        lines.append("")
    return "\n".join(lines)


def convert_docx(path: Path) -> str:
    try:
        from docx import Document
    except ImportError as exc:
        raise RuntimeError("缺少 python-docx，请先运行 pip install -r requirements-optional.txt") from exc

    document = Document(str(path))
    lines = [f"# {path.stem}", ""]
    for paragraph in document.paragraphs:
        text = paragraph.text.strip()
        if text:
            lines.append(text)
    for table_index, table in enumerate(document.tables, start=1):
        lines.append("")
        lines.append(f"## 表格 {table_index}")
        for row in table.rows:
            lines.append(" | ".join(cell.text.strip() for cell in row.cells))
    return "\n".join(lines)


def convert_xlsx(path: Path) -> str:
    try:
        from openpyxl import load_workbook
    except ImportError as exc:
        raise RuntimeError("缺少 openpyxl，请先运行 pip install -r requirements-optional.txt") from exc

    workbook = load_workbook(filename=str(path), read_only=True, data_only=True)
    lines = [f"# {path.stem}", ""]
    for sheet in workbook.worksheets:
        lines.append(f"## {sheet.title}")
        for row in sheet.iter_rows(values_only=True):
            values = ["" if cell is None else str(cell).strip() for cell in row]
            if any(values):
                lines.append(" | ".join(values))
        lines.append("")
    return "\n".join(lines)


def convert_file(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in {".md", ".txt"}:
        return read_text(path)
    if suffix == ".csv":
        return convert_csv(path)
    if suffix == ".pdf":
        return convert_pdf(path)
    if suffix == ".docx":
        return convert_docx(path)
    if suffix == ".xlsx":
        return convert_xlsx(path)
    raise RuntimeError(f"不支持的文件类型：{path}")


def iter_files(input_path: Path) -> list[Path]:
    if input_path.is_file():
        return [input_path]
    return sorted(item for item in input_path.rglob("*") if item.is_file() and item.suffix.lower() in SUPPORTED)


def safe_output_name(path: Path) -> str:
    return path.stem.replace(" ", "_") + ".md"


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert policy files to Markdown for the knowledge base.")
    parser.add_argument("input", help="Input file or folder")
    parser.add_argument("output", nargs="?", default="data/knowledge", help="Output folder")
    args = parser.parse_args()

    input_path = Path(args.input).resolve()
    output_dir = Path(args.output).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    files = iter_files(input_path)
    if not files:
        print("没有找到可转换的文件。")
        return

    failed = 0
    for path in files:
        try:
            markdown = convert_file(path)
            output_path = output_dir / safe_output_name(path)
            output_path.write_text(markdown, encoding="utf-8")
            print(f"OK  {path} -> {output_path}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL {path}: {exc}", file=sys.stderr)

    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

