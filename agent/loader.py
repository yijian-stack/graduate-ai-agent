from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

from agent.config import ROOT_DIR


SUPPORTED_EXTENSIONS = {".md", ".txt", ".csv"}
MAX_CHARS = 900
OVERLAP_CHARS = 120


@dataclass(frozen=True)
class DocumentChunk:
    id: str
    source_path: str
    title: str
    text: str
    start_line: int
    end_line: int

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def default_knowledge_paths(root: Path | None = None) -> list[Path]:
    base = root or ROOT_DIR
    paths = [base / "data" / "knowledge"]
    describe = base / "discribe.md"
    if describe.exists():
        paths.append(describe)
    return paths


def read_text_file(path: Path) -> str:
    for encoding in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            return path.read_text(encoding=encoding)
        except UnicodeDecodeError:
            continue
    return path.read_text(encoding="utf-8", errors="replace")


def iter_source_files(paths: Iterable[Path]) -> list[Path]:
    files: list[Path] = []
    for path in paths:
        if path.is_dir():
            files.extend(
                item
                for item in path.rglob("*")
                if item.is_file() and item.suffix.lower() in SUPPORTED_EXTENSIONS
            )
        elif path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            files.append(path)
    return sorted(set(files))


def _relative(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT_DIR))
    except ValueError:
        return str(path.resolve())


def _chunk_id(source_path: str, start_line: int, text: str) -> str:
    digest = hashlib.sha1(f"{source_path}:{start_line}:{text}".encode("utf-8")).hexdigest()
    return digest[:16]


def _current_heading(line: str, previous: str) -> str:
    match = re.match(r"^\s{0,3}#{1,6}\s+(.+?)\s*$", line)
    if match:
        return match.group(1).strip()
    return previous


def chunk_file(path: Path) -> list[DocumentChunk]:
    text = read_text_file(path)
    lines = text.splitlines()
    source_path = _relative(path)
    chunks: list[DocumentChunk] = []
    buffer: list[str] = []
    start_line = 1
    heading = path.stem
    active_heading = heading

    def flush(end_line: int) -> None:
        nonlocal buffer, start_line
        body = "\n".join(buffer).strip()
        if not body:
            buffer = []
            start_line = end_line + 1
            return
        chunks.append(
            DocumentChunk(
                id=_chunk_id(source_path, start_line, body),
                source_path=source_path,
                title=active_heading or heading,
                text=body,
                start_line=start_line,
                end_line=end_line,
            )
        )
        overlap = body[-OVERLAP_CHARS:]
        buffer = [overlap] if len(body) > OVERLAP_CHARS else []
        start_line = max(start_line, end_line)

    for index, line in enumerate(lines, start=1):
        new_heading = _current_heading(line, active_heading)
        if new_heading != active_heading and buffer:
            flush(index - 1)
        active_heading = new_heading

        if not buffer and line.strip():
            start_line = index
        buffer.append(line)
        if len("\n".join(buffer)) >= MAX_CHARS:
            flush(index)

    if buffer:
        flush(len(lines))
    return chunks


def load_chunks(paths: Iterable[Path] | None = None) -> list[DocumentChunk]:
    source_paths = iter_source_files(paths or default_knowledge_paths())
    chunks: list[DocumentChunk] = []
    for path in source_paths:
        chunks.extend(chunk_file(path))
    return chunks

