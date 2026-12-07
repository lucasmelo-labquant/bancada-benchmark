from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

PAGE_MARKER = re.compile(r"<!--\s*P(?:a|á)gina\s+(\d+)\s*-->", re.IGNORECASE)
OCR_PATTERNS = (
    re.compile(r"\ufffd"),
    re.compile(r"\b(?:[A-Za-zÀ-ÿ]\s){5,}[A-Za-zÀ-ÿ]\b"),
    re.compile(r"\.{8,}"),
)


PROVENANCE_FIELDS = ("source_url", "accessed_at", "publisher", "published_at", "notes")
REQUIRED_PROVENANCE = ("source_url", "accessed_at")
ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def load_provenance(path: Path | None) -> dict[str, dict]:
    """Read the provenance sidecar kept outside the regenerated manifest."""
    if path is None or not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    entries = payload.get("documents", payload) if isinstance(payload, dict) else payload
    if not isinstance(entries, dict):
        raise TypeError(f"{path}: 'documents' must map document_id to provenance fields.")
    for doc_id, entry in entries.items():
        if not isinstance(entry, dict):
            raise TypeError(f"{path}: provenance for {doc_id} must be an object.")
        unknown = sorted(set(entry) - set(PROVENANCE_FIELDS))
        if unknown:
            raise ValueError(f"{path}: unknown field(s) for {doc_id}: {', '.join(unknown)}")
        for field in ("accessed_at", "published_at"):
            value = entry.get(field)
            if value is not None and not ISO_DATE.match(str(value)):
                raise ValueError(f"{path}: {field} for {doc_id} must be YYYY-MM-DD, got {value!r}.")
    return entries


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def document_id(path: Path, source_root: Path) -> str:
    relative = path.relative_to(source_root).with_suffix("").as_posix()
    normalized = unicodedata.normalize("NFKD", relative).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-zA-Z0-9]+", "-", normalized).strip("-").lower()


def title_from_markdown(text: str, fallback: str) -> str:
    for line in text.splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return fallback


def split_pages(text: str) -> list[tuple[int | None, str]]:
    matches = list(PAGE_MARKER.finditer(text))
    if not matches:
        return [(None, text.strip())]
    pages: list[tuple[int | None, str]] = []
    prefix = text[: matches[0].start()].strip()
    if prefix:
        pages.append((None, prefix))
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        page_text = text[match.end() : end].strip()
        if page_text:
            pages.append((int(match.group(1)), page_text))
    return pages


def audit_corpus(source_root: Path, provenance: dict[str, dict] | None = None) -> dict:
    provenance = provenance or {}
    documents = []
    total_pages = 0
    total_ocr_flags = 0
    for path in sorted(source_root.rglob("*.md")):
        text = path.read_text(encoding="utf-8", errors="replace")
        pages = split_pages(text)
        flags = sum(len(pattern.findall(text)) for pattern in OCR_PATTERNS)
        total_pages += len(pages)
        total_ocr_flags += flags
        doc_id = document_id(path, source_root)
        entry = provenance.get(doc_id, {})
        complete = all(entry.get(field) for field in REQUIRED_PROVENANCE)
        documents.append(
            {
                "document_id": doc_id,
                "title": title_from_markdown(text, path.stem),
                "collection": path.relative_to(source_root).parts[0],
                "relative_path": path.relative_to(source_root).as_posix(),
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
                "page_units": len(pages),
                "ocr_flags": flags,
                "source_url": entry.get("source_url"),
                "accessed_at": entry.get("accessed_at"),
                "publisher": entry.get("publisher"),
                "published_at": entry.get("published_at"),
                "provenance_status": "complete" if complete else "incomplete",
            }
        )
    unknown_ids = sorted(set(provenance) - {document["document_id"] for document in documents})
    return {
        "manifest_version": "1.1",
        "source_root": source_root.name,
        "document_count": len(documents),
        "page_units": total_pages,
        "ocr_flags": total_ocr_flags,
        "provenance_complete": sum(
            1 for document in documents if document["provenance_status"] == "complete"
        ),
        "provenance_unknown_ids": unknown_ids,
        "documents": documents,
    }


def write_corpus_manifest(
    source_root: Path, output_path: Path, provenance_path: Path | None = None
) -> dict:
    report = audit_corpus(source_root, load_provenance(provenance_path))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def provenance_template(manifest: dict, existing: dict[str, dict]) -> dict[str, dict]:
    """Scaffold sidecar entries so every audited document has a slot to fill."""
    scaffold = {doc_id: dict(entry) for doc_id, entry in existing.items()}
    for document in manifest["documents"]:
        entry = scaffold.setdefault(document["document_id"], {})
        entry.setdefault("source_url", None)
        entry.setdefault("accessed_at", None)
        entry.setdefault("publisher", document["collection"].upper())
    return dict(sorted(scaffold.items()))


def write_provenance(path: Path, entries: dict[str, dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"provenance_version": "1.0", "documents": entries}
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def missing_provenance(manifest: dict) -> list[dict]:
    """List audited documents that cannot yet be frozen for lack of provenance."""
    return [
        {
            "document_id": document["document_id"],
            "collection": document["collection"],
            "title": document["title"],
            "missing": [field for field in REQUIRED_PROVENANCE if not document.get(field)],
        }
        for document in manifest["documents"]
        if document["provenance_status"] != "complete"
    ]


@dataclass(frozen=True)
class CorpusChunk:
    chunk_id: str
    document_id: str
    document_title: str
    page_start: int | None
    page_end: int | None
    text: str
    relative_path: str

    def as_dict(self) -> dict:
        return self.__dict__.copy()


def _paragraph_units(page: int | None, text: str) -> Iterable[tuple[int | None, str]]:
    for paragraph in re.split(r"\n\s*\n", text):
        cleaned = re.sub(r"[ \t]+", " ", paragraph).strip()
        if cleaned:
            yield page, cleaned


def chunk_document(
    path: Path,
    source_root: Path,
    target_chars: int = 2400,
    overlap_chars: int = 300,
) -> list[CorpusChunk]:
    text = path.read_text(encoding="utf-8", errors="replace")
    doc_id = document_id(path, source_root)
    title = title_from_markdown(text, path.stem)
    units = [unit for page, body in split_pages(text) for unit in _paragraph_units(page, body)]
    chunks: list[CorpusChunk] = []
    buffer: list[tuple[int | None, str]] = []
    size = 0

    def flush() -> None:
        nonlocal buffer, size
        if not buffer:
            return
        body = "\n\n".join(value for _, value in buffer)
        pages = [page for page, _ in buffer if page is not None]
        ordinal = len(chunks) + 1
        chunks.append(
            CorpusChunk(
                chunk_id=f"{doc_id}::c{ordinal:05d}",
                document_id=doc_id,
                document_title=title,
                page_start=min(pages) if pages else None,
                page_end=max(pages) if pages else None,
                text=body,
                relative_path=path.relative_to(source_root).as_posix(),
            )
        )
        overlap: list[tuple[int | None, str]] = []
        overlap_size = 0
        for item in reversed(buffer):
            overlap.insert(0, item)
            overlap_size += len(item[1])
            if overlap_size >= overlap_chars:
                break
        buffer = overlap
        size = overlap_size

    for unit in units:
        if buffer and size + len(unit[1]) > target_chars:
            flush()
        buffer.append(unit)
        size += len(unit[1])
    flush()
    return chunks


def build_chunks(source_root: Path, output_path: Path, target_chars: int = 2400) -> list[dict]:
    chunks = [
        chunk.as_dict()
        for path in sorted(source_root.rglob("*.md"))
        for chunk in chunk_document(path, source_root, target_chars=target_chars)
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for chunk in chunks:
            handle.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    return chunks


def load_chunks(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]
