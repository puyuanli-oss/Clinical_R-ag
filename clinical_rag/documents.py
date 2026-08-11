from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .core import Node, PageText, stable_hash
from .embeddings import EmbeddingBackend, TokenWindow


SUPPORTED_SUFFIXES = {".txt", ".md", ".pdf"}


@dataclass(frozen=True)
class LoadedDocument:
    path: Path
    source: str
    doc_id: str
    file_hash: str
    file_mtime: float
    pages: Sequence[PageText]
    clinical_metadata: Dict[str, str] = field(default_factory=dict)


CLINICAL_METADATA_FIELDS = {
    "patient_id",
    "encounter_id",
    "event_time",
    "source_kind",
    "division_code",
    "document_status",
}


def load_clinical_metadata(path: Path) -> Dict[str, str]:
    """Load optional ``<document-name>.meta.json`` metadata.

    Ward-round retrieval relies on explicit patient and encounter identifiers.
    Missing values remain empty instead of being inferred from filenames.
    """
    sidecar = Path(str(path) + ".meta.json")
    defaults = {
        "patient_id": "",
        "encounter_id": "",
        "event_time": "",
        "source_kind": "clinical_document",
        "division_code": "",
        "document_status": "active",
    }
    if not sidecar.exists():
        return defaults
    try:
        payload: Any = json.loads(sidecar.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise RuntimeError(f"Invalid clinical metadata sidecar: {sidecar}") from error
    if not isinstance(payload, dict):
        raise RuntimeError(f"Clinical metadata sidecar must contain an object: {sidecar}")
    unknown = set(payload) - CLINICAL_METADATA_FIELDS
    if unknown:
        raise RuntimeError(
            f"Unsupported clinical metadata field(s) in {sidecar}: {', '.join(sorted(unknown))}"
        )
    for field, value in payload.items():
        if value is None:
            continue
        if not isinstance(value, (str, int, float, bool)):
            raise RuntimeError(f"Clinical metadata field '{field}' must be scalar: {sidecar}")
        defaults[field] = str(value).strip()
    return defaults


def clean_pdf_text(text: str) -> str:
    text = re.sub(
        r"fmx_T3RoZXJNaXJyb3Jz\s*CHINESE MEDICAL CASE REPOSITORY"
        r"(?:\s*\d{4}\s*,\s*\d+)?",
        "",
        text,
        flags=re.IGNORECASE,
    )
    lines = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.isdigit():
            continue
        lines.append(line)
    return "\n".join(lines).strip()


def truncate_at_references(text: str) -> Tuple[str, bool]:
    matches = []
    chinese = re.search(r"(?m)^\s*参考文献\s*$", text)
    english = re.search(r"(?im)^\s*references\s*:?\s*$", text)
    if chinese:
        matches.append(chinese.start())
    if english:
        matches.append(english.start())
    if not matches:
        return text.strip(), False
    return text[:min(matches)].strip(), True


def meaningful_length(text: str) -> int:
    return sum(not char.isspace() for char in text)


def ocr_pdf_pages(path: Path, page_numbers: Sequence[int], dpi: int, language: str) -> dict[int, str]:
    try:
        try:
            import pymupdf as fitz
        except ImportError:
            import fitz
        import pytesseract
        from PIL import Image
    except ImportError as error:
        raise RuntimeError(
            "OCR requires pymupdf, Pillow and pytesseract. "
            "Install the OCR extras listed in requirements-ocr.txt."
        ) from error

    results: dict[int, str] = {}
    try:
        with fitz.open(str(path)) as document:
            scale = dpi / 72.0
            matrix = fitz.Matrix(scale, scale)
            for page_number in page_numbers:
                page = document.load_page(page_number - 1)
                pixmap = page.get_pixmap(matrix=matrix, alpha=False)
                mode = {1: "L", 3: "RGB", 4: "RGBA"}.get(pixmap.n, "RGB")
                image = Image.frombytes(mode, (pixmap.width, pixmap.height), pixmap.samples)
                results[page_number] = pytesseract.image_to_string(image, lang=language)
    except pytesseract.TesseractNotFoundError as error:
        raise RuntimeError("Tesseract was not found. On macOS: brew install tesseract tesseract-lang") from error
    except pytesseract.TesseractError as error:
        raise RuntimeError(f"Tesseract OCR failed for language '{language}': {error}") from error
    return results


def load_pages(
    path: Path,
    ocr_mode: str = "off",
    ocr_language: str = "chi_sim+eng",
    ocr_dpi: int = 200,
    ocr_min_chars: int = 40,
) -> List[PageText]:
    suffix = path.suffix.lower()
    if suffix in {".txt", ".md"}:
        return [PageText(path.read_text(encoding="utf-8", errors="ignore"), None)]
    if suffix != ".pdf":
        return []
    if ocr_mode not in {"off", "auto", "always"}:
        raise ValueError("OCR mode must be off, auto or always.")
    if ocr_dpi <= 0 or ocr_min_chars < 0:
        raise ValueError("OCR DPI must be positive and OCR minimum characters non-negative.")

    try:
        from pypdf import PdfReader
    except ImportError as error:
        raise RuntimeError("pypdf is required. Run: pip install -r requirements.txt") from error

    reader = PdfReader(path)
    extracted: List[Tuple[int, str]] = []
    for page_number, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception as error:
            print(f"Warning: extraction failed for {path}, page {page_number}: {error}")
            text = ""
        extracted.append((page_number, text))

    if ocr_mode == "always":
        pages_to_ocr = [number for number, _ in extracted]
    elif ocr_mode == "auto":
        pages_to_ocr = [
            number for number, text in extracted
            if meaningful_length(clean_pdf_text(text)) < ocr_min_chars
        ]
    else:
        pages_to_ocr = []

    ocr_text = ocr_pdf_pages(path, pages_to_ocr, ocr_dpi, ocr_language) if pages_to_ocr else {}
    pages: List[PageText] = []
    for page_number, extracted_text in extracted:
        selected = clean_pdf_text(ocr_text.get(page_number) or extracted_text)
        selected, references_started = truncate_at_references(selected)
        if selected:
            pages.append(PageText(selected, page_number))
        if references_started:
            break
    return pages


def load_documents(
    documents_dir: Path,
    ocr_mode: str,
    ocr_language: str,
    ocr_dpi: int,
    ocr_min_chars: int,
) -> List[LoadedDocument]:
    paths = sorted(
        path for path in documents_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
    )
    documents: List[LoadedDocument] = []
    for path in paths:
        source = str(path.relative_to(documents_dir))
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        pages = load_pages(path, ocr_mode, ocr_language, ocr_dpi, ocr_min_chars)
        if not pages:
            print(f"Warning: no readable text extracted from {path}")
            continue
        documents.append(
            LoadedDocument(
                path=path,
                source=source,
                doc_id=stable_hash(source),
                file_hash=digest.hexdigest()[:24],
                file_mtime=path.stat().st_mtime,
                pages=pages,
                clinical_metadata=load_clinical_metadata(path),
            )
        )
    return documents


def looks_like_heading(line: str) -> bool:
    line = line.strip()
    if not line or len(line) > 120:
        return False
    ordinal_patterns = (
        r"^第[一二三四五六七八九十百零0-9]+[章节条篇部分]",
        r"^[一二三四五六七八九十百]+、",
        r"^（[一二三四五六七八九十百零0-9]+）",
        r"^\([一二三四五六七八九十百零0-9]+\)",
        r"^\d+(?:\.\d+){0,3}\s*[^。；;]{1,40}$",
    )
    if any(re.match(pattern, line) for pattern in ordinal_patterns):
        return True
    headings = {
        "临床资料", "一般资料", "主诉", "现病史", "既往史", "个人史", "家族史",
        "体格检查", "专科检查", "辅助检查", "实验室检查", "入院诊断", "临床诊断",
        "护理诊断", "鉴别诊断", "治疗经过", "治疗方法", "护理措施", "治疗与护理措施",
        "康复治疗", "康复计划", "出院情况", "出院指导", "随访", "讨论", "病例讨论", "小结",
        "chief complaint", "history of present illness", "past medical history",
        "physical examination", "assessment", "diagnosis", "treatment", "hospital course",
        "discharge plan", "follow-up", "discussion",
    }
    normalized = re.sub(r"[：:]\s*.*$", "", line).strip().casefold()
    return normalized in headings


def heading_title(line: str) -> str:
    line = line.strip()
    for marker in ("：", ":"):
        index = line.find(marker)
        if 1 <= index <= 80:
            return line[:index].strip()
    return line[:80]


def sections_across_pages(pages: Sequence[PageText]) -> List[Tuple[Optional[int], str, str]]:
    """Carry the last recognized section label onto continuation pages."""
    output: List[Tuple[Optional[int], str, str]] = []
    active_title = ""
    for page in pages:
        current_lines: List[str] = []
        current_title = active_title
        for raw_line in page.text.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if looks_like_heading(line):
                if current_lines:
                    output.append((page.page, current_title, "\n".join(current_lines)))
                current_title = heading_title(line)
                active_title = current_title
                current_lines = [line]
            else:
                current_lines.append(line)
        if current_lines:
            output.append((page.page, current_title, "\n".join(current_lines)))
    return output


def _best_parent(child: TokenWindow, parents: Sequence[TokenWindow]) -> int:
    def score(parent: TokenWindow) -> Tuple[int, float]:
        overlap = max(0, min(child.end, parent.end) - max(child.start, parent.start))
        child_center = (child.start + child.end) / 2.0
        parent_center = (parent.start + parent.end) / 2.0
        return overlap, -abs(child_center - parent_center)
    return max(range(len(parents)), key=lambda index: score(parents[index]))


def build_nodes(
    document: LoadedDocument,
    backend: EmbeddingBackend,
    child_tokens: int = 160,
    child_overlap: int = 32,
    parent_tokens: int = 384,
    parent_overlap: int = 64,
    router_tokens: int = 192,
) -> List[Node]:
    bounded_child = backend.bounded_size(child_tokens)
    bounded_parent = backend.bounded_size(parent_tokens)
    if bounded_parent <= bounded_child:
        raise ValueError(
            f"The effective parent size ({bounded_parent}) must exceed the effective "
            f"child size ({bounded_child}) for model {backend.model_name}."
        )

    nodes: List[Node] = []
    common_metadata = {
        "patient_id": document.clinical_metadata.get("patient_id", ""),
        "encounter_id": document.clinical_metadata.get("encounter_id", ""),
        "event_time": document.clinical_metadata.get("event_time", ""),
        "source_kind": document.clinical_metadata.get("source_kind", "clinical_document"),
        "division_code": document.clinical_metadata.get("division_code", ""),
        "document_status": document.clinical_metadata.get("document_status", "active"),
    }
    full_text = "\n\n".join(page.text for page in document.pages if page.text.strip())
    # Bound the displayed source name, then measure the real prefix token cost.
    # The representative body is sized from the remaining model capacity, so
    # no user-provided path length can silently truncate the router node.
    source_ids = backend.token_ids(document.source)
    safe_source = backend.decode(source_ids[-min(32, len(source_ids)):]) or document.source
    prefix_samples = [
        f"Document: {safe_source}\nRepresentative segment {index + 1}:\n"
        for index in range(4)
    ]
    prefix_tokens = max(len(backend.token_ids(prefix)) for prefix in prefix_samples)
    router_body_tokens = min(
        backend.bounded_size(router_tokens),
        max(8, backend.max_content_tokens - prefix_tokens),
    )
    for router_index, segment in enumerate(
        backend.sampled_segments(full_text, router_body_tokens, count=4)
    ):
        text = f"Document: {safe_source}\nRepresentative segment {router_index + 1}:\n{segment.text}"
        nodes.append(
            Node(
                id=stable_hash(f"{document.doc_id}:document:{router_index}:{segment.text}"),
                text=text,
                source=document.source,
                page=None,
                doc_id=document.doc_id,
                file_hash=document.file_hash,
                file_mtime=document.file_mtime,
                node_type="document",
                router_index=router_index,
                **common_metadata,
            )
        )

    parent_index = 0
    child_index = 0
    for page, section, section_text in sections_across_pages(document.pages):
        parents = backend.windows(section_text, bounded_parent, parent_overlap)
        children = backend.windows(section_text, bounded_child, child_overlap)
        if not parents:
            continue
        parent_ids: List[str] = []
        parent_indexes: List[int] = []
        for parent in parents:
            parent_id = stable_hash(
                f"{document.doc_id}:parent:{page}:{parent_index}:{parent.text}"
            )
            parent_ids.append(parent_id)
            parent_indexes.append(parent_index)
            nodes.append(
                Node(
                    id=parent_id,
                    text=parent.text,
                    source=document.source,
                    page=page,
                    doc_id=document.doc_id,
                    file_hash=document.file_hash,
                    file_mtime=document.file_mtime,
                    node_type="parent",
                    parent_index=parent_index,
                    section=section,
                    **common_metadata,
                )
            )
            parent_index += 1

        for child in children:
            local_parent = _best_parent(child, parents)
            parent_id = parent_ids[local_parent]
            nodes.append(
                Node(
                    id=stable_hash(
                        f"{document.doc_id}:child:{page}:{child_index}:{child.text}"
                    ),
                    text=child.text,
                    source=document.source,
                    page=page,
                    doc_id=document.doc_id,
                    file_hash=document.file_hash,
                    file_mtime=document.file_mtime,
                    node_type="child",
                    chunk_index=child_index,
                    parent_id=parent_id,
                    parent_index=parent_indexes[local_parent],
                    section=section,
                    **common_metadata,
                )
            )
            child_index += 1
    return nodes
