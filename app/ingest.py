"""Phase 1: Resume discovery, pre-LLM deduplication, structured LLM parsing, and checkpointing."""

from __future__ import annotations

import hashlib
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import docx
import pymupdf as fitz

from app.config import settings
from app.db import db_session, init_db
from app.llm import LLMClient
from app.models import ExtractedResume, ResumeExtractionPayload

SUPPORTED_EXTENSIONS = {".pdf", ".docx"}
EXCLUDED_DIR_NAMES = {"output", "data", ".git", "__pycache__", ".venv", "venv"}
NON_RESUME_NAME_TOKENS = ("cover_letter", "cover letter", "job_description", "job description", "certificate")
MIN_RESUME_WORDS = 150

EXTRACTION_SYSTEM_PROMPT = """You are a high-precision resume parser.
Extract all structured information from the provided resume text into the requested JSON schema.

Rules:
1. Preserve exact company names, job titles, project names, dates, GPAs, and metrics as written.
2. Do NOT invent or embellish bullets, skills, dates, or credentials.
3. Split multi-line or compound bullet points cleanly into individual bullet strings.
4. Categorize skills logically (e.g., "Languages", "Frameworks & Libraries", "Cloud & DevOps", "Databases", "Tools & Security").
5. Infer a concise snake_case `domain_tag` representing the resume's primary target domain (e.g., `software_engineering`, `data_analyst`, `video_annotation`, `cybersecurity`, `ml_engineering`, `ai_evaluation`).
"""


@dataclass
class PreflightResult:
    """Breakdown of files discovered vs. filtered before LLM extraction."""

    total_files_scanned: int = 0
    skipped_stem_pairs: int = 0
    skipped_non_resume: int = 0
    skipped_already_ingested: int = 0
    skipped_text_duplicates: int = 0
    queued_files: list[tuple[Path, str, str]] = field(default_factory=list)  # (path, file_hash, raw_text)


@dataclass
class IngestSummary:
    """Summary of an ingestion run."""

    total_files_scanned: int = 0
    skipped_stem_pairs: int = 0
    skipped_non_resume: int = 0
    skipped_already_ingested: int = 0
    skipped_text_duplicates: int = 0
    newly_ingested: int = 0
    failed_files: list[tuple[str, str]] = field(default_factory=list)


def compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compute_normalized_text_hash(text: str) -> str:
    """Normalize whitespace/case and compute SHA-256 of extracted text."""
    normalized = " ".join(text.lower().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def extract_text_from_pdf(file_path: Path) -> str:
    """Extract text from a PDF file using PyMuPDF."""
    parts: list[str] = []
    with fitz.open(str(file_path)) as doc:
        for page in doc:
            text = page.get_text("text")
            if text and text.strip():
                parts.append(text.strip())
    return "\n\n".join(parts).strip()


def extract_text_from_docx(file_path: Path) -> str:
    """Extract text from a DOCX file including paragraphs and tables."""
    document = docx.Document(str(file_path))
    lines: list[str] = []
    for para in document.paragraphs:
        text = para.text.strip()
        if text:
            lines.append(text)
    for table in document.tables:
        for row in table.rows:
            row_cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if row_cells:
                lines.append(" | ".join(dict.fromkeys(row_cells)))
    return "\n".join(lines).strip()


def extract_raw_text(file_path: Path) -> str:
    """Dispatch raw text extraction based on file extension."""
    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        return extract_text_from_pdf(file_path)
    if suffix == ".docx":
        return extract_text_from_docx(file_path)
    raise ValueError(f"Unsupported file type: {suffix}")


def discover_resume_files(input_dir: Path) -> list[Path]:
    """Scan `input_dir` for .pdf and .docx files, excluding internal directories."""
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")

    files: list[Path] = []
    for path in sorted(input_dir.rglob("*")):
        if not path.is_file():
            continue
        if any(part.lower() in EXCLUDED_DIR_NAMES for part in path.parts):
            continue
        if path.name.startswith("~$") or path.name.startswith("."):
            continue
        if path.suffix.lower() in SUPPORTED_EXTENSIONS:
            files.append(path)
    return files


def _is_non_resume_filename(name: str) -> bool:
    low = name.lower()
    if any(tok in low for tok in NON_RESUME_NAME_TOKENS):
        return True
    # Match standalone 'jd' token (e.g. 'jd.pdf', 'ge_jd.docx')
    return re.search(r"(?<![a-z0-9])jd(?![a-z0-9])", low) is not None


def preflight_scan(input_dir: Optional[Path] = None) -> tuple[PreflightResult, list[tuple[str, str]]]:
    """Run stem-pair, non-resume, file-hash, and normalized text-hash deduplication."""
    target_dir = Path(input_dir or settings.resumes_raw_dir)
    init_db()
    all_files = discover_resume_files(target_dir)
    res = PreflightResult(total_files_scanned=len(all_files))
    read_errors: list[tuple[str, str]] = []

    # 1. Stem-pair dedup: prefer .docx over .pdf when both exist for the same stem
    docx_stems = {(p.parent, p.stem.lower()) for p in all_files if p.suffix.lower() == ".docx"}
    stem_filtered: list[Path] = []
    for p in all_files:
        if p.suffix.lower() == ".pdf" and (p.parent, p.stem.lower()) in docx_stems:
            res.skipped_stem_pairs += 1
            continue
        stem_filtered.append(p)

    # Load existing hashes & normalized text hashes from SQLite
    with db_session() as conn:
        rows = conn.execute("SELECT file_hash, raw_text FROM ingested_files").fetchall()
    existing_file_hashes = {r["file_hash"] for r in rows}
    seen_text_hashes = {compute_normalized_text_hash(r["raw_text"]) for r in rows}

    # 2. Non-resume guard + file-hash + normalized text-hash dedup
    for p in stem_filtered:
        if _is_non_resume_filename(p.name):
            res.skipped_non_resume += 1
            continue

        file_hash = compute_sha256(p)
        if file_hash in existing_file_hashes:
            res.skipped_already_ingested += 1
            continue

        try:
            raw_text = extract_raw_text(p)
        except Exception as exc:  # noqa: BLE001
            read_errors.append((p.name, f"Text extraction failed: {exc}"))
            continue

        word_count = len(raw_text.split())
        if word_count < MIN_RESUME_WORDS:
            res.skipped_non_resume += 1
            continue

        text_hash = compute_normalized_text_hash(raw_text)
        if text_hash in seen_text_hashes:
            res.skipped_text_duplicates += 1
            continue

        seen_text_hashes.add(text_hash)
        res.queued_files.append((p, file_hash, raw_text))

    return res, read_errors


def _safe_filename(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)[:60]


def ingest_resumes(
    input_dir: Optional[Path] = None,
    *,
    limit: Optional[int] = None,
    provider: Optional[str] = None,
) -> IngestSummary:
    """Ingest unique PDF/DOCX resumes with pre-LLM dedup and per-file SQLite checkpointing."""
    target_dir = Path(input_dir or settings.resumes_raw_dir)
    cache_dir = Path(settings.data_dir) / "extracted_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    preflight, read_errors = preflight_scan(target_dir)
    summary = IngestSummary(
        total_files_scanned=preflight.total_files_scanned,
        skipped_stem_pairs=preflight.skipped_stem_pairs,
        skipped_non_resume=preflight.skipped_non_resume,
        skipped_already_ingested=preflight.skipped_already_ingested,
        skipped_text_duplicates=preflight.skipped_text_duplicates,
        failed_files=list(read_errors),
    )

    llm = LLMClient(provider=provider)
    to_process = preflight.queued_files[:limit] if limit is not None else preflight.queued_files

    for idx, (file_path, file_hash, raw_text) in enumerate(to_process):
        if idx > 0 and settings.ingest_delay_seconds > 0:
            time.sleep(settings.ingest_delay_seconds)

        try:
            prompt = (
                f"Filename: {file_path.name}\n\n"
                f"Resume Text:\n---\n{raw_text}\n---"
            )
            payload = llm.generate_structured(
                prompt=prompt,
                schema=ResumeExtractionPayload,
                system_prompt=EXTRACTION_SYSTEM_PROMPT,
            )
            extracted = ExtractedResume(
                **payload.model_dump(),
                source_file=str(file_path),
                file_hash=file_hash,
                ingested_at=datetime.now(timezone.utc),
            )
            extracted_json = extracted.model_dump_json(indent=2)

            cache_file = cache_dir / f"{file_hash[:12]}_{_safe_filename(file_path.stem)}.json"
            cache_file.write_text(extracted_json, encoding="utf-8")

            with db_session() as conn:
                conn.execute(
                    """
                    INSERT INTO ingested_files (
                        file_hash, file_path, file_name, file_type,
                        domain_tag, raw_text, extracted_json, ingested_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        file_hash,
                        str(file_path),
                        file_path.name,
                        file_path.suffix.lower(),
                        extracted.domain_tag,
                        raw_text,
                        extracted_json,
                        extracted.ingested_at.isoformat(),
                    ),
                )

            summary.newly_ingested += 1

        except Exception as exc:  # noqa: BLE001
            summary.failed_files.append((file_path.name, str(exc)))

    return summary
