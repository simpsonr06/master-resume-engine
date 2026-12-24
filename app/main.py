"""FastAPI local web UI & API for the Master Resume Intelligence & Tailoring Engine."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from jinja2 import Environment, FileSystemLoader, select_autoescape
from pydantic import BaseModel, Field

from app.config import settings
from app.db import db_session, init_db
from app.models import MasterProfile, MatchReport, ProjectSelectionRationale
from app.render import render_and_audit
from app.tailor import load_master_profile, tailor_resume
from app.text_utils import build_resume_slug

app = FastAPI(
    title="Master Resume Intelligence & Tailoring Engine",
    version="0.3.0",
)


class TailorRequest(BaseModel):
    """Request payload for POST /api/tailor."""

    jd_text: str = Field(..., min_length=20, description="Raw Job Description text")
    company_name: Optional[str] = Field(
        default=None, description="Optional Company Name override (auto-detected if blank)"
    )
    position_name: Optional[str] = Field(
        default=None, description="Optional Position Name override (auto-detected if blank)"
    )
    slug: Optional[str] = Field(
        default=None, description="Optional explicit filename slug (without extension)"
    )
    offline: bool = Field(
        default=False, description="Use deterministic keyword matching without calling an LLM API"
    )
    provider: Optional[str] = Field(
        default=None, description="Optional LLM provider override (gemini, openai, ollama)"
    )
    excluded_projects: list[str] = Field(
        default_factory=list, description="Project entity_ids to exclude for this generation"
    )
    pinned_projects: list[str] = Field(
        default_factory=list, description="Project entity_ids to force-include in top 3"
    )
    domain_override: Optional[str] = Field(
        default=None, description="Optional target domain override (e.g. software_engineering, cybersecurity)"
    )


class TailorResponse(BaseModel):
    """Response payload containing generated PDF, DOCX, and MatchReport paths/URLs."""

    slug: str
    pdf_path: str
    docx_path: str
    match_report_path: str
    pdf_download_url: str
    docx_download_url: str
    match_report_download_url: str
    pdf_preview_url: str
    report: MatchReport


class HistoryItem(BaseModel):
    """Summary entry for a previously generated tailored resume."""

    slug: str
    target_role: str
    company_name: Optional[str] = None
    domain: str
    generated_at: str
    ats_keyword_coverage_pct: float
    page_count: int
    page_fill_pct: Optional[float] = None
    line_height: Optional[float] = None
    para_gap_pt: Optional[float] = None
    trimmed_bullets_count: int = 0
    matched_keywords: list[str] = Field(default_factory=list)
    missing_skills_from_jd: list[str] = Field(default_factory=list)
    project_selection_rationale: Optional[ProjectSelectionRationale] = None
    pdf_download_url: str
    docx_download_url: str
    match_report_download_url: str
    pdf_preview_url: str


def _resolve_output_file(filename: str) -> Path:
    safe_name = Path(filename).name
    target = (Path(settings.output_dir) / safe_name).resolve()
    out_root = Path(settings.output_dir).resolve()
    if out_root not in target.parents or not target.exists():
        raise HTTPException(status_code=404, detail="File not found.")
    return target


@app.get("/", response_class=HTMLResponse)
def dashboard() -> HTMLResponse:
    """Serve the local split-pane resume tailoring web dashboard."""
    env = Environment(
        loader=FileSystemLoader(str(settings.templates_dir)),
        autoescape=select_autoescape(["html", "xml"]),
    )
    html = env.get_template("index.html").render()
    return HTMLResponse(content=html)


@app.get("/health")
def health() -> dict[str, str]:
    """Basic liveness check."""
    return {"status": "ok"}


@app.get("/api/master-profile", response_model=MasterProfile)
def get_master_profile() -> MasterProfile:
    """Return the consolidated data/master_profile.json."""
    try:
        return load_master_profile()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/status")
def get_status() -> dict[str, int]:
    """Return SQLite Master Career Graph counts."""
    init_db()
    with db_session() as conn:
        return {
            "ingested_files": conn.execute("SELECT COUNT(*) FROM ingested_files").fetchone()[0],
            "entities": conn.execute("SELECT COUNT(*) FROM entities").fetchone()[0],
            "canonical_bullets": conn.execute(
                "SELECT COUNT(*) FROM bullet_variants WHERE is_canonical = 1"
            ).fetchone()[0],
            "bullet_variants": conn.execute("SELECT COUNT(*) FROM bullet_variants").fetchone()[0],
            "skills": conn.execute("SELECT COUNT(*) FROM skills").fetchone()[0],
        }


@app.get("/api/history", response_model=list[HistoryItem])
def get_history() -> list[HistoryItem]:
    """Scan output/*_match_report.json sorted newest-first."""
    out_dir = Path(settings.output_dir)
    if not out_dir.exists():
        return []

    items: list[HistoryItem] = []
    report_files = sorted(
        out_dir.glob("*_match_report.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for rpath in report_files:
        try:
            rep = MatchReport.model_validate_json(rpath.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        slug = rpath.name.removesuffix("_match_report.json")
        items.append(
            HistoryItem(
                slug=slug,
                target_role=rep.target_role,
                company_name=rep.company_name,
                domain=rep.domain,
                generated_at=rep.generated_at.isoformat(),
                ats_keyword_coverage_pct=rep.ats_keyword_coverage_pct,
                page_count=rep.page_count,
                page_fill_pct=rep.page_fill_pct,
                line_height=rep.line_height,
                para_gap_pt=rep.para_gap_pt,
                trimmed_bullets_count=rep.trimmed_bullets_count,
                matched_keywords=rep.matched_keywords,
                missing_skills_from_jd=rep.missing_skills_from_jd,
                project_selection_rationale=rep.project_selection_rationale,
                pdf_download_url=f"/api/download/{slug}.pdf",
                docx_download_url=f"/api/download/{slug}.docx",
                match_report_download_url=f"/api/download/{rpath.name}",
                pdf_preview_url=f"/api/preview/{slug}.pdf",
            )
        )
    items.sort(key=lambda x: x.generated_at, reverse=True)
    return items


@app.post("/api/tailor", response_model=TailorResponse)
def api_tailor(req: TailorRequest) -> TailorResponse:
    """Tailor a 1-page resume and export both PDF and DOCX alongside <slug>_match_report.json."""
    try:
        tailored = tailor_resume(
            req.jd_text,
            provider=req.provider,
            use_llm=not req.offline,
            excluded_projects=req.excluded_projects,
            pinned_projects=req.pinned_projects,
            domain_override=req.domain_override,
        )
        if req.company_name and req.company_name.strip():
            tailored.jd_analysis.company_name = req.company_name.strip()
        if req.position_name and req.position_name.strip():
            tailored.jd_analysis.target_role = req.position_name.strip()

        out_pdf: Optional[Path] = None
        if req.slug and req.slug.strip():
            safe_slug = re.sub(r"[^A-Za-z0-9_-]+", "_", req.slug.strip()).strip("_")
            if safe_slug:
                out_pdf = Path(settings.output_dir) / f"{safe_slug}.pdf"
        else:
            auto_slug = build_resume_slug(
                tailored.contact.full_name,
                tailored.jd_analysis.company_name,
                tailored.jd_analysis.target_role,
            )
            out_pdf = Path(settings.output_dir) / f"{auto_slug}.pdf"

        pdf_path, docx_path, report_path, report = render_and_audit(
            tailored, output_pdf_path=out_pdf
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return TailorResponse(
        slug=pdf_path.stem,
        pdf_path=str(pdf_path),
        docx_path=str(docx_path),
        match_report_path=str(report_path),
        pdf_download_url=f"/api/download/{pdf_path.name}",
        docx_download_url=f"/api/download/{docx_path.name}",
        match_report_download_url=f"/api/download/{report_path.name}",
        pdf_preview_url=f"/api/preview/{pdf_path.name}",
        report=report,
    )


@app.get("/api/preview/{filename}")
def preview_pdf_file(filename: str) -> FileResponse:
    """Serve a generated PDF inline for the embedded iframe viewer."""
    target = _resolve_output_file(filename)
    return FileResponse(
        path=str(target),
        media_type="application/pdf",
        headers={"Content-Disposition": f'inline; filename="{target.name}"'},
    )


@app.get("/api/download/{filename}")
def download_output_file(filename: str) -> FileResponse:
    """Safely download a generated .pdf, .docx, or .json artifact from output/."""
    target = _resolve_output_file(filename)
    return FileResponse(
        path=str(target),
        filename=target.name,
        headers={"Content-Disposition": f'attachment; filename="{target.name}"'},
    )
