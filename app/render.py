"""Phase 4: Dual-format (PDF via Playwright + DOCX via python-docx) with dynamic 1-page auto-fit."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import docx
import pymupdf as fitz
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from jinja2 import Environment, FileSystemLoader, select_autoescape
from playwright.sync_api import Page, sync_playwright

from app.config import settings
from app.models import BulletTrace, ContactInfo, MatchReport, TailoredEntity, TailoredResume
from app.text_utils import build_resume_slug, deduplicate_skills_list, sanitize_bullet, sanitize_text

FONT_NAME = "Times New Roman"
# Printable height of Letter (11in) minus 0.4in top & 0.4in bottom margins at 96 DPI
PRINTABLE_HEIGHT_PX = (11.0 - 0.8) * 96.0


@dataclass
class SpacingParams:
    """Adaptive spacing parameters interpolated from t in [0.0, 1.0]."""

    line_height: float
    para_gap: float
    section_gap: float
    entry_gap: float


def spacing_from_factor(t: float) -> SpacingParams:
    """Interpolate spacing parameters cleanly for t in [0.0, 1.0]."""
    t = max(0.0, min(1.0, t))
    return SpacingParams(
        line_height=round(1.0 + 0.5 * t, 3),
        para_gap=round(1.5 + 4.0 * t, 2),
        section_gap=round(5.0 + 7.0 * t, 2),
        entry_gap=round(2.5 + 5.0 * t, 2),
    )


def format_date_range(start_date: Optional[str], end_date: Optional[str]) -> str:
    """Normalize date ranges, collapsing identical start/end dates."""
    s = (start_date or "").strip()
    e = (end_date or "").strip()
    if s and e:
        if s.lower() == e.lower():
            return s
        return f"{s} – {e}"
    if s:
        return f"{s} – Present"
    return e


def _strip_url_scheme(url: str) -> str:
    cleaned = re.sub(r"^https?://(www\.)?", "", url.strip(), flags=re.IGNORECASE)
    return cleaned.rstrip("/")


def _format_visible_contact_items(contact: ContactInfo) -> tuple[list[str], list[str]]:
    """Return (html_items, plain_text_items) for header contact line."""
    html_items: list[str] = []
    plain_items: list[str] = []
    if contact.phone:
        p = contact.phone.strip()
        html_items.append(p)
        plain_items.append(p)
    if contact.email:
        email = contact.email.strip()
        html_items.append(f'<a href="mailto:{email}">{email}</a>')
        plain_items.append(email)
    if contact.github:
        href = contact.github.strip()
        if not href.startswith("http"):
            href = f"https://{href}"
        vis = _strip_url_scheme(href)
        html_items.append(f'<a href="{href}">{vis}</a>')
        plain_items.append(vis)
    if contact.linkedin:
        href = contact.linkedin.strip()
        if not href.startswith("http"):
            href = f"https://{href}"
        vis = _strip_url_scheme(href)
        html_items.append(f'<a href="{href}">{vis}</a>')
        plain_items.append(vis)
    if contact.portfolio:
        href = contact.portfolio.strip()
        if not href.startswith("http"):
            href = f"https://{href}"
        vis = _strip_url_scheme(href)
        html_items.append(f'<a href="{href}">{vis}</a>')
        plain_items.append(vis)
    loc_label = "India" if (contact.location and "india" in contact.location.lower()) else contact.location
    if loc_label:
        html_items.append(loc_label)
        plain_items.append(loc_label)
    return html_items, plain_items


def _build_cert_pub_lines(resume: TailoredResume) -> list[str]:
    """Combine certifications and publications into clean single-line bullets."""
    lines: list[str] = []
    seen_lower: set[str] = set()

    for cert in resume.certifications:
        line = cert.name
        if cert.issuer:
            line += f" — {cert.issuer}"
        if cert.credential_id:
            line += f" ({cert.credential_id})"
        if cert.date:
            line += f", {cert.date}"
        low = line.lower()
        if ("ijsart" in low and any("ijsart" in s for s in seen_lower)) or (
            "rashtriya raksha" in low and any("rashtriya raksha" in s for s in seen_lower)
        ):
            continue
        if low in seen_lower:
            continue
        lines.append(line)
        seen_lower.add(low)

    for pub in resume.research_publications:
        if any(pub.title.lower() in s for s in seen_lower):
            continue
        line = f"Research Publication — {pub.title} ({pub.venue})"
        if pub.date:
            line += f", {pub.date}"
        lines.append(line)
    return lines


def _render_html(
    resume: TailoredResume,
    spacing: SpacingParams,
    template_name: str = "resume.html",
) -> str:
    env = Environment(
        loader=FileSystemLoader(str(settings.templates_dir)),
        autoescape=select_autoescape(["html", "xml"]),
    )
    template = env.get_template(template_name)
    html_items, _ = _format_visible_contact_items(resume.contact)
    return template.render(
        resume=resume,
        spacing=spacing,
        contact_items=html_items,
        cert_pub_lines=_build_cert_pub_lines(resume),
        format_date_range=format_date_range,
    )


def _measure_and_export_pdf(page: Page, html_content: str, pdf_path: Path) -> tuple[int, float]:
    """Load HTML into an open Playwright page, measure fill %, export PDF, return (pages, fill_pct)."""
    page.set_content(html_content, wait_until="networkidle")
    scroll_h = float(page.evaluate("() => document.body.scrollHeight"))
    fill_pct = round((scroll_h / PRINTABLE_HEIGHT_PX) * 100.0, 1)
    page.pdf(
        path=str(pdf_path),
        format="Letter",
        print_background=True,
        prefer_css_page_size=True,
    )
    with fitz.open(str(pdf_path)) as doc:
        return len(doc), fill_pct


def _add_bottom_border(paragraph, color_hex: str = "000000", sz: str = "6") -> None:
    """Add a clean bottom border rule (w:pBdr) to a DOCX section heading paragraph."""
    pPr = paragraph._p.get_or_add_pPr()
    pBdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), sz)
    bottom.set(qn("w:space"), "2")
    bottom.set(qn("w:color"), color_hex)
    pBdr.append(bottom)
    pPr.append(pBdr)


def _force_times_new_roman_rpr(rPr) -> None:
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    rFonts.set(qn("w:ascii"), FONT_NAME)
    rFonts.set(qn("w:hAnsi"), FONT_NAME)
    rFonts.set(qn("w:cs"), FONT_NAME)


def _set_run_font(
    run,
    *,
    size_pt: float,
    bold: bool = False,
    italic: bool = False,
    color: RGBColor = RGBColor(0x11, 0x18, 0x27),
) -> None:
    run.font.name = FONT_NAME
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic
    run.font.color.rgb = color
    _force_times_new_roman_rpr(run._r.get_or_add_rPr())


def _add_bullet_paragraph(
    doc: docx.Document,
    text: str,
    spacing: SpacingParams,
    *,
    size_pt: float = 9.5,
) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(0.22)
    p.paragraph_format.first_line_indent = Inches(-0.14)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(spacing.para_gap)
    p.paragraph_format.line_spacing = spacing.line_height
    run = p.add_run(f"•  {text}")
    _set_run_font(run, size_pt=size_pt)


def render_docx(
    resume: TailoredResume,
    output_path: Path,
    spacing: Optional[SpacingParams] = None,
) -> Path:
    """Render TailoredResume to an ATS-safe Times New Roman DOCX matching the PDF."""
    sp = spacing or spacing_from_factor(0.35)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc = docx.Document()

    normal_style = doc.styles["Normal"]
    normal_style.font.name = FONT_NAME
    normal_style.font.size = Pt(9.5)
    _force_times_new_roman_rpr(normal_style._element.get_or_add_rPr())

    section = doc.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11.0)
    section.top_margin = Inches(0.4)
    section.bottom_margin = Inches(0.4)
    section.left_margin = Inches(0.45)
    section.right_margin = Inches(0.45)
    right_tab_pos = Inches(7.6)

    black = RGBColor(0x00, 0x00, 0x00)
    dark = RGBColor(0x11, 0x18, 0x27)
    muted = RGBColor(0x1F, 0x29, 0x37)

    # 1. Header
    p_name = doc.add_paragraph()
    p_name.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_name.paragraph_format.space_before = Pt(0)
    p_name.paragraph_format.space_after = Pt(2)
    r_name = p_name.add_run(resume.contact.full_name.rstrip(".").upper())
    _set_run_font(r_name, size_pt=16.0, bold=True, color=black)

    if resume.tagline:
        p_tag = doc.add_paragraph()
        p_tag.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_tag.paragraph_format.space_before = Pt(0)
        p_tag.paragraph_format.space_after = Pt(2)
        r_tag = p_tag.add_run(resume.tagline.upper())
        _set_run_font(r_tag, size_pt=9.5, bold=True, color=dark)

    _, plain_contact = _format_visible_contact_items(resume.contact)
    p_contact = doc.add_paragraph()
    p_contact.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_contact.paragraph_format.space_before = Pt(0)
    p_contact.paragraph_format.space_after = Pt(sp.entry_gap)
    r_contact = p_contact.add_run(" | ".join(plain_contact))
    _set_run_font(r_contact, size_pt=9.5, color=muted)

    def add_section_heading(title: str) -> None:
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(sp.section_gap)
        p.paragraph_format.space_after = Pt(sp.para_gap)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(title.upper())
        _set_run_font(r, size_pt=10.5, bold=True, color=black)
        _add_bottom_border(p)

    # 2. Professional Summary
    summary_body = resume.professional_summary or resume.summary
    if summary_body:
        add_section_heading("Professional Summary")
        p_sum = doc.add_paragraph()
        p_sum.paragraph_format.space_before = Pt(0)
        p_sum.paragraph_format.space_after = Pt(sp.para_gap)
        p_sum.paragraph_format.line_spacing = sp.line_height
        r_sum = p_sum.add_run(summary_body)
        _set_run_font(r_sum, size_pt=9.5, color=dark)

    # 3. Technical Skills
    if resume.skills:
        add_section_heading("Technical Skills")
        for cat in resume.skills:
            p_sk = doc.add_paragraph()
            p_sk.paragraph_format.space_before = Pt(0)
            p_sk.paragraph_format.space_after = Pt(sp.para_gap * 0.65)
            p_sk.paragraph_format.line_spacing = sp.line_height
            r_cat = p_sk.add_run(f"{cat.category}: ")
            _set_run_font(r_cat, size_pt=9.5, bold=True, color=black)
            r_vals = p_sk.add_run(", ".join(cat.skills))
            _set_run_font(r_vals, size_pt=9.5, color=dark)

    # 4. Selected Projects
    if resume.projects:
        add_section_heading("Selected Projects")
        for proj in resume.projects:
            p_hdr = doc.add_paragraph()
            p_hdr.paragraph_format.space_before = Pt(sp.entry_gap * 0.5)
            p_hdr.paragraph_format.space_after = Pt(sp.para_gap * 0.5)
            p_hdr.paragraph_format.keep_with_next = True
            p_hdr.paragraph_format.tab_stops.add_tab_stop(right_tab_pos, WD_TAB_ALIGNMENT.RIGHT)

            r_title = p_hdr.add_run(proj.organization_or_name)
            _set_run_font(r_title, size_pt=9.5, bold=True, color=black)
            if proj.tech_stack:
                r_stack = p_hdr.add_run(f"\t{', '.join(proj.tech_stack)}")
                _set_run_font(r_stack, size_pt=9.2, bold=True, color=dark)

            for b in proj.bullets:
                _add_bullet_paragraph(doc, b.tailored_text, sp, size_pt=9.5)

    # 5. Experience & Leadership
    if resume.work_experience:
        add_section_heading("Experience & Leadership")
        for work in resume.work_experience:
            p_hdr = doc.add_paragraph()
            p_hdr.paragraph_format.space_before = Pt(sp.entry_gap * 0.5)
            p_hdr.paragraph_format.space_after = Pt(sp.para_gap * 0.5)
            p_hdr.paragraph_format.keep_with_next = True
            p_hdr.paragraph_format.tab_stops.add_tab_stop(right_tab_pos, WD_TAB_ALIGNMENT.RIGHT)

            r_role = p_hdr.add_run(work.title_or_role)
            _set_run_font(r_role, size_pt=9.5, bold=True, color=black)
            org_str = f" | {work.organization_or_name}" + (f", {work.location}" if work.location else "")
            r_org = p_hdr.add_run(org_str)
            _set_run_font(r_org, size_pt=9.5, italic=True, color=muted)
            date_str = format_date_range(work.start_date, work.end_date)
            if date_str:
                r_date = p_hdr.add_run(f"\t{date_str}")
                _set_run_font(r_date, size_pt=9.2, bold=True, color=black)

            for b in work.bullets:
                _add_bullet_paragraph(doc, b.tailored_text, sp, size_pt=9.5)

    # 6. Education
    if resume.education:
        add_section_heading("Education")
        for ed in resume.education:
            p_ed = doc.add_paragraph()
            p_ed.paragraph_format.space_before = Pt(1)
            p_ed.paragraph_format.space_after = Pt(sp.para_gap)
            p_ed.paragraph_format.tab_stops.add_tab_stop(right_tab_pos, WD_TAB_ALIGNMENT.RIGHT)

            r_deg = p_ed.add_run(ed.title_or_role)
            _set_run_font(r_deg, size_pt=9.5, bold=True, color=black)
            r_inst = p_ed.add_run(f" | {ed.organization_or_name}")
            _set_run_font(r_inst, size_pt=9.5, color=dark)
            ed_date = format_date_range(ed.start_date, ed.end_date)
            if ed_date:
                r_ed_date = p_ed.add_run(f"\t{ed_date}")
                _set_run_font(r_ed_date, size_pt=9.2, bold=True, color=black)

    # 7. Certifications & Publications
    cert_pub_lines = _build_cert_pub_lines(resume)
    if cert_pub_lines:
        add_section_heading("Certifications & Publications")
        for line in cert_pub_lines:
            _add_bullet_paragraph(doc, line, sp, size_pt=9.3)

    doc.save(str(output_path))
    return output_path


def _trim_lowest_scoring_bullet(resume: TailoredResume) -> bool:
    """Trim overflow while preserving >= 2 bullets on every kept project."""
    candidates: list[tuple[float, float, list[TailoredEntity], int, int]] = []
    for group in (resume.projects, resume.work_experience):
        for ent_idx, ent in enumerate(group):
            if len(ent.bullets) >= 3:
                b_idx = len(ent.bullets) - 1
                candidates.append(
                    (ent.bullets[b_idx].relevance_score, ent.relevance_score, group, ent_idx, b_idx)
                )
    if candidates:
        candidates.sort(key=lambda item: (item[0], item[1]))
        _, _, group, ent_idx, b_idx = candidates[0]
        group[ent_idx].bullets.pop(b_idx)
        return True

    for pub in resume.research_publications:
        if len(pub.bullets) > 1:
            pub.bullets.pop()
            return True

    exp_candidates: list[tuple[float, int, int]] = []
    for ent_idx, ent in enumerate(resume.work_experience):
        if len(ent.bullets) >= 2:
            b_idx = len(ent.bullets) - 1
            exp_candidates.append((ent.relevance_score, ent_idx, b_idx))
    if exp_candidates:
        exp_candidates.sort(key=lambda item: item[0])
        _, ent_idx, b_idx = exp_candidates[0]
        resume.work_experience[ent_idx].bullets.pop(b_idx)
        return True

    if len(resume.projects) > 2:
        lowest_idx = min(range(len(resume.projects)), key=lambda i: resume.projects[i].relevance_score)
        resume.projects.pop(lowest_idx)
        return True

    for min_len in (2, 1):
        fallback: list[tuple[float, float, list[TailoredEntity], int, int]] = []
        for group in (resume.work_experience, resume.projects):
            for ent_idx, ent in enumerate(group):
                if len(ent.bullets) >= min_len:
                    b_idx = len(ent.bullets) - 1
                    fallback.append(
                        (ent.bullets[b_idx].relevance_score, ent.relevance_score, group, ent_idx, b_idx)
                    )
        if fallback:
            fallback.sort(key=lambda item: (item[0], item[1]))
            _, _, group, ent_idx, b_idx = fallback[0]
            group[ent_idx].bullets.pop(b_idx)
            if not group[ent_idx].bullets:
                group.pop(ent_idx)
            return True

    return False


def _compute_ats_coverage(resume: TailoredResume) -> tuple[float, list[str], list[str]]:
    """Compute ATS keyword coverage against required_hard_skills + key_ats_terms."""
    target_terms = list(
        dict.fromkeys(
            resume.jd_analysis.required_hard_skills
            + resume.jd_analysis.preferred_skills
            + resume.jd_analysis.key_ats_terms
        )
    )
    if not target_terms:
        return 100.0, [], []

    corpus_parts: list[str] = []
    if resume.tagline:
        corpus_parts.append(resume.tagline)
    if resume.professional_summary:
        corpus_parts.append(resume.professional_summary)
    elif resume.summary:
        corpus_parts.append(resume.summary)
    for ent in resume.work_experience + resume.projects + resume.education:
        corpus_parts.append(ent.organization_or_name)
        corpus_parts.append(ent.title_or_role)
        corpus_parts.extend(ent.tech_stack)
        corpus_parts.extend(b.tailored_text for b in ent.bullets)
    for pub in resume.research_publications:
        corpus_parts.append(pub.title)
        corpus_parts.append(pub.venue)
        corpus_parts.extend(pub.bullets)
    for cat in resume.skills:
        corpus_parts.extend(cat.skills)
    for cert in resume.certifications:
        corpus_parts.append(cert.name)

    corpus = " ".join(corpus_parts).lower()
    matched: list[str] = []
    missing: list[str] = []

    for term in target_terms:
        t_low = term.lower().strip()
        if not t_low:
            continue
        pattern = rf"(?<![a-z0-9]){re.escape(t_low)}(?![a-z0-9])"
        if re.search(pattern, corpus) or t_low in corpus:
            matched.append(term)
        else:
            missing.append(term)

    total = len(matched) + len(missing)
    pct = round((len(matched) / total) * 100.0, 1) if total else 100.0
    return pct, matched, missing


def _sanitize_resume_in_place(resume: TailoredResume) -> None:
    """Final deterministic sanitization pass on summary, skills, tech stacks, and bullets."""
    if resume.professional_summary:
        resume.professional_summary = sanitize_text(resume.professional_summary)
    if resume.summary:
        resume.summary = sanitize_text(resume.summary)
    for cat in resume.skills:
        cat.skills = deduplicate_skills_list(cat.skills)
    for ent in resume.projects + resume.work_experience:
        ent.tech_stack = deduplicate_skills_list(ent.tech_stack)
        for b in ent.bullets:
            b.tailored_text = sanitize_bullet(b.tailored_text)


def render_and_audit(
    resume: TailoredResume,
    *,
    output_pdf_path: Optional[Path] = None,
    output_report_path: Optional[Path] = None,
    max_trim_iterations: int = 12,
) -> tuple[Path, Path, Path, MatchReport]:
    """Two-stage auto-fit PDF + DOCX rendering and <slug>_match_report.json audit."""
    _sanitize_resume_in_place(resume)
    out_dir = Path(settings.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    default_slug = build_resume_slug(
        resume.contact.full_name,
        resume.jd_analysis.company_name,
        resume.jd_analysis.target_role,
    )
    pdf_path = Path(output_pdf_path or (out_dir / f"{default_slug}.pdf"))
    docx_path = pdf_path.with_suffix(".docx")
    report_path = Path(output_report_path or pdf_path.with_name(f"{pdf_path.stem}_match_report.json"))
    html_path = pdf_path.with_suffix(".html")

    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    trimmed_count = 0

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            page = browser.new_page(viewport={"width": 816, "height": 1056})

            # Stage 1: Overflow Guard at minimum compact spacing (t = 0.0 -> line_height = 1.0)
            floor_sp = spacing_from_factor(0.0)
            html_content = _render_html(resume, floor_sp)
            page_count, fill_pct = _measure_and_export_pdf(page, html_content, pdf_path)

            while page_count > 1 and trimmed_count < max_trim_iterations:
                if not _trim_lowest_scoring_bullet(resume):
                    break
                trimmed_count += 1
                html_content = _render_html(resume, floor_sp)
                page_count, fill_pct = _measure_and_export_pdf(page, html_content, pdf_path)

            # Stage 2: Binary Search in t in [0.0, 1.0] targeting 93%-97% fill with 1 page
            best_t = 0.0
            best_sp = floor_sp
            best_html = html_content
            best_fill = fill_pct
            best_pages = page_count

            if page_count == 1 and fill_pct < 93.0:
                lo, hi = 0.0, 1.0
                for _ in range(8):
                    mid = (lo + hi) / 2.0
                    cand_sp = spacing_from_factor(mid)
                    cand_html = _render_html(resume, cand_sp)
                    cand_pages, cand_fill = _measure_and_export_pdf(page, cand_html, pdf_path)

                    if cand_pages > 1:
                        hi = mid
                    else:
                        best_t = mid
                        best_sp = cand_sp
                        best_html = cand_html
                        best_fill = cand_fill
                        best_pages = cand_pages
                        if 93.0 <= cand_fill <= 97.0:
                            break
                        if cand_fill < 93.0:
                            lo = mid
                        else:
                            hi = mid

                # Re-write the exact winning PDF state
                best_pages, best_fill = _measure_and_export_pdf(page, best_html, pdf_path)
        finally:
            browser.close()

    html_path.write_text(best_html, encoding="utf-8")
    render_docx(resume, docx_path, spacing=best_sp)

    coverage_pct, matched_kw, missing_kw = _compute_ats_coverage(resume)
    traces = [
        BulletTrace(
            output_text=b.tailored_text,
            source_bullet_id=b.source_bullet_id,
            entity_id=ent.entity_id,
            relevance_score=b.relevance_score,
        )
        for ent in (resume.work_experience + resume.projects)
        for b in ent.bullets
    ]

    report = MatchReport(
        generated_at=datetime.now(timezone.utc),
        target_role=resume.jd_analysis.target_role,
        company_name=resume.jd_analysis.company_name,
        domain=resume.jd_analysis.domain,
        pdf_path=str(pdf_path),
        docx_path=str(docx_path),
        page_count=best_pages,
        trimmed_bullets_count=trimmed_count,
        line_height=best_sp.line_height,
        para_gap_pt=best_sp.para_gap,
        section_gap_pt=best_sp.section_gap,
        entry_gap_pt=best_sp.entry_gap,
        page_fill_pct=best_fill,
        ats_keyword_coverage_pct=coverage_pct,
        matched_keywords=matched_kw,
        missing_skills_from_jd=missing_kw,
        project_selection_rationale=resume.project_selection_rationale,
        bullet_traceability=traces,
    )
    report_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return pdf_path, docx_path, report_path, report
