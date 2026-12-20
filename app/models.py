"""Pydantic data models for ingestion, master career graph, tailoring, and audit."""

from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, Field


EntityType = Literal["work_experience", "project", "education"]


# ---------------------------------------------------------------------------
# Phase 1: Ingestion & Extraction Models
# ---------------------------------------------------------------------------


class ContactInfo(BaseModel):
    """Canonical contact information and profile links."""

    full_name: str = Field(default="", description="Candidate full name")
    email: Optional[str] = Field(default=None, description="Primary email address")
    phone: Optional[str] = Field(default=None, description="Phone number")
    location: Optional[str] = Field(default=None, description="City, State/Country")
    linkedin: Optional[str] = Field(default=None, description="LinkedIn profile URL")
    github: Optional[str] = Field(default=None, description="GitHub profile URL")
    portfolio: Optional[str] = Field(default=None, description="Personal website or portfolio URL")
    other_links: list[str] = Field(default_factory=list, description="Additional relevant URLs")


class EducationEntry(BaseModel):
    """Extracted education entry from a single resume."""

    institution: str
    degree: str
    field_of_study: Optional[str] = None
    location: Optional[str] = None
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    gpa: Optional[str] = None
    coursework: list[str] = Field(default_factory=list)
    honors: list[str] = Field(default_factory=list)


class WorkExperienceEntry(BaseModel):
    """Extracted work experience entry from a single resume."""

    company: str
    role: str
    location: Optional[str] = None
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    is_current: bool = False
    bullets: list[str] = Field(default_factory=list)


class ProjectEntry(BaseModel):
    """Extracted project entry from a single resume."""

    name: str
    tech_stack: list[str] = Field(default_factory=list)
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    url: Optional[str] = None
    bullets: list[str] = Field(default_factory=list)


class SkillCategory(BaseModel):
    """Categorized skills list (e.g., Languages, Frameworks, Cloud/DevOps)."""

    category: str
    skills: list[str] = Field(default_factory=list)


class CertificationEntry(BaseModel):
    """Extracted certification or license."""

    name: str
    issuer: Optional[str] = None
    date: Optional[str] = None
    credential_id: Optional[str] = None


class ResearchPublication(BaseModel):
    """Research publication entry."""

    title: str
    venue: str
    date: Optional[str] = None
    bullets: list[str] = Field(default_factory=list)


class ResumeExtractionPayload(BaseModel):
    """Schema passed to the LLM for structured resume extraction."""

    domain_tag: str = Field(
        description=(
            "Primary inferred domain tag for this resume, e.g. "
            "'software_engineering', 'data_analyst', 'video_annotation', "
            "'cybersecurity', 'ml_engineering'."
        )
    )
    contact: ContactInfo
    summary: Optional[str] = None
    education: list[EducationEntry] = Field(default_factory=list)
    work_experience: list[WorkExperienceEntry] = Field(default_factory=list)
    projects: list[ProjectEntry] = Field(default_factory=list)
    skills: list[SkillCategory] = Field(default_factory=list)
    certifications: list[CertificationEntry] = Field(default_factory=list)
    achievements: list[str] = Field(default_factory=list)


class ExtractedResume(ResumeExtractionPayload):
    """Full extracted resume record including file metadata."""

    source_file: str
    file_hash: str
    ingested_at: datetime = Field(default_factory=datetime.utcnow)


# ---------------------------------------------------------------------------
# Phase 2: Deduplication & Master Career Graph Models
# ---------------------------------------------------------------------------


class BulletVariant(BaseModel):
    """A phrasing variation of an achievement/responsibility linked to an entity."""

    bullet_id: str
    entity_id: str
    text: str
    canonical_bullet_id: Optional[str] = None
    is_canonical: bool = True
    domain_tag: str
    skills_mentioned: list[str] = Field(default_factory=list)
    source_hashes: list[str] = Field(default_factory=list)
    locked: bool = False


class MasterEntity(BaseModel):
    """Canonical entity (role, project, or education) in the Master Career Graph."""

    entity_id: str
    entity_type: EntityType
    organization_or_name: str
    title_or_role: str
    location: Optional[str] = None
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    is_current: bool = False
    tech_stack: list[str] = Field(default_factory=list)
    url: Optional[str] = None
    gpa: Optional[str] = None
    coursework: list[str] = Field(default_factory=list)
    honors: list[str] = Field(default_factory=list)
    locked: bool = False
    bullets: list[BulletVariant] = Field(default_factory=list)


class MasterProfile(BaseModel):
    """Human-editable master_profile.json exported from SQLite for review/locking."""

    version: str = "1.0"
    exported_at: datetime = Field(default_factory=datetime.utcnow)
    domains: list[str] = Field(default_factory=list)
    contact: ContactInfo = Field(default_factory=ContactInfo)
    education: list[MasterEntity] = Field(default_factory=list)
    work_experience: list[MasterEntity] = Field(default_factory=list)
    projects: list[MasterEntity] = Field(default_factory=list)
    skills: dict[str, list[str]] = Field(default_factory=dict)
    certifications: list[CertificationEntry] = Field(default_factory=list)
    research_publications: list[ResearchPublication] = Field(default_factory=list)
    achievements: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Phase 3: JD Analysis & Resume Tailoring Models
# ---------------------------------------------------------------------------


class JDAnalysis(BaseModel):
    """Structured breakdown of a target Job Description."""

    target_role: str
    company_name: Optional[str] = None
    domain: str
    secondary_domain: Optional[str] = None
    required_hard_skills: list[str] = Field(default_factory=list)
    preferred_skills: list[str] = Field(default_factory=list)
    key_ats_terms: list[str] = Field(default_factory=list)
    responsibilities_summary: list[str] = Field(default_factory=list)


class TailoredBullet(BaseModel):
    """A tailored resume bullet strictly traced back to a source bullet_id."""

    source_bullet_id: str
    original_text: str
    tailored_text: str
    relevance_score: float = Field(ge=0.0, le=1.0)
    matched_skills: list[str] = Field(default_factory=list)


class TailoredEntity(BaseModel):
    """Ranked and selected entity for the tailored 1-page resume."""

    entity_id: str
    entity_type: EntityType
    organization_or_name: str
    title_or_role: str
    location: Optional[str] = None
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    tech_stack: list[str] = Field(default_factory=list)
    url: Optional[str] = None
    gpa: Optional[str] = None
    relevance_score: float = Field(ge=0.0, le=1.0)
    bullets: list[TailoredBullet] = Field(default_factory=list)


class ProjectSelectionItem(BaseModel):
    """Audit entry explaining why a project was selected or skipped."""

    entity_id: str
    name: str
    score: float
    matched_requirements: list[str] = Field(default_factory=list)
    rationale: str


class ProjectSelectionRationale(BaseModel):
    """Transparency breakdown for project selection."""

    selected: list[ProjectSelectionItem] = Field(default_factory=list)
    skipped: list[ProjectSelectionItem] = Field(default_factory=list)


class TailoredResume(BaseModel):
    """Complete tailored resume data passed into the Jinja2 HTML template."""

    jd_analysis: JDAnalysis
    contact: ContactInfo
    tagline: str = ""
    subtitle: Optional[str] = None
    professional_summary: Optional[str] = None
    summary: Optional[str] = None
    education: list[TailoredEntity] = Field(default_factory=list)
    work_experience: list[TailoredEntity] = Field(default_factory=list)
    projects: list[TailoredEntity] = Field(default_factory=list)
    skills: list[SkillCategory] = Field(default_factory=list)
    research_publications: list[ResearchPublication] = Field(default_factory=list)
    certifications: list[CertificationEntry] = Field(default_factory=list)
    project_selection_rationale: Optional[ProjectSelectionRationale] = None


# ---------------------------------------------------------------------------
# Phase 4: Rendering & Verification Audit Models
# ---------------------------------------------------------------------------


class BulletTrace(BaseModel):
    """Traceability record mapping a rendered bullet back to its canonical source."""

    output_text: str
    source_bullet_id: str
    entity_id: str
    relevance_score: float


class MatchReport(BaseModel):
    """Post-generation ATS audit and traceability report (match_report.json)."""

    generated_at: datetime = Field(default_factory=datetime.utcnow)
    target_role: str
    company_name: Optional[str] = None
    domain: str
    pdf_path: str
    docx_path: Optional[str] = None
    page_count: int
    trimmed_bullets_count: int = 0
    line_height: Optional[float] = None
    para_gap_pt: Optional[float] = None
    section_gap_pt: Optional[float] = None
    entry_gap_pt: Optional[float] = None
    page_fill_pct: Optional[float] = None
    ats_keyword_coverage_pct: float = Field(ge=0.0, le=100.0)
    matched_keywords: list[str] = Field(default_factory=list)
    missing_skills_from_jd: list[str] = Field(default_factory=list)
    project_selection_rationale: Optional[ProjectSelectionRationale] = None
    bullet_traceability: list[BulletTrace] = Field(default_factory=list)

