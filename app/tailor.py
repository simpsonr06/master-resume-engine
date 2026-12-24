"""Phase 3: Job Description analysis, hybrid scoring, and strictly grounded resume tailoring."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Optional

import numpy as np
from pydantic import BaseModel, Field

from app.config import settings
from app.db import blob_to_vector, db_session
from app.llm import LLMClient
from app.models import (
    BulletVariant,
    ContactInfo,
    JDAnalysis,
    MasterEntity,
    MasterProfile,
    ProjectSelectionItem,
    ProjectSelectionRationale,
    SkillCategory,
    TailoredBullet,
    TailoredEntity,
    TailoredResume,
)
from app.text_utils import (
    deduplicate_skills_list,
    map_to_canonical_category,
    sanitize_bullet,
    sanitize_text,
)

JD_ANALYSIS_SYSTEM_PROMPT = """You are an expert ATS and technical recruiter.
Extract structured requirements from the Job Description:
- target_role: exact job title (ignore job-board boilerplate like "company logo", "Actively Hiring", employee counts, or "About the role")
- company_name: hiring company name (e.g. from "<Company> company logo" or "Company: <Name>"), or null if not stated
- domain: concise snake_case primary domain tag anchored heavily on `target_role` (e.g., software_engineering, cybersecurity, data_analyst, ai_ml, video_annotation)
- secondary_domain: optional secondary domain tag if the role blends two areas (e.g., domain="software_engineering", secondary_domain="ai_ml")
- required_hard_skills: must-have programming languages, frameworks, tools, and technical skills
- preferred_skills: nice-to-have or bonus skills
- key_ats_terms: important domain/process/action keywords from the JD
- responsibilities_summary: 3-6 concise summary points of core responsibilities
"""

REWRITE_SYSTEM_PROMPT = """You are a strict, truthful resume editor.
1. Generate a 3-pillar uppercase pipe-separated `tagline` aligned to the target JD (e.g., "SOFTWARE ENGINEERING | FULL-STACK | AI & AUTOMATION" or "CYBERSECURITY | THREAT ANALYSIS | SECURITY ENGINEERING").
2. Generate a concise 3-4 line `professional_summary` grounded strictly in the provided profile and aligned to the target JD.
   - Do NOT repeat the full degree name or university name already shown in the Education section; open directly with impact and domain focus (e.g., "4th-year Cyber Security undergraduate with hands-on experience...").
3. Lightly rewrite each bullet to mirror the target Job Description's terminology (weaving in verified matching skills from `master_profile.json` where truthful) while preserving 100% of the original facts.
4. Order bullets within each project logically:
   (1) High-level architecture / purpose -> (2) Core technical implementation -> (3) Validation, metrics, and impact.

STRICT GUARDRAILS:
- Do NOT invent skills, tools, frameworks, job titles, companies, dates, or metrics that are not in the original bullet, profile, or entity tech_stack.
- Keep each bullet concise (1-2 lines, ~18-28 words), starting with a strong action verb.
- Return the exact `source_bullet_id` unchanged for every bullet.
"""


class _BulletRewriteItem(BaseModel):
    source_bullet_id: str
    tailored_text: str


class _BulletRewriteBatch(BaseModel):
    tagline: str = ""
    professional_summary: str = ""
    bullets: list[_BulletRewriteItem] = Field(default_factory=list)


def _clean_tech_stack(stack: list[str], max_items: int = 4) -> list[str]:
    """Strip stray separators (/, |) and keep concise comma-separated stack items."""
    cleaned: list[str] = []
    seen: set[str] = set()
    for raw in stack:
        item = re.sub(r"^[\s/|•-]+|[\s/|•-]+$", "", raw).strip()
        if item and item.lower() not in seen:
            seen.add(item.lower())
            cleaned.append(item)
    return cleaned[:max_items]


def _bullet_stage_rank(text: str) -> int:
    """Order bullets: 0 = architecture/purpose, 1 = implementation, 2 = validation/metrics."""
    low = text.lower().strip()
    if any(
        k in low
        for k in (
            "validated",
            "evaluated",
            "benchmarked",
            "tested",
            "passing tests",
            "automated tests",
            "accuracy",
            "rmse",
            "roc-auc",
            "ndcg",
            "latency",
            "published in",
        )
    ):
        return 2
    if low.startswith(("implemented", "integrated", "added", "configured")):
        return 1
    return 0


_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in", "into",
    "is", "it", "of", "on", "or", "that", "the", "to", "using", "via", "with",
}


def _bullet_lexical_sim(a: str, b: str) -> tuple[float, float]:
    """Return (content_word_jaccard, word_bigram_cosine) between two bullets."""
    wa = [w for w in re.findall(r"[a-z0-9]+", a.lower()) if w not in _STOPWORDS]
    wb = [w for w in re.findall(r"[a-z0-9]+", b.lower()) if w not in _STOPWORDS]
    sa, sb = set(wa), set(wb)
    jaccard = (len(sa & sb) / len(sa | sb)) if (sa and sb) else 0.0

    ga = wa + [f"{wa[i]}_{wa[i+1]}" for i in range(len(wa) - 1)]
    gb = wb + [f"{wb[i]}_{wb[i+1]}" for i in range(len(wb) - 1)]
    if not ga or not gb:
        return jaccard, 0.0
    vocab = list(set(ga) | set(gb))
    va = np.array([ga.count(t) for t in vocab], dtype=np.float32)
    vb = np.array([gb.count(t) for t in vocab], dtype=np.float32)
    cosine = _cosine_sim(va, vb)
    return jaccard, cosine


def _build_offline_tagline(jd: JDAnalysis) -> str:
    """Derive 3 uppercase pipe-separated pillars anchored on jd.domain and secondary_domain."""
    if jd.domain == "data_analyst":
        return "DATA ANALYTICS | SQL & PYTHON | DATA PIPELINES"
    if jd.domain in {"ai_ml", "ai_engineering", "ml_engineering"}:
        return "AI & DATA STRATEGY | LLM WORKFLOWS | DATA ENGINEERING"
    if jd.domain == "cybersecurity":
        return "CYBERSECURITY | THREAT ANALYSIS | SECURITY ENGINEERING"
    if jd.domain == "cloud_devops":
        return "CLOUD & DEVOPS | INFRASTRUCTURE | AUTOMATION"
    if jd.domain == "video_annotation":
        return "AI DATA ANNOTATION | COMPUTER VISION | QUALITY EVALUATION"
    if jd.secondary_domain == "cybersecurity":
        return "SOFTWARE ENGINEERING | NETWORKING & SECURITY | BACKEND APIS"
    if jd.secondary_domain == "cloud_devops":
        return "SOFTWARE ENGINEERING | CLOUD & DEVOPS | AUTOMATION"
    return "SOFTWARE ENGINEERING | FULL-STACK | AI & AUTOMATION"


def _build_offline_summary(profile: MasterProfile, jd: JDAnalysis, skills: list[SkillCategory]) -> str:
    """Build a grounded 3-4 line professional summary without duplicate skills or header repetition."""
    raw_skills = [s for cat in skills for s in cat.skills]
    jd_lower = {t.lower() for t in (jd.required_hard_skills + jd.preferred_skills + jd.key_ats_terms)}
    prioritized = [s for s in raw_skills if s.lower() in jd_lower or any(t in s.lower() for t in jd_lower)]
    prioritized.extend(s for s in raw_skills if s not in prioritized)
    top_skills_str = ", ".join(deduplicate_skills_list(prioritized, max_items=7))

    if jd.domain == "cybersecurity":
        text = (
            f"4th-year Cyber Security undergraduate with hands-on experience in threat analysis, "
            f"security engineering, Python automation, and evidence-based investigation. Proficient in {top_skills_str}, "
            f"with a track record of building explainable URL threat-detection tooling, RBAC/authentication systems, "
            f"and integrity-monitored pipelines validated through automated testing."
        )
    elif jd.domain == "data_analyst":
        text = (
            f"4th-year B.Tech undergraduate with hands-on experience in data analytics, SQL querying, "
            f"Python data preparation, and interactive dashboard development. Proficient in {top_skills_str}, "
            f"with a track record of auditing structured datasets, building reproducible analytical pipelines, "
            f"and translating metrics into clear, decision-ready reporting."
        )
    elif jd.domain in {"ai_ml", "ai_engineering", "ml_engineering"}:
        text = (
            f"4th-year B.Tech undergraduate with hands-on experience designing AI workflows, LLM/RAG pipelines, "
            f"and structured data-engineering systems. Proficient in {top_skills_str}, "
            f"with a track record of building evidence-grounded AI applications, automated evaluation suites, "
            f"and clean data pipelines validated through rigorous testing."
        )
    else:
        text = (
            f"4th-year B.Tech undergraduate with hands-on experience building full-stack applications, "
            f"REST APIs, process automation, and AI/Machine Learning workflows. Proficient in {top_skills_str}, "
            f"with a track record of developing interactive dashboards, data preparation pipelines, "
            f"and validating systems through automated unit and integration testing."
        )
    return sanitize_text(text)


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9+#.]+", text.lower()))


def _keyword_overlap_score(text: str, jd_terms: list[str]) -> tuple[float, list[str]]:
    if not jd_terms:
        return 0.0, []
    lowered = text.lower()
    tokens = _tokenize(text)
    matched: list[str] = []
    for term in jd_terms:
        t_low = term.lower().strip()
        if not t_low:
            continue
        if (" " in t_low and t_low in lowered) or (t_low in tokens) or (
            re.search(rf"(?<![a-z0-9]){re.escape(t_low)}(?![a-z0-9])", lowered) is not None
        ):
            matched.append(term)
    score = len(matched) / max(len(jd_terms), 1)
    return min(score, 1.0), matched


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def load_master_profile(profile_path: Optional[Path] = None) -> MasterProfile:
    """Load master_profile.json as the ground-truth source of truth."""
    path = Path(profile_path or settings.master_profile_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Master profile not found at {path}. Run `ingest` and `consolidate` first."
        )
    return MasterProfile.model_validate_json(path.read_text(encoding="utf-8"))


_BOILERPLATE_LINE_RE = re.compile(
    r"^(?:"
    r"actively\s+hiring|"
    r"\d+[\d,\-–+]*\s+employees?|"
    r"(?:growth|early|seed|late)\s+stage|"
    r"series\s+[a-z]\+?|"
    r"top\s+investors?|"
    r"recently\s+funded|"
    r"b2b|b2c|b2b2c|saas|"
    r"about\s+the\s+(?:role|job|company)|"
    r"job\s+description(?:\s+summary)?|"
    r"key\s+responsibilities|responsibilities|qualifications|requirements|"
    r"desired\s+(?:skills|characteristics)|additional\s+information|"
    r"apply(?:\s+now)?|save|share|posted\s+.*|locations?|time\s+type|full\s*time|part\s*time"
    r")$",
    re.IGNORECASE,
)
_ROLE_KEYWORD_RE = re.compile(
    r"\b(?:intern|internship|engineer|developer|analyst|scientist|trainee|associate|sde|architect|consultant|manager)\b",
    re.IGNORECASE,
)


_KNOWN_COMPANY_SLUGS: dict[str, str] = {
    "cisco": "Cisco",
    "gevernova": "GE Vernova",
    "ge-vernova": "GE Vernova",
    "vernova": "GE Vernova",
    "paloaltonetworks": "Palo Alto Networks",
    "apnamart": "Apna Mart",
    "apna-mart": "Apna Mart",
}
_FREQ_STOPWORDS = {
    "Software", "Engineer", "Engineering", "Intern", "Internship", "India", "Team",
    "Apply", "Full", "Time", "Part", "Bachelor", "Master", "Experience", "Equal",
    "Opportunity", "Employer", "Key", "Responsibilities", "Qualifications", "Desired",
    "Skills", "Additional", "Information", "Job", "Description", "Summary", "Location",
    "Locations", "Bengaluru", "Bangalore", "Chennai", "Hyderabad", "Pune", "Mumbai",
    "Delhi", "Python", "Java", "JavaScript", "TypeScript", "React", "Docker", "Linux",
    "About", "Role", "Company", "Work", "Requirements", "Preferred", "Posted", "End",
    "Date", "Relocation", "Assistance", "Provided", "Yes", "No", "The", "This", "You",
    "We", "Our", "Your", "With", "For", "And", "Are", "Will", "Have", "Using",
}


def _normalize_company_slug(slug: str) -> str:
    low = slug.strip().lower()
    if low in _KNOWN_COMPANY_SLUGS:
        return _KNOWN_COMPANY_SLUGS[low]
    compact = re.sub(r"[-_]+", "", low)
    if compact in _KNOWN_COMPANY_SLUGS:
        return _KNOWN_COMPANY_SLUGS[compact]
    parts = [p for p in re.split(r"[-_]+", slug.strip()) if p]
    return " ".join(p.upper() if len(p) <= 2 else p.capitalize() for p in parts)


def _extract_company_and_role(lines: list[str], full_text: str = "") -> tuple[Optional[str], str]:
    """Extract clean (company_name, target_role) using URLs, prose anchors, headers, and frequency."""
    company_name: Optional[str] = None
    target_role: Optional[str] = None
    cleaned_lines: list[str] = []
    text_blob = full_text or "\n".join(lines)

    # 1. Scan lines for explicit labels, company logo, and role lines
    for raw in lines:
        ln = raw.strip()
        if not ln:
            continue
        logo_m = re.match(r"^(.+?)\s+company\s+logo$", ln, flags=re.IGNORECASE)
        if logo_m:
            if not company_name:
                company_name = logo_m.group(1).strip()
            continue
        comp_m = re.match(r"^(?:company|organization)\s*:\s*(.+)$", ln, flags=re.IGNORECASE)
        if comp_m:
            company_name = comp_m.group(1).strip()
            continue
        role_m = re.match(r"^(?:role|position|job\s*title|title)\s*:\s*(.+)$", ln, flags=re.IGNORECASE)
        if role_m and not target_role:
            target_role = role_m.group(1).strip()[:80]
            continue
        if _BOILERPLATE_LINE_RE.match(ln):
            continue
        if re.match(r"^\[.*\]\(https?://", ln):
            continue
        cleaned_lines.append(ln)

    # 2. Signal 1 (Highest Confidence): Career Portal / Workday / ATS URLs
    if not company_name:
        url_patterns = (
            r"https?://(?:careers|jobs)\.([a-z0-9-]+)\.(?:com|io|org|net|ai|co)\b",
            r"https?://([a-z0-9-]+)\.wd\d+\.myworkday(?:jobs)?\.com\b",
            r"https?://(?:boards\.greenhouse\.io|jobs\.lever\.co|jobs\.ashbyhq\.com)/([a-z0-9-]+)\b",
            r"https?://(?:www\.)?([a-z0-9-]+)\.(?:com|io|ai)/careers\b",
        )
        for pat in url_patterns:
            m = re.search(pat, text_blob, flags=re.IGNORECASE)
            if m:
                slug = m.group(1)
                if slug.lower() not in {"myworkdayjobs", "workday", "greenhouse", "lever", "ashbyhq"}:
                    company_name = _normalize_company_slug(slug)
                    break

    # 3. Signal 2: Prose anchors across the full JD
    if not company_name:
        prose_patterns = (
            r"\b([A-Z][A-Za-z0-9&\-]{1,25})\s+(?:is an Equal Opportunity|bears no responsibility|is a global leader|is hiring)\b",
            r"\bAt\s+([A-Z][A-Za-z0-9&\-]{2,25}),",
            r"\bJoin\s+([A-Z][A-Za-z0-9&\-]{2,25})(?:\s+to\b|\s+as\b|,|!)",
            r"\bAbout\s+([A-Z][A-Za-z0-9&\-\s]{1,35}?)(?=\n|\r|\.|,|—|-|:)",
        )
        for pat in prose_patterns:
            m = re.search(pat, text_blob)
            if m:
                cand = m.group(1).strip()
                if cand.lower() not in {"the role", "the job", "the team", "us", "the company"}:
                    company_name = cand
                    break

    # 4. Pick target_role from explicit role-keyword lines
    if not target_role:
        for ln in cleaned_lines[:20]:
            if len(ln) <= 85 and _ROLE_KEYWORD_RE.search(ln):
                if company_name and ln.lower() == company_name.lower():
                    continue
                target_role = ln
                break

    if not target_role:
        for ln in cleaned_lines:
            if not company_name or ln.lower() != company_name.lower():
                target_role = ln[:80]
                break

    # 5. Signal 3: Frequency fallback (>= 3 occurrences of a capitalized brand-like token)
    if not company_name:
        tokens = re.findall(r"\b([A-Z][A-Za-z0-9&\-]{2,24})\b", text_blob)
        counts: dict[str, int] = {}
        for tok in tokens:
            if tok in _FREQ_STOPWORDS:
                continue
            counts[tok] = counts.get(tok, 0) + 1
        frequent = [(cnt, tok) for tok, cnt in counts.items() if cnt >= 3]
        if frequent:
            frequent.sort(reverse=True)
            company_name = frequent[0][1]

    if not company_name and cleaned_lines:
        first = cleaned_lines[0]
        if target_role and first.lower() != target_role.lower() and len(first) <= 45 and not _ROLE_KEYWORD_RE.search(first):
            company_name = first

    return company_name, (target_role or "Tailored Resume")


def _infer_offline_domains(target_role: str, jd_text: str) -> tuple[str, Optional[str]]:
    """Hybrid title + body domain scoring."""
    role_low = target_role.lower()
    low = jd_text.lower()

    # Unambiguous title anchors
    if any(k in role_low for k in ("security", "soc", "mdr", "secops", "threat", "cyber", "iam", "grc")):
        return "cybersecurity", None
    if any(k in role_low for k in ("data analytics", "data analyst", "business analyst", "bi ", "bi-", "analytics", "data intern")):
        return "data_analyst", None
    if any(k in role_low for k in ("ai", "llm", "genai", "ml", "machine learning", "strategy")):
        sec = "data_analyst" if any(k in role_low or k in low for k in ("data", "analytics", "pipeline")) else None
        return "ai_ml", sec
    if any(k in role_low for k in ("cloud", "devops", "sre", "platform")):
        return "cloud_devops", None
    if any(k in role_low for k in ("annotat", "video", "image")):
        return "video_annotation", None

    # Broad titles (e.g. Software Engineer / Software Intern): score body clusters
    sec_hits = sum(
        1 for k in ("cybersecurity", "network security", "cryptograph", "tcp/ip", "firewall", "vulnerability", "intrusion", "zero trust", "threat", "networking")
        if k in low
    )
    ai_hits = sum(
        1 for k in ("machine learning", "llm", "rag", "generative ai", "multi-modal", "agentic", "ai/ml")
        if k in low
    )
    data_hits = sum(
        1 for k in ("data analytics", "powerbi", "tableau", "alteryx", "data preparation", "sql queries", "kpi")
        if k in low
    )
    cloud_hits = sum(
        1 for k in ("kubernetes", "terraform", "ci/cd", "docker", "aws", "azure", "gcp", "devops")
        if k in low
    )

    if any(k in role_low for k in ("software", "swe", "full-stack", "full stack", "backend", "frontend", "sde", "developer")):
        best_sec = max(
            [
                (sec_hits, "cybersecurity"),
                (ai_hits, "ai_ml"),
                (cloud_hits, "cloud_devops"),
                (data_hits, "data_analyst"),
            ],
            key=lambda x: x[0],
        )
        return "software_engineering", (best_sec[1] if best_sec[0] >= 2 else None)

    if sec_hits >= 2:
        return "cybersecurity", None
    if data_hits >= 2:
        return "data_analyst", None
    if ai_hits >= 2:
        return "ai_ml", None
    if cloud_hits >= 2:
        return "cloud_devops", None
    return "software_engineering", None


def analyze_jd(
    jd_text: str,
    *,
    provider: Optional[str] = None,
    use_llm: bool = True,
) -> JDAnalysis:
    """Extract structured role, company, domain, skills, and ATS terms from a raw JD."""
    if use_llm:
        llm = LLMClient(provider=provider)
        return llm.generate_structured(
            prompt=f"Job Description:\n---\n{jd_text}\n---",
            schema=JDAnalysis,
            system_prompt=JD_ANALYSIS_SYSTEM_PROMPT,
        )

    # Deterministic fallback when running offline without an API key
    lines = [ln.strip() for ln in jd_text.splitlines() if ln.strip()]
    company_name, target_role = _extract_company_and_role(lines, jd_text)
    domain, secondary_domain = _infer_offline_domains(target_role, jd_text)

    known_terms = [
        "Python", "Java", "JavaScript", "TypeScript", "React", "React.js", "Next.js", "Spring Boot",
        "FastAPI", "SQL", "PostgreSQL", "SQLite", "AI", "ML", "Machine Learning", "LLM", "Multi-modal",
        "PowerBI", "Tableau", "Alteryx", "Dataiku", "Full-Stack", "Automation",
        "Dashboards", "Data Preparation", "Data Cleaning", "Testing", "Integration",
        "Performance", "Compliance", "Git", "Docker", "REST API",
        "Threat Analysis", "Incident Response", "Security", "Cybersecurity", "Network Security",
        "RDAP", "Wireshark", "Nmap", "Burp Suite", "Kali Linux", "Detection", "Risk Scoring",
        "Authentication", "RBAC", "JWT", "Ed25519", "SHA-256", "Forensics", "Root-Cause",
        "Cryptography", "Cryptographic", "Open-Source", "Infrastructure",
        "Communication", "Training", "Documentation", "Coordination", "Stakeholder",
    ]
    _, found = _keyword_overlap_score(jd_text, known_terms)
    return JDAnalysis(
        target_role=target_role,
        company_name=company_name,
        domain=domain,
        secondary_domain=secondary_domain,
        required_hard_skills=found[:10],
        preferred_skills=found[10:],
        key_ats_terms=found,
        responsibilities_summary=lines[1:5],
    )


def _load_bullet_embeddings() -> dict[str, np.ndarray]:
    if not Path(settings.sqlite_db_path).exists():
        return {}
    with db_session() as conn:
        rows = conn.execute(
            "SELECT bullet_id, embedding FROM bullet_variants WHERE embedding IS NOT NULL"
        ).fetchall()
    return {r["bullet_id"]: blob_to_vector(r["embedding"]) for r in rows}


def _prioritize_tech_stack(stack: list[str], jd_terms: list[str], max_items: int = 4) -> list[str]:
    """Reorder verified tech_stack JD-first and deduplicate canonical tool names."""
    clean = deduplicate_skills_list(_clean_tech_stack(stack, max_items=12))
    jd_lower = {t.lower() for t in jd_terms}
    matched = [s for s in clean if s.lower() in jd_lower or any(t in s.lower() for t in jd_lower)]
    rest = [s for s in clean if s not in matched]
    return deduplicate_skills_list(matched + rest, max_items=max_items)


def _adapt_project_name(name: str, jd: JDAnalysis) -> str:
    """Adapt project short descriptor to reflect the target JD's lens using verified facts only."""
    base = name.split("—")[0].strip() if "—" in name else name.strip()
    b_low = base.lower()
    if jd.domain == "cybersecurity":
        if "phishshield" in b_low:
            return "PhishShield — Explainable URL Threat & Risk Analyzer"
        if "aeroguard" in b_low:
            return "AeroGuard — Predictive Maintenance & Integrity Monitoring"
        if "nexus" in b_low:
            return "NEXUS — Authentication & RBAC Security Platform"
        if "yellowforce" in b_low:
            return "YellowForce — Full-Stack Security Posture Dashboard"
    elif jd.domain == "data_scientist":
        if "aeroguard" in b_low:
            return "AeroGuard — Predictive Maintenance & Drift Analytics"
        if "ivf" in b_low:
            return "IVF Insight — Clinical Data Cleaning & Predictive Modelling"
    else:
        if "phishshield" in b_low:
            return "PhishShield — Full-Stack URL Risk Analysis Service"
        if "nexus" in b_low:
            return "NEXUS — Full-Stack RBAC & Distributed API Platform"
        if "yellowforce" in b_low:
            return "YellowForce — Full-Stack Security & Telemetry Dashboard"
    return name


_TECHNICAL_DOMAINS = {
    "software_engineering",
    "cybersecurity",
    "ai_ml",
    "ai_engineering",
    "ml_engineering",
    "data_analyst",
    "data_scientist",
    "cloud_engineering",
    "devops",
    "full_stack_ai",
    "systems_engineering",
}
_CREATIVE_ENTITY_KEYWORDS = (
    "kolli",
    "reel",
    "comedy",
    "visual content",
    "photography",
    "social media",
    "skyf",
    "mayura",
    "om thiru",
)
_SECURITY_INFRA_KEYWORDS = (
    "phishshield",
    "nexus",
    "aeroguard",
    "yellowforce",
    "threatatlas",
)


def _is_creative_media_entity(ent: MasterEntity) -> bool:
    """Return True if an entity is creative/media/non-technical."""
    combined = f"{ent.organization_or_name} {ent.title_or_role}".lower()
    return any(k in combined for k in _CREATIVE_ENTITY_KEYWORDS)


def _jd_allows_creative_media(jd: JDAnalysis) -> bool:
    """Allow creative_media entities only when JD explicitly targets creative/media/video."""
    role_and_domain = f"{jd.target_role} {jd.domain}".lower()
    if any(k in role_and_domain for k in ("video_annotation", "content", "media", "marketing", "creative")):
        return True
    return jd.domain not in _TECHNICAL_DOMAINS


def _score_and_select_entities(
    entities: list[MasterEntity],
    jd: JDAnalysis,
    jd_vec: Optional[np.ndarray],
    bullet_vecs: dict[str, np.ndarray],
    *,
    max_entities: int,
    max_bullets_per_entity: int,
    jd_raw_text: str = "",
    excluded_ids: Optional[set[str]] = None,
    pinned_ids: Optional[set[str]] = None,
) -> tuple[list[TailoredEntity], dict[str, list[str]], list[TailoredEntity]]:
    all_jd_terms = list(
        dict.fromkeys(jd.required_hard_skills + jd.preferred_skills + jd.key_ats_terms)
    )
    req_terms = list(dict.fromkeys(jd.required_hard_skills + jd.preferred_skills))
    scored_entities: list[TailoredEntity] = []
    matched_by_entity: dict[str, list[str]] = {}
    allow_creative = _jd_allows_creative_media(jd)
    excl = excluded_ids or set()
    pinned = pinned_ids or set()
    jd_low = jd_raw_text.lower()
    has_sec_infra_signal = any(
        k in jd_low for k in ("cryptograph", "security", "open-source", "open source", "infrastructure")
    )

    for ent in entities:
        # Skip template placeholder entities (e.g. "[Company]", "[Degree and subject]")
        if "[" in ent.organization_or_name or "[" in ent.title_or_role:
            continue
        if ent.entity_id in excl:
            continue
        if ent.entity_id not in pinned and not allow_creative and _is_creative_media_entity(ent):
            continue
        # Group variants by canonical_bullet_id so we pick the strongest variant per underlying fact
        groups: dict[str, list[BulletVariant]] = {}
        for bv in ent.bullets:
            canon_key = bv.canonical_bullet_id or bv.bullet_id
            groups.setdefault(canon_key, []).append(bv)

        chosen_bullets: list[TailoredBullet] = []
        ent_matched_terms: set[str] = set()
        for variants in groups.values():
            best_bv: Optional[BulletVariant] = None
            best_score = -1.0
            best_matched: list[str] = []

            for bv in variants:
                kw_score, matched = _keyword_overlap_score(
                    f"{bv.text} {' '.join(bv.skills_mentioned)} {' '.join(ent.tech_stack)}",
                    all_jd_terms,
                )
                req_score, req_matched = _keyword_overlap_score(
                    f"{bv.text} {' '.join(bv.skills_mentioned)} {' '.join(ent.tech_stack)}",
                    req_terms,
                )
                emb_score = 0.0
                if jd_vec is not None and bv.bullet_id in bullet_vecs:
                    emb_score = max(0.0, _cosine_sim(jd_vec, bullet_vecs[bv.bullet_id]))

                domain_bonus = 0.0
                if bv.domain_tag == jd.domain:
                    domain_bonus = 0.06
                elif jd.secondary_domain and bv.domain_tag == jd.secondary_domain:
                    domain_bonus = 0.03

                # Responsibility token overlap (ensures Experience bullets receive real non-zero scores)
                resp_tokens = _tokenize(" ".join(jd.responsibilities_summary) + " " + jd.target_role)
                bv_tokens = _tokenize(f"{bv.text} {' '.join(bv.skills_mentioned)}")
                resp_overlap = (
                    len(resp_tokens & bv_tokens) / max(len(resp_tokens), 1)
                    if resp_tokens
                    else 0.0
                )

                if jd_vec is not None and bv.bullet_id in bullet_vecs:
                    hybrid = (
                        0.45 * emb_score
                        + 0.35 * req_score
                        + 0.14 * kw_score
                        + 0.15 * resp_overlap
                        + domain_bonus
                    )
                else:
                    hybrid = (
                        0.58 * req_score
                        + 0.28 * kw_score
                        + 0.20 * resp_overlap
                        + domain_bonus
                    )

                hybrid = min(max(hybrid, 0.0), 1.0)
                if hybrid > best_score:
                    best_score = hybrid
                    best_bv = bv
                    best_matched = list(dict.fromkeys(req_matched + matched))

            if best_bv is not None:
                ent_matched_terms.update(best_matched)
                chosen_bullets.append(
                    TailoredBullet(
                        source_bullet_id=best_bv.bullet_id,
                        original_text=best_bv.text,
                        tailored_text=sanitize_bullet(best_bv.text),
                        relevance_score=round(best_score, 4),
                        matched_skills=best_matched,
                    )
                )

        chosen_bullets.sort(key=lambda b: b.relevance_score, reverse=True)
        # Pairwise lexical/TF-IDF similarity guard: never select near-duplicate bullets in the same entry
        top_bullets: list[TailoredBullet] = []
        for cand in chosen_bullets:
            is_dup = False
            for existing in top_bullets:
                jac, cos = _bullet_lexical_sim(cand.tailored_text, existing.tailored_text)
                if jac >= 0.45 or cos >= 0.50:
                    is_dup = True
                    break
            if not is_dup:
                top_bullets.append(cand)
            if len(top_bullets) >= max_bullets_per_entity:
                break
        top_bullets.sort(key=lambda b: (_bullet_stage_rank(b.tailored_text), -b.relevance_score))

        clean_stack = _prioritize_tech_stack(ent.tech_stack, all_jd_terms)
        ent_kw_score, ent_kw_matched = _keyword_overlap_score(
            f"{ent.organization_or_name} {ent.title_or_role} {' '.join(clean_stack)}",
            all_jd_terms,
        )
        ent_matched_terms.update(ent_kw_matched)
        matched_by_entity[ent.entity_id] = sorted(ent_matched_terms)

        avg_bullet_score = (
            sum(b.relevance_score for b in top_bullets) / len(top_bullets)
            if top_bullets
            else 0.0
        )
        ent_req_score, _ = _keyword_overlap_score(
            f"{ent.organization_or_name} {ent.title_or_role} {' '.join(clean_stack)} "
            + " ".join(b.original_text for b in top_bullets),
            req_terms,
        )
        domain_ent_bonus = 0.04 if any(bv.domain_tag == jd.domain for bv in ent.bullets) else 0.0
        sec_infra_bonus = (
            0.12
            if (
                has_sec_infra_signal
                and ent.entity_type == "project"
                and any(k in ent.organization_or_name.lower() for k in _SECURITY_INFRA_KEYWORDS)
            )
            else 0.0
        )
        ent_score = min(
            1.0,
            0.55 * avg_bullet_score + 0.35 * ent_req_score + 0.10 * ent_kw_score + domain_ent_bonus + sec_infra_bonus,
        )

        display_name = (
            _adapt_project_name(ent.organization_or_name, jd)
            if ent.entity_type == "project"
            else ent.organization_or_name
        )

        scored_entities.append(
            TailoredEntity(
                entity_id=ent.entity_id,
                entity_type=ent.entity_type,
                organization_or_name=display_name,
                title_or_role=ent.title_or_role,
                location=ent.location,
                start_date=ent.start_date,
                end_date=ent.end_date,
                tech_stack=clean_stack,
                url=ent.url,
                gpa=ent.gpa,
                relevance_score=round(ent_score, 4),
                bullets=top_bullets,
            )
        )

    scored_entities.sort(key=lambda e: e.relevance_score, reverse=True)

    # Deduplicate by underlying organization / project base name so the same company or project
    # never appears twice on a single tailored resume.
    deduped: list[TailoredEntity] = []
    seen_keys: set[str] = set()
    for ent in scored_entities:
        if ent.entity_type == "project":
            base = ent.organization_or_name.split("—")[0].strip().lower()
            if "phishshield" in base or "url risk" in base or "phishing" in base:
                key = "proj:phishshield"
            elif "aeroguard" in base or "aerosentinel" in base or "aircraft predictive" in base:
                key = "proj:aeroguard"
            elif "fact-check" in base or "fact check" in base:
                key = "proj:factcheck"
            else:
                key = f"proj:{re.sub(r'[^a-z0-9]+', '', base)}"
        elif ent.entity_type == "work_experience":
            org_low = ent.organization_or_name.lower()
            if "rashtriya raksha" in org_low:
                key = "work:rru"
            elif "dhanalakshmi srinivasan" in org_low:
                key = "work:dsu"
            elif "nim technologies" in org_low:
                key = "work:nim"
            else:
                key = f"work:{re.sub(r'[^a-z0-9]+', '', org_low)}"
        else:
            key = f"edu:{re.sub(r'[^a-z0-9]+', '', ent.organization_or_name.lower())}"

        if key in seen_keys:
            continue
        seen_keys.add(key)
        deduped.append(ent)

    if pinned:
        pinned_ents = [e for e in deduped if e.entity_id in pinned]
        other_ents = [e for e in deduped if e.entity_id not in pinned]
        final_selected = (pinned_ents + other_ents)[:max_entities]
    else:
        final_selected = deduped[:max_entities]

    return final_selected, matched_by_entity, deduped


def _select_skill_categories(
    skills_dict: dict[str, list[str]],
    jd: JDAnalysis,
) -> list[SkillCategory]:
    all_jd_terms = list(
        dict.fromkeys(jd.required_hard_skills + jd.preferred_skills + jd.key_ats_terms)
    )
    jd_lower = {t.lower() for t in all_jd_terms}

    # Merge noisy raw categories into 6 clean canonical categories
    grouped: dict[str, list[str]] = {}
    for raw_cat, sk_list in skills_dict.items():
        if not sk_list:
            continue
        canon_cat = map_to_canonical_category(raw_cat)
        grouped.setdefault(canon_cat, []).extend(sk_list)

    # Domain-priority ordering for categories
    domain_cat_order: dict[str, list[str]] = {
        "data_analyst": [
            "Programming & Querying",
            "Data & ML",
            "Databases & Tools",
            "AI & LLM Workflows",
            "Backend & APIs",
            "Security & Networking",
        ],
        "ai_ml": [
            "AI & LLM Workflows",
            "Programming & Querying",
            "Data & ML",
            "Backend & APIs",
            "Databases & Tools",
            "Security & Networking",
        ],
        "software_engineering": [
            "Programming & Querying",
            "Backend & APIs",
            "AI & LLM Workflows",
            "Databases & Tools",
            "Data & ML",
            "Security & Networking",
        ],
        "cybersecurity": [
            "Security & Networking",
            "Programming & Querying",
            "Backend & APIs",
            "Databases & Tools",
            "Data & ML",
            "AI & LLM Workflows",
        ],
    }
    preferred_order = domain_cat_order.get(
        jd.domain,
        [
            "Programming & Querying",
            "Backend & APIs",
            "Data & ML",
            "AI & LLM Workflows",
            "Databases & Tools",
            "Security & Networking",
        ],
    )

    seen_global: set[str] = set()
    result: list[SkillCategory] = []
    for cat_name in preferred_order:
        if jd.domain != "cybersecurity" and cat_name == "Security & Networking":
            continue
        raw_vals = grouped.get(cat_name, [])
        if not raw_vals:
            continue
        matched = [s for s in raw_vals if s.lower() in jd_lower or any(t in s.lower() for t in jd_lower)]
        unmatched = [s for s in raw_vals if s not in matched]
        deduped = deduplicate_skills_list(matched + unmatched, seen_global=seen_global, max_items=10)
        if deduped:
            result.append(SkillCategory(category=cat_name, skills=deduped))
        if len(result) >= 5:
            break

    return result


_MONTH_MAP = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}


def _date_sort_key(ent: TailoredEntity) -> tuple[int, int, int]:
    """Return (is_present, year, month) for reverse-chronological sorting."""
    end_str = (ent.end_date or "").strip()
    start_str = (ent.start_date or "").strip()
    combined = f"{start_str} {end_str}".lower()
    if "present" in combined or "current" in combined or (start_str and not end_str):
        return (1, 9999, 12)

    target = end_str or start_str
    year_match = re.search(r"(20\d{2}|19\d{2})", target)
    year = int(year_match.group(1)) if year_match else 0
    month = 12
    for tok in re.findall(r"[a-z]+", target.lower()):
        if tok in _MONTH_MAP:
            month = _MONTH_MAP[tok]
            break
    return (0, year, month)


def tailor_resume(
    jd_text: str,
    *,
    profile_path: Optional[Path] = None,
    provider: Optional[str] = None,
    use_llm: bool = True,
    max_work: int = 3,
    max_projects: int = 3,
    max_bullets_per_entity: int = 3,
    excluded_projects: Optional[list[str]] = None,
    pinned_projects: Optional[list[str]] = None,
    domain_override: Optional[str] = None,
) -> TailoredResume:
    """Analyze a JD and build a strictly traceable TailoredResume from master_profile.json."""
    profile = load_master_profile(profile_path)
    jd = analyze_jd(jd_text, provider=provider, use_llm=use_llm)
    if domain_override and domain_override.strip() and domain_override.strip().lower() != "auto":
        jd.domain = domain_override.strip()
        jd.secondary_domain = None

    jd_vec: Optional[np.ndarray] = None
    bullet_vecs = _load_bullet_embeddings()

    if use_llm and bullet_vecs:
        llm = LLMClient(provider=provider)
        jd_summary_text = (
            f"{jd.target_role} | Domain: {jd.domain} | "
            f"Skills: {', '.join(jd.required_hard_skills + jd.preferred_skills)} | "
            f"ATS: {', '.join(jd.key_ats_terms)}"
        )
        jd_vec = np.asarray(llm.embed_texts([jd_summary_text])[0], dtype=np.float32)

    selected_work, _, _ = _score_and_select_entities(
        profile.work_experience,
        jd,
        jd_vec,
        bullet_vecs,
        max_entities=max_work,
        max_bullets_per_entity=min(max_bullets_per_entity, 2),
        jd_raw_text=jd_text,
    )
    selected_work.sort(key=_date_sort_key, reverse=True)
    selected_projects, proj_matched, all_projects_ranked = _score_and_select_entities(
        profile.projects,
        jd,
        jd_vec,
        bullet_vecs,
        max_entities=max_projects,
        max_bullets_per_entity=max_bullets_per_entity,
        jd_raw_text=jd_text,
        excluded_ids=set(excluded_projects or []),
        pinned_ids=set(pinned_projects or []),
    )
    selected_ids = {p.entity_id for p in selected_projects}
    rationale = ProjectSelectionRationale(
        selected=[
            ProjectSelectionItem(
                entity_id=p.entity_id,
                name=p.organization_or_name,
                score=p.relevance_score,
                matched_requirements=proj_matched.get(p.entity_id, []),
                rationale=(
                    f"Top-{len(selected_projects)} match for {jd.domain} "
                    f"(score={p.relevance_score:.3f}, matched={len(proj_matched.get(p.entity_id, []))} JD terms)"
                ),
            )
            for p in selected_projects
        ],
        skipped=[
            ProjectSelectionItem(
                entity_id=p.entity_id,
                name=p.organization_or_name,
                score=p.relevance_score,
                matched_requirements=proj_matched.get(p.entity_id, []),
                rationale=f"Ranked below top {max_projects} for {jd.domain} (score={p.relevance_score:.3f})",
            )
            for p in all_projects_ranked
            if p.entity_id not in selected_ids
        ],
    )
    education_entities = [
        TailoredEntity(
            entity_id=ed.entity_id,
            entity_type="education",
            organization_or_name=ed.organization_or_name,
            title_or_role=ed.title_or_role,
            location=ed.location,
            start_date=ed.start_date,
            end_date=ed.end_date,
            tech_stack=ed.coursework[:6],
            gpa=ed.gpa,
            relevance_score=1.0,
            bullets=[],
        )
        for ed in profile.education
        if "[" not in ed.organization_or_name and "[" not in ed.title_or_role
    ][:1]

    selected_skills = _select_skill_categories(profile.skills, jd)
    tagline = _build_offline_tagline(jd)
    prof_summary = _build_offline_summary(profile, jd, selected_skills)

    # Optional LLM light-rewrite pass with strict source_bullet_id verification
    if use_llm:
        llm = LLMClient(provider=provider)
        all_selected = selected_work + selected_projects
        bullet_payload = [
            {
                "source_bullet_id": b.source_bullet_id,
                "entity": f"{ent.organization_or_name} ({ent.title_or_role})",
                "tech_stack": ent.tech_stack,
                "original_text": b.original_text,
            }
            for ent in all_selected
            for b in ent.bullets
        ]
        if bullet_payload:
            prompt = (
                f"Target Role: {jd.target_role}\n"
                f"Required Skills: {', '.join(jd.required_hard_skills)}\n"
                f"ATS Terms: {', '.join(jd.key_ats_terms)}\n"
                f"Education: {profile.education[0].title_or_role if profile.education else ''} at "
                f"{profile.education[0].organization_or_name if profile.education else ''}\n\n"
                f"Bullets to lightly tailor:\n{json.dumps(bullet_payload, indent=2)}"
            )
            rewritten = llm.generate_structured(
                prompt=prompt,
                schema=_BulletRewriteBatch,
                system_prompt=REWRITE_SYSTEM_PROMPT,
            )
            if rewritten.tagline.strip():
                tagline = rewritten.tagline.strip().upper()
            if rewritten.professional_summary.strip():
                prof_summary = rewritten.professional_summary.strip()
            rewrite_map = {item.source_bullet_id: item.tailored_text.strip() for item in rewritten.bullets}
            for ent in all_selected:
                for b in ent.bullets:
                    if b.source_bullet_id in rewrite_map and rewrite_map[b.source_bullet_id]:
                        b.tailored_text = rewrite_map[b.source_bullet_id]
                ent.bullets.sort(key=lambda b: (_bullet_stage_rank(b.tailored_text), -b.relevance_score))

    subtitle = None
    if profile.education:
        subtitle = f"B.Tech Cyber Security (4th Year) — {profile.education[0].organization_or_name}"

    return TailoredResume(
        jd_analysis=jd,
        contact=profile.contact,
        tagline=tagline,
        subtitle=subtitle,
        professional_summary=prof_summary,
        summary=prof_summary,
        education=education_entities,
        work_experience=selected_work,
        projects=selected_projects,
        skills=selected_skills,
        research_publications=profile.research_publications[:1],
        certifications=profile.certifications[:4],
        project_selection_rationale=rationale,
    )

