"""Shared text sanitization, skill canonicalization, and category mapping utilities."""

from __future__ import annotations

import re
from typing import Optional

_AL_TYPO_RE = re.compile(
    r"\bAl(?=\s+(?:pipelines?|automation|agent|agents|reliability|workflows?|models?|systems?|engineering|applications?|tools?|solutions?|strategy)|/)"
)
_PREFIX_RE = re.compile(
    r"^(?:Solution|Problem|Challenge|Result|Impact|Approach)\s*:\s*",
    flags=re.IGNORECASE,
)

# Canonical skill mappings: (exact_or_prefix_pattern, key, clean_display_name)
_SKILL_ALIASES: list[tuple[re.Pattern[str], str, str]] = [
    (re.compile(r"^python\b", re.I), "python", "Python"),
    (re.compile(r"^sql\b", re.I), "sql", "SQL"),
    (re.compile(r"^java(?:\s*\(oop\))?$", re.I), "java", "Java"),
    (re.compile(r"^javascript\b", re.I), "javascript", "JavaScript"),
    (re.compile(r"^typescript\b", re.I), "typescript", "TypeScript"),
    (re.compile(r"^postgresql\b", re.I), "postgresql", "PostgreSQL"),
    (re.compile(r"^sqlite\b", re.I), "sqlite", "SQLite"),
    (re.compile(r"^supabase\b", re.I), "supabase", "Supabase"),
    (re.compile(r"^react(?:\.js)?(?:\s+(?:fundamentals|exposure|\(exposure\)))?$", re.I), "react", "React.js"),
    (re.compile(r"^next\.js\b", re.I), "nextjs", "Next.js"),
    (re.compile(r"^fastapi\b", re.I), "fastapi", "FastAPI"),
    (re.compile(r"^(?:rest\s*api|rest\s*integration|api\s*integration|third-party\s*api\s*integration|asynchronous\s*api\s*integration)", re.I), "restapis", "REST APIs"),
    (re.compile(r"^html(?:\s*5|\s*/\s*css)?$", re.I), "htmlcss", "HTML/CSS"),
    (re.compile(r"^css\s*3?$", re.I), "css", "CSS"),
    (re.compile(r"^tailwind\s*css\b", re.I), "tailwindcss", "Tailwind CSS"),
    (re.compile(r"^(?:interactive\s+web\s+|real-time\s+)?dashboards?$", re.I), "dashboards", "Dashboards"),
    (re.compile(r"^(?:unit\s*(?:&|/|and)\s*integration\s+testing|automated\s+testing)$", re.I), "testing", "Unit & Integration Testing"),
    (re.compile(r"^machine\s+learning\b", re.I), "ml", "Machine Learning"),
    (re.compile(r"^git(?:\s*/\s*github)?$", re.I), "git", "Git/GitHub"),
    (re.compile(r"^bash\b", re.I), "bash", "Bash"),
    (re.compile(r"^linux\b", re.I), "linux", "Linux"),
]


def sanitize_text(text: str) -> str:
    """Fix OCR typos ('Al' -> 'AI', 'LLM APIS' -> 'LLM APIs') and normalize whitespace."""
    if not text:
        return ""
    cleaned = _AL_TYPO_RE.sub("AI", text)
    cleaned = re.sub(r"\bLLM APIS\b", "LLM APIs", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def sanitize_bullet(text: str) -> str:
    """Sanitize a bullet point, strip structural prefixes, and ensure a single trailing period."""
    cleaned = sanitize_text(text)
    cleaned = _PREFIX_RE.sub("", cleaned).strip()
    if not cleaned:
        return ""
    if cleaned[0].islower():
        cleaned = cleaned[0].upper() + cleaned[1:]
    cleaned = re.sub(r"[.;,\s]+$", "", cleaned)
    return f"{cleaned}."


def canonical_skill_root(skill: str) -> tuple[str, str]:
    """Return (canonical_key, clean_display_name) for a skill string."""
    s = sanitize_text(skill)
    if "[" in s or "]" in s:
        return "", ""
    s = re.sub(r"^[\s/|•-]+|[\s/|•-]+$", "", s).strip()
    if not s:
        return "", ""

    for pat, key, display in _SKILL_ALIASES:
        if pat.match(s):
            return key, display

    # Strip parenthetical qualifiers & fluff suffixes for root comparison
    base = re.sub(r"\s*\([^)]*\)", "", s).strip()
    base = re.sub(r"\s+(?:fundamentals|exposure|primary|basics)\b", "", base, flags=re.I).strip()
    key = re.sub(r"[^a-z0-9]+", "", base.lower())
    display = base if base else s
    return key, display


def deduplicate_skills_list(
    skills: list[str],
    seen_global: Optional[set[str]] = None,
    *,
    max_items: Optional[int] = None,
) -> list[str]:
    """Deduplicate skills by canonical root, optionally across global categories."""
    local_seen = seen_global if seen_global is not None else set()
    out: list[str] = []
    for raw in skills:
        key, display = canonical_skill_root(raw)
        if not key or key in local_seen:
            continue
        local_seen.add(key)
        out.append(display)
        if max_items is not None and len(out) >= max_items:
            break
    return out


def map_to_canonical_category(raw_category: str) -> str:
    """Map noisy extracted skill categories into 6 clean, mutually exclusive categories."""
    low = raw_category.lower()
    if any(k in low for k in ("security", "cyber", "threat", "soc", "forensic", "network")):
        return "Security & Networking"
    if any(k in low for k in ("ai", "llm", "genai", "agent", "rag", "nlp", "prompt")):
        return "AI & LLM Workflows"
    if any(k in low for k in ("data", "ml", "machine learning", "analytics", "stat", "visual", "dashboard")):
        return "Data & ML"
    if any(k in low for k in ("program", "language", "script", "query")):
        return "Programming & Querying"
    if any(k in low for k in ("backend", "api", "full-stack", "full stack", "frontend", "web", "mobile")):
        return "Backend & APIs"
    return "Databases & Tools"


def _slug_part(text: Optional[str]) -> str:
    if not text:
        return ""
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", text.strip())
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    return cleaned


def build_resume_slug(
    my_name: str,
    company_name: Optional[str],
    position_name: Optional[str],
    *,
    max_len: int = 80,
) -> str:
    """Build standardized <MyName>_<CompanyName>_<PositionName> filename slug."""
    raw_name_part = _slug_part(my_name) or "Resume"
    name_part = "_".join(tok.capitalize() for tok in raw_name_part.split("_") if tok)
    comp_part = _slug_part(company_name)
    pos_part = _slug_part(position_name)

    if comp_part and pos_part:
        slug = f"{name_part}_{comp_part}_{pos_part}"
    elif pos_part:
        slug = f"{name_part}_{pos_part}"
    elif comp_part:
        slug = f"{name_part}_{comp_part}_Resume"
    else:
        slug = f"{name_part}_Tailored_Resume"

    if len(slug) > max_len:
        truncated = slug[:max_len].rstrip("_")
        if "_" in truncated:
            truncated = truncated.rsplit("_", 1)[0] or truncated
        slug = truncated
    return slug

