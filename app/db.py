"""SQLite database schema, connection management, and vector helpers."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Optional

import numpy as np

from app.config import settings

SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

-- Phase 1: Raw ingested files & structured LLM extraction cache
CREATE TABLE IF NOT EXISTS ingested_files (
    file_hash       TEXT PRIMARY KEY,
    file_path       TEXT NOT NULL,
    file_name       TEXT NOT NULL,
    file_type       TEXT NOT NULL,
    domain_tag      TEXT,
    raw_text        TEXT NOT NULL,
    extracted_json  TEXT NOT NULL,
    ingested_at     TEXT NOT NULL
);

-- Phase 2: Canonical contact info (single row, id=1)
CREATE TABLE IF NOT EXISTS contact_info (
    id          INTEGER PRIMARY KEY CHECK (id = 1),
    data_json   TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);

-- Phase 2: Canonical career entities (work_experience, project, education)
CREATE TABLE IF NOT EXISTS entities (
    entity_id            TEXT PRIMARY KEY,
    entity_type          TEXT NOT NULL CHECK (entity_type IN ('work_experience', 'project', 'education')),
    organization_or_name TEXT NOT NULL,
    title_or_role        TEXT NOT NULL,
    location             TEXT,
    start_date           TEXT,
    end_date             TEXT,
    is_current           INTEGER NOT NULL DEFAULT 0,
    tech_stack_json      TEXT NOT NULL DEFAULT '[]',
    url                  TEXT,
    extra_json           TEXT NOT NULL DEFAULT '{}',
    locked               INTEGER NOT NULL DEFAULT 0,
    created_at           TEXT NOT NULL,
    updated_at           TEXT NOT NULL
);

-- Phase 2: Bullet variants linked to parent entities, with vector embeddings
CREATE TABLE IF NOT EXISTS bullet_variants (
    bullet_id              TEXT PRIMARY KEY,
    entity_id              TEXT NOT NULL REFERENCES entities(entity_id) ON DELETE CASCADE,
    text                   TEXT NOT NULL,
    canonical_bullet_id    TEXT REFERENCES bullet_variants(bullet_id) ON DELETE SET NULL,
    is_canonical           INTEGER NOT NULL DEFAULT 1,
    domain_tag             TEXT NOT NULL,
    skills_mentioned_json  TEXT NOT NULL DEFAULT '[]',
    source_hashes_json     TEXT NOT NULL DEFAULT '[]',
    embedding              BLOB,
    embedding_dim          INTEGER,
    embedding_model        TEXT,
    locked                 INTEGER NOT NULL DEFAULT 0,
    created_at             TEXT NOT NULL
);

-- Phase 2: Categorized skills
CREATE TABLE IF NOT EXISTS skills (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    category         TEXT NOT NULL,
    skill_name       TEXT NOT NULL,
    domain_tags_json TEXT NOT NULL DEFAULT '[]',
    UNIQUE(category, skill_name)
);

-- Phase 2: Certifications
CREATE TABLE IF NOT EXISTS certifications (
    cert_id        TEXT PRIMARY KEY,
    name           TEXT NOT NULL,
    issuer         TEXT,
    date           TEXT,
    credential_id  TEXT,
    locked         INTEGER NOT NULL DEFAULT 0
);

-- Phase 2: Achievements
CREATE TABLE IF NOT EXISTS achievements (
    achievement_id  TEXT PRIMARY KEY,
    text            TEXT NOT NULL UNIQUE,
    domain_tag      TEXT,
    locked          INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_entities_type ON entities(entity_type);
CREATE INDEX IF NOT EXISTS idx_bullets_entity ON bullet_variants(entity_id);
CREATE INDEX IF NOT EXISTS idx_bullets_canonical ON bullet_variants(canonical_bullet_id);
CREATE INDEX IF NOT EXISTS idx_bullets_domain ON bullet_variants(domain_tag);
"""


def get_connection(db_path: Optional[Path] = None) -> sqlite3.Connection:
    """Open a SQLite connection with foreign keys enabled and Row factory."""
    target = Path(db_path or settings.sqlite_db_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


@contextmanager
def db_session(db_path: Optional[Path] = None) -> Iterator[sqlite3.Connection]:
    """Context manager that commits on success and rolls back on exception."""
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Optional[Path] = None) -> Path:
    """Initialize the SQLite database schema if it does not already exist."""
    target = Path(db_path or settings.sqlite_db_path)
    with db_session(target) as conn:
        conn.executescript(SCHEMA_SQL)
    return target


def vector_to_blob(vec: list[float] | np.ndarray) -> bytes:
    """Serialize a float embedding vector to compact float32 bytes."""
    arr = np.asarray(vec, dtype=np.float32)
    return arr.tobytes()


def blob_to_vector(blob: bytes) -> np.ndarray:
    """Deserialize float32 bytes back into a 1D numpy array."""
    return np.frombuffer(blob, dtype=np.float32)

