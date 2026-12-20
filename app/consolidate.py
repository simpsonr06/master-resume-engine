"""Phase 2: Entity-first merging, within-entity bullet deduplication, and master_profile.json export."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Optional

import numpy as np
from pydantic import BaseModel, Field

from app.config import settings
from app.db import blob_to_vector, db_session, init_db, vector_to_blob
from app.llm import LLMClient, LLMError
from app.text_utils import deduplicate_skills_list, map_to_canonical_category, sanitize_bullet
from app.models import (
    BulletVariant,
    CertificationEntry,
    ContactInfo,
    EntityType,
    ExtractedResume,
    MasterEntity,
    MasterProfile,
)


class EntityMatchDecision(BaseModel):
    """LLM verification result for whether two entity mentions refer to the same entity."""

    is_same_entity: bool
    canonical_org_or_name: str = ""
    canonical_title_or_role: str = ""
    reason: str = ""


class BulletReconcileResult(BaseModel):
    """LLM reconciliation result for a cluster of near-identical bullets."""

    canonical_index: int = Field(ge=0, description="0-based index of the cleanest bullet in the list")
    skills_mentioned: list[str] = Field(default_factory=list)


@dataclass
class ConsolidateSummary:
    """Summary report returned by the consolidation pipeline."""

    total_files_processed: int = 0
    entities_before: int = 0
    entities_after: int = 0
    entities_merged: int = 0
    bullets_before: int = 0
    bullets_canonical_after: int = 0
    bullet_variants_total: int = 0
    conflicts: list[str] = field(default_factory=list)
    master_profile_path: str = ""


@dataclass
class _RawEntityMention:
    entity_type: EntityType
    organization_or_name: str
    title_or_role: str
    location: Optional[str]
    start_date: Optional[str]
    end_date: Optional[str]
    is_current: bool
    tech_stack: list[str]
    url: Optional[str]
    gpa: Optional[str]
    coursework: list[str]
    honors: list[str]
    bullets: list[str]
    domain_tag: str
    file_hash: str


@dataclass
class _MergedEntityCluster:
    entity_id: str
    entity_type: EntityType
    mentions: list[_RawEntityMention] = field(default_factory=list)
    canonical_org_or_name: str = ""
    canonical_title_or_role: str = ""


def _norm(text: Optional[str]) -> str:
    if not text:
        return ""
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _str_sim(a: str, b: str) -> float:
    na, nb = _norm(a), _norm(b)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    return SequenceMatcher(None, na, nb).ratio()


def _stable_id(prefix: str, key: str) -> str:
    digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:12]
    return f"{prefix}_{digest}"


def _cosine_similarity_matrix(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1e-12, norms)
    normalized = vectors / norms
    return normalized @ normalized.T


def _pick_most_common(values: list[Optional[str]]) -> Optional[str]:
    cleaned = [v.strip() for v in values if v and v.strip()]
    if not cleaned:
        return None
    return Counter(cleaned).most_common(1)[0][0]


def _union_preserve_order(lists: list[list[str]]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for lst in lists:
        for item in lst:
            val = item.strip()
            if val and val.lower() not in seen:
                seen.add(val.lower())
                out.append(val)
    return out


def _verify_entity_match_with_llm(
    llm: LLMClient,
    cluster: _MergedEntityCluster,
    mention: _RawEntityMention,
    cache: dict[tuple[str, str], EntityMatchDecision],
) -> EntityMatchDecision:
    key = (
        f"{cluster.entity_type}|{_norm(cluster.canonical_org_or_name)}|{_norm(cluster.canonical_title_or_role)}",
        f"{mention.entity_type}|{_norm(mention.organization_or_name)}|{_norm(mention.title_or_role)}",
    )
    if key in cache:
        return cache[key]

    prompt = (
        f"Entity Type: {mention.entity_type}\n"
        f"Candidate A: org/name='{cluster.canonical_org_or_name}', title/role='{cluster.canonical_title_or_role}', "
        f"dates='{cluster.mentions[0].start_date} - {cluster.mentions[0].end_date}'\n"
        f"Candidate B: org/name='{mention.organization_or_name}', title/role='{mention.title_or_role}', "
        f"dates='{mention.start_date} - {mention.end_date}'\n\n"
        "Do Candidate A and Candidate B refer to the exact same underlying job, project, or degree "
        "(just phrased/formatted slightly differently across tailored resumes)?"
    )
    decision = llm.generate_structured(
        prompt=prompt,
        schema=EntityMatchDecision,
        system_prompt="You are an entity resolution judge for resume deduplication.",
    )
    cache[key] = decision
    return decision


def _cluster_entities(
    mentions: list[_RawEntityMention],
    llm: Optional[LLMClient],
) -> list[_MergedEntityCluster]:
    clusters: list[_MergedEntityCluster] = []
    llm_cache: dict[tuple[str, str], EntityMatchDecision] = {}

    for m in mentions:
        matched_cluster: Optional[_MergedEntityCluster] = None

        for c in clusters:
            if c.entity_type != m.entity_type:
                continue

            org_sim = _str_sim(c.canonical_org_or_name, m.organization_or_name)
            role_sim = _str_sim(c.canonical_title_or_role, m.title_or_role)

            if m.entity_type == "project":
                if org_sim >= 0.88:
                    matched_cluster = c
                    break
                if org_sim >= 0.65 and llm is not None:
                    dec = _verify_entity_match_with_llm(llm, c, m, llm_cache)
                    if dec.is_same_entity:
                        matched_cluster = c
                        break
            elif m.entity_type == "work_experience":
                if org_sim >= 0.85 and role_sim >= 0.85:
                    matched_cluster = c
                    break
                if org_sim >= 0.78 and role_sim >= 0.45 and llm is not None:
                    dec = _verify_entity_match_with_llm(llm, c, m, llm_cache)
                    if dec.is_same_entity:
                        matched_cluster = c
                        break
            else:  # education
                if org_sim >= 0.85 and role_sim >= 0.80:
                    matched_cluster = c
                    break
                if org_sim >= 0.75 and role_sim >= 0.50 and llm is not None:
                    dec = _verify_entity_match_with_llm(llm, c, m, llm_cache)
                    if dec.is_same_entity:
                        matched_cluster = c
                        break

        if matched_cluster is not None:
            matched_cluster.mentions.append(m)
        else:
            eid = _stable_id(
                m.entity_type[:4],
                f"{m.entity_type}|{_norm(m.organization_or_name)}|{_norm(m.title_or_role)}",
            )
            clusters.append(
                _MergedEntityCluster(
                    entity_id=eid,
                    entity_type=m.entity_type,
                    mentions=[m],
                    canonical_org_or_name=m.organization_or_name.strip(),
                    canonical_title_or_role=m.title_or_role.strip(),
                )
            )

    return clusters


def _extract_skills_from_text(text: str, known_skills: set[str]) -> list[str]:
    lowered = text.lower()
    found: list[str] = []
    for skill in sorted(known_skills, key=len, reverse=True):
        pattern = rf"(?<![A-Za-z0-9]){re.escape(skill.lower())}(?![A-Za-z0-9])"
        if re.search(pattern, lowered):
            found.append(skill)
    return found


def consolidate_master_graph(
    *,
    similarity_threshold: Optional[float] = None,
    skip_llm_reconcile: bool = False,
    provider: Optional[str] = None,
) -> ConsolidateSummary:
    """Merge extracted entities, deduplicate bullets within entities, and export master_profile.json."""
    init_db()
    threshold = similarity_threshold or settings.dedup_similarity_threshold
    llm = LLMClient(provider=provider)
    now_iso = datetime.now(timezone.utc).isoformat()

    with db_session() as conn:
        rows = conn.execute(
            "SELECT file_hash, extracted_json FROM ingested_files ORDER BY ingested_at ASC"
        ).fetchall()

    if not rows:
        raise ValueError("No ingested resumes found in SQLite. Run `ingest` first.")

    resumes = [ExtractedResume.model_validate_json(r["extracted_json"]) for r in rows]

    # Load existing master_profile.json if present so locked ground-truth entries are preserved
    existing_profile: Optional[MasterProfile] = None
    mp_path = Path(settings.master_profile_path)
    if mp_path.exists():
        try:
            existing_profile = MasterProfile.model_validate_json(mp_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            existing_profile = None

    # ------------------------------------------------------------------
    # 1. Merge Contact, Skills, Certifications, Achievements
    # ------------------------------------------------------------------
    if existing_profile and existing_profile.contact.full_name:
        contact = existing_profile.contact
    else:
        contact = ContactInfo(
            full_name=_pick_most_common([r.contact.full_name for r in resumes]) or "",
            email=_pick_most_common([r.contact.email for r in resumes]),
            phone=_pick_most_common([r.contact.phone for r in resumes]),
            location=_pick_most_common([r.contact.location for r in resumes]),
            linkedin=_pick_most_common([r.contact.linkedin for r in resumes]),
            github=_pick_most_common([r.contact.github for r in resumes]),
            portfolio=_pick_most_common([r.contact.portfolio for r in resumes]),
            other_links=_union_preserve_order([r.contact.other_links for r in resumes]),
        )

    skills_by_cat: dict[str, list[str]] = defaultdict(list)
    skill_domains: dict[tuple[str, str], set[str]] = defaultdict(set)
    known_skills: set[str] = set()
    for r in resumes:
        for cat in r.skills:
            cat_name = cat.category.strip() or "General"
            for sk in cat.skills:
                sk_clean = sk.strip()
                if sk_clean:
                    skills_by_cat[cat_name].append(sk_clean)
                    skill_domains[(cat_name, sk_clean.lower())].add(r.domain_tag)
                    known_skills.add(sk_clean)

    merged_skills: dict[str, list[str]] = {
        cat: _union_preserve_order([vals]) for cat, vals in skills_by_cat.items()
    }

    cert_map: dict[str, CertificationEntry] = {}
    if existing_profile:
        for c in existing_profile.certifications:
            key = _norm(c.name)
            if key:
                cert_map[key] = c
    for r in resumes:
        for c in r.certifications:
            key = _norm(c.name)
            if key and key not in cert_map:
                cert_map[key] = c

    achievements = _union_preserve_order([r.achievements for r in resumes])
    domains = sorted({r.domain_tag for r in resumes if r.domain_tag})

    # ------------------------------------------------------------------
    # 2. Collect raw entity mentions & Entity-first merging
    # ------------------------------------------------------------------
    raw_mentions: list[_RawEntityMention] = []
    for r in resumes:
        for w in r.work_experience:
            raw_mentions.append(
                _RawEntityMention(
                    entity_type="work_experience",
                    organization_or_name=w.company,
                    title_or_role=w.role,
                    location=w.location,
                    start_date=w.start_date,
                    end_date=w.end_date,
                    is_current=w.is_current,
                    tech_stack=[],
                    url=None,
                    gpa=None,
                    coursework=[],
                    honors=[],
                    bullets=w.bullets,
                    domain_tag=r.domain_tag,
                    file_hash=r.file_hash,
                )
            )
        for p in r.projects:
            raw_mentions.append(
                _RawEntityMention(
                    entity_type="project",
                    organization_or_name=p.name,
                    title_or_role="Project",
                    location=None,
                    start_date=p.start_date,
                    end_date=p.end_date,
                    is_current=False,
                    tech_stack=p.tech_stack,
                    url=p.url,
                    gpa=None,
                    coursework=[],
                    honors=[],
                    bullets=p.bullets,
                    domain_tag=r.domain_tag,
                    file_hash=r.file_hash,
                )
            )
        for ed in r.education:
            degree_title = ed.degree if not ed.field_of_study else f"{ed.degree} in {ed.field_of_study}"
            raw_mentions.append(
                _RawEntityMention(
                    entity_type="education",
                    organization_or_name=ed.institution,
                    title_or_role=degree_title,
                    location=ed.location,
                    start_date=ed.start_date,
                    end_date=ed.end_date,
                    is_current=False,
                    tech_stack=[],
                    url=None,
                    gpa=ed.gpa,
                    coursework=ed.coursework,
                    honors=ed.honors,
                    bullets=[],
                    domain_tag=r.domain_tag,
                    file_hash=r.file_hash,
                )
            )

    entity_clusters = _cluster_entities(raw_mentions, None if skip_llm_reconcile else llm)

    # Preserve locked entities from SQLite AND existing master_profile.json
    locked_json_by_key: dict[tuple[str, str], MasterEntity] = {}
    if existing_profile:
        for le in (
            existing_profile.education
            + existing_profile.work_experience
            + existing_profile.projects
        ):
            if le.locked:
                base_name = le.organization_or_name.split("—")[0].strip()
                locked_json_by_key[(le.entity_type, _norm(base_name))] = le

    with db_session() as conn:
        locked_entities = {
            row["entity_id"]: dict(row)
            for row in conn.execute("SELECT * FROM entities WHERE locked = 1").fetchall()
        }
        existing_embeddings = {
            row["bullet_id"]: (row["embedding"], row["embedding_model"])
            for row in conn.execute(
                "SELECT bullet_id, embedding, embedding_model FROM bullet_variants WHERE embedding IS NOT NULL"
            ).fetchall()
        }

    conflicts: list[str] = []
    master_entities: list[MasterEntity] = []
    raw_bullets_count = 0

    # Prepare unique normalized bullets per entity
    entity_bullet_records: dict[str, list[dict]] = {}

    for cluster in entity_clusters:
        eid = cluster.entity_id
        orgs = [m.organization_or_name for m in cluster.mentions]
        titles = [m.title_or_role for m in cluster.mentions]
        starts = [m.start_date for m in cluster.mentions]
        ends = [m.end_date for m in cluster.mentions]

        # Match against locked ground-truth entities from master_profile.json if applicable
        matched_locked_json: Optional[MasterEntity] = None
        cand_base = (_pick_most_common(orgs) or cluster.canonical_org_or_name).split("—")[0].strip()
        cand_norm = _norm(cand_base)
        for (l_type, l_norm), l_ent in locked_json_by_key.items():
            if l_type == cluster.entity_type and (
                l_norm == cand_norm or l_norm in cand_norm or cand_norm in l_norm
            ):
                matched_locked_json = l_ent
                eid = l_ent.entity_id
                break

        distinct_titles = {t.strip() for t in titles if t and t.strip()}
        distinct_starts = {s.strip() for s in starts if s and s.strip()}
        distinct_ends = {e.strip() for e in ends if e and e.strip()}

        if len(distinct_titles) > 1:
            conflicts.append(
                f"[{eid}] Title conflict for '{_pick_most_common(orgs)}': {sorted(distinct_titles)}"
            )
        if len(distinct_starts) > 1 or len(distinct_ends) > 1:
            conflicts.append(
                f"[{eid}] Date conflict for '{_pick_most_common(orgs)}': "
                f"starts={sorted(distinct_starts)}, ends={sorted(distinct_ends)}"
            )

        locked_row = locked_entities.get(eid)
        if matched_locked_json is not None:
            entity = matched_locked_json.model_copy(deep=True)
            # Keep locked bullets and merge any newly discovered bullets underneath
            existing_locked_ids = {b.bullet_id for b in entity.bullets}
            by_norm_text: dict[str, dict] = {
                b.bullet_id: {
                    "bullet_id": b.bullet_id,
                    "entity_id": eid,
                    "text": b.text,
                    "domain_tag": b.domain_tag,
                    "source_hashes": set(b.source_hashes),
                    "locked": b.locked,
                }
                for b in entity.bullets
            }
            entity.bullets = []
        elif locked_row:
            extra = json.loads(locked_row.get("extra_json") or "{}")
            entity = MasterEntity(
                entity_id=eid,
                entity_type=cluster.entity_type,
                organization_or_name=locked_row["organization_or_name"],
                title_or_role=locked_row["title_or_role"],
                location=locked_row["location"],
                start_date=locked_row["start_date"],
                end_date=locked_row["end_date"],
                is_current=bool(locked_row["is_current"]),
                tech_stack=json.loads(locked_row["tech_stack_json"] or "[]"),
                url=locked_row["url"],
                gpa=extra.get("gpa"),
                coursework=extra.get("coursework", []),
                honors=extra.get("honors", []),
                locked=True,
                bullets=[],
            )
            by_norm_text = {}
        else:
            entity = MasterEntity(
                entity_id=eid,
                entity_type=cluster.entity_type,
                organization_or_name=_pick_most_common(orgs) or cluster.canonical_org_or_name,
                title_or_role=_pick_most_common(titles) or cluster.canonical_title_or_role,
                location=_pick_most_common([m.location for m in cluster.mentions]),
                start_date=_pick_most_common(starts),
                end_date=_pick_most_common(ends),
                is_current=any(m.is_current for m in cluster.mentions),
                tech_stack=_union_preserve_order([m.tech_stack for m in cluster.mentions]),
                url=_pick_most_common([m.url for m in cluster.mentions]),
                gpa=_pick_most_common([m.gpa for m in cluster.mentions]),
                coursework=_union_preserve_order([m.coursework for m in cluster.mentions]),
                honors=_union_preserve_order([m.honors for m in cluster.mentions]),
                locked=False,
                bullets=[],
            )
            by_norm_text = {}
        master_entities.append(entity)

        # Deduplicate exact-normalized bullets within this entity while tracking source hashes
        for m in cluster.mentions:
            for b_text in m.bullets:
                b_clean = " ".join(b_text.split()).strip()
                if not b_clean:
                    continue
                raw_bullets_count += 1
                bid = _stable_id("bul", f"{eid}|{_norm(b_clean)}")
                if bid not in by_norm_text:
                    by_norm_text[bid] = {
                        "bullet_id": bid,
                        "entity_id": eid,
                        "text": b_clean,
                        "domain_tag": m.domain_tag,
                        "source_hashes": {m.file_hash},
                    }
                else:
                    by_norm_text[bid]["source_hashes"].add(m.file_hash)
        entity_bullet_records[eid] = list(by_norm_text.values())

    # ------------------------------------------------------------------
    # 3. Batch-generate embeddings for bullets needing them
    # ------------------------------------------------------------------
    all_records = [rec for recs in entity_bullet_records.values() for rec in recs]
    to_embed_indices: list[int] = []
    vectors_by_id: dict[str, np.ndarray] = {}

    for idx, rec in enumerate(all_records):
        cached = existing_embeddings.get(rec["bullet_id"])
        if cached and cached[0] is not None:
            vectors_by_id[rec["bullet_id"]] = blob_to_vector(cached[0])
        else:
            to_embed_indices.append(idx)

    if to_embed_indices:
        texts_to_embed = [all_records[i]["text"] for i in to_embed_indices]
        try:
            new_vecs = llm.embed_texts(texts_to_embed)
            for idx, vec in zip(to_embed_indices, new_vecs):
                bid = all_records[idx]["bullet_id"]
                vectors_by_id[bid] = np.asarray(vec, dtype=np.float32)
        except LLMError:
            # Graceful fallback to local normalized word+bigram TF vectors when API embedding quota is exhausted
            vocab: dict[str, int] = {}
            tokenized: list[list[str]] = []
            for t in texts_to_embed:
                words = re.findall(r"[a-z0-9]+", t.lower())
                grams = words + [f"{words[k]}_{words[k+1]}" for k in range(len(words) - 1)]
                tokenized.append(grams)
                for g in grams:
                    if g not in vocab:
                        vocab[g] = len(vocab)
            dim = max(len(vocab), 1)
            for idx, grams in zip(to_embed_indices, tokenized):
                vec_arr = np.zeros(dim, dtype=np.float32)
                for g in grams:
                    vec_arr[vocab[g]] += 1.0
                norm = float(np.linalg.norm(vec_arr))
                if norm > 0:
                    vec_arr /= norm
                vectors_by_id[all_records[idx]["bullet_id"]] = vec_arr

    # ------------------------------------------------------------------
    # 4. Within-entity bullet deduplication (never across entities!)
    # ------------------------------------------------------------------
    canonical_count = 0
    total_variants_count = 0
    entity_map = {e.entity_id: e for e in master_entities}

    for eid, recs in entity_bullet_records.items():
        if not recs:
            continue

        n = len(recs)
        parent = list(range(n))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        if n > 1:
            mat = np.vstack([vectors_by_id[r["bullet_id"]] for r in recs])
            sim_mat = _cosine_similarity_matrix(mat)
            for i in range(n):
                for j in range(i + 1, n):
                    if sim_mat[i, j] >= threshold:
                        union(i, j)

        clusters_by_root: dict[int, list[dict]] = defaultdict(list)
        for idx, rec in enumerate(recs):
            clusters_by_root[find(idx)].append(rec)

        for group in clusters_by_root.values():
            canonical_idx = 0
            extra_skills: list[str] = []

            if len(group) > 1 and not skip_llm_reconcile:
                numbered = "\n".join(f"[{i}] {g['text']}" for i, g in enumerate(group))
                reconcile = llm.generate_structured(
                    prompt=(
                        "Select the single cleanest, most impactful, and grammatically complete "
                        "canonical bullet from these near-duplicate variants, and list technical "
                        f"skills mentioned:\n\n{numbered}"
                    ),
                    schema=BulletReconcileResult,
                    system_prompt="You reconcile duplicate resume bullet variants without inventing facts.",
                )
                if 0 <= reconcile.canonical_index < len(group):
                    canonical_idx = reconcile.canonical_index
                extra_skills = reconcile.skills_mentioned
            elif len(group) > 1:
                canonical_idx = max(range(len(group)), key=lambda i: len(group[i]["text"]))

            canonical_id = group[canonical_idx]["bullet_id"]
            canonical_count += 1

            for idx, rec in enumerate(group):
                is_canon = idx == canonical_idx
                skills_found = _union_preserve_order(
                    [
                        _extract_skills_from_text(rec["text"], known_skills),
                        extra_skills if is_canon else [],
                    ]
                )
                variant = BulletVariant(
                    bullet_id=rec["bullet_id"],
                    entity_id=eid,
                    text=rec["text"],
                    canonical_bullet_id=canonical_id,
                    is_canonical=is_canon,
                    domain_tag=rec["domain_tag"],
                    skills_mentioned=skills_found,
                    source_hashes=sorted(rec["source_hashes"]),
                    locked=False,
                )
                entity_map[eid].bullets.append(variant)
                total_variants_count += 1

    # ------------------------------------------------------------------
    # 5. Persist consolidated graph to SQLite
    # ------------------------------------------------------------------
    with db_session() as conn:
        conn.execute(
            """
            INSERT INTO contact_info (id, data_json, updated_at)
            VALUES (1, ?, ?)
            ON CONFLICT(id) DO UPDATE SET data_json = excluded.data_json, updated_at = excluded.updated_at
            """,
            (contact.model_dump_json(), now_iso),
        )

        # Preserve locked entities; replace unlocked entities cleanly
        for ent in master_entities:
            extra_json = json.dumps(
                {"gpa": ent.gpa, "coursework": ent.coursework, "honors": ent.honors}
            )
            conn.execute(
                """
                INSERT INTO entities (
                    entity_id, entity_type, organization_or_name, title_or_role,
                    location, start_date, end_date, is_current, tech_stack_json,
                    url, extra_json, locked, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(entity_id) DO UPDATE SET
                    organization_or_name = excluded.organization_or_name,
                    title_or_role = excluded.title_or_role,
                    location = excluded.location,
                    start_date = excluded.start_date,
                    end_date = excluded.end_date,
                    is_current = excluded.is_current,
                    tech_stack_json = excluded.tech_stack_json,
                    url = excluded.url,
                    extra_json = excluded.extra_json,
                    updated_at = excluded.updated_at
                WHERE entities.locked = 0
                """,
                (
                    ent.entity_id,
                    ent.entity_type,
                    ent.organization_or_name,
                    ent.title_or_role,
                    ent.location,
                    ent.start_date,
                    ent.end_date,
                    int(ent.is_current),
                    json.dumps(ent.tech_stack),
                    ent.url,
                    extra_json,
                    int(ent.locked),
                    now_iso,
                    now_iso,
                ),
            )

            for bv in sorted(ent.bullets, key=lambda b: not b.is_canonical):
                vec = vectors_by_id.get(bv.bullet_id)
                blob = vector_to_blob(vec) if vec is not None else None
                dim = int(vec.shape[0]) if vec is not None else None
                conn.execute(
                    """
                    INSERT INTO bullet_variants (
                        bullet_id, entity_id, text, canonical_bullet_id, is_canonical,
                        domain_tag, skills_mentioned_json, source_hashes_json,
                        embedding, embedding_dim, embedding_model, locked, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
                    ON CONFLICT(bullet_id) DO UPDATE SET
                        text = excluded.text,
                        canonical_bullet_id = excluded.canonical_bullet_id,
                        is_canonical = excluded.is_canonical,
                        domain_tag = excluded.domain_tag,
                        skills_mentioned_json = excluded.skills_mentioned_json,
                        source_hashes_json = excluded.source_hashes_json,
                        embedding = COALESCE(excluded.embedding, bullet_variants.embedding),
                        embedding_dim = COALESCE(excluded.embedding_dim, bullet_variants.embedding_dim),
                        embedding_model = COALESCE(excluded.embedding_model, bullet_variants.embedding_model)
                    """,
                    (
                        bv.bullet_id,
                        bv.entity_id,
                        bv.text,
                        bv.canonical_bullet_id,
                        int(bv.is_canonical),
                        bv.domain_tag,
                        json.dumps(bv.skills_mentioned),
                        json.dumps(bv.source_hashes),
                        blob,
                        dim,
                        llm.embedding_model_name,
                        now_iso,
                    ),
                )

        conn.execute("DELETE FROM skills")
        for cat, sk_list in merged_skills.items():
            for sk in sk_list:
                doms = sorted(skill_domains.get((cat, sk.lower()), set()))
                conn.execute(
                    "INSERT OR IGNORE INTO skills (category, skill_name, domain_tags_json) VALUES (?, ?, ?)",
                    (cat, sk, json.dumps(doms)),
                )

        for cert in cert_map.values():
            cid = _stable_id("cert", _norm(cert.name))
            conn.execute(
                """
                INSERT INTO certifications (cert_id, name, issuer, date, credential_id, locked)
                VALUES (?, ?, ?, ?, ?, 0)
                ON CONFLICT(cert_id) DO UPDATE SET
                    issuer = COALESCE(excluded.issuer, certifications.issuer),
                    date = COALESCE(excluded.date, certifications.date),
                    credential_id = COALESCE(excluded.credential_id, certifications.credential_id)
                """,
                (cid, cert.name, cert.issuer, cert.date, cert.credential_id),
            )

        for ach in achievements:
            aid = _stable_id("ach", _norm(ach))
            conn.execute(
                "INSERT OR IGNORE INTO achievements (achievement_id, text, locked) VALUES (?, ?, 0)",
                (aid, ach),
            )

    # Ensure any locked entities from master_profile.json that didn't appear in clusters are still preserved
    seen_eids = {e.entity_id for e in master_entities}
    if existing_profile:
        for le in (
            existing_profile.education
            + existing_profile.work_experience
            + existing_profile.projects
        ):
            if le.locked and le.entity_id not in seen_eids:
                master_entities.append(le)

    # ------------------------------------------------------------------
    # 6. Export master_profile.json
    # ------------------------------------------------------------------
    profile = MasterProfile(
        exported_at=datetime.now(timezone.utc),
        domains=sorted(set(domains + (existing_profile.domains if existing_profile else []))),
        contact=contact,
        education=[e for e in master_entities if e.entity_type == "education"],
        work_experience=[e for e in master_entities if e.entity_type == "work_experience"],
        projects=[e for e in master_entities if e.entity_type == "project"],
        skills=merged_skills,
        certifications=list(cert_map.values()),
        research_publications=existing_profile.research_publications if existing_profile else [],
        achievements=achievements,
    )
    out_path = Path(settings.master_profile_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(profile.model_dump_json(indent=2), encoding="utf-8")

    return ConsolidateSummary(
        total_files_processed=len(resumes),
        entities_before=len(raw_mentions),
        entities_after=len(master_entities),
        entities_merged=len(raw_mentions) - len(master_entities),
        bullets_before=raw_bullets_count,
        bullets_canonical_after=canonical_count,
        bullet_variants_total=total_variants_count,
        conflicts=conflicts,
        master_profile_path=str(out_path),
    )


def _canonical_alias_key(ent: MasterEntity) -> tuple[str, str]:
    """Map noisy entity names/titles to clean canonical alias keys."""
    org = ent.organization_or_name.split("—")[0].split("(")[0].strip().lower()
    if ent.entity_type == "project":
        if "phishshield" in org or "url risk" in org or "phishing detection" in org or "phishing url" in org:
            return ("project", "phishshield")
        if "fact-check" in org or "fact check" in org:
            return ("project", "factcheck")
        if "threatatlas" in org or "threat atlas" in org:
            return ("project", "threatatlas")
        if "aeroguard" in org or "aerosentinel" in org or "aircraft predictive maintenance" in org:
            return ("project", "aeroguard")
        if "relay" in org:
            return ("project", "therelay")
        if "yellowforce" in org:
            return ("project", "yellowforce")
        if "marksmen" in org:
            return ("project", "marksmen")
        if "nexus" in org:
            return ("project", "nexus")
        if "ivf" in org:
            return ("project", "ivfinsight")
        if "print it" in org or "printit" in org:
            return ("project", "printit")
        if "hookrec" in org:
            return ("project", "hookrec")
        if "ai life" in org or "life dashboard" in org:
            return ("project", "ailifedashboard")
        return ("project", _norm(org))
    if ent.entity_type == "work_experience":
        if "rashtriya raksha" in org or "rru" in org:
            return ("work_experience", "rru")
        if "dhanalakshmi srinivasan" in org or "dsu" in org:
            return ("work_experience", "dsu")
        if "nim technologies" in org:
            return ("work_experience", "nim")
        if "om thiru" in org:
            return ("work_experience", "omthiru")
        return ("work_experience", _norm(org))
    if "dhanalakshmi srinivasan" in org or "dsu" in org:
        return ("education", "dsu")
    return ("education", _norm(org))


def _jaccard_tokens(a: str, b: str) -> float:
    ta = set(re.findall(r"[a-z0-9]+", a.lower()))
    tb = set(re.findall(r"[a-z0-9]+", b.lower()))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def _local_tf_vectors(texts: list[str]) -> np.ndarray:
    vocab: dict[str, int] = {}
    tokenized: list[list[str]] = []
    for t in texts:
        words = re.findall(r"[a-z0-9]+", t.lower())
        grams = words + [f"{words[k]}_{words[k+1]}" for k in range(len(words) - 1)]
        tokenized.append(grams)
        for g in grams:
            if g not in vocab:
                vocab[g] = len(vocab)
    dim = max(len(vocab), 1)
    mat = np.zeros((len(texts), dim), dtype=np.float32)
    for i, grams in enumerate(tokenized):
        for g in grams:
            mat[i, vocab[g]] += 1.0
        norm = float(np.linalg.norm(mat[i]))
        if norm > 0:
            mat[i] /= norm
    return mat


def sync_master_to_sqlite(profile_path: Optional[Path] = None) -> tuple[int, int, int]:
    """Sync master_profile.json back into SQLite tables (zero API calls)."""
    init_db()
    mp_path = Path(profile_path or settings.master_profile_path)
    profile = MasterProfile.model_validate_json(mp_path.read_text(encoding="utf-8"))
    now_iso = datetime.now(timezone.utc).isoformat()

    all_entities = profile.education + profile.work_experience + profile.projects
    canon_count = 0
    variant_count = 0

    with db_session() as conn:
        conn.execute(
            """
            INSERT INTO contact_info (id, data_json, updated_at)
            VALUES (1, ?, ?)
            ON CONFLICT(id) DO UPDATE SET data_json = excluded.data_json, updated_at = excluded.updated_at
            """,
            (profile.contact.model_dump_json(), now_iso),
        )
        conn.execute("DELETE FROM bullet_variants")
        conn.execute("DELETE FROM entities")

        for ent in all_entities:
            extra_json = json.dumps(
                {"gpa": ent.gpa, "coursework": ent.coursework, "honors": ent.honors}
            )
            conn.execute(
                """
                INSERT INTO entities (
                    entity_id, entity_type, organization_or_name, title_or_role,
                    location, start_date, end_date, is_current, tech_stack_json,
                    url, extra_json, locked, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ent.entity_id,
                    ent.entity_type,
                    ent.organization_or_name,
                    ent.title_or_role,
                    ent.location,
                    ent.start_date,
                    ent.end_date,
                    int(ent.is_current),
                    json.dumps(ent.tech_stack),
                    ent.url,
                    extra_json,
                    int(ent.locked),
                    now_iso,
                    now_iso,
                ),
            )
            for bv in sorted(ent.bullets, key=lambda b: not b.is_canonical):
                canon_id = bv.canonical_bullet_id if bv.canonical_bullet_id else bv.bullet_id
                conn.execute(
                    """
                    INSERT OR IGNORE INTO bullet_variants (
                        bullet_id, entity_id, text, canonical_bullet_id, is_canonical,
                        domain_tag, skills_mentioned_json, source_hashes_json,
                        locked, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        bv.bullet_id,
                        ent.entity_id,
                        bv.text,
                        canon_id,
                        int(bv.is_canonical),
                        bv.domain_tag,
                        json.dumps(bv.skills_mentioned),
                        json.dumps(bv.source_hashes),
                        int(bv.locked),
                        now_iso,
                    ),
                )
                variant_count += 1
                if bv.is_canonical:
                    canon_count += 1

        conn.execute("DELETE FROM certifications")
        for cert in profile.certifications:
            cid = _stable_id("cert", _norm(cert.name))
            conn.execute(
                """
                INSERT OR IGNORE INTO certifications (cert_id, name, issuer, date, credential_id, locked)
                VALUES (?, ?, ?, ?, ?, 1)
                """,
                (cid, cert.name, cert.issuer, cert.date, cert.credential_id),
            )

    return len(all_entities), canon_count, variant_count


def offline_cleanup_master_graph(
    *,
    profile_path: Optional[Path] = None,
    bullet_sim_threshold: float = 0.85,
) -> ConsolidateSummary:
    """Purge template placeholders, merge entity aliases offline, lock ground truth, and sync SQLite."""
    init_db()
    mp_path = Path(profile_path or settings.master_profile_path)
    profile = MasterProfile.model_validate_json(mp_path.read_text(encoding="utf-8"))

    # 1. Purge template junk from SQLite ingested_files
    with db_session() as conn:
        conn.execute(
            "DELETE FROM ingested_files WHERE file_name LIKE '%Mercor_CV_Template%' "
            "OR raw_text LIKE '%[Degree and subject]%' OR raw_text LIKE '%[Company]%'"
        )

    all_raw = profile.education + profile.work_experience + profile.projects
    entities_before = len(all_raw)
    bullets_before = sum(len(e.bullets) for e in all_raw)

    # 2. Filter out placeholder entities
    clean_entities = [
        e for e in all_raw
        if "[" not in e.organization_or_name and "[" not in e.title_or_role
    ]

    # 3. Group by alias key + Jaccard similarity fallback (zero LLM calls)
    groups: list[tuple[tuple[str, str], list[MasterEntity]]] = []
    for ent in clean_entities:
        akey = _canonical_alias_key(ent)
        placed = False
        for gkey, gents in groups:
            if gkey == akey:
                gents.append(ent)
                placed = True
                break
            if gkey[0] == ent.entity_type and _jaccard_tokens(
                gents[0].organization_or_name.split("—")[0],
                ent.organization_or_name.split("—")[0],
            ) >= 0.65:
                gents.append(ent)
                placed = True
                break
        if not placed:
            groups.append((akey, [ent]))

    # Canonical overrides for known entities (resolving flagged conflicts & locking ground truth)
    canonical_overrides: dict[tuple[str, str], dict] = {
        ("work_experience", "rru"): {
            "entity_id": "work_rru_intern",
            "organization_or_name": "Rashtriya Raksha University (Ministry of Home Affairs)",
            "title_or_role": "Cybersecurity Intern — Integrated Internship & Training Program",
            "location": "Puducherry, India",
            "start_date": "Jul 2026",
            "end_date": "Jul 2026",
            "locked": True,
        },
        ("work_experience", "dsu"): {
            "entity_id": "work_dsu_president",
            "organization_or_name": "Dhanalakshmi Srinivasan University",
            "title_or_role": "President, Cyber Security Department",
            "location": "Tiruchirappalli, India",
            "start_date": "2025",
            "end_date": "Present",
            "is_current": True,
            "locked": True,
        },
        ("work_experience", "nim"): {
            "entity_id": "work_nim_trainer",
            "organization_or_name": "Nim Technologies",
            "title_or_role": "Guest Technical Trainer",
            "location": None,
            "start_date": "Dec 2025",
            "end_date": "Jan 2026",
            "locked": True,
        },
        ("education", "dsu"): {
            "entity_id": "edu_dsu_btech",
            "organization_or_name": "Dhanalakshmi Srinivasan University",
            "title_or_role": "Bachelor of Technology (B.Tech) - Cyber Security",
            "location": "Tiruchirappalli, India",
            "start_date": "2023",
            "end_date": "2027",
            "is_current": True,
            "locked": True,
        },
    }

    merged_entities: list[MasterEntity] = []
    canonical_bullets_after = 0
    total_variants_after = 0

    for gkey, gents in groups:
        # Prefer locked entity as base if present
        locked_base = next((g for g in gents if g.locked), None)
        base = (locked_base or gents[0]).model_copy(deep=True)
        override = canonical_overrides.get(gkey)
        if override:
            for k, v in override.items():
                setattr(base, k, v)
        base.tech_stack = deduplicate_skills_list(
            _union_preserve_order([g.tech_stack for g in gents])
        )
        base.coursework = _union_preserve_order([g.coursework for g in gents])
        base.honors = _union_preserve_order([g.honors for g in gents])

        # Collect & deduplicate bullets within this merged entity
        raw_bullets: dict[str, BulletVariant] = {}
        for g in gents:
            for b in g.bullets:
                b_clean = sanitize_bullet(b.text)
                if not b_clean or "[" in b_clean:
                    continue
                bid = _stable_id("bul", f"{base.entity_id}|{_norm(b_clean)}")
                if bid not in raw_bullets:
                    raw_bullets[bid] = BulletVariant(
                        bullet_id=bid,
                        entity_id=base.entity_id,
                        text=b_clean,
                        canonical_bullet_id=bid,
                        is_canonical=True,
                        domain_tag=b.domain_tag,
                        skills_mentioned=list(b.skills_mentioned),
                        source_hashes=list(b.source_hashes),
                        locked=b.locked,
                    )
                else:
                    raw_bullets[bid].source_hashes = sorted(
                        set(raw_bullets[bid].source_hashes) | set(b.source_hashes)
                    )

        b_list = list(raw_bullets.values())
        if len(b_list) > 1:
            mat = _local_tf_vectors([b.text for b in b_list])
            sim_mat = mat @ mat.T
            n = len(b_list)
            parent = list(range(n))

            def find(x: int) -> int:
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x

            for i in range(n):
                for j in range(i + 1, n):
                    if sim_mat[i, j] >= bullet_sim_threshold:
                        ri, rj = find(i), find(j)
                        if ri != rj:
                            parent[rj] = ri

            clusters: dict[int, list[BulletVariant]] = defaultdict(list)
            for idx, bv in enumerate(b_list):
                clusters[find(idx)].append(bv)

            final_bullets: list[BulletVariant] = []
            for grp in clusters.values():
                canon_idx = next((i for i, b in enumerate(grp) if b.locked), None)
                if canon_idx is None:
                    canon_idx = max(range(len(grp)), key=lambda i: len(grp[i].text))
                canon_id = grp[canon_idx].bullet_id
                canonical_bullets_after += 1
                for i, bv in enumerate(grp):
                    bv.is_canonical = i == canon_idx
                    bv.canonical_bullet_id = canon_id
                    final_bullets.append(bv)
                    total_variants_after += 1
            base.bullets = final_bullets
        else:
            for bv in b_list:
                bv.is_canonical = True
                bv.canonical_bullet_id = bv.bullet_id
                canonical_bullets_after += 1
                total_variants_after += 1
            base.bullets = b_list

        merged_entities.append(base)

    # Deduplicate certifications cleanly (keep locked IJSART & RRU & IIIT Kottayam + unique others)
    seen_cert_keys: set[str] = set()
    clean_certs: list[CertificationEntry] = []
    for cert in profile.certifications:
        low = f"{cert.name} {cert.issuer or ''}".lower()
        if "ijsart" in low:
            ckey = "ijsart"
        elif "rashtriya raksha" in low:
            ckey = "rru"
        elif "iiit kottayam" in low:
            ckey = "iiitk"
        else:
            ckey = _norm(cert.name)
        if ckey and ckey not in seen_cert_keys:
            seen_cert_keys.add(ckey)
            clean_certs.append(cert)

    cleaned_profile = MasterProfile(
        version=profile.version,
        exported_at=datetime.now(timezone.utc),
        domains=profile.domains,
        contact=profile.contact,
        education=[e for e in merged_entities if e.entity_type == "education"],
        work_experience=[e for e in merged_entities if e.entity_type == "work_experience"],
        projects=[e for e in merged_entities if e.entity_type == "project"],
        skills=profile.skills,
        certifications=clean_certs,
        research_publications=profile.research_publications,
        achievements=profile.achievements,
    )
    mp_path.write_text(cleaned_profile.model_dump_json(indent=2), encoding="utf-8")
    sync_master_to_sqlite(mp_path)

    return ConsolidateSummary(
        total_files_processed=0,
        entities_before=entities_before,
        entities_after=len(merged_entities),
        entities_merged=entities_before - len(merged_entities),
        bullets_before=bullets_before,
        bullets_canonical_after=canonical_bullets_after,
        bullet_variants_total=total_variants_after,
        conflicts=[],
        master_profile_path=str(mp_path),
    )

