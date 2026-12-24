# Master Resume Intelligence & Tailoring Engine

A local-first Python application that ingests a folder of multi-domain resumes (`.pdf` and `.docx`), deduplicates them into a canonical SQLite **Master Career Graph**, and compiles tailored, ATS-safe **1-page Times New Roman `.pdf` and `.docx` resumes** for any Job Description—with strict anti-hallucination `source_bullet_id` traceability.

---

## Architecture

| Phase | Module | Responsibility |
| :--- | :--- | :--- |
| **1. Ingest** | `app/ingest.py` | Scans `resumes_raw/`, skips `.pdf`/`.docx` stem pairs, non-resumes, and text-hash duplicates before calling the LLM, extracts structured Pydantic payloads, and checkpoints SHA-256 hashes per file to SQLite. |
| **2. Consolidate** | `app/consolidate.py` | Performs entity-first merging across roles, projects, and education, deduplicates near-identical bullets *within* each parent entity via embeddings / local TF-IDF cosine similarity, preserves `locked` ground-truth facts, and exports `data/master_profile.json`. |
| **3. JD Tailor** | `app/tailor.py` | Extracts company, role, domain, and skills from a raw JD (filtering job-board boilerplate), ranks projects & domain-tagged `bullet_variants` using hybrid scoring, prevents redundant bullets via lexical similarity guards, and orders work history reverse-chronologically. |
| **4. Auto-Fit Render & Audit** | `app/render.py` | Uses a two-stage Playwright + PyMuPDF binary-search spacing solver (`line_height` `1.0–1.5`) targeting 93%–97% 1-page fill, exports matching Times New Roman `.pdf` and `.docx` (`python-docx`), and writes `<slug>_match_report.json`. |

---

## Key Features

- **Pre-LLM Deduplication:** Eliminates `.pdf`/`.docx` pairs, non-resume documents, and identical normalized text hashes before spending LLM tokens.
- **Anti-Hallucination Traceability:** Every rendered bullet traces back to a verified `source_bullet_id` in `data/master_profile.json`; missing JD skills are reported honestly in `match_report.json` rather than fabricated.
- **Offline Multi-Signal Company & Domain Extraction:** Detects company names from career/Workday/Greenhouse/Lever/Ashby URLs, prose anchors, and capitalized frequency, with hybrid title+body domain scoring and optional UI overrides (`Company Name`, `Position Name`, `Target Domain`).
- **Domain-Gated & Interactive Project Selection:** Hard-excludes non-technical `creative_media` entities on technical JDs, reorders tech stacks JD-first, logs `project_selection_rationale`, and supports **Pin / Exclude** + **1-Click Project Swap** in the Web UI.
- **1-Page Auto-Fit Spacing Solver:** Automatically trims overflow at floor spacing (`line_height = 1.0`) and binary-searches spacing parameters (`1.0–1.5`) to fill a single Letter page cleanly, mirroring the exact spacing into `.docx`.
- **Offline + Multi-Provider LLM Modes:** Supports Gemini, OpenAI, and local Ollama via `.env`, plus a zero-API-call `--offline` tailoring and `--offline-cleanup` mode.
- **Split-Pane FastAPI Web UI:** Includes live embedded PDF preview (`/api/preview/{filename}`), History browser (`/api/history`), Master Profile explorer (`/api/master-profile`), and 1-click `.pdf` / `.docx` downloads (`<MyName>_<CompanyName>_<PositionName>`).

---

## Quick Start

### 1. Environment Setup (Windows / PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
playwright install chromium
```

### 2. Configure `.env` & Demo Profile
```powershell
Copy-Item .env.example .env
# Add your GEMINI_API_KEY, OPENAI_API_KEY, or configure OLLAMA_BASE_URL in .env

# Optional: test immediately with the anonymized demo profile
Copy-Item data\master_profile.example.json data\master_profile.json
```

### 3. CLI Usage
```powershell
# Initialize SQLite schema
python -m app.cli init-db

# Phase 1: Ingest resumes from resumes_raw/ (supports --limit N)
python -m app.cli ingest

# Phase 2: Consolidate into Master Career Graph & master_profile.json
python -m app.cli consolidate
# Or run offline alias cleanup & sync edited master_profile.json:
python -m app.cli consolidate --offline-cleanup
python -m app.cli sync-master

# Phase 3 & 4: Tailor a 1-page PDF + DOCX resume for a JD
python -m app.cli tailor --jd-file path\to\jd.txt --offline
```

### 4. Launch the Local Web UI
Double-click **`Launch_Resume_UI.bat`** or run:
```powershell
.\start_ui.ps1
```
Then open `http://127.0.0.1:8000` in your browser.

---

## Tech Stack

- **Backend & CLI:** Python 3.11+, FastAPI, Uvicorn, Typer, Pydantic v2, Rich
- **Document Parsing:** PyMuPDF (`pymupdf`), `python-docx`, NumPy
- **LLM & Embeddings:** `google-genai` (Gemini), `openai` (OpenAI & Ollama-compatible)
- **Rendering:** Jinja2, Playwright (headless Chromium PDF), `python-docx` (Word/Google Docs `.docx`)
- **Storage:** SQLite + JSON (`data/master_profile.json`)

