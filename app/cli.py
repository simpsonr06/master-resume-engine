"""Typer CLI entrypoint for the Master Resume Intelligence & Tailoring Engine."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from app.config import settings
from app.consolidate import (
    consolidate_master_graph,
    offline_cleanup_master_graph,
    sync_master_to_sqlite,
)
from app.db import db_session, init_db
from app.ingest import ingest_resumes
from app.render import render_and_audit
from app.tailor import tailor_resume

cli = typer.Typer(
    name="resume-engine",
    help="Master Resume Intelligence & Tailoring Engine CLI.",
    no_args_is_help=True,
)
console = Console()


@cli.command("init-db")
def cmd_init_db() -> None:
    """Initialize the SQLite database schema."""
    db_path = init_db()
    console.print(f"[green]Initialized SQLite database at:[/green] {db_path}")


@cli.command("ingest")
def cmd_ingest(
    limit: Optional[int] = typer.Option(
        None, "--limit", "-n", help="Maximum number of new resumes to ingest in this run."
    ),
    input_dir: Optional[Path] = typer.Option(
        None, "--input-dir", "-i", help="Override RESUMES_RAW_DIR input folder."
    ),
    provider: Optional[str] = typer.Option(
        None, "--provider", "-p", help="Override LLM_PROVIDER (gemini, openai, ollama)."
    ),
) -> None:
    """Phase 1: Scan RESUMES_RAW_DIR, extract structured resume JSON, and checkpoint to SQLite."""
    target = input_dir or settings.resumes_raw_dir
    console.print(f"[cyan]Scanning for resumes in:[/cyan] {target}")
    summary = ingest_resumes(input_dir=target, limit=limit, provider=provider)

    table = Table(title="Ingestion Summary")
    table.add_column("Metric", style="bold")
    table.add_column("Count", justify="right")
    table.add_row("Total PDF/DOCX files found", str(summary.total_files_scanned))
    table.add_row("Skipped (.pdf/.docx stem pairs)", str(summary.skipped_stem_pairs))
    table.add_row("Skipped (non-resume / <150 words)", str(summary.skipped_non_resume))
    table.add_row("Skipped (already ingested)", str(summary.skipped_already_ingested))
    table.add_row("Skipped (text-hash duplicates)", str(summary.skipped_text_duplicates))
    table.add_row("Newly ingested", str(summary.newly_ingested))
    table.add_row("Failed", str(len(summary.failed_files)))
    console.print(table)

    if summary.failed_files:
        console.print("[red]Failed files:[/red]")
        for fname, err in summary.failed_files:
            console.print(f"  • {fname}: {err}")


@cli.command("consolidate")
def cmd_consolidate(
    threshold: Optional[float] = typer.Option(
        None, "--threshold", "-t", help="Cosine similarity threshold for bullet deduplication."
    ),
    skip_llm_reconcile: bool = typer.Option(
        False, "--skip-llm-reconcile", help="Skip LLM entity/bullet reconciliation calls."
    ),
    offline_cleanup: bool = typer.Option(
        False, "--offline-cleanup", help="Purge placeholders, merge entity aliases offline, and sync SQLite."
    ),
    provider: Optional[str] = typer.Option(
        None, "--provider", "-p", help="Override LLM_PROVIDER (gemini, openai, ollama)."
    ),
) -> None:
    """Phase 2: Merge entities, deduplicate bullets within entities, and export master_profile.json."""
    if offline_cleanup:
        console.print("[cyan]Running offline alias cleanup & SQLite sync (zero API calls)...[/cyan]")
        summary = offline_cleanup_master_graph()
    else:
        console.print("[cyan]Consolidating Master Career Graph...[/cyan]")
        summary = consolidate_master_graph(
            similarity_threshold=threshold,
            skip_llm_reconcile=skip_llm_reconcile,
            provider=provider,
        )

    table = Table(title="Consolidation Summary")
    table.add_column("Metric", style="bold")
    table.add_column("Value", justify="right")
    table.add_row("Files processed", str(summary.total_files_processed))
    table.add_row("Entities (before -> after)", f"{summary.entities_before} -> {summary.entities_after}")
    table.add_row("Entities merged", str(summary.entities_merged))
    table.add_row(
        "Bullets (raw -> canonical / variants)",
        f"{summary.bullets_before} -> {summary.bullets_canonical_after} / {summary.bullet_variants_total}",
    )
    table.add_row("Master profile exported", summary.master_profile_path)
    console.print(table)

    if summary.conflicts:
        console.print(f"\n[yellow]Flagged {len(summary.conflicts)} date/title conflict(s) for review:[/yellow]")
        for conflict in summary.conflicts:
            console.print(f"  ! {conflict}")
    else:
        console.print("\n[green]No date/title conflicts detected.[/green]")


@cli.command("status")
def cmd_status() -> None:
    """Show current counts in the SQLite Master Career Graph."""
    init_db()
    with db_session() as conn:
        files_cnt = conn.execute("SELECT COUNT(*) FROM ingested_files").fetchone()[0]
        ent_cnt = conn.execute("SELECT COUNT(*) FROM entities").fetchone()[0]
        canon_cnt = conn.execute(
            "SELECT COUNT(*) FROM bullet_variants WHERE is_canonical = 1"
        ).fetchone()[0]
        var_cnt = conn.execute("SELECT COUNT(*) FROM bullet_variants").fetchone()[0]
        skills_cnt = conn.execute("SELECT COUNT(*) FROM skills").fetchone()[0]

    table = Table(title="Master Career Graph Status")
    table.add_column("Table / Metric", style="bold")
    table.add_column("Count", justify="right")
    table.add_row("Ingested files", str(files_cnt))
    table.add_row("Canonical entities", str(ent_cnt))
    table.add_row("Canonical bullets", str(canon_cnt))
    table.add_row("Total bullet variants", str(var_cnt))
    table.add_row("Skills", str(skills_cnt))
    console.print(table)


@cli.command("sync-master")
def cmd_sync_master() -> None:
    """Sync edited/locked data/master_profile.json back into SQLite (zero API calls)."""
    ents, canons, variants = sync_master_to_sqlite()
    console.print(
        f"[green]Synced master_profile.json -> SQLite:[/green] "
        f"{ents} entities, {canons} canonical bullets, {variants} total variants."
    )


@cli.command("tailor")
def cmd_tailor(
    jd_file: Optional[Path] = typer.Option(
        None, "--jd-file", "-f", help="Path to a text/markdown file containing the Job Description."
    ),
    jd_text: Optional[str] = typer.Option(
        None, "--jd-text", "-j", help="Raw Job Description text."
    ),
    out_pdf: Optional[Path] = typer.Option(
        None, "--out", "-o", help="Output PDF path (defaults to output/Tailored_<Role>.pdf)."
    ),
    offline: bool = typer.Option(
        False, "--offline", help="Use deterministic keyword matching without calling an LLM API."
    ),
    provider: Optional[str] = typer.Option(
        None, "--provider", "-p", help="Override LLM_PROVIDER (gemini, openai, ollama)."
    ),
) -> None:
    """Phase 3 & 4: Tailor a 1-page ATS-friendly PDF resume for a Job Description."""
    if jd_file is not None:
        raw_jd = jd_file.read_text(encoding="utf-8")
    elif jd_text is not None:
        raw_jd = jd_text
    else:
        raise typer.BadParameter("Provide either --jd-file or --jd-text.")

    console.print("[cyan]Analyzing JD and selecting grounded experiences...[/cyan]")
    tailored = tailor_resume(raw_jd, provider=provider, use_llm=not offline)

    console.print("[cyan]Rendering 1-page ATS PDF (Playwright) + DOCX (python-docx)...[/cyan]")
    pdf_path, docx_path, report_path, report = render_and_audit(tailored, output_pdf_path=out_pdf)

    table = Table(title="Tailored Resume Audit")
    table.add_column("Metric", style="bold")
    table.add_column("Value")
    table.add_row("Target Role", report.target_role)
    table.add_row("PDF Output", str(pdf_path))
    table.add_row("DOCX Output", str(docx_path))
    table.add_row("Match Report", str(report_path))
    table.add_row("Page Count", str(report.page_count))
    table.add_row("Page Fill", f"{report.page_fill_pct}%")
    table.add_row(
        "Auto-Fit Spacing",
        f"line_height={report.line_height}, para_gap={report.para_gap_pt}pt, section_gap={report.section_gap_pt}pt",
    )
    table.add_row("Trimmed Bullets", str(report.trimmed_bullets_count))
    table.add_row("ATS Keyword Coverage", f"{report.ats_keyword_coverage_pct}%")
    table.add_row("Matched Keywords", ", ".join(report.matched_keywords) or "None")
    table.add_row("Missing JD Skills", ", ".join(report.missing_skills_from_jd) or "None")
    console.print(table)


if __name__ == "__main__":
    cli()

