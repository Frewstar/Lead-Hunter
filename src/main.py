"""Ailsa Lead Hunter - CLI orchestrator.

Runs the 3-stage lead generation pipeline:
1. Discovery: DuckDuckGo search for companies
2. Analysis: browser-use + Gemini visits each website
3. Scoring: Gemini scores and generates call prep

Usage:
    uv run python -m src.main --sector "Whisky & Distillery"
    uv run python -m src.main --sector "Food & Beverage" --max-leads 10
    uv run python -m src.main --all
    uv run python -m src.main --list-sectors
"""

import argparse
import asyncio
import uuid
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

from .config import (
    SEARCH_CONFIGS,
    DELAY_BETWEEN_SITE_VISITS,
    MAX_LEADS_PER_RUN,
    get_sector_config,
    get_all_sectors,
)
from .models import SearchRun
from .search import discover_companies
from .analyze import analyze_company
from .score import score_lead
from .utils import logger, rate_limit, save_results


async def run_pipeline(
    sector: str,
    max_leads: int = MAX_LEADS_PER_RUN,
    output_dir: str = "output",
) -> SearchRun:
    """Run the full lead generation pipeline for a sector.

    Args:
        sector: Industry sector name (must match config)
        max_leads: Maximum leads to generate
        output_dir: Directory for JSON output

    Returns:
        SearchRun with all leads
    """
    config = get_sector_config(sector)
    if not config:
        raise ValueError(
            f"Unknown sector: '{sector}'. "
            f"Available: {', '.join(get_all_sectors())}"
        )

    run = SearchRun(
        run_id=str(uuid.uuid4())[:8],
        search_config=sector,
        started_at=datetime.now().isoformat(),
    )

    logger.info(f"{'=' * 60}")
    logger.info(f"AILSA LEAD HUNTER - {sector}")
    logger.info(f"Max leads: {max_leads}")
    logger.info(f"{'=' * 60}")

    # Stage 1: Discovery
    logger.info(f"\n--- STAGE 1: DISCOVERY ---")
    queries = config["queries"]
    companies = await discover_companies(queries, max_per_query=10)
    run.total_companies_found = len(companies)

    if not companies:
        logger.warning("No companies found. Try different search queries.")
        run.completed_at = datetime.now().isoformat()
        save_results(run, output_dir)
        return run

    # Cap to max_leads
    companies = companies[:max_leads]
    logger.info(f"Proceeding to analyze {len(companies)} companies")

    # Stage 2: Analysis
    logger.info(f"\n--- STAGE 2: ANALYSIS ---")
    leads = []
    for i, company in enumerate(companies):
        if i > 0:
            await rate_limit(DELAY_BETWEEN_SITE_VISITS, "between site visits")

        logger.info(f"\n[{i + 1}/{len(companies)}] {company['name']}")
        lead = await analyze_company(
            company,
            sector=sector,
            equipment_keywords=config["equipment_keywords"],
        )
        if lead:
            leads.append(lead)

    run.total_companies_analyzed = len(leads)
    logger.info(f"\nAnalyzed {len(leads)} of {len(companies)} companies successfully")

    if not leads:
        logger.warning("No leads generated from analysis.")
        run.completed_at = datetime.now().isoformat()
        save_results(run, output_dir)
        return run

    # Stage 3: Scoring
    logger.info(f"\n--- STAGE 3: SCORING ---")
    for i, lead in enumerate(leads):
        logger.info(f"Scoring [{i + 1}/{len(leads)}]: {lead.company_name}")
        lead = await score_lead(lead)

    # Sort by overall score descending
    leads.sort(key=lambda l: l.score.overall_score, reverse=True)

    run.leads = leads
    run.completed_at = datetime.now().isoformat()

    # Save results
    filepath = save_results(run, output_dir)

    # Print summary
    _print_summary(run)

    return run


def _print_summary(run: SearchRun) -> None:
    """Print a summary of the search run."""
    logger.info(f"\n{'=' * 60}")
    logger.info(f"RESULTS SUMMARY - {run.search_config}")
    logger.info(f"{'=' * 60}")
    logger.info(f"Companies found: {run.total_companies_found}")
    logger.info(f"Companies analyzed: {run.total_companies_analyzed}")
    logger.info(f"Total leads: {len(run.leads)}")

    # Score distribution
    score_counts = {5: 0, 4: 0, 3: 0, 2: 0, 1: 0}
    for lead in run.leads:
        score_counts[lead.score.overall_score] += 1

    logger.info(f"\nScore distribution:")
    for score in [5, 4, 3, 2, 1]:
        stars = "*" * score
        count = score_counts[score]
        if count > 0:
            logger.info(f"  {stars:<5} ({score}/5): {count} leads")

    # Top leads
    hot_leads = [l for l in run.leads if l.score.overall_score >= 4]
    if hot_leads:
        logger.info(f"\nHOT LEADS (score 4+):")
        for lead in hot_leads:
            contact = ""
            if lead.decision_makers:
                dm = lead.decision_makers[0]
                contact = f" | Contact: {dm.name} ({dm.job_title})"
            logger.info(
                f"  [{lead.score.overall_score}/5] {lead.company_name} "
                f"- {lead.location or 'Scotland'}{contact}"
            )


def main():
    """CLI entry point."""
    # Load .env from the lead-hunter directory
    env_path = Path(__file__).parent.parent / ".env"
    load_dotenv(env_path)

    parser = argparse.ArgumentParser(
        description="Ailsa Lead Hunter - AI-powered lead generation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  uv run python -m src.main --sector "Whisky & Distillery"
  uv run python -m src.main --sector "Food & Beverage" --max-leads 10
  uv run python -m src.main --all
  uv run python -m src.main --list-sectors
        """,
    )
    parser.add_argument(
        "--sector",
        type=str,
        help="Industry sector to search (use --list-sectors to see options)",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run all sectors",
    )
    parser.add_argument(
        "--max-leads",
        type=int,
        default=MAX_LEADS_PER_RUN,
        help=f"Maximum leads per sector (default: {MAX_LEADS_PER_RUN})",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="output",
        help="Output directory (default: output/)",
    )
    parser.add_argument(
        "--list-sectors",
        action="store_true",
        help="List available sectors and exit",
    )

    args = parser.parse_args()

    if args.list_sectors:
        print("Available sectors:")
        for sector in get_all_sectors():
            config = get_sector_config(sector)
            print(f"  - {sector} ({len(config['queries'])} search queries)")
        return

    if args.all:
        sectors = get_all_sectors()
    elif args.sector:
        sectors = [args.sector]
    else:
        parser.print_help()
        print("\nError: specify --sector or --all")
        return

    for sector in sectors:
        try:
            asyncio.run(
                run_pipeline(
                    sector=sector,
                    max_leads=args.max_leads,
                    output_dir=args.output,
                )
            )
        except Exception as e:
            logger.error(f"Pipeline failed for {sector}: {e}")
            continue


if __name__ == "__main__":
    main()
