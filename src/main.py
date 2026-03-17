"""Ailsa Lead Hunter - CLI orchestrator.

Runs the 3-stage lead generation pipeline:
1. Discovery: DuckDuckGo search for companies
2. Analysis: browser-use + Gemini visits each website
3. Scoring: Gemini scores and generates call prep

Usage:
    # Run a built-in sector
    uv run python -m src.main --sector "Whisky & Distillery"
    uv run python -m src.main --sector "Food & Beverage" --max-leads 10
    uv run python -m src.main --all
    uv run python -m src.main --list-sectors

    # Create a custom lead generator
    uv run python -m src.main create
    uv run python -m src.main create --name "Renewables" --queries "wind farm Scotland" "solar farm Scotland"

    # Run a saved generator
    uv run python -m src.main run-generator output/generators/renewables.json

    # List saved generators
    uv run python -m src.main list-generators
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
from .generator import LeadGenerator, create_generator_interactive, list_saved_generators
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

    gen = LeadGenerator(
        name=sector,
        queries=config["queries"],
        equipment_keywords=config["equipment_keywords"],
    )
    return await gen.run(max_leads=max_leads, output_dir=output_dir)


def _cmd_create(args) -> None:
    """Handle the 'create' subcommand."""
    if args.name and args.queries:
        # Non-interactive creation
        keywords = []
        if args.keywords:
            keywords = [kw.strip() for kw in args.keywords.split(",") if kw.strip()]

        gen = LeadGenerator(
            name=args.name,
            queries=args.queries,
            equipment_keywords=keywords,
            description=args.description or "",
            region=args.region or "Scotland",
        )

        # Save the generator config
        safe_name = args.name.replace(" ", "_").replace("&", "and").lower()
        save_dir = args.save_dir or "output/generators"
        save_path = f"{save_dir}/{safe_name}.json"
        gen.save(save_path)

        print(f"\nCreated lead generator: {gen}")
        print(f"Saved to: {save_path}")

        if args.run:
            print("\nRunning generator...")
            asyncio.run(gen.run(max_leads=args.max_leads, output_dir=args.output))
    else:
        # Interactive creation
        gen = create_generator_interactive()

        if args.run:
            print("\nRunning generator...")
            asyncio.run(gen.run(max_leads=args.max_leads, output_dir=args.output))


def _cmd_run_generator(args) -> None:
    """Handle the 'run-generator' subcommand."""
    filepath = args.config_file
    if not Path(filepath).exists():
        print(f"Error: Config file not found: {filepath}")
        return

    gen = LeadGenerator.load(filepath)
    print(f"Loaded generator: {gen}")
    asyncio.run(gen.run(max_leads=args.max_leads, output_dir=args.output))


def _cmd_list_generators(args) -> None:
    """Handle the 'list-generators' subcommand."""
    gen_dir = args.directory or "output/generators"
    generators = list_saved_generators(gen_dir)

    if not generators:
        print(f"No saved generators found in {gen_dir}/")
        print("Create one with: uv run python -m src.main create")
        return

    print(f"\nSaved generators ({gen_dir}/):")
    print("-" * 50)
    for g in generators:
        queries_count = len(g.get("queries", []))
        keywords_count = len(g.get("equipment_keywords", []))
        desc = g.get("description", "")
        desc_str = f" — {desc}" if desc else ""
        print(f"  {g['name']}{desc_str}")
        print(f"    Queries: {queries_count} | Keywords: {keywords_count}")
        print(f"    File: {g['_filepath']}")
        print()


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
  # Built-in sectors
  uv run python -m src.main --sector "Whisky & Distillery"
  uv run python -m src.main --all

  # Custom lead generators
  uv run python -m src.main create
  uv run python -m src.main create --name "Renewables" --queries "wind farm Scotland" --keywords "turbine,inverter" --run
  uv run python -m src.main run-generator output/generators/renewables.json
  uv run python -m src.main list-generators
        """,
    )

    subparsers = parser.add_subparsers(dest="command", help="Commands")

    # --- 'create' subcommand ---
    create_parser = subparsers.add_parser(
        "create",
        help="Create a new custom lead generator",
    )
    create_parser.add_argument(
        "--name", type=str, help="Generator name (required for non-interactive mode)"
    )
    create_parser.add_argument(
        "--queries", nargs="+", help="Search queries (required for non-interactive mode)"
    )
    create_parser.add_argument(
        "--keywords", type=str, help="Comma-separated equipment keywords"
    )
    create_parser.add_argument(
        "--description", type=str, help="Description of the generator"
    )
    create_parser.add_argument(
        "--region", type=str, default="Scotland", help="Target region (default: Scotland)"
    )
    create_parser.add_argument(
        "--save-dir", type=str, default="output/generators",
        help="Directory to save the generator config (default: output/generators/)"
    )
    create_parser.add_argument(
        "--run", action="store_true", help="Run the generator immediately after creating it"
    )
    create_parser.add_argument(
        "--max-leads", type=int, default=MAX_LEADS_PER_RUN,
        help=f"Maximum leads (default: {MAX_LEADS_PER_RUN})"
    )
    create_parser.add_argument(
        "--output", type=str, default="output", help="Output directory for results"
    )

    # --- 'run-generator' subcommand ---
    run_gen_parser = subparsers.add_parser(
        "run-generator",
        help="Run a saved lead generator config",
    )
    run_gen_parser.add_argument(
        "config_file", type=str, help="Path to the generator JSON config file"
    )
    run_gen_parser.add_argument(
        "--max-leads", type=int, default=MAX_LEADS_PER_RUN,
        help=f"Maximum leads (default: {MAX_LEADS_PER_RUN})"
    )
    run_gen_parser.add_argument(
        "--output", type=str, default="output", help="Output directory for results"
    )

    # --- 'list-generators' subcommand ---
    list_gen_parser = subparsers.add_parser(
        "list-generators",
        help="List saved lead generator configs",
    )
    list_gen_parser.add_argument(
        "--directory", type=str, default="output/generators",
        help="Directory to scan (default: output/generators/)"
    )

    # --- Original flags (backwards compatible) ---
    parser.add_argument(
        "--sector",
        type=str,
        help="Industry sector to search (use --list-sectors to see options)",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run all built-in sectors",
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
        help="List available built-in sectors and exit",
    )

    args = parser.parse_args()

    # Handle subcommands
    if args.command == "create":
        _cmd_create(args)
        return
    elif args.command == "run-generator":
        _cmd_run_generator(args)
        return
    elif args.command == "list-generators":
        _cmd_list_generators(args)
        return

    # Handle original flag-based interface
    if args.list_sectors:
        print("Available built-in sectors:")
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
