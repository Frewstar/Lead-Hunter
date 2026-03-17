"""Lead Hunter - AI-powered lead generation for any business.

Runs the 3-stage lead generation pipeline:
1. Discovery: DuckDuckGo search + Google Maps + LinkedIn
2. Analysis: Crawl4AI / browser-use + Gemini visits each website
3. Scoring: Gemini scores and generates call prep

Configurable via business profiles — works for condition monitoring,
IT services, telecoms, or any B2B sales team.

Usage:
    # "I'm going to Glasgow — find me leads"
    uv run python -m src.main --profile profiles/ailsa_condition_monitoring.json --location Glasgow
    uv run python -m src.main --profile profiles/ailsa_condition_monitoring.json --location Montrose --sector "Whisky & Distillery"
    uv run python -m src.main --profile profiles/it_managed_services.json --location Edinburgh --max-leads 15

    # Run by sector (nationwide)
    uv run python -m src.main --profile profiles/ailsa_condition_monitoring.json --sector "Whisky & Distillery"
    uv run python -m src.main --profile profiles/it_managed_services.json --all

    # List available profiles and their sectors
    uv run python -m src.main --list-profiles
    uv run python -m src.main --profile profiles/ailsa_condition_monitoring.json --list-sectors

    # Custom lead generators
    uv run python -m src.main create --profile profiles/it_managed_services.json
    uv run python -m src.main run-generator output/generators/renewables.json
"""

import argparse
import asyncio
from pathlib import Path

from dotenv import load_dotenv

from .config import MAX_LEADS_PER_RUN
from .export import export_csv, export_call_sheet, generate_email_draft
from .checkpoint import Checkpoint, find_checkpoint
from .generator import LeadGenerator, create_generator_interactive, list_saved_generators, run_location_pipeline
from .profile import (
    BusinessProfile,
    load_profile,
    list_profiles,
    get_profile_sector_config,
    get_profile_sectors,
)
from .utils import logger, load_results


def _load_profile_or_exit(args) -> BusinessProfile:
    """Load the profile from args, or exit with an error."""
    if not args.profile:
        print("Error: --profile is required. Specify a business profile JSON file.")
        print("\nAvailable profiles:")
        for p in list_profiles():
            print(f"  --profile {p['filepath']}  ({p['name']})")
        if not list_profiles():
            print("  No profiles found in profiles/ directory.")
            print("  See profiles/ for examples.")
        raise SystemExit(1)

    try:
        return load_profile(args.profile)
    except FileNotFoundError:
        print(f"Error: Profile not found: {args.profile}")
        raise SystemExit(1)


async def run_pipeline(
    sector: str,
    profile: BusinessProfile,
    max_leads: int = MAX_LEADS_PER_RUN,
    output_dir: str = "output",
    min_score: int = 1,
):
    """Run the full lead generation pipeline for a sector using a profile."""
    config = get_profile_sector_config(profile, sector)
    if not config:
        available = ", ".join(get_profile_sectors(profile))
        raise ValueError(
            f"Unknown sector: '{sector}'. "
            f"Available in this profile: {available}"
        )

    gen = LeadGenerator(
        name=config.sector,
        queries=config.queries,
        equipment_keywords=config.target_keywords,
        region=profile.target_region,
        profile=profile,
    )
    return await gen.run(max_leads=max_leads, output_dir=output_dir, min_score=min_score)


def _cmd_create(args) -> None:
    """Handle the 'create' subcommand."""
    profile = None
    if args.profile:
        try:
            profile = load_profile(args.profile)
        except FileNotFoundError:
            print(f"Warning: Profile not found: {args.profile}")

    if args.name and args.queries:
        keywords = []
        if args.keywords:
            keywords = [kw.strip() for kw in args.keywords.split(",") if kw.strip()]

        gen = LeadGenerator(
            name=args.name,
            queries=args.queries,
            equipment_keywords=keywords,
            description=args.description or "",
            region=args.region or "Scotland",
            profile=profile,
            profile_path=args.profile,
        )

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
        gen = create_generator_interactive(profile=profile)

        if args.run:
            print("\nRunning generator...")
            asyncio.run(gen.run(max_leads=args.max_leads, output_dir=args.output))


def _cmd_run_generator(args) -> None:
    """Handle the 'run-generator' subcommand."""
    filepath = args.config_file
    if not Path(filepath).exists():
        print(f"Error: Config file not found: {filepath}")
        return

    profile = None
    if args.profile:
        try:
            profile = load_profile(args.profile)
        except FileNotFoundError:
            print(f"Warning: Profile not found: {args.profile}")

    gen = LeadGenerator.load(filepath, profile=profile)
    print(f"Loaded generator: {gen}")
    asyncio.run(gen.run(
        max_leads=args.max_leads,
        output_dir=args.output,
        min_score=args.min_score,
    ))


def _cmd_export_emails(args) -> None:
    """Handle the 'export-emails' subcommand — generate email drafts from results."""
    filepath = args.results_file
    if not Path(filepath).exists():
        print(f"Error: Results file not found: {filepath}")
        return

    profile = None
    if args.profile:
        try:
            profile = load_profile(args.profile)
        except FileNotFoundError:
            print(f"Warning: Profile not found: {args.profile}")

    run = load_results(filepath)
    min_score = args.min_score

    qualified = [l for l in run.leads if l.score.overall_score >= min_score]
    if not qualified:
        print(f"No leads with score >= {min_score} found.")
        return

    output_path = Path(args.output)
    output_path.mkdir(parents=True, exist_ok=True)

    safe_config = run.search_config.replace(" ", "_").replace("&", "and").lower()
    email_file = output_path / f"emails_{safe_config}_{run.run_id}.txt"

    with open(email_file, "w", encoding="utf-8") as f:
        for i, lead in enumerate(qualified, 1):
            f.write(f"{'=' * 70}\n")
            f.write(f"EMAIL #{i} — {lead.company_name} (Score: {lead.score.overall_score}/5)\n")
            f.write(f"{'=' * 70}\n\n")
            f.write(generate_email_draft(lead, profile=profile))
            f.write("\n\n")

    print(f"Generated {len(qualified)} email drafts -> {email_file}")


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
        profile_str = f" [profile: {g['profile_path']}]" if g.get("profile_path") else ""
        print(f"  {g['name']}{desc_str}{profile_str}")
        print(f"    Queries: {queries_count} | Keywords: {keywords_count}")
        print(f"    File: {g['_filepath']}")
        print()


def main():
    """CLI entry point."""
    # Load .env from the lead-hunter directory
    env_path = Path(__file__).parent.parent / ".env"
    load_dotenv(env_path)

    parser = argparse.ArgumentParser(
        description="Lead Hunter - AI-powered lead generation for any business",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # "I'm going to Glasgow — find me leads"
  uv run python -m src.main --profile profiles/ailsa_condition_monitoring.json --location Glasgow
  uv run python -m src.main --profile profiles/ailsa_condition_monitoring.json --location Montrose --sector "Whisky & Distillery"
  uv run python -m src.main --profile profiles/it_managed_services.json --location Edinburgh --max-leads 15

  # Run by sector (nationwide)
  uv run python -m src.main --profile profiles/ailsa_condition_monitoring.json --sector "Whisky & Distillery"
  uv run python -m src.main --profile profiles/it_managed_services.json --all --max-leads 10

  # List profiles and sectors
  uv run python -m src.main --list-profiles
  uv run python -m src.main --profile profiles/ailsa_condition_monitoring.json --list-sectors

  # Resume a cancelled/crashed search
  uv run python -m src.main --profile profiles/ailsa_condition_monitoring.json --resume

  # Custom lead generators
  uv run python -m src.main create --profile profiles/it_managed_services.json
  uv run python -m src.main run-generator output/generators/renewables.json
        """,
    )

    subparsers = parser.add_subparsers(dest="command", help="Commands")

    # --- Global --profile argument ---
    parser.add_argument(
        "--profile",
        type=str,
        help="Path to a business profile JSON file (e.g. profiles/ailsa_condition_monitoring.json)",
    )

    # --- 'create' subcommand ---
    create_parser = subparsers.add_parser(
        "create",
        help="Create a new custom lead generator",
    )
    create_parser.add_argument("--profile", type=str, help="Business profile JSON file")
    create_parser.add_argument(
        "--name", type=str, help="Generator name (required for non-interactive mode)"
    )
    create_parser.add_argument(
        "--queries", nargs="+", help="Search queries (required for non-interactive mode)"
    )
    create_parser.add_argument(
        "--keywords", type=str, help="Comma-separated target keywords"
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
    run_gen_parser.add_argument("--profile", type=str, help="Business profile JSON file")
    run_gen_parser.add_argument(
        "config_file", type=str, help="Path to the generator JSON config file"
    )
    run_gen_parser.add_argument(
        "--max-leads", type=int, default=MAX_LEADS_PER_RUN,
        help=f"Maximum leads (default: {MAX_LEADS_PER_RUN})"
    )
    run_gen_parser.add_argument(
        "--min-score", type=int, default=1, choices=[1, 2, 3, 4, 5],
        help="Minimum score for call sheet export (default: 1)"
    )
    run_gen_parser.add_argument(
        "--output", type=str, default="output", help="Output directory for results"
    )

    # --- 'export-emails' subcommand ---
    email_parser = subparsers.add_parser(
        "export-emails",
        help="Generate cold email drafts from a previous run's results",
    )
    email_parser.add_argument("--profile", type=str, help="Business profile JSON file")
    email_parser.add_argument(
        "results_file", type=str, help="Path to a leads JSON results file"
    )
    email_parser.add_argument(
        "--min-score", type=int, default=3, choices=[1, 2, 3, 4, 5],
        help="Minimum score to generate emails for (default: 3)"
    )
    email_parser.add_argument(
        "--output", type=str, default="output", help="Output directory"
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

    # --- Original flags ---
    parser.add_argument(
        "--location",
        type=str,
        help="City/town to find leads near (e.g. Glasgow, Montrose, Aberdeen). "
             "Searches all sectors unless --sector is also specified.",
    )
    parser.add_argument(
        "--sector",
        type=str,
        help="Industry sector to search (use --list-sectors to see options). "
             "Can be combined with --location to target a specific sector in a city.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run all sectors in the profile",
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
        "--min-score",
        type=int,
        default=1,
        choices=[1, 2, 3, 4, 5],
        help="Minimum score for call sheet export (default: 1)",
    )
    parser.add_argument(
        "--list-sectors",
        action="store_true",
        help="List available sectors for the loaded profile",
    )
    parser.add_argument(
        "--list-profiles",
        action="store_true",
        help="List available business profiles",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume a cancelled/crashed run from its checkpoint",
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
    elif args.command == "export-emails":
        _cmd_export_emails(args)
        return

    # Handle --list-profiles
    if args.list_profiles:
        profiles = list_profiles()
        if not profiles:
            print("No profiles found in profiles/ directory.")
            return
        print("\nAvailable business profiles:")
        print("-" * 60)
        for p in profiles:
            print(f"  {p['name']}")
            print(f"    {p['description']}")
            print(f"    Sectors: {p['sectors']}")
            print(f"    File: {p['filepath']}")
            print()
        return

    # Handle --list-sectors (requires profile)
    if args.list_sectors:
        profile = _load_profile_or_exit(args)
        sectors = get_profile_sectors(profile)
        print(f"\nSectors in {profile.business_name} profile:")
        for sector_name in sectors:
            config = get_profile_sector_config(profile, sector_name)
            print(f"  - {sector_name} ({len(config.queries)} queries, {len(config.target_keywords)} keywords)")
        return

    # Handle --resume
    if args.resume:
        cp_path = find_checkpoint(args.output)
        if not cp_path:
            print(f"No checkpoint found in {args.output}/. Nothing to resume.")
            return

        cp = Checkpoint.load(cp_path)
        logger.info(f"Found checkpoint: {cp.search_config} (run {cp.run_id}, stage: {cp.stage})")
        logger.info(f"  Discovered: {len(cp.discovered_companies)} companies")
        logger.info(f"  Analyzed: {len(cp.analyzed_leads)} leads")
        logger.info(f"  Scored: {len(cp.scored_leads)} leads")

        profile = _load_profile_or_exit(args)

        # Check if it's a location pipeline (has location in data)
        if cp.data.get("location"):
            try:
                asyncio.run(
                    run_location_pipeline(
                        location=cp.data["location"],
                        profile=profile,
                        sectors=cp.data.get("sectors") or None,
                        max_leads=args.max_leads,
                        output_dir=args.output,
                        min_score=args.min_score,
                        resume_checkpoint=cp,
                    )
                )
            except Exception as e:
                logger.error(f"Resume failed: {e}")
        else:
            # It's a regular generator run — rebuild and resume
            gen = LeadGenerator(
                name=cp.search_config,
                queries=["(resumed)"],  # Not used — discovery is already done
                profile=profile,
            )
            try:
                asyncio.run(
                    gen.run(
                        max_leads=args.max_leads,
                        output_dir=args.output,
                        min_score=args.min_score,
                        resume_checkpoint=cp,
                    )
                )
            except Exception as e:
                logger.error(f"Resume failed: {e}")
        return

    # Handle --location (requires profile)
    if args.location:
        profile = _load_profile_or_exit(args)

        # If --sector is also specified, only search that sector in the location
        sectors = [args.sector] if args.sector else None

        try:
            asyncio.run(
                run_location_pipeline(
                    location=args.location,
                    profile=profile,
                    sectors=sectors,
                    max_leads=args.max_leads,
                    output_dir=args.output,
                    min_score=args.min_score,
                )
            )
        except Exception as e:
            logger.error(f"Location pipeline failed for {args.location}: {e}")
        return

    # Handle --sector or --all (requires profile)
    if args.all or args.sector:
        profile = _load_profile_or_exit(args)

        if args.all:
            sectors = get_profile_sectors(profile)
        else:
            sectors = [args.sector]

        for sector in sectors:
            try:
                asyncio.run(
                    run_pipeline(
                        sector=sector,
                        profile=profile,
                        max_leads=args.max_leads,
                        output_dir=args.output,
                        min_score=args.min_score,
                    )
                )
            except Exception as e:
                logger.error(f"Pipeline failed for {sector}: {e}")
                continue
        return

    parser.print_help()


if __name__ == "__main__":
    main()
