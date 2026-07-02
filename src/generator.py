"""Lead Generator — create, save, load, and run custom lead generation configs.

Allows users to define their own sectors, search queries, and equipment keywords
beyond the built-in defaults, and persist them as reusable JSON configs.

Usage:
    # Create and run programmatically
    gen = LeadGenerator(
        name="Renewable Energy Scotland",
        queries=["wind farm Scotland", "solar farm Scotland"],
        equipment_keywords=["turbine", "inverter", "transformer"],
    )
    results = await gen.run(max_leads=10)

    # Save / load
    gen.save("output/generators/renewables.json")
    gen = LeadGenerator.load("output/generators/renewables.json")
"""

import json
import uuid
from datetime import datetime
from pathlib import Path

from .checkpoint import Checkpoint, find_checkpoint
from .config import DELAY_BETWEEN_SITE_VISITS, MAX_LEADS_PER_RUN, REGION_CODES
from .export import export_csv, export_call_sheet
from .models import SearchRun, CompanyLead, SkippedCompany
from .profile import BusinessProfile
from .search import discover_companies, discover_companies_by_location
from .analyze import analyze_company
from .score import score_lead
from .telegram_client import notify_progress
from .utils import logger, rate_limit, save_results, deduplicate_leads_across_runs

# How often (in leads) to send an interim Telegram progress ping.
PROGRESS_PING_INTERVAL = 3


class LeadGenerator:
    """A configurable lead generation pipeline.

    Encapsulates a sector name, search queries, and equipment keywords.
    Can be saved to / loaded from JSON for reuse.
    """

    def __init__(
        self,
        name: str,
        queries: list[str],
        equipment_keywords: list[str] | None = None,
        description: str = "",
        region: str = "Scotland",
        profile: BusinessProfile | None = None,
        profile_path: str | None = None,
    ):
        if not name:
            raise ValueError("Generator name is required")
        if not queries:
            raise ValueError("At least one search query is required")

        self.name = name
        self.queries = queries
        self.equipment_keywords = equipment_keywords or []
        self.description = description
        self.region = region
        self.profile = profile
        self.profile_path = profile_path
        self.created_at = datetime.now().isoformat()

    async def run(
        self,
        max_leads: int = MAX_LEADS_PER_RUN,
        output_dir: str = "output",
        min_score: int = 1,
        dedup: bool = True,
        resume_checkpoint: Checkpoint | None = None,
    ) -> SearchRun:
        """Run the full lead generation pipeline with this generator's config.

        Args:
            max_leads: Maximum number of leads to generate.
            output_dir: Directory for JSON output.
            min_score: Minimum score to include in exports (1-5).
            dedup: If True, skip companies already in previous runs.
            resume_checkpoint: If provided, resume from this checkpoint.

        Returns:
            SearchRun with all discovered, analyzed, and scored leads.
        """
        cp = resume_checkpoint
        resuming = cp is not None

        if resuming:
            run_id = cp.run_id
            started_at = cp.data["started_at"]
            logger.info(f"RESUMING from checkpoint (run {run_id}, stage: {cp.stage})")
        else:
            run_id = str(uuid.uuid4())[:8]
            started_at = datetime.now().isoformat()
            cp = Checkpoint(run_id, self.name, output_dir)

        run = SearchRun(
            run_id=run_id,
            search_config=self.name,
            started_at=started_at,
        )

        # Map region name to DuckDuckGo region code
        region_code = REGION_CODES.get(self.region, "uk-en")

        profile_name = self.profile.business_name if self.profile else "default"

        logger.info(f"{'=' * 60}")
        logger.info(f"LEAD GENERATOR — {self.name}")
        logger.info(f"Profile: {profile_name}")
        if self.description:
            logger.info(f"  {self.description}")
        logger.info(f"Region: {self.region} ({region_code})")
        logger.info(f"Queries: {len(self.queries)} | Max leads: {max_leads}")
        logger.info(f"{'=' * 60}")

        if not resuming:
            notify_progress(f"Starting: {max_leads} leads, {profile_name}, {self.name}")

        # Stage 1: Discovery
        if resuming and cp.stage != "init":
            companies = cp.discovered_companies
            logger.info(f"\n--- STAGE 1: DISCOVERY (resumed — {len(companies)} companies from checkpoint) ---")
        else:
            logger.info("\n--- STAGE 1: DISCOVERY ---")
            companies = await discover_companies(
                self.queries, max_per_query=10, region=region_code
            )
            companies = companies[:max_leads]
            cp.save_discovery(companies, started_at)

        run.total_companies_found = len(companies)

        if not companies:
            logger.warning("No companies found. Try different search queries.")
            run.completed_at = datetime.now().isoformat()
            save_results(run, output_dir)
            cp.mark_complete()
            return run

        logger.info(f"Proceeding to analyze {len(companies)} companies")

        # Stage 2: Analysis
        if resuming and cp.stage in ("analyzing", "scoring"):
            leads = [CompanyLead(**ld) for ld in cp.analyzed_leads]
            run.skipped = [SkippedCompany(**s) for s in cp.skipped]
            start_index = cp.next_analysis_index
            logger.info(f"\n--- STAGE 2: ANALYSIS (resuming from #{start_index + 1}/{len(companies)}) ---")
        else:
            leads = []
            start_index = 0
            logger.info("\n--- STAGE 2: ANALYSIS ---")

        # Only continue analysis if not already past it
        if cp.stage != "scoring":
            for i in range(start_index, len(companies)):
                company = companies[i]
                if i > 0:
                    await rate_limit(DELAY_BETWEEN_SITE_VISITS, "between site visits")

                logger.info(f"\n[{i + 1}/{len(companies)}] {company['name']}")
                lead = await analyze_company(
                    company,
                    sector=self.name,
                    equipment_keywords=self.equipment_keywords,
                    profile=self.profile,
                )
                if lead:
                    leads.append(lead)
                    cp.save_analyzed_lead(lead.model_dump(), i)
                else:
                    reason = company.get(
                        "_failure_reason",
                        "Analysis failed or returned no data",
                    )
                    skipped = SkippedCompany(
                        name=company["name"],
                        url=company["url"],
                        reason=reason,
                    )
                    run.skipped.append(skipped)
                    cp.save_skipped(skipped.model_dump())

                if (i + 1) % PROGRESS_PING_INTERVAL == 0:
                    notify_progress(f"Progress: {i + 1}/{len(companies)} analyzed")

        run.total_companies_analyzed = len(leads)
        logger.info(f"\nAnalyzed {len(leads)} of {len(companies)} companies successfully")

        if run.skipped:
            logger.info(f"Skipped {len(run.skipped)} companies (see output for details)")

        if not leads:
            logger.warning("No leads generated from analysis.")
            run.completed_at = datetime.now().isoformat()
            save_results(run, output_dir)
            cp.mark_complete()
            return run

        # Cross-run deduplication
        if dedup:
            leads = deduplicate_leads_across_runs(leads, output_dir)

        # Stage 3: Scoring
        if resuming and cp.stage == "scoring":
            scored_leads = [CompanyLead(**ld) for ld in cp.scored_leads]
            start_score = cp.next_scoring_index
            logger.info(f"\n--- STAGE 3: SCORING (resuming from #{start_score + 1}/{len(leads)}) ---")
        else:
            scored_leads = []
            start_score = 0
            logger.info("\n--- STAGE 3: SCORING ---")

        hot_count = sum(1 for l in scored_leads if l.score.overall_score >= 4)
        for i in range(start_score, len(leads)):
            lead = leads[i]
            logger.info(f"Scoring [{i + 1}/{len(leads)}]: {lead.company_name}")
            lead = await score_lead(lead, profile=self.profile)
            scored_leads.append(lead)
            cp.save_scored_lead(lead.model_dump(), i)

            if lead.score.overall_score >= 4:
                hot_count += 1
            if (i + 1) % PROGRESS_PING_INTERVAL == 0:
                notify_progress(
                    f"Progress: {i + 1}/{len(leads)} scored — {hot_count} scored 4+ so far"
                )

        scored_leads.sort(key=lambda l: l.score.overall_score, reverse=True)
        run.leads = scored_leads
        run.completed_at = datetime.now().isoformat()

        # Save results in multiple formats
        save_results(run, output_dir)
        export_csv(run, output_dir)
        export_call_sheet(run, output_dir, min_score=min_score)
        cp.mark_complete()

        _print_summary(run)

        return run

    def save(self, filepath: str) -> str:
        """Save this generator config to a JSON file."""
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)

        data = {
            "name": self.name,
            "queries": self.queries,
            "equipment_keywords": self.equipment_keywords,
            "description": self.description,
            "region": self.region,
            "profile_path": self.profile_path,
            "created_at": self.created_at,
        }

        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        logger.info(f"Generator config saved to {path}")
        return str(path)

    @classmethod
    def load(cls, filepath: str, profile: BusinessProfile | None = None) -> "LeadGenerator":
        """Load a generator config from a JSON file."""
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)

        profile_path = data.get("profile_path")

        # Load the profile if a path was saved and none was provided
        if profile is None and profile_path:
            from .profile import load_profile
            try:
                profile = load_profile(profile_path)
            except FileNotFoundError:
                logger.warning(f"Saved profile not found: {profile_path}")

        gen = cls(
            name=data["name"],
            queries=data["queries"],
            equipment_keywords=data.get("equipment_keywords", []),
            description=data.get("description", ""),
            region=data.get("region", "Scotland"),
            profile=profile,
            profile_path=profile_path,
        )
        gen.created_at = data.get("created_at", gen.created_at)
        return gen

    def to_dict(self) -> dict:
        """Return the generator config as a dictionary."""
        return {
            "name": self.name,
            "queries": self.queries,
            "equipment_keywords": self.equipment_keywords,
            "description": self.description,
            "region": self.region,
            "profile_path": self.profile_path,
            "created_at": self.created_at,
        }

    def __repr__(self) -> str:
        return (
            f"LeadGenerator(name={self.name!r}, "
            f"queries={len(self.queries)}, "
            f"keywords={len(self.equipment_keywords)})"
        )


def create_generator_interactive(profile: BusinessProfile | None = None) -> LeadGenerator:
    """Interactively create a new LeadGenerator via terminal prompts."""
    print("\n" + "=" * 60)
    print("  CREATE NEW LEAD GENERATOR")
    print("=" * 60)

    # Name
    name = ""
    while not name:
        name = input("\nGenerator name (e.g. 'Renewable Energy Scotland'): ").strip()
        if not name:
            print("  Name is required.")

    # Description
    description = input("Description (optional, press Enter to skip): ").strip()

    # Region
    region = input("Region (default: Scotland): ").strip() or "Scotland"

    # Queries
    print("\nEnter search queries (one per line, empty line to finish):")
    print("  Example: 'wind farm maintenance Scotland'")
    queries: list[str] = []
    while True:
        query = input(f"  Query {len(queries) + 1}: ").strip()
        if not query:
            if queries:
                break
            print("  At least one query is required.")
            continue
        queries.append(query)

    # Equipment keywords
    print("\nEnter target keywords (comma-separated, or press Enter to skip):")
    print("  Example: turbine, pump, compressor, motor, gearbox")
    keywords_input = input("  Keywords: ").strip()
    equipment_keywords = [
        kw.strip() for kw in keywords_input.split(",") if kw.strip()
    ]

    gen = LeadGenerator(
        name=name,
        queries=queries,
        equipment_keywords=equipment_keywords,
        description=description,
        region=region,
        profile=profile,
    )

    print(f"\nCreated: {gen}")
    print(f"  Queries: {len(queries)}")
    print(f"  Keywords: {len(equipment_keywords)}")

    # Offer to save
    save_path = input(
        "\nSave config? Enter path (or press Enter to skip): "
    ).strip()
    if save_path:
        gen.save(save_path)

    return gen


async def run_location_pipeline(
    location: str,
    profile: BusinessProfile,
    sectors: list[str] | None = None,
    max_leads: int = MAX_LEADS_PER_RUN,
    output_dir: str = "output",
    min_score: int = 1,
    resume_checkpoint: Checkpoint | None = None,
) -> SearchRun:
    """Run lead generation focused on a specific location.

    Saves progress after every step so cancelled runs can be resumed
    with --resume. Uses checkpoint files in the output directory.

    Usage:
        # "I'm going to Glasgow, find me leads"
        run = await run_location_pipeline("Glasgow", profile)

        # Resume a cancelled run
        run = await run_location_pipeline("Glasgow", profile, resume_checkpoint=cp)
    """
    from .profile import get_profile_sector_config, get_profile_sectors

    # Determine which sectors to search
    all_sector_names = get_profile_sectors(profile)
    if sectors:
        for s in sectors:
            if not get_profile_sector_config(profile, s):
                available = ", ".join(all_sector_names)
                raise ValueError(f"Unknown sector: '{s}'. Available: {available}")
        target_sectors = sectors
    else:
        target_sectors = all_sector_names

    cp = resume_checkpoint
    resuming = cp is not None

    if resuming:
        run_id = cp.run_id
        started_at = cp.data["started_at"]
        search_config = cp.search_config
        logger.info(f"RESUMING from checkpoint (run {run_id}, stage: {cp.stage})")
    else:
        run_id = str(uuid.uuid4())[:8]
        started_at = datetime.now().isoformat()
        search_config = f"{location} — {', '.join(target_sectors[:3])}{'...' if len(target_sectors) > 3 else ''}"
        cp = Checkpoint(run_id, search_config, output_dir)

    run = SearchRun(
        run_id=run_id,
        search_config=search_config,
        started_at=started_at,
    )

    region_code = REGION_CODES.get(profile.target_region, "uk-en")

    logger.info(f"{'=' * 60}")
    logger.info(f"LOCATION HUNT — {location}")
    logger.info(f"Profile: {profile.business_name}")
    logger.info(f"Sectors: {len(target_sectors)} — {', '.join(target_sectors)}")
    logger.info(f"Max leads: {max_leads}")
    logger.info(f"{'=' * 60}")

    if not resuming:
        notify_progress(f"Starting: {max_leads} leads, {profile.business_name}, {location}")

    # Stage 1: Discovery — search each sector in this location
    if resuming and cp.stage != "init":
        all_companies = cp.discovered_companies
        logger.info(f"\n--- STAGE 1: LOCATION DISCOVERY (resumed — {len(all_companies)} companies from checkpoint) ---")
    else:
        logger.info("\n--- STAGE 1: LOCATION DISCOVERY ---")
        all_companies: list[dict[str, str]] = []

        for sector_name in target_sectors:
            config = get_profile_sector_config(profile, sector_name)
            if not config:
                continue

            sector_keywords = []
            for q in config.queries:
                clean = q.lower()
                for remove in ["site:.co.uk", "site:.com", "site:.ac.uk",
                               "about us", "about", "contact", "company"]:
                    clean = clean.replace(remove, "")
                clean = clean.strip()
                if clean and clean != profile.target_region.lower():
                    sector_keywords.append(clean)

            sector_keywords.insert(0, sector_name.lower())

            companies = await discover_companies_by_location(
                location=location,
                sector_keywords=sector_keywords,
                sector_name=sector_name,
                max_results=max(5, max_leads // len(target_sectors)),
                region=region_code,
            )

            for c in companies:
                c["_sector"] = sector_name
                c["_keywords"] = config.target_keywords
            all_companies.extend(companies)

        from .utils import deduplicate_urls
        all_companies = deduplicate_urls(all_companies)
        all_companies = all_companies[:max_leads]

        # Save discovery checkpoint — this is where the 30 mins of work goes
        cp.save_discovery(all_companies, started_at, location, target_sectors)

    run.total_companies_found = len(all_companies)

    if not all_companies:
        logger.warning(f"No companies found near {location}. Try a larger city.")
        run.completed_at = datetime.now().isoformat()
        save_results(run, output_dir)
        cp.mark_complete()
        return run

    logger.info(f"\nFound {len(all_companies)} unique companies near {location}")

    # Stage 2: Analysis
    if resuming and cp.stage in ("analyzing", "scoring"):
        leads = [CompanyLead(**ld) for ld in cp.analyzed_leads]
        run.skipped = [SkippedCompany(**s) for s in cp.skipped]
        start_index = cp.next_analysis_index
        logger.info(f"\n--- STAGE 2: ANALYSIS (resuming from #{start_index + 1}/{len(all_companies)}) ---")
    else:
        leads = []
        start_index = 0
        logger.info("\n--- STAGE 2: ANALYSIS ---")

    if cp.stage != "scoring":
        for i in range(start_index, len(all_companies)):
            company = all_companies[i]
            if i > 0:
                await rate_limit(DELAY_BETWEEN_SITE_VISITS, "between site visits")

            sector = company.get("_sector", "General")
            keywords = company.get("_keywords", [])

            logger.info(f"\n[{i + 1}/{len(all_companies)}] {company['name']} ({sector})")
            lead = await analyze_company(
                company,
                sector=sector,
                equipment_keywords=keywords,
                profile=profile,
            )
            if lead:
                leads.append(lead)
                cp.save_analyzed_lead(lead.model_dump(), i)
            else:
                reason = company.get("_failure_reason", "Analysis failed or returned no data")
                skipped = SkippedCompany(
                    name=company["name"],
                    url=company["url"],
                    reason=reason,
                )
                run.skipped.append(skipped)
                cp.save_skipped(skipped.model_dump())

            if (i + 1) % PROGRESS_PING_INTERVAL == 0:
                notify_progress(f"Progress: {i + 1}/{len(all_companies)} analyzed")

    run.total_companies_analyzed = len(leads)
    logger.info(f"\nAnalyzed {len(leads)} of {len(all_companies)} companies")

    if not leads:
        logger.warning("No leads generated from analysis.")
        run.completed_at = datetime.now().isoformat()
        save_results(run, output_dir)
        cp.mark_complete()
        return run

    # Stage 3: Scoring
    if resuming and cp.stage == "scoring":
        scored_leads = [CompanyLead(**ld) for ld in cp.scored_leads]
        start_score = cp.next_scoring_index
        logger.info(f"\n--- STAGE 3: SCORING (resuming from #{start_score + 1}/{len(leads)}) ---")
    else:
        scored_leads = []
        start_score = 0
        logger.info("\n--- STAGE 3: SCORING ---")

    hot_count = sum(1 for l in scored_leads if l.score.overall_score >= 4)
    for i in range(start_score, len(leads)):
        lead = leads[i]
        logger.info(f"Scoring [{i + 1}/{len(leads)}]: {lead.company_name}")
        lead = await score_lead(lead, profile=profile)
        scored_leads.append(lead)
        cp.save_scored_lead(lead.model_dump(), i)

        if lead.score.overall_score >= 4:
            hot_count += 1
        if (i + 1) % PROGRESS_PING_INTERVAL == 0:
            notify_progress(
                f"Progress: {i + 1}/{len(leads)} scored — {hot_count} scored 4+ so far"
            )

    scored_leads.sort(key=lambda l: l.score.overall_score, reverse=True)
    run.leads = scored_leads
    run.completed_at = datetime.now().isoformat()

    save_results(run, output_dir)
    export_csv(run, output_dir)
    export_call_sheet(run, output_dir, min_score=min_score)
    cp.mark_complete()

    _print_summary(run)

    return run


def list_saved_generators(directory: str = "output/generators") -> list[dict]:
    """List all saved generator configs in a directory."""
    gen_dir = Path(directory)
    if not gen_dir.exists():
        return []

    generators = []
    for path in sorted(gen_dir.glob("*.json")):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            data["_filepath"] = str(path)
            generators.append(data)
        except (json.JSONDecodeError, KeyError):
            continue

    return generators


def _print_summary(run: SearchRun) -> None:
    """Print a summary of the search run."""
    logger.info(f"\n{'=' * 60}")
    logger.info(f"RESULTS SUMMARY — {run.search_config}")
    logger.info(f"{'=' * 60}")
    logger.info(f"Companies found: {run.total_companies_found}")
    logger.info(f"Companies analyzed: {run.total_companies_analyzed}")
    logger.info(f"Total leads: {len(run.leads)}")

    score_counts = {5: 0, 4: 0, 3: 0, 2: 0, 1: 0}
    for lead in run.leads:
        score_counts[lead.score.overall_score] += 1

    logger.info("Score distribution:")
    for score in [5, 4, 3, 2, 1]:
        stars = "*" * score
        count = score_counts[score]
        if count > 0:
            logger.info(f"  {stars:<5} ({score}/5): {count} leads")

    hot_leads = [l for l in run.leads if l.score.overall_score >= 4]
    if hot_leads:
        logger.info("HOT LEADS (score 4+):")
        for lead in hot_leads:
            contact = ""
            if lead.decision_makers:
                dm = lead.decision_makers[0]
                contact = f" | Contact: {dm.name} ({dm.job_title})"
            logger.info(
                f"  [{lead.score.overall_score}/5] {lead.company_name} "
                f"- {lead.location or 'Scotland'}{contact}"
            )
