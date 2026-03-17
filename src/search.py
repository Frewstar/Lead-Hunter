"""Stage 1: Company discovery via DuckDuckGo search.

Uses the ddgs library which provides a clean API
for search results. Free, no API key needed, no scraping issues.

Three discovery strategies:
1. Direct website search — finds company .co.uk/.com sites directly
2. LinkedIn company search — finds real company names via LinkedIn,
   then resolves to their actual websites
3. Google Maps search — finds local businesses by type and location,
   extracts website URLs from map listings

Includes retry logic because DuckDuckGo can be flaky —
the same query sometimes returns results and sometimes returns zero.
"""

import asyncio
import re
from urllib.parse import urlparse

from ddgs import DDGS

from .config import DELAY_BETWEEN_GOOGLE_SEARCHES
from .utils import logger, rate_limit, deduplicate_urls

# Sites to skip in results — job boards, social media, news, tourism, etc.
SKIP_DOMAINS = {
    # Job boards & social
    "indeed.com", "reed.co.uk", "linkedin.com", "facebook.com",
    "twitter.com", "x.com", "instagram.com", "youtube.com",
    "pinterest.com", "tiktok.com", "glassdoor.com",
    # Directories & review sites
    "wikipedia.org", "yell.com", "trustpilot.com", "yelp.com",
    "192.com", "checkacompany.co.uk", "allhealthandcare.co.uk",
    # E-commerce & retail
    "amazon.co.uk", "amazon.com", "ebay.co.uk", "ebay.com",
    "tesco.com", "sainsburys.co.uk", "asda.com", "boots.com",
    # Government
    "gov.uk", "gov.scot",
    # News & media
    "bbc.co.uk", "bbc.com", "theguardian.com", "dailyrecord.co.uk",
    "scotsman.com", "heraldscotland.com", "pressandjournal.co.uk",
    "thetimes.co.uk", "telegraph.co.uk", "independent.co.uk",
    "mirror.co.uk", "metro.co.uk", "express.co.uk",
    "cntraveller.com", "elitetraveler.com",
    # Tourism & travel & flights
    "tripadvisor.com", "tripadvisor.co.uk", "getyourguide.com",
    "visitscotland.com", "viator.com", "booking.com",
    "expedia.co.uk", "expedia.com", "lonelyplanet.com",
    "skyscanner.net", "skyscanner.com", "kayak.com", "kayak.co.uk",
    "opodo.co.uk", "opodo.com", "lastminute.com",
    "easyjet.com", "ryanair.com", "britishairways.com",
    # Time / utility sites
    "timeanddate.com", "worldtimebuddy.com",
    # Stock photos & media
    "alamy.com", "shutterstock.com", "gettyimages.com",
    # Aggregators & platforms
    "google.com", "reddit.com", "quora.com", "medium.com",
    "substack.com",
    # Ferry / transport blogs (not target companies)
    "northlinkferries.co.uk", "calmac.co.uk",
    # Generic directories & store locators
    "glasgowonline.co.uk", "thomsonlocal.com", "hotfrog.co.uk",
}

# Title patterns that indicate non-company pages (listicles, articles, guides)
_NON_COMPANY_TITLE_PATTERNS = [
    "best ", "top ", "guide to ", "expert's guide",
    " tours ", " tour ", "things to do",
    "stock photography", "stock photo", "hi-res",
    " map ", "map of ", "distillery map",
    "how to ", "what is ", "what are ",
    " vs ", " versus ",
    "review:", "reviews of",
    "full list of ", "list of ",
    "cheap flights", "flights from", "flights to",
    "hotels in", "hotels near",
    "local time in", "current time",
    "opening hours", "store locator",
    "nearest ", "near me",
    "pharmacies near", "pharmacy near",
]

MAX_RETRIES = 3
RETRY_DELAYS = [2, 5, 10]  # seconds between retries


async def discover_companies(
    queries: list[str],
    max_per_query: int = 10,
    region: str = "uk-en",
    use_linkedin: bool = True,
    use_maps: bool = True,
) -> list[dict[str, str]]:
    """Search DuckDuckGo for companies matching the given queries.

    Runs three strategies:
    1. Direct website search using the provided queries
    2. LinkedIn company search — finds company pages on LinkedIn,
       extracts company names, then resolves to real websites
    3. Google Maps search — finds local businesses with websites
       from DuckDuckGo Maps results

    Retries each query up to 3 times if zero results are returned,
    since DuckDuckGo can intermittently return empty results.
    """
    all_companies: list[dict[str, str]] = []

    # Strategy 1: Direct website search
    for i, query in enumerate(queries):
        if i > 0:
            await rate_limit(DELAY_BETWEEN_GOOGLE_SEARCHES, "between searches")

        logger.info(f"Searching: '{query}' ({i + 1}/{len(queries)})")

        companies = await _search_with_retries(query, max_per_query, region=region)
        for company in companies:
            company["search_query"] = query
        all_companies.extend(companies)
        logger.info(f"Found {len(companies)} companies for this query")

    # Strategy 2: LinkedIn company discovery
    if use_linkedin:
        linkedin_companies = await _discover_via_linkedin(
            queries, max_per_query, region
        )
        all_companies.extend(linkedin_companies)

    # Strategy 3: Google Maps / local business discovery
    if use_maps:
        maps_companies = await _discover_via_maps(queries, region)
        all_companies.extend(maps_companies)

    unique = deduplicate_urls(all_companies)
    logger.info(
        f"Discovery complete: {len(all_companies)} found, "
        f"{len(unique)} unique after dedup"
    )
    return unique


async def discover_companies_by_location(
    location: str,
    sector_keywords: list[str],
    sector_name: str,
    max_results: int = 15,
    region: str = "uk-en",
) -> list[dict[str, str]]:
    """Find companies near a specific location across all strategies.

    Builds location-targeted queries from sector keywords and runs
    web search, Maps, and LinkedIn discovery focused on the given area.

    Args:
        location: City or town name, e.g. "Glasgow", "Montrose", "Aberdeen"
        sector_keywords: Keywords describing the sector, e.g. ["distillery", "whisky"]
        sector_name: Human-readable sector name for logging
        max_results: Max companies to return
        region: DuckDuckGo region code
    """
    logger.info(f"\n--- Location search: {sector_name} near {location} ---")
    all_companies: list[dict[str, str]] = []

    # Build location-targeted web queries
    location_queries = []
    for kw in sector_keywords[:3]:
        location_queries.append(f"{kw} company {location}")
        location_queries.append(f"{kw} {location} site:.co.uk")

    # Web search with location queries
    for i, query in enumerate(location_queries):
        if i > 0:
            await rate_limit(DELAY_BETWEEN_GOOGLE_SEARCHES, "between searches")

        logger.info(f"  Web: '{query}'")
        companies = await _search_with_retries(query, max_results=8, region=region)
        for company in companies:
            company["search_query"] = query
        all_companies.extend(companies)

    # Maps search — this is the strongest strategy for location-based
    logger.info(f"  Maps search for {sector_name} in {location}...")
    for kw in sector_keywords[:4]:
        maps_query = f"{kw} {location}"

        await rate_limit(DELAY_BETWEEN_GOOGLE_SEARCHES, "Maps search")
        logger.info(f"  Maps: '{maps_query}'")

        try:
            ddgs = DDGS()
            map_results = ddgs.maps(maps_query, max_results=15)
        except Exception as e:
            logger.warning(f"    Maps search failed: {e}")
            continue

        for result in map_results:
            name = result.get("title", "")
            url = result.get("url", "") or result.get("website", "")
            address = result.get("address", "")

            if not name or not url:
                continue

            domain = urlparse(url).netloc.lower().removeprefix("www.")
            if domain in SKIP_DOMAINS or any(
                domain.endswith("." + skip) for skip in SKIP_DOMAINS
            ):
                continue

            all_companies.append({
                "name": name,
                "url": url,
                "search_query": f"maps:{maps_query}",
            })
            logger.info(f"    Maps: {name} ({address or url})")

    # LinkedIn search for location
    for kw in sector_keywords[:1]:
        linkedin_query = f"site:linkedin.com/company {kw} {location}"

        await rate_limit(DELAY_BETWEEN_GOOGLE_SEARCHES, "LinkedIn search")
        logger.info(f"  LinkedIn: '{linkedin_query}'")

        try:
            ddgs = DDGS()
            results = ddgs.text(linkedin_query, region=region, max_results=10)
        except Exception as e:
            logger.warning(f"    LinkedIn search failed: {e}")
            continue

        company_names = []
        for result in results:
            li_url = result.get("href", "")
            title = result.get("title", "")
            if "linkedin.com/company/" in li_url:
                name = _extract_linkedin_company_name(title)
                if name:
                    company_names.append(name)

        # Resolve LinkedIn names to websites
        for name in company_names[:5]:
            await rate_limit(DELAY_BETWEEN_GOOGLE_SEARCHES, "resolving website")
            try:
                ddgs = DDGS()
                results = ddgs.text(f'"{name}" {location} site:.co.uk', region=region, max_results=5)
            except Exception:
                continue

            companies = _filter_results(results, 1)
            if companies:
                companies[0]["name"] = name
                companies[0]["search_query"] = f"linkedin:{name} ({location})"
                all_companies.append(companies[0])
                logger.info(f"    LinkedIn resolved: {name} -> {companies[0]['url']}")

    unique = deduplicate_urls(all_companies)
    logger.info(
        f"  Location discovery complete for {sector_name}: "
        f"{len(all_companies)} found, {len(unique)} unique"
    )
    return unique[:max_results]


async def _discover_via_linkedin(
    queries: list[str],
    max_per_query: int,
    region: str,
) -> list[dict[str, str]]:
    """Find companies via LinkedIn profiles, then resolve to their websites.

    Searches DuckDuckGo for 'site:linkedin.com/company <query>' to find
    real company names, then searches for each company's actual website.
    """
    logger.info("\n--- LinkedIn company discovery ---")
    company_names: list[str] = []

    # Use first 2 queries to find LinkedIn company pages
    for query in queries[:2]:
        linkedin_query = f"site:linkedin.com/company {query}"

        await rate_limit(DELAY_BETWEEN_GOOGLE_SEARCHES, "LinkedIn search")
        logger.info(f"LinkedIn search: '{linkedin_query}'")

        try:
            ddgs = DDGS()
            results = ddgs.text(linkedin_query, region=region, max_results=10)
        except Exception as e:
            logger.warning(f"  LinkedIn search failed: {e}")
            continue

        for result in results:
            url = result.get("href", "")
            title = result.get("title", "")

            # Only accept linkedin.com/company/ URLs
            if "linkedin.com/company/" not in url:
                continue

            # Extract company name from LinkedIn title
            # Typical format: "Company Name | LinkedIn" or "Company Name - LinkedIn"
            name = _extract_linkedin_company_name(title)
            if name and name not in company_names:
                company_names.append(name)
                logger.info(f"  Found LinkedIn company: {name}")

    if not company_names:
        logger.info("  No companies found via LinkedIn")
        return []

    logger.info(f"  Found {len(company_names)} companies on LinkedIn, resolving websites...")

    # Now search for each company's actual website
    resolved: list[dict[str, str]] = []
    for name in company_names[:max_per_query]:
        await rate_limit(DELAY_BETWEEN_GOOGLE_SEARCHES, "resolving website")

        website_query = f'"{name}" official site'
        try:
            ddgs = DDGS()
            results = ddgs.text(website_query, region=region, max_results=5)
        except Exception:
            continue

        companies = _filter_results(results, 1)
        if companies:
            companies[0]["name"] = name
            companies[0]["search_query"] = f"linkedin:{name}"
            resolved.append(companies[0])
            logger.info(f"  Resolved: {name} -> {companies[0]['url']}")

    logger.info(f"  Resolved {len(resolved)} company websites from LinkedIn")
    return resolved


async def _discover_via_maps(
    queries: list[str],
    region: str,
) -> list[dict[str, str]]:
    """Find local businesses via DuckDuckGo Maps search.

    Uses the ddgs maps() method to find businesses by type and location.
    Extracts company name and website URL from map listings.
    """
    logger.info("\n--- Google Maps / local business discovery ---")
    results_found: list[dict[str, str]] = []

    # Build map-friendly queries from first 2 search queries
    for query in queries[:2]:
        # Strip site: operators and other search modifiers for maps
        clean_query = re.sub(r"site:\S+", "", query).strip()
        clean_query = re.sub(r'"([^"]+)"', r"\1", clean_query)  # Remove quotes

        if not clean_query:
            continue

        await rate_limit(DELAY_BETWEEN_GOOGLE_SEARCHES, "Maps search")
        logger.info(f"Maps search: '{clean_query}'")

        try:
            ddgs = DDGS()
            map_results = ddgs.maps(clean_query, max_results=10)
        except Exception as e:
            logger.warning(f"  Maps search failed: {e}")
            continue

        for result in map_results:
            name = result.get("title", "")
            url = result.get("url", "") or result.get("website", "")
            address = result.get("address", "")

            if not name or not url:
                continue

            # Skip if URL is a social media or directory page
            domain = urlparse(url).netloc.lower().removeprefix("www.")
            if domain in SKIP_DOMAINS or any(
                domain.endswith("." + skip) for skip in SKIP_DOMAINS
            ):
                continue

            results_found.append({
                "name": name,
                "url": url,
                "search_query": f"maps:{clean_query}",
            })
            logger.info(f"  Maps found: {name} ({address or url})")

    logger.info(f"  Found {len(results_found)} businesses from Maps")
    return results_found


def _extract_linkedin_company_name(title: str) -> str:
    """Extract company name from a LinkedIn company page title.

    Examples:
        'Ardnahoe Distillery | LinkedIn' -> 'Ardnahoe Distillery'
        'Ardnahoe Distillery - Overview | LinkedIn' -> 'Ardnahoe Distillery'
    """
    # Remove " | LinkedIn", " - LinkedIn", etc.
    name = re.sub(r"\s*[\|–-]\s*LinkedIn.*$", "", title, flags=re.IGNORECASE).strip()
    # Remove " - Overview", " - About", etc.
    name = re.sub(r"\s*[\|–-]\s*(Overview|About|Jobs|People).*$", "", name).strip()
    return name


async def _search_with_retries(
    query: str,
    max_results: int,
    region: str = "uk-en",
) -> list[dict[str, str]]:
    """Search DuckDuckGo with retry logic for flaky empty responses."""
    for attempt in range(MAX_RETRIES):
        try:
            ddgs = DDGS()
            results = ddgs.text(
                query,
                region=region,
                max_results=max_results + 5,
            )

            logger.info(f"  Raw results: {len(results)} (attempt {attempt + 1})")

            if not results:
                if attempt < MAX_RETRIES - 1:
                    delay = RETRY_DELAYS[attempt]
                    logger.warning(
                        f"  Zero results, retrying in {delay}s "
                        f"(attempt {attempt + 1}/{MAX_RETRIES})"
                    )
                    await asyncio.sleep(delay)
                    continue
                else:
                    logger.warning(f"  Zero results after {MAX_RETRIES} attempts")
                    return []

            companies = _filter_results(results, max_results)
            if companies:
                return companies

            # Got raw results but all filtered out — don't retry
            logger.info(f"  All {len(results)} results filtered out by domain rules")
            return []

        except Exception as e:
            if attempt < MAX_RETRIES - 1:
                delay = RETRY_DELAYS[attempt]
                logger.warning(
                    f"  Search error: {e}, retrying in {delay}s "
                    f"(attempt {attempt + 1}/{MAX_RETRIES})"
                )
                await asyncio.sleep(delay)
            else:
                logger.error(f"  Search failed after {MAX_RETRIES} attempts: {e}")

    return []


def _filter_results(
    results: list[dict],
    max_results: int,
) -> list[dict[str, str]]:
    """Filter DuckDuckGo results to real company websites."""
    companies: list[dict[str, str]] = []

    for result in results:
        url = result.get("href", "")
        title = result.get("title", "")

        if not url or not title:
            continue

        # Skip unwanted domains (exact match or suffix match to avoid
        # filtering legitimate domains like "indeedbrewing.com")
        domain = urlparse(url).netloc.lower().removeprefix("www.")
        if domain in SKIP_DOMAINS or any(
            domain.endswith("." + skip) for skip in SKIP_DOMAINS
        ):
            continue

        # Skip listicle / article / tourism titles
        title_lower = title.lower()
        if any(pat in title_lower for pat in _NON_COMPANY_TITLE_PATTERNS):
            continue

        name = _clean_company_name(title)
        if name:
            companies.append({"name": name, "url": url})

        if len(companies) >= max_results:
            break

    return companies


def _clean_company_name(title: str) -> str:
    """Clean up a search result title to extract a company name."""
    for suffix in [
        " - Home", " | Home", " - Official Site", " | Official",
        " - About", " | About", " - Contact", " | Contact",
        " - Welcome", " | Welcome", " - Scotland", " | Scotland",
        " - Homepage", " | Homepage",
    ]:
        if title.lower().endswith(suffix.lower()):
            title = title[: -len(suffix)]

    return title.strip()
