"""Stage 1: Company discovery via DuckDuckGo search.

Uses the duckduckgo-search library which provides a clean API
for search results. Free, no API key needed, no scraping issues.

Includes retry logic because DuckDuckGo can be flaky —
the same query sometimes returns results and sometimes returns zero.
"""

import asyncio
from urllib.parse import urlparse

from duckduckgo_search import DDGS

from .config import DELAY_BETWEEN_GOOGLE_SEARCHES
from .utils import logger, rate_limit, deduplicate_urls

# Sites to skip in results
SKIP_DOMAINS = {
    "indeed.com", "reed.co.uk", "linkedin.com", "facebook.com",
    "twitter.com", "x.com", "instagram.com", "youtube.com",
    "wikipedia.org", "yell.com", "trustpilot.com", "yelp.com",
    "glassdoor.com", "gov.uk", "gov.scot", "amazon.co.uk",
    "ebay.co.uk", "tripadvisor.com", "bbc.co.uk", "google.com",
    "pinterest.com", "tiktok.com",
}

MAX_RETRIES = 3
RETRY_DELAYS = [2, 5, 10]  # seconds between retries


async def discover_companies(
    queries: list[str],
    max_per_query: int = 10,
    region: str = "uk-en",
) -> list[dict[str, str]]:
    """Search DuckDuckGo for companies matching the given queries.

    Retries each query up to 3 times if zero results are returned,
    since DuckDuckGo can intermittently return empty results.
    """
    all_companies: list[dict[str, str]] = []

    for i, query in enumerate(queries):
        if i > 0:
            await rate_limit(DELAY_BETWEEN_GOOGLE_SEARCHES, "between searches")

        logger.info(f"Searching: '{query}' ({i + 1}/{len(queries)})")

        companies = await _search_with_retries(query, max_per_query, region=region)
        for company in companies:
            company["search_query"] = query
        all_companies.extend(companies)
        logger.info(f"Found {len(companies)} companies for this query")

    unique = deduplicate_urls(all_companies)
    logger.info(
        f"Discovery complete: {len(all_companies)} found, "
        f"{len(unique)} unique after dedup"
    )
    return unique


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
