"""Stage 2: Website analysis — three scraping strategies + Gemini extraction.

Tries methods in order of quality:
1. browser-use Cloud — best results, handles JS/SPAs (requires BROWSER_USE_API_KEY)
2. Crawl4AI — headless Chromium, renders JS, returns clean markdown (no API key needed)
3. HTTP + BeautifulSoup — lightest fallback, works in constrained environments

All three feed the scraped text into Gemini Flash for structured data extraction.
"""

import asyncio
import json
import os
import re
from urllib.parse import urljoin, urlparse

import httpx
from bs4 import BeautifulSoup
from google import genai

from .config import BROWSER_USE_MAX_STEPS
from .models import CompanyLead, DecisionMaker, EquipmentIntelligence, PainSignal
from .profile import BusinessProfile, build_analysis_instructions
from .utils import logger, get_gemini_api_key, truncate_text, generate_lead_id
from .validate import sanitize_lead_data

# Timeouts
BROWSER_TIMEOUT = 120  # seconds for browser-use cloud
CRAWL4AI_TIMEOUT = 30  # seconds per page for Crawl4AI
HTTP_TIMEOUT = 20      # seconds for HTTP fallback

# Max text length to send to Gemini (chars)
MAX_TEXT_FOR_LLM = 12000

# HTTP user agent
_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)

# Module-level Gemini client
_gemini_client: genai.Client | None = None


def _get_gemini_client() -> genai.Client:
    """Get or create the shared Gemini client."""
    global _gemini_client
    if _gemini_client is None:
        _gemini_client = genai.Client(api_key=get_gemini_api_key())
    return _gemini_client


def _has_browser_use_cloud() -> bool:
    """Check if browser-use Cloud is configured."""
    return bool(os.environ.get("BROWSER_USE_API_KEY"))


# ---------------------------------------------------------------------------
# Strategy 1: Browser-use Cloud (best quality, requires API key)
# ---------------------------------------------------------------------------

def _build_browser_task(
    company_name: str,
    url: str,
    sector: str,
    keywords: list[str],
    profile: BusinessProfile,
) -> str:
    """Build the browser-use agent task."""
    analysis_instructions = build_analysis_instructions(profile, keywords)
    signal_types = ", ".join(profile.analysis.signal_types)

    return f"""Research the company "{company_name}" by visiting their website at {url}.

STEPS:
1. Go to {url} and read the homepage
2. Look for and visit the About/About Us page if you can find a link to it
3. Look for and visit the Contact/Contact Us page if you can find a link to it
4. Look for Team/People/Leadership page if available

EXTRACT THIS INFORMATION (only what you actually see on the site):
- Full company name
- Location (city/town)
- Phone number and email address
- Key people: names and job titles (especially decision makers like managers, directors, owners)
- {analysis_instructions}

IMPORTANT: Only report information you actually see. Never make up contact details.

When done, output ONLY this JSON (no other text):
{{
  "company_name": "Full Company Name",
  "location": "City, Country",
  "phone": "phone or null",
  "email": "email or null",
  "company_description": "One paragraph summary",
  "employee_count_estimate": "estimate or null",
  "decision_makers": [{{"name": "Name", "job_title": "Title", "email": null, "phone": null}}],
  "equipment_mentioned": ["list", "of", "relevant", "items"],
  "rotating_equipment_likely": true,
  "equipment_evidence": "what you saw on the site",
  "pain_signals": [{{"signal_type": "type", "evidence": "what you saw", "strength": 3}}]
}}

{profile.analysis.target_signals_label} types: {signal_types}

This is a {sector} company. We are {profile.business_name}, {profile.business_description}."""


async def _analyze_with_browser_use(
    name: str,
    url: str,
    sector: str,
    keywords: list[str],
    search_query: str,
    profile: BusinessProfile,
) -> CompanyLead | None:
    """Analyze using browser-use Cloud (remote browser, no local Chromium)."""
    from browser_use import Agent, Browser
    from browser_use.llm import ChatGoogle

    llm = ChatGoogle(
        model="gemini-2.0-flash",
        api_key=get_gemini_api_key(),
    )

    browser = Browser(
        use_cloud=True,
        cloud_proxy_country_code="uk",
        cloud_timeout=3,  # minutes
    )

    task = _build_browser_task(name, url, sector, keywords, profile)
    agent = Agent(task=task, llm=llm, browser=browser)

    try:
        history = await asyncio.wait_for(
            agent.run(max_steps=BROWSER_USE_MAX_STEPS),
            timeout=BROWSER_TIMEOUT,
        )
    except asyncio.TimeoutError:
        logger.warning(f"  Browser-use timeout after {BROWSER_TIMEOUT}s for {name}")
        return None

    result_text = history.final_result()
    if not result_text:
        logger.warning(f"  No result from browser-use for {name}")
        return None

    extracted = _parse_json_result(result_text)
    if not extracted:
        logger.warning(f"  Could not parse browser-use result for {name}")
        return None

    return _build_lead(extracted, url, sector, search_query, result_text)


# ---------------------------------------------------------------------------
# Strategy 2: Crawl4AI — headless browser, JS rendering, clean markdown
# ---------------------------------------------------------------------------

async def _crawl4ai_fetch(url: str) -> str | None:
    """Fetch a page with Crawl4AI and return its markdown content."""
    try:
        from crawl4ai import AsyncWebCrawler, BrowserConfig, CrawlerRunConfig, CacheMode

        browser_conf = BrowserConfig(
            headless=True,
            text_mode=True,  # Faster, no images
        )
        run_conf = CrawlerRunConfig(
            cache_mode=CacheMode.BYPASS,
            page_timeout=CRAWL4AI_TIMEOUT * 1000,  # ms
        )

        async with AsyncWebCrawler(config=browser_conf) as crawler:
            result = await crawler.arun(url=url, config=run_conf)
            if result.success and result.markdown:
                # result.markdown can be a string or MarkdownGenerationResult
                md = result.markdown
                if hasattr(md, "raw_markdown"):
                    return md.raw_markdown
                return str(md)
    except Exception as e:
        logger.debug(f"  Crawl4AI error for {url}: {type(e).__name__}: {e}")
    return None


async def _crawl4ai_find_subpages(html_or_md: str, base_url: str) -> dict[str, str]:
    """Find About/Contact/Team links from markdown or HTML content."""
    # Look for markdown links [text](url)
    targets: dict[str, str] = {}
    patterns = {
        "about": re.compile(r"\babout\b", re.IGNORECASE),
        "contact": re.compile(r"\bcontact\b", re.IGNORECASE),
        "team": re.compile(r"\b(team|people|staff|leadership|management)\b", re.IGNORECASE),
    }

    # Match markdown links
    for match in re.finditer(r"\[([^\]]+)\]\(([^)]+)\)", html_or_md):
        text, href = match.group(1), match.group(2)
        full_url = urljoin(base_url, href)

        if urlparse(full_url).netloc != urlparse(base_url).netloc:
            continue

        for page_type, pattern in patterns.items():
            if page_type not in targets:
                if pattern.search(text) or pattern.search(href):
                    targets[page_type] = full_url

    return targets


async def _analyze_with_crawl4ai(
    name: str,
    url: str,
    sector: str,
    keywords: list[str],
    search_query: str,
    profile: BusinessProfile,
) -> CompanyLead | None:
    """Analyze using Crawl4AI — headless Chromium that handles JS sites."""
    all_text_parts: list[str] = []

    homepage_md = await _crawl4ai_fetch(url)
    if not homepage_md:
        logger.warning(f"  Crawl4AI could not fetch homepage for {name}")
        return None

    if len(homepage_md.strip()) < 50:
        logger.warning(f"  Crawl4AI: homepage too short ({len(homepage_md)} chars) for {name}")
        return None

    all_text_parts.append(f"=== HOMEPAGE ===\n{homepage_md}")

    # Find and fetch subpages
    subpages = await _crawl4ai_find_subpages(homepage_md, url)
    for page_type, page_url in subpages.items():
        page_md = await _crawl4ai_fetch(page_url)
        if page_md and len(page_md.strip()) > 20:
            all_text_parts.append(f"=== {page_type.upper()} PAGE ===\n{page_md}")
            logger.info(f"  Crawl4AI fetched {page_type} page ({len(page_md)} chars)")

    combined_text = "\n\n".join(all_text_parts)
    if len(combined_text) > MAX_TEXT_FOR_LLM:
        combined_text = combined_text[:MAX_TEXT_FOR_LLM] + "\n[...truncated]"

    logger.info(f"  Crawl4AI scraped {len(all_text_parts)} pages, {len(combined_text)} chars total")

    return await _extract_with_gemini(name, url, sector, keywords, combined_text, search_query, profile)


# ---------------------------------------------------------------------------
# Strategy 3: HTTP + BeautifulSoup fallback (lightest, no browser needed)
# ---------------------------------------------------------------------------

async def _fetch_page(url: str, client: httpx.AsyncClient) -> str | None:
    """Fetch a page and return its HTML."""
    try:
        resp = await client.get(url, follow_redirects=True, timeout=HTTP_TIMEOUT)
        if resp.status_code == 200 and "text/html" in resp.headers.get("content-type", ""):
            return resp.text
    except Exception as e:
        logger.debug(f"  Could not fetch {url}: {e}")
    return None


def _extract_text(html: str) -> str:
    """Extract readable text from HTML."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "svg", "iframe"]):
        tag.decompose()
    text = soup.get_text(separator="\n", strip=True)
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return "\n".join(lines)


def _find_subpage_urls(html: str, base_url: str) -> dict[str, str]:
    """Find links to About, Contact, Team pages."""
    soup = BeautifulSoup(html, "html.parser")
    targets: dict[str, str] = {}

    patterns = {
        "about": re.compile(r"\babout\b", re.IGNORECASE),
        "contact": re.compile(r"\bcontact\b", re.IGNORECASE),
        "team": re.compile(r"\b(team|people|staff|leadership|management)\b", re.IGNORECASE),
    }

    for link in soup.find_all("a", href=True):
        href = link.get("href", "")
        text = link.get_text(strip=True).lower()
        full_url = urljoin(base_url, href)

        if urlparse(full_url).netloc != urlparse(base_url).netloc:
            continue

        for page_type, pattern in patterns.items():
            if page_type not in targets:
                if pattern.search(text) or pattern.search(href):
                    targets[page_type] = full_url

    return targets


async def _analyze_with_http(
    name: str,
    url: str,
    sector: str,
    keywords: list[str],
    search_query: str,
    profile: BusinessProfile,
) -> CompanyLead | None:
    """Analyze using HTTP scraping + Gemini (no browser needed)."""
    all_text_parts: list[str] = []

    async with httpx.AsyncClient(
        headers={"User-Agent": _USER_AGENT},
        verify=False,
    ) as client:
        homepage_html = await _fetch_page(url, client)
        if not homepage_html:
            logger.warning(f"  HTTP could not fetch homepage for {name}")
            return None

        homepage_text = _extract_text(homepage_html)
        if len(homepage_text.strip()) < 50:
            logger.warning(f"  HTTP: homepage too short ({len(homepage_text)} chars) for {name}")
            return None

        all_text_parts.append(f"=== HOMEPAGE ===\n{homepage_text}")

        subpages = _find_subpage_urls(homepage_html, url)
        for page_type, page_url in subpages.items():
            html = await _fetch_page(page_url, client)
            if html:
                text = _extract_text(html)
                if len(text.strip()) > 20:
                    all_text_parts.append(f"=== {page_type.upper()} PAGE ===\n{text}")
                    logger.info(f"  HTTP fetched {page_type} page ({len(text)} chars)")

    combined_text = "\n\n".join(all_text_parts)
    if len(combined_text) > MAX_TEXT_FOR_LLM:
        combined_text = combined_text[:MAX_TEXT_FOR_LLM] + "\n[...truncated]"

    logger.info(f"  HTTP scraped {len(all_text_parts)} pages, {len(combined_text)} chars total")

    return await _extract_with_gemini(name, url, sector, keywords, combined_text, search_query, profile)


# ---------------------------------------------------------------------------
# Shared Gemini extraction (used by Crawl4AI and HTTP strategies)
# ---------------------------------------------------------------------------

async def _extract_with_gemini(
    name: str,
    url: str,
    sector: str,
    keywords: list[str],
    combined_text: str,
    search_query: str,
    profile: BusinessProfile,
) -> CompanyLead | None:
    """Send scraped text to Gemini for structured data extraction."""
    try:
        prompt = _build_gemini_prompt(name, url, sector, keywords, combined_text, profile)
        gemini = _get_gemini_client()

        response = gemini.models.generate_content(
            model="gemini-2.0-flash",
            contents=prompt,
        )
    except Exception as e:
        logger.error(f"  Gemini API error for {name}: {type(e).__name__}: {e}")
        return None

    if not response.text:
        logger.warning(f"  Gemini returned empty response for {name}")
        return None

    extracted = _parse_json_result(response.text)
    if not extracted:
        snippet = response.text[:200].replace("\n", " ")
        logger.warning(f"  Could not parse Gemini response for {name}: {snippet}...")
        return None

    return _build_lead(extracted, url, sector, search_query, combined_text)


def _build_gemini_prompt(
    company_name: str,
    url: str,
    sector: str,
    keywords: list[str],
    website_text: str,
    profile: BusinessProfile,
) -> str:
    """Build the Gemini prompt to extract lead data from website text."""
    analysis_instructions = build_analysis_instructions(profile, keywords)
    signal_types = ", ".join(profile.analysis.signal_types)

    return f"""Analyze this company website text and extract structured lead data.

Company: "{company_name}"
Website: {url}
Industry sector: {sector}

We are {profile.business_name}, {profile.business_description}.

WEBSITE TEXT:
{website_text}

EXTRACT THIS INFORMATION (only what you actually see in the text above):
- Full company name
- Location (city/town)
- Phone number and email address
- Key people: names and job titles (especially decision makers like managers, directors, owners)
- {analysis_instructions}

IMPORTANT: Only report information you actually see in the text. Never make up contact details.

Return ONLY this JSON (no other text):
{{
  "company_name": "Full Company Name",
  "location": "City, Country",
  "phone": "phone or null",
  "email": "email or null",
  "company_description": "One paragraph summary of what they do",
  "employee_count_estimate": "estimate or null",
  "decision_makers": [{{"name": "Name", "job_title": "Title", "email": null, "phone": null}}],
  "equipment_mentioned": ["list", "of", "relevant", "items"],
  "rotating_equipment_likely": true,
  "equipment_evidence": "what you found in the text",
  "pain_signals": [{{"signal_type": "type", "evidence": "what you found", "strength": 3}}]
}}

{profile.analysis.target_signals_label} types: {signal_types}"""


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

async def analyze_company(
    company: dict[str, str],
    sector: str,
    equipment_keywords: list[str],
    profile: BusinessProfile | None = None,
) -> CompanyLead | None:
    """Analyze a company website and extract structured lead data.

    Tries three strategies in order:
    1. browser-use Cloud (if BROWSER_USE_API_KEY set) — best quality
    2. Crawl4AI headless browser — handles JS, no API key needed
    3. HTTP + BeautifulSoup — lightest fallback

    Returns:
        CompanyLead on success, None on failure. When None is returned,
        the failure reason is stored in company["_failure_reason"].
    """
    # If no profile provided, create a minimal default
    if profile is None:
        from .profile import BusinessProfile, AnalysisConfig, ScoringDimension
        profile = BusinessProfile(
            business_name="Lead Hunter",
            business_description="a business development tool",
            scoring=[
                ScoringDimension(name="equipment_score", label="Relevance", weight=0.40,
                                 rubric="5=highly relevant, 1=not relevant"),
                ScoringDimension(name="pain_score", label="Need", weight=0.35,
                                 rubric="5=urgent need, 1=no need"),
                ScoringDimension(name="accessibility_score", label="Accessibility", weight=0.25,
                                 rubric="5=easy to reach, 1=no contacts"),
            ],
            analysis=AnalysisConfig(
                what_to_look_for="Relevant products/services: look for {keywords}",
                signal_types=["need_detected", "growth_signal", "pain_point"],
            ),
        )

    name = company["name"]
    url = company["url"]
    search_query = company.get("search_query", "")

    logger.info(f"Analyzing: {name} ({url})")

    try:
        lead = None

        # Strategy 1: browser-use Cloud
        if _has_browser_use_cloud():
            logger.info(f"  Trying: browser-use Cloud")
            try:
                lead = await _analyze_with_browser_use(
                    name, url, sector, equipment_keywords, search_query, profile
                )
            except Exception as e:
                # Any Strategy 1 failure (billing/auth errors, network errors,
                # unexpected browser-use exceptions, ...) must fall through to
                # Crawl4AI rather than aborting the whole company analysis —
                # only asyncio.TimeoutError is handled inside
                # _analyze_with_browser_use itself.
                logger.warning(f"  browser-use Cloud error for {name}: {type(e).__name__}: {e}")
                lead = None
            if lead:
                lead.lead_id = generate_lead_id(url)
                sanitize_lead_data(lead)
                logger.info(f"  Success (browser-use): {lead.company_name}")
                return lead
            logger.info(f"  browser-use Cloud failed, falling back to Crawl4AI")

        # Strategy 2: Crawl4AI
        logger.info(f"  Trying: Crawl4AI (headless browser)")
        lead = await _analyze_with_crawl4ai(
            name, url, sector, equipment_keywords, search_query, profile
        )
        if lead:
            lead.lead_id = generate_lead_id(url)
            sanitize_lead_data(lead)
            logger.info(f"  Success (Crawl4AI): {lead.company_name}")
            return lead

        # Strategy 3: HTTP + BeautifulSoup
        logger.info(f"  Crawl4AI failed, falling back to HTTP scraping")
        lead = await _analyze_with_http(
            name, url, sector, equipment_keywords, search_query, profile
        )
        if lead:
            lead.lead_id = generate_lead_id(url)
            sanitize_lead_data(lead)
            logger.info(f"  Success (HTTP): {lead.company_name}")
            return lead

        company["_failure_reason"] = "All scraping strategies failed — site may block automated access"
        return None

    except ValueError as e:
        reason = f"Config error: {e}"
        logger.error(f"  Analysis failed for {name}: {reason}")
        company["_failure_reason"] = reason
        return None
    except Exception as e:
        reason = f"{type(e).__name__}: {e}"
        logger.error(f"  Analysis failed for {name}: {reason}")
        company["_failure_reason"] = reason
        return None


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _parse_json_result(text: str) -> dict | None:
    """Extract JSON using bracket-counting for reliable extraction."""
    start = text.find("{")
    if start == -1:
        return None

    depth = 0
    in_string = False
    escape_next = False
    for i, ch in enumerate(text[start:], start):
        if escape_next:
            escape_next = False
            continue
        if ch == "\\":
            escape_next = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(text[start : i + 1])
                except json.JSONDecodeError:
                    return None

    return None


def _build_lead(
    data: dict,
    url: str,
    sector: str,
    search_query: str,
    raw_text: str,
) -> CompanyLead | None:
    """Build a CompanyLead from extracted data."""
    decision_makers = []
    for dm in data.get("decision_makers", []):
        if isinstance(dm, dict) and dm.get("name"):
            decision_makers.append(
                DecisionMaker(
                    name=dm.get("name"),
                    job_title=dm.get("job_title"),
                    email=dm.get("email"),
                    phone=dm.get("phone"),
                    source="website",
                )
            )

    equipment = EquipmentIntelligence(
        equipment_mentioned=data.get("equipment_mentioned", []),
        rotating_equipment_likely=data.get("rotating_equipment_likely", False),
        equipment_evidence=data.get("equipment_evidence", ""),
    )

    pain_signals = []
    for ps in data.get("pain_signals", []):
        if isinstance(ps, dict) and ps.get("signal_type"):
            pain_signals.append(
                PainSignal(
                    signal_type=ps["signal_type"],
                    evidence=ps.get("evidence", ""),
                    strength=min(5, max(1, ps.get("strength", 1))),
                )
            )

    return CompanyLead(
        company_name=data.get("company_name", "Unknown"),
        website_url=url,
        industry_sector=sector,
        location=data.get("location"),
        postcode=data.get("postcode"),
        phone=data.get("phone"),
        email=data.get("email"),
        company_description=data.get("company_description", ""),
        employee_count_estimate=data.get("employee_count_estimate"),
        decision_makers=decision_makers,
        equipment=equipment,
        pain_signals=pain_signals,
        search_query_used=search_query,
        raw_website_text_snippet=truncate_text(raw_text, 500),
    )
