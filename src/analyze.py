"""Stage 2: Website analysis via browser-use Cloud + Gemini.

Uses browser-use with Cloud browsers (no local Chromium needed).
Falls back to lightweight HTTP scraping + Gemini if browser-use
Cloud is not configured.

Cloud setup: set BROWSER_USE_API_KEY in your .env file.
Get a key at https://cloud.browser-use.com/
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
HTTP_TIMEOUT = 20      # seconds for HTTP fallback

# Max text length to send to Gemini (chars)
MAX_TEXT_FOR_LLM = 8000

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
# Browser-use Cloud analysis (primary method)
# ---------------------------------------------------------------------------

def _build_browser_task(
    company_name: str,
    url: str,
    sector: str,
    keywords: list[str],
    profile: BusinessProfile,
) -> str:
    """Build the browser-use agent task."""
    keywords_label = profile.analysis.target_keywords_label
    signals_label = profile.analysis.target_signals_label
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

{signals_label} types: {signal_types}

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
        logger.warning(f"Browser timeout after {BROWSER_TIMEOUT}s for {name}")
        return None

    result_text = history.final_result()
    if not result_text:
        logger.warning(f"No result from browser-use for {name}")
        return None

    extracted = _parse_json_result(result_text)
    if not extracted:
        logger.warning(f"Could not parse browser-use result for {name}")
        return None

    return _build_lead(extracted, url, sector, search_query, result_text)


# ---------------------------------------------------------------------------
# HTTP + Gemini fallback (no browser needed)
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
            logger.warning(f"  Could not fetch homepage for {name} — site may be blocking requests")
            return None

        homepage_text = _extract_text(homepage_html)
        if len(homepage_text.strip()) < 50:
            logger.warning(f"  Homepage text too short ({len(homepage_text)} chars) for {name} — likely JS-only site")
            return None

        all_text_parts.append(f"=== HOMEPAGE ===\n{homepage_text}")

        subpages = _find_subpage_urls(homepage_html, url)
        for page_type, page_url in subpages.items():
            html = await _fetch_page(page_url, client)
            if html:
                text = _extract_text(html)
                if len(text.strip()) > 20:
                    all_text_parts.append(f"=== {page_type.upper()} PAGE ===\n{text}")
                    logger.info(f"  Fetched {page_type} page ({len(text)} chars)")

    combined_text = "\n\n".join(all_text_parts)
    if len(combined_text) > MAX_TEXT_FOR_LLM:
        combined_text = combined_text[:MAX_TEXT_FOR_LLM] + "\n[...truncated]"

    logger.info(f"  Scraped {len(all_text_parts)} pages, {len(combined_text)} chars total")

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

    Uses browser-use Cloud if BROWSER_USE_API_KEY is set (best results —
    handles JavaScript, SPAs, and complex sites).

    Falls back to HTTP scraping + Gemini if no cloud key is configured
    (works for most company websites, no extra setup needed).

    Returns:
        CompanyLead on success, None on failure. When None is returned,
        the failure reason is stored in company["_failure_reason"] so the
        caller can include it in the skip record.
    """
    # If no profile provided, create a minimal default
    if profile is None:
        from .profile import BusinessProfile, AnalysisConfig, ScoringDimension, OutreachConfig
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
        if _has_browser_use_cloud():
            logger.info(f"  Using browser-use Cloud")
            lead = await _analyze_with_browser_use(
                name, url, sector, equipment_keywords, search_query, profile
            )
        else:
            logger.info(f"  Using HTTP scraping + Gemini")
            lead = await _analyze_with_http(
                name, url, sector, equipment_keywords, search_query, profile
            )

        if lead:
            lead.lead_id = generate_lead_id(url)
            sanitize_lead_data(lead)
            logger.info(f"Successfully analyzed: {lead.company_name} (id: {lead.lead_id})")
        else:
            company["_failure_reason"] = "Analysis returned no extractable data"

        return lead

    except ValueError as e:
        reason = f"Config error: {e}"
        logger.error(f"Analysis failed for {name}: {reason}")
        company["_failure_reason"] = reason
        return None
    except Exception as e:
        reason = f"{type(e).__name__}: {e}"
        logger.error(f"Analysis failed for {name}: {reason}")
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
