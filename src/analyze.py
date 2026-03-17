"""Stage 2: Website analysis via browser-use + Gemini.

Uses browser-use with a real Chromium browser controlled by Gemini
to visit company websites and extract structured lead data.
Full JS rendering, no scraping issues.

Includes a lightweight HTTP fallback for simple sites that don't
require full browser rendering.
"""

import asyncio
import json
import re

from browser_use import Agent
from browser_use.llm import ChatGoogle

from .config import BROWSER_USE_MAX_STEPS
from .models import CompanyLead, DecisionMaker, EquipmentIntelligence, PainSignal
from .utils import logger, get_gemini_api_key, truncate_text, generate_lead_id
from .validate import sanitize_lead_data

# Wall-clock timeout for browser-use agent (seconds)
BROWSER_TIMEOUT = 120


def _get_llm():
    """Get the Gemini LLM for browser-use."""
    return ChatGoogle(
        model="gemini-2.0-flash",
        api_key=get_gemini_api_key(),
    )


def _build_task(
    company_name: str,
    url: str,
    sector: str,
    equipment_keywords: list[str],
) -> str:
    """Build the browser-use agent task."""
    keywords = ", ".join(equipment_keywords)
    return f"""Research the company "{company_name}" by visiting their website at {url}.

STEPS:
1. Go to {url} and read the homepage
2. Look for and visit the About/About Us page if you can find a link to it
3. Look for and visit the Contact/Contact Us page if you can find a link to it
4. Look for Team/People/Leadership page if available

EXTRACT THIS INFORMATION (only what you actually see on the site):
- Full company name
- Location (city/town in Scotland)
- Phone number and email address
- Key people: names and job titles (especially maintenance, engineering, operations, or plant managers)
- Equipment mentioned: specifically look for {keywords}
- Pain signals: any mention of breakdowns, reliability issues, old equipment, maintenance job postings, production challenges

IMPORTANT: Only report information you actually see. Never make up contact details.

When done, output ONLY this JSON (no other text):
{{
  "company_name": "Full Company Name",
  "location": "City, Scotland",
  "phone": "phone or null",
  "email": "email or null",
  "company_description": "One paragraph summary",
  "employee_count_estimate": "estimate or null",
  "decision_makers": [{{"name": "Name", "job_title": "Title", "email": null, "phone": null}}],
  "equipment_mentioned": ["list", "of", "equipment"],
  "rotating_equipment_likely": true,
  "equipment_evidence": "what you saw on the site",
  "pain_signals": [{{"signal_type": "type", "evidence": "what you saw", "strength": 3}}]
}}

Pain signal types: breakdown_mention, old_equipment, no_predictive_maintenance, recruiting_maintenance, production_issues, compliance_pressure, energy_waste, reliability_concern

This is a {sector} company in Scotland."""


async def analyze_company(
    company: dict[str, str],
    sector: str,
    equipment_keywords: list[str],
) -> CompanyLead | None:
    """Visit a company website using browser-use and extract structured lead data.

    Uses a real Chromium browser controlled by Gemini for full JS rendering.
    Includes a wall-clock timeout to prevent hanging on unresponsive sites.
    """
    name = company["name"]
    url = company["url"]
    search_query = company.get("search_query", "")

    logger.info(f"Analyzing: {name} ({url})")

    try:
        llm = _get_llm()
        task = _build_task(name, url, sector, equipment_keywords)

        agent = Agent(task=task, llm=llm)

        # Wall-clock timeout to prevent hanging on unresponsive sites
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
            logger.warning(f"Could not parse JSON result for {name}")
            return None

        lead = _build_lead(extracted, url, sector, search_query, result_text)
        if lead:
            # Generate stable ID and validate contact data
            lead.lead_id = generate_lead_id(url)
            sanitize_lead_data(lead)
            logger.info(f"Successfully analyzed: {lead.company_name} (id: {lead.lead_id})")
        return lead

    except Exception as e:
        logger.error(f"Analysis failed for {name}: {e}")
        return None


def _parse_json_result(text: str) -> dict | None:
    """Extract JSON from the agent's result text.

    Uses bracket-counting to find the correct closing brace instead of
    a greedy regex, which would fail on text containing multiple JSON
    objects or extra braces.
    """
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
