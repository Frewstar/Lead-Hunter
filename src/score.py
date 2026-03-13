"""Stage 3: Lead scoring via Gemini Flash (free tier).

Scores each lead and generates cold call prep.
No paid API needed — uses Google Gemini free tier.
"""

import json
import re

from google import genai

from .config import SCORING_SYSTEM_PROMPT, EQUIPMENT_WEIGHT, PAIN_WEIGHT, ACCESSIBILITY_WEIGHT
from .models import CompanyLead, LeadScore
from .utils import logger, get_gemini_api_key


async def score_lead(lead: CompanyLead) -> CompanyLead:
    """Score a lead and generate cold call prep using Gemini Flash.

    Free tier: 15 RPM, 1M tokens/day — more than enough.
    """
    client = genai.Client(api_key=get_gemini_api_key())
    lead_summary = _build_lead_summary(lead)

    prompt = (
        f"{SCORING_SYSTEM_PROMPT}\n\n"
        f"Score this lead and generate cold call prep:\n\n"
        f"{lead_summary}\n\n"
        f"Return a JSON object with:\n"
        f'{{"equipment_score": 1-5, "pain_score": 1-5, '
        f'"accessibility_score": 1-5, "reasoning": "...", '
        f'"suggested_opening": "...", "suggested_value_prop": "..."}}'
    )

    try:
        response = client.models.generate_content(
            model="gemini-2.0-flash",
            contents=prompt,
        )

        if response.text:
            score_data = _parse_score_response(response.text)

            if score_data:
                overall = round(
                    score_data["equipment_score"] * EQUIPMENT_WEIGHT
                    + score_data["pain_score"] * PAIN_WEIGHT
                    + score_data["accessibility_score"] * ACCESSIBILITY_WEIGHT
                )
                overall = max(1, min(5, overall))

                lead.score = LeadScore(
                    overall_score=overall,
                    equipment_score=score_data["equipment_score"],
                    pain_score=score_data["pain_score"],
                    accessibility_score=score_data["accessibility_score"],
                    reasoning=score_data.get("reasoning", ""),
                )
                lead.suggested_opening = score_data.get("suggested_opening", "")
                lead.suggested_value_prop = score_data.get("suggested_value_prop", "")

                logger.info(
                    f"Scored {lead.company_name}: {overall}/5 "
                    f"(E:{score_data['equipment_score']} "
                    f"P:{score_data['pain_score']} "
                    f"A:{score_data['accessibility_score']})"
                )
            else:
                logger.warning(f"Could not parse score for {lead.company_name}")

    except Exception as e:
        logger.error(f"Scoring failed for {lead.company_name}: {e}")

    return lead


def _build_lead_summary(lead: CompanyLead) -> str:
    """Build a text summary of lead data for the scoring prompt."""
    lines = [
        f"Company: {lead.company_name}",
        f"Sector: {lead.industry_sector}",
        f"Location: {lead.location or 'Unknown'}",
        f"Website: {lead.website_url}",
        f"Description: {lead.company_description}",
    ]

    if lead.phone:
        lines.append(f"Phone: {lead.phone}")
    if lead.email:
        lines.append(f"Email: {lead.email}")

    if lead.decision_makers:
        lines.append("\nDecision Makers:")
        for dm in lead.decision_makers:
            parts = [dm.name or "Unknown"]
            if dm.job_title:
                parts.append(f"({dm.job_title})")
            if dm.email:
                parts.append(f"- {dm.email}")
            if dm.phone:
                parts.append(f"- {dm.phone}")
            lines.append(f"  - {' '.join(parts)}")

    if lead.equipment.equipment_mentioned:
        lines.append(
            f"\nEquipment mentioned: {', '.join(lead.equipment.equipment_mentioned)}"
        )
    lines.append(
        f"Rotating equipment likely: {lead.equipment.rotating_equipment_likely}"
    )
    if lead.equipment.equipment_evidence:
        lines.append(f"Equipment evidence: {lead.equipment.equipment_evidence}")

    if lead.pain_signals:
        lines.append("\nPain signals:")
        for ps in lead.pain_signals:
            lines.append(
                f"  - [{ps.signal_type}] (strength {ps.strength}/5): {ps.evidence}"
            )

    if lead.raw_website_text_snippet:
        lines.append(f"\nWebsite text snippet: {lead.raw_website_text_snippet}")

    return "\n".join(lines)


def _parse_score_response(raw_result: str) -> dict | None:
    """Parse the scoring response."""
    match = re.search(r"\{[\s\S]*\}", raw_result)
    if not match:
        return None

    try:
        data = json.loads(match.group())
        required = ["equipment_score", "pain_score", "accessibility_score"]
        if all(k in data for k in required):
            for key in required:
                data[key] = max(1, min(5, int(data[key])))
            return data
    except (json.JSONDecodeError, ValueError):
        pass

    return None
