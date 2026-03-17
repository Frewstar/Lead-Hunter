"""Stage 3: Lead scoring via deterministic pre-score + Gemini Flash.

First computes a deterministic base score from structured data already
extracted during analysis (equipment, pain signals, contacts). Then
sends to Gemini for nuanced scoring and cold call prep generation.
"""

import json
import math

from google import genai

from .models import CompanyLead, LeadScore
from .profile import BusinessProfile, build_scoring_prompt
from .utils import logger, get_gemini_api_key

# Module-level client, created once on first use
_gemini_client: genai.Client | None = None


def _get_client() -> genai.Client:
    """Get or create the shared Gemini client."""
    global _gemini_client
    if _gemini_client is None:
        _gemini_client = genai.Client(api_key=get_gemini_api_key())
    return _gemini_client


def compute_base_scores(lead: CompanyLead) -> dict[str, int]:
    """Compute deterministic base scores from structured lead data.

    Uses the actual extracted data (equipment list, pain signals,
    decision makers) to produce a floor score before LLM evaluation.
    This ensures scores are grounded in evidence, not just LLM opinion.

    Returns:
        Dict with equipment_score, pain_score, accessibility_score (each 1-5).
    """
    # Equipment score: based on count and type of equipment found
    equip = lead.equipment
    equip_count = len(equip.equipment_mentioned)
    if equip_count >= 5:
        equipment_score = 5
    elif equip_count >= 3:
        equipment_score = 4
    elif equip_count >= 1:
        equipment_score = 3
    elif equip.rotating_equipment_likely:
        equipment_score = 2
    else:
        equipment_score = 1

    # Pain score: based on count and strength of pain signals
    if lead.pain_signals:
        avg_strength = sum(ps.strength for ps in lead.pain_signals) / len(lead.pain_signals)
        signal_count = len(lead.pain_signals)
        if signal_count >= 3 and avg_strength >= 3:
            pain_score = 5
        elif signal_count >= 2 or avg_strength >= 4:
            pain_score = 4
        elif avg_strength >= 3:
            pain_score = 3
        else:
            pain_score = 2
    else:
        pain_score = 1

    # Accessibility score: based on quality of contact info
    has_dm_with_title = any(
        dm.name and dm.job_title for dm in lead.decision_makers
    )
    has_dm_email = any(dm.email for dm in lead.decision_makers)
    has_dm_phone = any(dm.phone for dm in lead.decision_makers)
    has_company_contact = bool(lead.phone or lead.email)

    if has_dm_with_title and (has_dm_email or has_dm_phone):
        accessibility_score = 5
    elif has_dm_with_title:
        accessibility_score = 4
    elif has_company_contact and lead.decision_makers:
        accessibility_score = 3
    elif has_company_contact:
        accessibility_score = 2
    else:
        accessibility_score = 1

    return {
        "equipment_score": equipment_score,
        "pain_score": pain_score,
        "accessibility_score": accessibility_score,
    }


def _get_weights(profile: BusinessProfile | None) -> dict[str, float]:
    """Get scoring weights from profile or defaults."""
    if profile:
        return {dim.name: dim.weight for dim in profile.scoring}
    return {
        "equipment_score": 0.40,
        "pain_score": 0.35,
        "accessibility_score": 0.25,
    }


async def score_lead(
    lead: CompanyLead,
    profile: BusinessProfile | None = None,
) -> CompanyLead:
    """Score a lead using deterministic pre-scoring + Gemini Flash.

    1. Computes base scores from structured data (equipment, pain, contacts).
    2. Sends to Gemini for nuanced scoring and call prep generation.
    3. Averages base and LLM scores for the final result.
    """
    base = compute_base_scores(lead)
    weights = _get_weights(profile)

    logger.info(
        f"  Base scores for {lead.company_name}: "
        f"E:{base['equipment_score']} P:{base['pain_score']} A:{base['accessibility_score']}"
    )

    scoring_prompt = build_scoring_prompt(profile) if profile else _default_scoring_prompt()

    client = _get_client()
    lead_summary = _build_lead_summary(lead)

    prompt = (
        f"{scoring_prompt}\n\n"
        f"Score this lead and generate cold call prep:\n\n"
        f"{lead_summary}\n\n"
        f"Deterministic base scores (from structured data):\n"
        f"  Equipment: {base['equipment_score']}/5, "
        f"Pain: {base['pain_score']}/5, "
        f"Accessibility: {base['accessibility_score']}/5\n\n"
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
            llm_data = _parse_score_response(response.text)

            if llm_data:
                # Average base and LLM scores for a balanced result
                final = {}
                for key in ["equipment_score", "pain_score", "accessibility_score"]:
                    avg = (base[key] + llm_data[key]) / 2
                    final[key] = max(1, min(5, int(math.ceil(avg))))

                overall = int(math.ceil(
                    final["equipment_score"] * weights.get("equipment_score", 0.40)
                    + final["pain_score"] * weights.get("pain_score", 0.35)
                    + final["accessibility_score"] * weights.get("accessibility_score", 0.25)
                ))
                overall = max(1, min(5, overall))

                lead.score = LeadScore(
                    overall_score=overall,
                    equipment_score=final["equipment_score"],
                    pain_score=final["pain_score"],
                    accessibility_score=final["accessibility_score"],
                    reasoning=llm_data.get("reasoning", ""),
                )
                lead.suggested_opening = llm_data.get("suggested_opening", "")
                lead.suggested_value_prop = llm_data.get("suggested_value_prop", "")

                logger.info(
                    f"Scored {lead.company_name}: {overall}/5 "
                    f"(E:{final['equipment_score']} "
                    f"P:{final['pain_score']} "
                    f"A:{final['accessibility_score']})"
                )
                return lead

        logger.warning(f"Could not parse LLM score for {lead.company_name}, using base scores")

    except Exception as e:
        logger.error(f"LLM scoring failed for {lead.company_name}: {e}")
        logger.info(f"Falling back to base scores for {lead.company_name}")

    # Fallback: use base scores only (never leave a lead unscored)
    overall = int(math.ceil(
        base["equipment_score"] * weights.get("equipment_score", 0.40)
        + base["pain_score"] * weights.get("pain_score", 0.35)
        + base["accessibility_score"] * weights.get("accessibility_score", 0.25)
    ))
    overall = max(1, min(5, overall))

    lead.score = LeadScore(
        overall_score=overall,
        equipment_score=base["equipment_score"],
        pain_score=base["pain_score"],
        accessibility_score=base["accessibility_score"],
        reasoning="Scored using deterministic base scores (LLM unavailable)",
    )
    return lead


def _default_scoring_prompt() -> str:
    """Fallback scoring prompt when no profile is loaded."""
    return """You are a lead scoring assistant. Score each lead on three dimensions (1-5):

EQUIPMENT SCORE: How much relevant infrastructure/equipment does this company have?
PAIN SCORE: How much do they need help? Look for pain signals, growth, and challenges.
ACCESSIBILITY SCORE: How easy is it to reach decision makers?

OVERALL SCORE = weighted average: Equipment (40%) + Pain (35%) + Accessibility (25%)

Also generate a cold call opening line and value proposition."""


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
    """Parse the scoring response using bracket-counting for reliable extraction."""
    start = raw_result.find("{")
    if start == -1:
        return None

    depth = 0
    in_string = False
    escape_next = False
    for i, ch in enumerate(raw_result[start:], start):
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
                    data = json.loads(raw_result[start : i + 1])
                    required = ["equipment_score", "pain_score", "accessibility_score"]
                    if all(k in data for k in required):
                        for key in required:
                            data[key] = max(1, min(5, int(data[key])))
                        return data
                except (json.JSONDecodeError, ValueError):
                    pass
                return None

    return None
