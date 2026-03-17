"""Business profile — configurable identity for any sales team.

A profile defines who you are, what you sell, what to look for in prospects,
and how to score and reach out. This makes Lead Hunter work for any business,
not just condition monitoring.

Usage:
    profile = load_profile("profiles/ailsa_condition_monitoring.json")
    prompt = build_scoring_prompt(profile)
"""

import json
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

from .utils import logger


class ScoringDimension(BaseModel):
    name: str = Field(description="Internal field name, e.g. 'equipment_score'")
    label: str = Field(description="Display label, e.g. 'Equipment' or 'Technology'")
    weight: float = Field(ge=0, le=1, description="Weight in overall score (0-1)")
    rubric: str = Field(description="1-5 scoring rubric for the LLM")


class AnalysisConfig(BaseModel):
    target_keywords_label: str = Field(
        default="Equipment",
        description="Label for what to look for, e.g. 'Equipment', 'Technology', 'Services'",
    )
    target_signals_label: str = Field(
        default="Pain signals",
        description="Label for signals, e.g. 'Pain signals', 'IT issues', 'Needs'",
    )
    what_to_look_for: str = Field(
        description="Instructions for what to extract from websites. Use {keywords} placeholder.",
    )
    signal_types: list[str] = Field(
        description="List of signal type categories the LLM should use",
    )


class OutreachConfig(BaseModel):
    email_subject_template: str = Field(
        default="Improving operations at {company_name}",
        description="Email subject line. Use {company_name} placeholder.",
    )
    services_summary: str = Field(
        default="",
        description="One-line summary of your services for email body",
    )
    sign_off_name: str = Field(default="[Your Name]")
    sign_off_company: str = Field(default="[Your Company]")
    sign_off_phone: str = Field(default="[Phone]")
    sign_off_email: str = Field(default="[Email]")
    default_value_prop: str = Field(
        default="We help companies like yours improve operations and reduce costs.",
        description="Fallback value proposition if AI doesn't generate one",
    )


class SectorConfig(BaseModel):
    sector: str
    queries: list[str]
    target_keywords: list[str] = Field(default_factory=list)


class BusinessProfile(BaseModel):
    business_name: str
    business_description: str
    services: list[str] = Field(default_factory=list)
    target_region: str = Field(default="Scotland")

    search_configs: list[SectorConfig] = Field(default_factory=list)

    scoring: list[ScoringDimension] = Field(
        description="Three scoring dimensions with weights that sum to 1.0"
    )

    analysis: AnalysisConfig
    outreach: OutreachConfig = Field(default_factory=OutreachConfig)


def load_profile(path: str) -> BusinessProfile:
    """Load a business profile from a JSON file."""
    filepath = Path(path)
    if not filepath.exists():
        raise FileNotFoundError(f"Profile not found: {path}")

    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)

    profile = BusinessProfile(**data)
    logger.info(f"Loaded profile: {profile.business_name} ({path})")
    return profile


def list_profiles(directory: str = "profiles") -> list[dict]:
    """List all available profile files in a directory."""
    prof_dir = Path(directory)
    if not prof_dir.exists():
        return []

    profiles = []
    for path in sorted(prof_dir.glob("*.json")):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            profiles.append({
                "name": data.get("business_name", path.stem),
                "description": data.get("business_description", ""),
                "sectors": len(data.get("search_configs", [])),
                "filepath": str(path),
            })
        except (json.JSONDecodeError, KeyError):
            continue

    return profiles


def build_scoring_prompt(profile: BusinessProfile) -> str:
    """Build the scoring system prompt from a business profile."""
    services_list = ", ".join(profile.services) if profile.services else "our services"

    lines = [
        f"You are a lead scoring assistant for {profile.business_name},",
        f"{profile.business_description}.",
        "",
        f"{profile.business_name} provides: {services_list}.",
        "",
        "Score each lead on three dimensions (1-5 scale):",
        "",
    ]

    for dim in profile.scoring:
        lines.append(f"{dim.label.upper()} SCORE:")
        lines.append(dim.rubric)
        lines.append("")

    # Build weight description
    weight_parts = []
    for dim in profile.scoring:
        pct = int(dim.weight * 100)
        weight_parts.append(f"{dim.label} ({pct}%)")
    lines.append(f"OVERALL SCORE = weighted average: {' + '.join(weight_parts)}, rounded to nearest integer.")
    lines.append("")
    lines.append("Also generate:")
    lines.append("- A tailored cold call opening line (max 2 sentences, reference something specific about their business)")
    lines.append("- A value proposition (max 3 sentences, connect their industry to our services)")
    lines.append("")
    lines.append("Only extract information actually visible in the provided data. Never fabricate contact details.")

    return "\n".join(lines)


def build_analysis_instructions(
    profile: BusinessProfile,
    keywords: list[str],
) -> str:
    """Build website analysis extraction instructions from a profile."""
    keywords_str = ", ".join(keywords)
    instructions = profile.analysis.what_to_look_for.replace("{keywords}", keywords_str)
    signal_types = ", ".join(profile.analysis.signal_types)

    return (
        f"{instructions}\n\n"
        f"{profile.analysis.target_signals_label} types: {signal_types}"
    )


def get_profile_sector_config(profile: BusinessProfile, sector_name: str) -> SectorConfig | None:
    """Get search config for a specific sector from a profile."""
    for config in profile.search_configs:
        if config.sector.lower() == sector_name.lower():
            return config
    return None


def get_profile_sectors(profile: BusinessProfile) -> list[str]:
    """Get list of all sector names from a profile."""
    return [config.sector for config in profile.search_configs]
