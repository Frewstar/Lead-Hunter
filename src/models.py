"""Pydantic data models for Ailsa Lead Hunter."""

import hashlib
from pydantic import BaseModel, Field
from typing import Optional
from enum import Enum
from datetime import datetime


class IndustrySector(str, Enum):
    WHISKY_DISTILLERY = "Whisky & Distillery"
    FOOD_BEVERAGE = "Food & Beverage"
    OIL_GAS = "Oil & Gas"
    PHARMA = "Pharmaceutical"
    CHEMICALS = "Chemical Processing"
    PAPER_PULP = "Paper & Pulp"
    POWER_GENERATION = "Power Generation"
    WATER_TREATMENT = "Water Treatment"
    MANUFACTURING = "Manufacturing"
    MINING_QUARRYING = "Mining & Quarrying"
    MARINE = "Marine & Offshore"
    RENEWABLES = "Renewables"
    TIMBER = "Timber & Sawmills"
    TEXTILES = "Textiles"


class DecisionMaker(BaseModel):
    name: Optional[str] = None
    job_title: Optional[str] = None
    email: Optional[str] = None
    phone: Optional[str] = None
    linkedin_url: Optional[str] = None
    source: str = Field(
        default="website",
        description="Where this contact was found: website, linkedin, directory",
    )


class EquipmentIntelligence(BaseModel):
    equipment_mentioned: list[str] = Field(
        default_factory=list,
        description="Specific equipment types found on the website",
    )
    rotating_equipment_likely: bool = Field(
        default=False,
        description="Whether the company likely operates rotating equipment",
    )
    equipment_evidence: str = Field(
        default="",
        description="Text evidence from the website about equipment",
    )


class PainSignalType(str, Enum):
    BREAKDOWN_MENTION = "breakdown_mention"
    OLD_EQUIPMENT = "old_equipment"
    NO_PREDICTIVE_MAINTENANCE = "no_predictive_maintenance"
    RECRUITING_MAINTENANCE = "recruiting_maintenance"
    PRODUCTION_ISSUES = "production_issues"
    COMPLIANCE_PRESSURE = "compliance_pressure"
    ENERGY_WASTE = "energy_waste"
    RELIABILITY_CONCERN = "reliability_concern"


class PainSignal(BaseModel):
    signal_type: str = Field(
        description=(
            "Category: breakdown_mention, old_equipment, no_predictive_maintenance, "
            "recruiting_maintenance, production_issues, compliance_pressure, "
            "energy_waste, reliability_concern"
        ),
    )
    evidence: str = Field(description="The actual text or context from the website")
    strength: int = Field(
        ge=1,
        le=5,
        description="How strong this signal is (1=weak hint, 5=explicit need)",
    )


class LeadScore(BaseModel):
    overall_score: int = Field(
        ge=1, le=5, description="1=unlikely fit, 5=perfect fit for condition monitoring"
    )
    equipment_score: int = Field(ge=1, le=5)
    pain_score: int = Field(ge=1, le=5)
    accessibility_score: int = Field(ge=1, le=5)
    reasoning: str = Field(description="Brief explanation of the score")


class CompanyLead(BaseModel):
    lead_id: str = Field(
        default="",
        description="Unique ID derived from domain name for cross-run deduplication",
    )
    company_name: str
    website_url: str
    industry_sector: str
    sub_sector: Optional[str] = None
    location: Optional[str] = None
    postcode: Optional[str] = None
    phone: Optional[str] = None
    email: Optional[str] = None

    company_description: str = Field(
        default="", description="One-paragraph summary of what the company does"
    )
    employee_count_estimate: Optional[str] = None

    decision_makers: list[DecisionMaker] = Field(default_factory=list)
    equipment: EquipmentIntelligence = Field(default_factory=EquipmentIntelligence)
    pain_signals: list[PainSignal] = Field(default_factory=list)
    score: LeadScore = Field(
        default_factory=lambda: LeadScore(
            overall_score=1,
            equipment_score=1,
            pain_score=1,
            accessibility_score=1,
            reasoning="Not yet scored",
        )
    )

    search_query_used: str = ""
    scraped_at: str = Field(default_factory=lambda: datetime.now().isoformat())
    raw_website_text_snippet: str = Field(
        default="", description="First 500 chars of extracted website text"
    )

    suggested_opening: str = Field(
        default="", description="AI-generated cold call opening line"
    )
    suggested_value_prop: str = Field(
        default="", description="AI-generated value proposition"
    )


class SkippedCompany(BaseModel):
    name: str
    url: str
    reason: str = Field(description="Why this company was skipped or failed")


class SearchRun(BaseModel):
    run_id: str
    search_config: str
    started_at: str
    completed_at: str = ""
    total_companies_found: int = 0
    total_companies_analyzed: int = 0
    leads: list[CompanyLead] = Field(default_factory=list)
    skipped: list[SkippedCompany] = Field(
        default_factory=list,
        description="Companies that were skipped or failed during analysis",
    )
