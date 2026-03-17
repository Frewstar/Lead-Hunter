"""Search configurations and scoring rubric for Ailsa Lead Hunter."""

# Scottish industry search configurations
# Each sector has targeted Google queries and equipment keywords to look for
SEARCH_CONFIGS = [
    {
        "sector": "Whisky & Distillery",
        "queries": [
            "whisky distillery Scotland",
            "Scotch whisky distillery operations",
            "grain distillery Scotland",
        ],
        "equipment_keywords": [
            "mash tun", "still", "pump", "compressor", "cooling",
            "bottling line", "conveyor", "motor", "fan", "boiler",
        ],
    },
    {
        "sector": "Food & Beverage",
        "queries": [
            "food manufacturing Scotland",
            "beverage production Scotland",
            "dairy processing Scotland",
            "fish processing Scotland",
            "meat processing plant Scotland",
            "brewery Scotland",
        ],
        "equipment_keywords": [
            "production line", "conveyor", "refrigeration", "compressor",
            "pump", "mixer", "agitator", "packaging",
        ],
    },
    {
        "sector": "Oil & Gas",
        "queries": [
            "oil gas operator Aberdeen Scotland",
            "petroleum refinery Scotland",
            "gas processing plant Scotland",
        ],
        "equipment_keywords": [
            "pump", "compressor", "turbine", "motor", "gearbox",
            "valve", "separator", "heat exchanger",
        ],
    },
    {
        "sector": "Pharmaceutical",
        "queries": [
            "pharmaceutical manufacturing Scotland",
            "pharma production facility Scotland",
            "biotech manufacturing Scotland",
        ],
        "equipment_keywords": [
            "HVAC", "cleanroom", "compressor", "pump", "chiller",
            "air handling unit", "centrifuge",
        ],
    },
    {
        "sector": "Paper & Pulp",
        "queries": [
            "paper mill Scotland",
            "pulp manufacturing Scotland",
            "tissue manufacturing Scotland",
        ],
        "equipment_keywords": [
            "paper machine", "dryer", "fan", "pump", "conveyor",
            "motor", "gearbox", "roller",
        ],
    },
    {
        "sector": "Power Generation",
        "queries": [
            "power station Scotland",
            "biomass power plant Scotland",
            "combined heat power CHP Scotland",
            "energy from waste Scotland",
        ],
        "equipment_keywords": [
            "turbine", "generator", "pump", "fan", "compressor",
            "motor", "boiler feed pump", "cooling tower",
        ],
    },
    {
        "sector": "Water Treatment",
        "queries": [
            "water treatment works Scotland",
            "wastewater treatment Scotland",
        ],
        "equipment_keywords": [
            "pump", "blower", "aerator", "motor", "gearbox",
            "mixer", "compressor", "centrifuge",
        ],
    },
    {
        "sector": "Chemical Processing",
        "queries": [
            "chemical plant Scotland",
            "chemical manufacturing Scotland",
            "petrochemical Scotland",
        ],
        "equipment_keywords": [
            "reactor", "pump", "compressor", "agitator", "motor",
            "heat exchanger", "centrifuge", "fan",
        ],
    },
    {
        "sector": "Manufacturing",
        "queries": [
            "manufacturing plant Scotland",
            "engineering company Scotland",
            "production facility Scotland",
        ],
        "equipment_keywords": [
            "CNC", "motor", "pump", "compressor", "conveyor",
            "fan", "gearbox", "hydraulic",
        ],
    },
    {
        "sector": "Timber & Sawmills",
        "queries": [
            "sawmill Scotland",
            "timber processing Scotland",
        ],
        "equipment_keywords": [
            "saw", "conveyor", "motor", "fan", "dust extraction",
            "hydraulic", "gearbox",
        ],
    },
]

# Region codes for DuckDuckGo search
REGION_CODES = {
    "Scotland": "uk-en",
    "UK": "uk-en",
    "United Kingdom": "uk-en",
    "US": "us-en",
    "United States": "us-en",
    "Germany": "de-de",
    "France": "fr-fr",
    "Australia": "au-en",
    "Canada": "ca-en",
}

# Rate limiting configuration
DELAY_BETWEEN_GOOGLE_SEARCHES = 15  # seconds
DELAY_BETWEEN_SITE_VISITS = 5  # seconds
MAX_LEADS_PER_RUN = 30  # cap per run

# browser-use configuration
BROWSER_USE_MAX_STEPS = 20  # Max LLM steps per site visit

# Scoring rubric weights
EQUIPMENT_WEIGHT = 0.40
PAIN_WEIGHT = 0.35
ACCESSIBILITY_WEIGHT = 0.25

# Scoring system prompt for the Claude API scoring stage
SCORING_SYSTEM_PROMPT = """You are a lead scoring assistant for Ailsa Reliability Solutions,
a condition monitoring and asset reliability services company based in Scotland.

Ailsa provides: vibration analysis, thermography, oil analysis, motor current signature analysis (MCSA),
laser alignment, and predictive maintenance consulting.

Score each lead on three dimensions (1-5 scale):

EQUIPMENT SCORE:
5 = Website explicitly mentions heavy rotating equipment (pumps, compressors, turbines, motors, fans, gearboxes)
4 = Industry strongly implies rotating equipment (oil & gas, power gen, water treatment)
3 = Industry moderately implies equipment (food manufacturing, distillery, paper mill)
2 = General manufacturing, some equipment possible
1 = Primarily office/service business, unlikely to have critical rotating equipment

PAIN SCORE:
5 = Explicit mention of breakdowns, reliability issues, or actively seeking maintenance solutions
4 = Job postings for maintenance staff, mentions of old equipment, production targets
3 = General "continuous improvement" or "operational excellence" language
2 = No specific pain signals but industry known for reliability challenges
1 = No pain signals detected

ACCESSIBILITY SCORE:
5 = Named maintenance/engineering manager with email or phone found
4 = Named relevant contact found (plant manager, ops director)
3 = General company phone/email found, can identify department
2 = Only general info@ or reception contact
1 = No contact information found

OVERALL SCORE = weighted average: Equipment (40%) + Pain (35%) + Accessibility (25%), rounded to nearest integer.

Also generate:
- A tailored cold call opening line (max 2 sentences, reference something specific about their business)
- A value proposition (max 3 sentences, connect their industry/equipment to Ailsa's services)

Only extract information actually visible in the provided data. Never fabricate contact details."""


def get_sector_config(sector_name: str) -> dict | None:
    """Get search config for a specific sector."""
    for config in SEARCH_CONFIGS:
        if config["sector"].lower() == sector_name.lower():
            return config
    return None


def get_all_sectors() -> list[str]:
    """Get list of all available sector names."""
    return [config["sector"] for config in SEARCH_CONFIGS]
