"""Operational constants for Lead Hunter.

Business-specific configuration (sectors, scoring rubrics, outreach templates)
lives in profile JSON files under profiles/. See src/profile.py for details.

This module only contains operational constants that are the same
regardless of which business profile is loaded.
"""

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
