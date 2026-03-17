"""Export leads to CSV, and generate formatted sales reports.

Provides multiple output formats beyond the default JSON so that
sales teams can immediately use the results in spreadsheets or CRMs.
"""

import csv
import json
from pathlib import Path

from .models import SearchRun, CompanyLead
from .utils import logger


def export_csv(run: SearchRun, output_dir: str = "output") -> str:
    """Export leads to a CSV file ready for import into CRMs or spreadsheets.

    Columns: Company, Sector, Location, Score, Equipment Score, Pain Score,
    Accessibility Score, Phone, Email, Website, Contact Name, Contact Title,
    Contact Email, Equipment Found, Pain Signals, Opening Line, Value Prop.

    Args:
        run: The completed SearchRun with scored leads.
        output_dir: Directory to write the CSV file.

    Returns:
        Path to the saved CSV file.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    safe_config = run.search_config.replace(" ", "_").replace("&", "and").lower()
    filename = f"leads_{safe_config}_{run.run_id}.csv"
    filepath = output_path / filename

    with open(filepath, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Company", "Sector", "Location", "Overall Score",
            "Equipment Score", "Pain Score", "Accessibility Score",
            "Phone", "Email", "Website",
            "Contact Name", "Contact Title", "Contact Email",
            "Equipment Found", "Pain Signals",
            "Opening Line", "Value Proposition", "Score Reasoning",
        ])

        for lead in run.leads:
            # Primary contact
            contact_name = ""
            contact_title = ""
            contact_email = ""
            if lead.decision_makers:
                dm = lead.decision_makers[0]
                contact_name = dm.name or ""
                contact_title = dm.job_title or ""
                contact_email = dm.email or ""

            equipment = ", ".join(lead.equipment.equipment_mentioned)
            pain = "; ".join(
                f"{ps.signal_type} ({ps.strength}/5): {ps.evidence}"
                for ps in lead.pain_signals
            )

            writer.writerow([
                lead.company_name,
                lead.industry_sector,
                lead.location or "",
                lead.score.overall_score,
                lead.score.equipment_score,
                lead.score.pain_score,
                lead.score.accessibility_score,
                lead.phone or "",
                lead.email or "",
                lead.website_url,
                contact_name,
                contact_title,
                contact_email,
                equipment,
                pain,
                lead.suggested_opening,
                lead.suggested_value_prop,
                lead.score.reasoning,
            ])

    logger.info(f"CSV exported to {filepath}")
    return str(filepath)


def export_call_sheet(run: SearchRun, output_dir: str = "output", min_score: int = 1) -> str:
    """Export a formatted call sheet as a text file for sales reps.

    Includes only leads at or above the min_score threshold, formatted
    for easy reading during cold calls.

    Args:
        run: The completed SearchRun.
        output_dir: Output directory.
        min_score: Minimum overall score to include (1-5).

    Returns:
        Path to the saved call sheet.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    safe_config = run.search_config.replace(" ", "_").replace("&", "and").lower()
    filename = f"call_sheet_{safe_config}_{run.run_id}.txt"
    filepath = output_path / filename

    qualified = [l for l in run.leads if l.score.overall_score >= min_score]

    with open(filepath, "w", encoding="utf-8") as f:
        f.write(f"CALL SHEET — {run.search_config}\n")
        f.write(f"Generated: {run.completed_at}\n")
        f.write(f"Leads: {len(qualified)} (score >= {min_score})\n")
        f.write("=" * 70 + "\n\n")

        for i, lead in enumerate(qualified, 1):
            f.write(f"--- Lead #{i}: {lead.company_name} ---\n")
            f.write(f"Score: {lead.score.overall_score}/5 ")
            f.write(f"(Equipment: {lead.score.equipment_score}, ")
            f.write(f"Pain: {lead.score.pain_score}, ")
            f.write(f"Access: {lead.score.accessibility_score})\n")
            f.write(f"Sector: {lead.industry_sector}\n")
            f.write(f"Location: {lead.location or 'Unknown'}\n")
            f.write(f"Website: {lead.website_url}\n")

            if lead.phone:
                f.write(f"Phone: {lead.phone}\n")
            if lead.email:
                f.write(f"Email: {lead.email}\n")

            if lead.decision_makers:
                f.write("\nKey Contacts:\n")
                for dm in lead.decision_makers:
                    parts = [f"  - {dm.name or 'Unknown'}"]
                    if dm.job_title:
                        parts.append(f"({dm.job_title})")
                    if dm.email:
                        parts.append(f"| {dm.email}")
                    if dm.phone:
                        parts.append(f"| {dm.phone}")
                    f.write(" ".join(parts) + "\n")

            if lead.suggested_opening:
                f.write(f"\nOpening Line:\n  \"{lead.suggested_opening}\"\n")

            if lead.suggested_value_prop:
                f.write(f"\nValue Proposition:\n  {lead.suggested_value_prop}\n")

            if lead.equipment.equipment_mentioned:
                f.write(f"\nEquipment: {', '.join(lead.equipment.equipment_mentioned)}\n")

            if lead.pain_signals:
                f.write("\nPain Signals:\n")
                for ps in lead.pain_signals:
                    f.write(f"  - [{ps.signal_type}] {ps.evidence} (strength: {ps.strength}/5)\n")

            f.write("\n" + "-" * 70 + "\n\n")

    logger.info(f"Call sheet exported to {filepath}")
    return str(filepath)


def generate_email_draft(lead: CompanyLead, profile=None) -> str:
    """Generate a cold email draft for a specific lead.

    Uses the AI-generated value proposition and opening line
    to create a ready-to-send email template.

    Args:
        lead: A scored CompanyLead.
        profile: Optional BusinessProfile for customised templates.

    Returns:
        Formatted email draft as a string.
    """
    contact_name = "there"
    if lead.decision_makers:
        first = lead.decision_makers[0]
        if first.name:
            contact_name = first.name.split()[0]  # First name only

    company = lead.company_name

    # Use profile settings or sensible defaults
    if profile:
        outreach = profile.outreach
        subject = outreach.email_subject_template.replace("{company_name}", company)
        default_vp = outreach.default_value_prop
        services = outreach.services_summary
        sign_name = outreach.sign_off_name
        sign_company = outreach.sign_off_company
        sign_phone = outreach.sign_off_phone
        sign_email = outreach.sign_off_email
        biz_name = profile.business_name
    else:
        subject = f"Improving operations at {company}"
        default_vp = "We help companies like yours improve operations and reduce costs."
        services = "our specialist services"
        sign_name = "[Your Name]"
        sign_company = "[Your Company]"
        sign_phone = "[Phone]"
        sign_email = "[Email]"
        biz_name = "our company"

    value_prop = lead.suggested_value_prop or default_vp

    equipment_line = ""
    if lead.equipment.equipment_mentioned:
        equip = ", ".join(lead.equipment.equipment_mentioned[:3])
        equipment_line = (
            f"\nI noticed you use {equip} — these are exactly the areas "
            f"where our {services} deliver the strongest results.\n"
        )

    email = f"""Subject: {subject}

Hi {contact_name},

{value_prop}
{equipment_line}
We work with companies across {lead.industry_sector}, helping them get better results. Our services include {services}.

Would you be open to a brief call this week to discuss how {biz_name} could help {company}?

Best regards,
{sign_name}
{sign_company}
{sign_phone}
{sign_email}"""

    return email
