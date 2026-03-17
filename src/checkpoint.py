"""Checkpoint system for crash-resilient, resumable lead generation.

Saves progress after every step so that cancelled or crashed runs can be
resumed from where they left off instead of starting from scratch.

Checkpoint file is saved as: output/.checkpoint_{run_id}.json
"""

import json
from pathlib import Path

from .utils import logger


class Checkpoint:
    """Manages incremental save/load of pipeline progress."""

    def __init__(self, run_id: str, search_config: str, output_dir: str = "output"):
        self.run_id = run_id
        self.search_config = search_config
        self.output_dir = output_dir
        self.filepath = Path(output_dir) / f".checkpoint_{run_id}.json"

        self.data = {
            "run_id": run_id,
            "search_config": search_config,
            "stage": "init",
            "discovered_companies": [],
            "analyzed_leads": [],
            "scored_leads": [],
            "skipped": [],
            "next_analysis_index": 0,
            "next_scoring_index": 0,
            "started_at": "",
            "location": "",
            "sectors": [],
            "profile_path": "",
        }

    def save(self):
        """Write current state to disk."""
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)
        with open(self.filepath, "w", encoding="utf-8") as f:
            json.dump(self.data, f, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, filepath: str) -> "Checkpoint":
        """Load a checkpoint from disk."""
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)

        cp = cls(
            run_id=data["run_id"],
            search_config=data["search_config"],
            output_dir=str(Path(filepath).parent),
        )
        cp.data = data
        cp.filepath = Path(filepath)
        return cp

    def save_discovery(self, companies: list[dict], started_at: str,
                       location: str = "", sectors: list[str] | None = None):
        """Save Stage 1 results — discovered companies."""
        self.data["stage"] = "discovery_complete"
        self.data["discovered_companies"] = companies
        self.data["started_at"] = started_at
        self.data["location"] = location
        self.data["sectors"] = sectors or []
        self.save()
        logger.info(f"Checkpoint saved: {len(companies)} companies discovered")

    def save_analyzed_lead(self, lead_dict: dict, index: int):
        """Save one analyzed lead (Stage 2 incremental)."""
        self.data["stage"] = "analyzing"
        self.data["analyzed_leads"].append(lead_dict)
        self.data["next_analysis_index"] = index + 1
        self.save()

    def save_skipped(self, skipped: dict):
        """Save a skipped company."""
        self.data["skipped"].append(skipped)
        self.save()

    def save_scored_lead(self, lead_dict: dict, index: int):
        """Save one scored lead (Stage 3 incremental)."""
        self.data["stage"] = "scoring"
        self.data["scored_leads"].append(lead_dict)
        self.data["next_scoring_index"] = index + 1
        self.save()

    def mark_complete(self):
        """Mark the run as fully complete and remove the checkpoint file."""
        self.data["stage"] = "complete"
        # Remove checkpoint file — the final results are saved separately
        if self.filepath.exists():
            self.filepath.unlink()
            logger.info("Checkpoint cleared (run complete)")

    @property
    def stage(self) -> str:
        return self.data["stage"]

    @property
    def discovered_companies(self) -> list[dict]:
        return self.data["discovered_companies"]

    @property
    def analyzed_leads(self) -> list[dict]:
        return self.data["analyzed_leads"]

    @property
    def scored_leads(self) -> list[dict]:
        return self.data["scored_leads"]

    @property
    def skipped(self) -> list[dict]:
        return self.data["skipped"]

    @property
    def next_analysis_index(self) -> int:
        return self.data["next_analysis_index"]

    @property
    def next_scoring_index(self) -> int:
        return self.data["next_scoring_index"]


def find_checkpoint(output_dir: str = "output") -> str | None:
    """Find the most recent checkpoint file in the output directory.

    Returns:
        Path to checkpoint file, or None if no checkpoint exists.
    """
    output_path = Path(output_dir)
    if not output_path.exists():
        return None

    checkpoints = list(output_path.glob(".checkpoint_*.json"))
    if not checkpoints:
        return None

    # Return the most recently modified checkpoint
    latest = max(checkpoints, key=lambda p: p.stat().st_mtime)
    return str(latest)
