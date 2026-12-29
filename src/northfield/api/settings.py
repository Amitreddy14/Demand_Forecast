"""Configuration from environment variables (12-factor style): the same image runs anywhere."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def _flag(name: str, default: bool) -> bool:
    v = os.environ.get(name)
    return default if v is None else v.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    bundle_dir: Path
    forecasts_dir: Path
    panel_path: Path
    api_key: str | None            # None = no key required (local development only)
    enable_scenarios: bool         # loads the panel (~1.6 GB RAM) for live what-if scoring
    llm_url: str | None = None     # OpenAI-compatible base URL, e.g. http://host.docker.internal:11434/v1 (Ollama)
    llm_model: str = "qwen3:8b"
    llm_reasoning: str | None = "none"   # reasoning_effort sent to the LLM; "none" switches thinking off
    max_page_size: int = 1000

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            bundle_dir=Path(os.environ.get("NORTHFIELD_BUNDLE", ROOT / "artifacts" / "lgbm_v4_final")),
            forecasts_dir=Path(os.environ.get("NORTHFIELD_FORECASTS", ROOT / "artifacts" / "forecasts")),
            panel_path=Path(os.environ.get("NORTHFIELD_PANEL", ROOT / "data" / "processed" / "weekly_panel_final.parquet")),
            api_key=os.environ.get("NORTHFIELD_API_KEY") or None,
            enable_scenarios=_flag("NORTHFIELD_ENABLE_SCENARIOS", True),
            llm_url=os.environ.get("NORTHFIELD_LLM_URL") or None,
            llm_model=os.environ.get("NORTHFIELD_LLM_MODEL", "qwen3:8b"),
            llm_reasoning=os.environ.get("NORTHFIELD_LLM_REASONING", "none") or None,
        )
