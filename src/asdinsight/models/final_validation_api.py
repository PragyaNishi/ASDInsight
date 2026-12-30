"""Read-only API loader for Task 17 Final ML Stability & Candidate Validation outputs.

Strict guarantees:
- Offline MMASD ROMP2D only (`romp2d_offline_only=True`, `mediapipe_compatible=False`).
- Strictly non-diagnostic (`non_diagnostic=True`, `clinical_validity_claimed=False`).
- Exposes ZERO raw participant/subject IDs.
- Returns graceful `unavailable` / `malformed` status when optional local artifacts are absent.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from asdinsight.config import PROJECT_ROOT

TASK17_VALIDATION_ARTIFACT_DIR = (
    PROJECT_ROOT / "artifacts" / "models" / "research_mmasd_final_validation_v1"
)


class FinalValidationResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    available: bool
    status: Literal["ready", "unavailable", "malformed"]
    status_message: str
    non_diagnostic: Literal[True] = True
    romp2d_offline_only: Literal[True] = True
    mediapipe_compatible: Literal[False] = False
    clinical_validity_claimed: Literal[False] = False
    asd_diagnostic_model_status: str = "unavailable"
    schema_version: str | None = None
    dataset_name: str | None = None
    n_clips: int | None = None
    n_participants: int | None = None
    n_classes: int | None = None
    n_distinct_partitions: int | None = None
    predeclared_seeds: list[int] = Field(default_factory=list)
    classes: list[str] = Field(default_factory=list)
    candidates: dict[str, Any] = Field(default_factory=dict)
    calibration_comparison: dict[str, Any] = Field(default_factory=dict)
    recommendations: dict[str, Any] = Field(default_factory=dict)
    limitations: list[str] = Field(default_factory=list)
    external_validation_status: str | None = None


def load_final_validation_report(
    artifact_dir: Path | None = None,
) -> FinalValidationResponse:
    """Safely read the anonymized Task 17 final validation JSON report without touching joblib."""
    target = TASK17_VALIDATION_ARTIFACT_DIR if artifact_dir is None else Path(artifact_dir)
    rep_path = target / "final_validation_report.json"
    if not rep_path.is_file():
        return FinalValidationResponse(
            available=False,
            status="unavailable",
            status_message=(
                "Optional local Task 17 final validation report is not present in this environment."
            ),
        )
    try:
        raw = json.loads(rep_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("Report root must be a JSON object.")
        if raw.get("schema_version") != "task17_final_validation_v1":
            raise ValueError("Unexpected Task 17 report schema_version.")
        candidates = raw.get("candidates")
        if not isinstance(candidates, dict) or len(candidates) != 5:
            raise ValueError("Expected exactly 5 validated candidate entries.")
        # Strip any accidental raw ID key defensively if ever present
        clean_cands: dict[str, Any] = {}
        for k, v in candidates.items():
            if not isinstance(v, dict):
                raise ValueError(f"Malformed candidate '{k}'.")
            item = dict(v)
            ps = item.get("anonymized_participant_summary")
            if isinstance(ps, dict):
                item["anonymized_participant_summary"] = {
                    pk: pv for pk, pv in ps.items() if pk not in ("per_participant", "subject_ids", "by_participant")
                }
            clean_cands[k] = item
        return FinalValidationResponse(
            available=True,
            status="ready",
            status_message=(
                f"Loaded Task 17 validation across {raw.get('n_distinct_partitions')} distinct "
                "participant-grouped partitions (MMASD ROMP2D only — non-diagnostic, not MediaPipe)."
            ),
            schema_version=str(raw.get("schema_version")),
            dataset_name=str(raw.get("dataset_name", "MMASD")),
            n_clips=int(raw["n_clips"]) if raw.get("n_clips") is not None else None,
            n_participants=int(raw["n_participants"]) if raw.get("n_participants") is not None else None,
            n_classes=int(raw["n_classes"]) if raw.get("n_classes") is not None else None,
            n_distinct_partitions=int(raw["n_distinct_partitions"]) if raw.get("n_distinct_partitions") is not None else None,
            predeclared_seeds=[int(s) for s in raw.get("predeclared_seeds", [])],
            classes=[str(c) for c in raw.get("classes", [])],
            candidates=clean_cands,
            calibration_comparison=dict(raw.get("calibration_comparison") or {}),
            recommendations=dict(raw.get("recommendations") or {}),
            limitations=[str(x) for x in raw.get("limitations", [])],
            external_validation_status=str(raw.get("external_validation_status", "BLOCKED_NO_EXTERNAL_COHORT")),
        )
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        return FinalValidationResponse(
            available=False,
            status="malformed",
            status_message=f"Task 17 validation report could not be loaded: {exc}",
        )
