from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class AnalysisSummary:
    status: str
    pills_present: int
    pills_missing: int
    warnings: list[str] = field(default_factory=list)
    timing_ms: dict[str, float] = field(default_factory=dict)
    detection_method: str | None = None
    regions_detected: int = 0
    low_confidence_regions: int = 0
    artifacts_saved: bool = False
    artifact_dir: str | None = None
