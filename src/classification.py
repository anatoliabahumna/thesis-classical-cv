from __future__ import annotations

import logging
from typing import Any

LOGGER = logging.getLogger(__name__)

RULE_MAP = {
    "mean_intensity_min": ("mean_intensity", "min"),
    "mean_intensity_max": ("mean_intensity", "max"),
    "edge_density_min": ("edge_density", "min"),
    "edge_density_max": ("edge_density", "max"),
    "center_ring_contrast_min": ("center_ring_contrast", "min"),
    "center_ring_contrast_max": ("center_ring_contrast", "max"),
}


def score_rules(features: dict[str, float], rules: dict[str, Any]):
    score = 0
    hits: list[str] = []
    misses: list[str] = []

    for rule_name, rule_value in rules.items():
        if rule_name not in RULE_MAP or rule_value is None:
            continue

        feature_name, direction = RULE_MAP[rule_name]
        observed = float(features.get(feature_name, 0.0))
        threshold = float(rule_value)

        if direction == "min":
            passed = observed >= threshold
            operator = ">="
        else:
            passed = observed <= threshold
            operator = "<="

        message = f"{feature_name} {observed:.3f} {operator} {threshold:.3f}"
        if passed:
            score += 1
            hits.append(message)
        else:
            misses.append(message)

    return score, hits, misses


def midpoint(low_value: Any, high_value: Any):
    if low_value is None or high_value is None:
        return None
    return (float(low_value) + float(high_value)) / 2.0


def break_tie(features: dict[str, float], present_rules: dict[str, Any], missing_rules: dict[str, Any]):
    edge_midpoint = midpoint(missing_rules.get("edge_density_max"), present_rules.get("edge_density_min"))
    if edge_midpoint is not None:
        label = "present" if features.get("edge_density", 0.0) >= edge_midpoint else "missing"
        return label, f"tie broken by edge density midpoint {edge_midpoint:.3f}"

    contrast_midpoint = midpoint(
        missing_rules.get("center_ring_contrast_max"),
        present_rules.get("center_ring_contrast_min"),
    )
    if contrast_midpoint is not None:
        label = "present" if features.get("center_ring_contrast", 0.0) >= contrast_midpoint else "missing"
        return label, f"tie broken by center-ring contrast midpoint {contrast_midpoint:.3f}"

    intensity_midpoint = midpoint(
        present_rules.get("mean_intensity_max"),
        missing_rules.get("mean_intensity_min"),
    )
    if intensity_midpoint is not None:
        label = "present" if features.get("mean_intensity", 0.0) <= intensity_midpoint else "missing"
        return label, f"tie broken by mean intensity midpoint {intensity_midpoint:.3f}"

    return "missing", "tie defaulted to missing because no tie-break threshold pair was configured"


def classify_candidates(candidates: list[dict[str, Any]], classification_config: dict[str, Any]):
    present_rules = classification_config.get("present", {})
    missing_rules = classification_config.get("missing", {})
    low_confidence_vote_gap = int(classification_config.get("low_confidence_vote_gap", 1))

    present_rule_count = sum(1 for k in present_rules if k in RULE_MAP and present_rules[k] is not None)
    missing_rule_count = sum(1 for k in missing_rules if k in RULE_MAP and missing_rules[k] is not None)
    if present_rule_count != missing_rule_count:
        LOGGER.warning(
            "Unbalanced rule counts: present has %d active rules, missing has %d. "
            "The side with more rules has a structural voting advantage.",
            present_rule_count,
            missing_rule_count,
        )

    low_confidence_count = 0
    classified_candidates = []

    for candidate in candidates:
        features = candidate.get("features", {})
        present_score, present_hits, present_misses = score_rules(features, present_rules)
        missing_score, missing_hits, missing_misses = score_rules(features, missing_rules)

        if present_score > missing_score:
            label = "present"
            decision_note = "present rules outscored missing rules"
        elif missing_score > present_score:
            label = "missing"
            decision_note = "missing rules outscored present rules"
        else:
            label, decision_note = break_tie(features, present_rules, missing_rules)

        score_gap = abs(present_score - missing_score)
        low_confidence = score_gap <= low_confidence_vote_gap
        if low_confidence:
            low_confidence_count += 1

        classified_candidate = dict(candidate)
        classified_candidate["classification"] = {
            "label": label,
            "present_score": present_score,
            "missing_score": missing_score,
            "low_confidence": low_confidence,
            "decision_note": decision_note,
            "present_rule_hits": present_hits,
            "present_rule_misses": present_misses,
            "missing_rule_hits": missing_hits,
            "missing_rule_misses": missing_misses,
        }
        classified_candidates.append(classified_candidate)

    warnings: list[str] = []
    if low_confidence_count > 0:
        warnings.append(
            f"{low_confidence_count} candidate regions were classified with low confidence. Review the debug outputs and thresholds."
        )

    return classified_candidates, {"warnings": warnings}


def summarize_counts(candidates: list[dict[str, Any]]):
    pills_present = 0
    pills_missing = 0
    low_confidence_regions = 0

    for candidate in candidates:
        classification = candidate.get("classification", {})
        if classification.get("label") == "present":
            pills_present += 1
        else:
            pills_missing += 1

        if classification.get("low_confidence", False):
            low_confidence_regions += 1

    return {
        "detected_regions": len(candidates),
        "pills_present": pills_present,
        "pills_missing": pills_missing,
        "low_confidence_regions": low_confidence_regions,
    }
