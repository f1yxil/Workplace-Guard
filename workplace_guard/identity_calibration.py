"""Small, local calibration helpers; no face vectors are returned in reports.

Positive samples measure repeatability, not a false acceptance rate. The
recommendation therefore keeps a conservative floor and never lowers an
existing profile's threshold when samples are added or removed.
"""

from __future__ import annotations

import math

import numpy as np


NEAR_DUPLICATE_SIMILARITY = 0.995
MIN_OWNER_THRESHOLD = 0.45
MAX_RECOMMENDED_THRESHOLD = 0.75
MAX_OWNER_THRESHOLD = 0.8
KNOWN_QUALITY_POLICY_VERSIONS = frozenset({1, 2})


def non_owner_cutoff(threshold: float, audit: dict, *, margin: float = .08) -> float:
    """Keep owner-like enrollment variation out of strong negative evidence.

    This changes only the rejection boundary, never owner acceptance. A view
    below the positive threshold may be uncertain rather than a different
    person. The independent leave-one-out score must be recomputed from the
    validated templates; persisted metadata is not sufficient evidence.
    """
    if (not math.isfinite(threshold) or not 0 < threshold <= 1
            or not math.isfinite(margin) or not 0 <= margin < threshold):
        raise ValueError("Некорректные границы подтверждения личности.")
    baseline = threshold - margin
    independent_min = audit.get("leave_one_out_min")
    if (type(independent_min) not in (int, float) or not math.isfinite(independent_min)
            or not -1 <= independent_min <= 1):
        return baseline
    # Valid profiles already enforce owner-owner similarity >= .25. Do not
    # widen positive acceptance or extend a person's authorization lifetime.
    return min(baseline, max(1e-6, float(independent_min) - margin))


def profile_statistics(templates, *, duplicate_similarity=NEAR_DUPLICATE_SIMILARITY) -> dict:
    """Describe unique pairs of caller-validated, normalized owner templates.

    The diagonal is excluded: a sample's self-similarity must not make the
    estimated consistency look better than the independent samples support.
    """
    values = np.asarray(templates, dtype=np.float64)
    if values.ndim != 2 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("Нужны как минимум два корректных образца лица.")
    if not math.isfinite(duplicate_similarity) or not 0 < duplicate_similarity <= 1:
        raise ValueError("Некорректный порог проверки повторяющихся снимков.")
    similarities = np.clip(values @ values.T, -1.0, 1.0)
    pairs = similarities[np.triu_indices(len(values), k=1)]
    return {
        "sample_count": len(values),
        "positive_min": float(np.min(pairs)),
        "positive_mean": float(np.mean(pairs)),
        "positive_median": float(np.median(pairs)),
        "positive_p10": float(np.quantile(pairs, 0.1)),
        "near_duplicate_pairs": int(np.count_nonzero(pairs >= duplicate_similarity)),
    }


def assert_distinct(templates, *, duplicate_similarity=NEAR_DUPLICATE_SIMILARITY) -> None:
    """Reject almost identical views while allowing small useful variations."""
    if len(templates) < 2:
        return
    if profile_statistics(templates, duplicate_similarity=duplicate_similarity)["near_duplicate_pairs"]:
        raise ValueError(
            "Снимки почти одинаковые. Немного поверните голову влево или вправо "
            "либо измените расстояние до камеры и сделайте новый снимок."
        )


def recommend_threshold(statistics: dict, *, previous_threshold: float | None = None) -> float:
    """Keep the established positive-only formula and existing safety floor."""
    p10 = statistics["positive_p10"]
    if not math.isfinite(p10) or not -1 <= p10 <= 1:
        raise ValueError("Некорректная статистика образцов владельца.")
    recommended = float(np.clip(p10 - 0.15, MIN_OWNER_THRESHOLD, MAX_RECOMMENDED_THRESHOLD))
    if previous_threshold is not None:
        if (isinstance(previous_threshold, bool) or not math.isfinite(previous_threshold)
                or not 0.3 <= previous_threshold <= MAX_OWNER_THRESHOLD):
            raise ValueError("Некорректный предыдущий порог профиля.")
        recommended = max(recommended, previous_threshold)
    return float(recommended)


def audit_calibration(templates, metadata: dict) -> dict:
    """Audit repeatability using the same two-template aggregation as runtime.

    Each enrolled view is treated as an independent query against the *other*
    views. Including its self-similarity would hide an isolated sample. This is
    a consistency check, not a measured false-accept rate, and never changes a
    stored threshold or profile. Quality/pose cannot be recovered from vectors
    in legacy profiles, so their absence is explicitly reported as unknown.
    The result contains only JSON-safe scalar summaries, never face vectors.
    """
    values = np.asarray(templates, dtype=np.float64)
    if (values.ndim != 2 or len(values) < 3 or values.shape[1] == 0
            or not np.isfinite(values).all()
            or not np.allclose(np.linalg.norm(values, axis=1), 1., rtol=1e-4, atol=1e-5)):
        raise ValueError("Нужны как минимум три нормализованных образца лица.")
    if not isinstance(metadata, dict):
        raise ValueError("Некорректные метаданные калибровки профиля.")
    threshold = metadata.get("threshold", MIN_OWNER_THRESHOLD)
    if (isinstance(threshold, bool) or not isinstance(threshold, (int, float))
            or not math.isfinite(threshold) or not .3 <= threshold <= MAX_OWNER_THRESHOLD):
        raise ValueError("Некорректный порог профиля.")

    statistics = profile_statistics(values)
    similarities = np.clip(values @ values.T, -1., 1.)
    np.fill_diagonal(similarities, -np.inf)
    leave_one_out = np.mean(np.sort(similarities, axis=1)[:, -2:], axis=1)
    below = int(np.count_nonzero(leave_one_out < threshold))
    version = metadata.get("quality_policy_version")
    # An unknown future policy cannot be presented as quality validated by this
    # application. Keep the profile usable, its samples and threshold untouched.
    known_quality = type(version) is int and version in KNOWN_QUALITY_POLICY_VERSIONS
    duplicates = statistics["near_duplicate_pairs"]
    return {
        "sample_count": len(values),
        "threshold": float(threshold),
        "leave_one_out_min": float(np.min(leave_one_out)),
        "leave_one_out_mean": float(np.mean(leave_one_out)),
        "leave_one_out_median": float(np.median(leave_one_out)),
        "leave_one_out_p10": float(np.quantile(leave_one_out, .1)),
        "below_threshold_count": below,
        "coverage_fraction": float((len(values) - below) / len(values)),
        "near_duplicate_pairs": duplicates,
        "quality_policy_version": version if known_quality else None,
        "legacy_quality_unknown": not known_quality,
        "needs_review": bool(below or duplicates),
        "warning_code": ("insufficient_owner_view_coverage" if below else
                         "near_duplicate_samples" if duplicates else
                         "legacy_sample_quality_unknown" if not known_quality else ""),
        # A reference for an explicitly replaced profile, never an instruction
        # to reduce an existing user's threshold or bypass negative calibration.
        "fresh_threshold_reference": recommend_threshold(statistics),
        "threshold_changed": False,
        "scope": "positive_sample_repeatability_only_not_false_accept_rate",
    }
