from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from .experiments import VERTICALS
from .metrics import evaluate_predictions


def apply_threshold(
    df: pd.DataFrame, threshold: float, *, score_column: str = "best_probability"
) -> np.ndarray:
    """Keep the original candidate only if its score passes the cutoff."""
    return np.where(
        df[score_column] >= threshold,
        df["best_candidate"],
        "NONE",
    )


def apply_vertical_thresholds(
    df: pd.DataFrame,
    thresholds: Mapping[str, float],
    *,
    score_column: str = "best_probability",
) -> np.ndarray:
    """Apply one predetermined cutoff per vertical."""
    mapped_thresholds = df["vertical"].map(thresholds)

    if not np.isfinite(mapped_thresholds).all():
        raise ValueError("A finite threshold is required for every observed vertical")

    return np.where(
        df[score_column] >= mapped_thresholds,
        df["best_candidate"],
        "NONE",
    )


def optimize_thresholds(
    dialogues: pd.DataFrame,
    thresholds: Sequence[float] | np.ndarray | None = None,
    *,
    score_column: str = "best_probability",
) -> tuple[float, dict[str, float], pd.DataFrame]:
    """Select cutoffs for the explicitly supplied calibration scores."""
    if thresholds is None:
        thresholds = np.linspace(0, 1, 201)
    if not len(thresholds) or not np.isfinite(thresholds).all():
        raise ValueError("Threshold grid must contain finite values")

    records = []

    for threshold in thresholds:
        predictions = apply_threshold(
            dialogues,
            threshold,
            score_column=score_column,
        )

        macro_f1, metrics = evaluate_predictions(
            dialogues,
            predictions,
        )

        records.append(
            {
                "threshold": threshold,
                "Macro-F1": macro_f1,
                **metrics["f1"].to_dict(),
            }
        )

    results = pd.DataFrame(records)

    global_threshold = results.loc[
        results["Macro-F1"].idxmax(),
        "threshold",
    ]

    vertical_thresholds = {
        vertical: results.loc[
            results[vertical].idxmax(),
            "threshold",
        ]
        for vertical in VERTICALS
    }

    return (
        global_threshold,
        vertical_thresholds,
        results,
    )
