from collections.abc import Mapping

import numpy as np
import pandas as pd

from .candidates import get_candidate_texts
from .metrics import evaluate_predictions
from .thresholds import apply_threshold, apply_vertical_thresholds, optimize_thresholds


def evaluate_threshold_variants(
    calibration: pd.DataFrame,
    validation: pd.DataFrame,
    thresholds: np.ndarray | None = None,
) -> tuple[pd.DataFrame, float, dict[str, float], dict[str, np.ndarray]]:
    """Fit thresholds on calibration scores and apply them to supplied validation."""
    scores, global_threshold, vertical_thresholds, _, _, val_predictions = (
        threshold_variant_details(calibration, validation, thresholds)
    )
    return scores, global_threshold, vertical_thresholds, val_predictions


def threshold_variant_details(
    calibration: pd.DataFrame,
    validation: pd.DataFrame,
    thresholds: np.ndarray | None = None,
) -> tuple[
    pd.DataFrame,
    float,
    dict[str, float],
    pd.DataFrame,
    dict[str, np.ndarray],
    dict[str, np.ndarray],
]:
    """Return scores, calibration curve, and predictions for three threshold rules."""
    global_threshold, vertical_thresholds, curve = optimize_thresholds(
        calibration, thresholds
    )
    variants = {
        "a": (
            calibration["best_candidate"].to_numpy(),
            validation["best_candidate"].to_numpy(),
        ),
        "b": (
            apply_threshold(calibration, global_threshold),
            apply_threshold(validation, global_threshold),
        ),
        "c": (
            apply_vertical_thresholds(calibration, vertical_thresholds),
            apply_vertical_thresholds(validation, vertical_thresholds),
        ),
    }

    records = []
    calibration_predictions = {}
    val_predictions = {}
    for variant, (calibration_preds, val_preds) in variants.items():
        calibration_f1, calibration_metrics = evaluate_predictions(
            calibration, calibration_preds
        )
        val_f1, val_metrics = evaluate_predictions(validation, val_preds)
        records.append(
            {
                "variant": variant,
                "calibration_macro_f1": calibration_f1,
                "val_macro_f1": val_f1,
                **{
                    f"calibration_{name}": score
                    for name, score in calibration_metrics["f1"].items()
                },
                **{f"val_{name}": score for name, score in val_metrics["f1"].items()},
            }
        )
        calibration_predictions[variant] = calibration_preds
        val_predictions[variant] = val_preds
    return (
        pd.DataFrame(records),
        global_threshold,
        vertical_thresholds,
        curve,
        calibration_predictions,
        val_predictions,
    )


def candidate_error_rows(
    dialogues: pd.DataFrame,
    prediction_by_id: Mapping,
    best_candidate_by_id: Mapping,
) -> pd.DataFrame:
    """Explain candidate errors by coverage, selection, and decision threshold."""
    output = dialogues[["dialogue_id", "vertical", "target"]].copy()
    output["prediction"] = output["dialogue_id"].map(prediction_by_id)
    output["best_candidate"] = output["dialogue_id"].map(best_candidate_by_id)
    if output[["prediction", "best_candidate"]].isna().any().any():
        raise ValueError("Prediction or best candidate missing for a dialogue")
    output["covered"] = [
        target in get_candidate_texts(candidates)
        for target, candidates in zip(
            dialogues["target"], dialogues["candidates"], strict=True
        )
    ]
    correct = output["target"].eq(output["prediction"])
    threshold_rejected_gold = output["prediction"].eq("NONE") & output["target"].eq(
        output["best_candidate"]
    )
    boundary_overlap = [
        target != "NONE"
        and best != "NONE"
        and target != best
        and (target in best or best in target)
        for target, best in zip(output["target"], output["best_candidate"], strict=True)
    ]
    output["error"] = np.select(
        [
            correct,
            output["target"].eq("NONE"),
            ~output["covered"],
            threshold_rejected_gold,
            boundary_overlap,
        ],
        [
            "Correct",
            "False positive",
            "Generation error",
            "Threshold error",
            "Possible boundary error",
        ],
        default="Selection error",
    )
    return output
