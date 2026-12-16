import numpy as np
import pandas as pd


def aggregate_predictions(
    dialogues: pd.DataFrame,
    candidates: pd.DataFrame,
    probability_col: str = "probability",
) -> pd.DataFrame:
    """Keep the top scored span per dialogue and retain rows without candidates."""
    if not candidates["dialogue_id"].isin(dialogues["dialogue_id"]).all():
        raise ValueError("Candidate dialogue_id is missing from its split")
    if not np.isfinite(candidates[probability_col].to_numpy(dtype=float)).all():
        raise ValueError("Candidate probabilities must be finite")
    best_candidates = (
        candidates.sort_values(
            probability_col,
            ascending=False,
            kind="stable",
        )
        .drop_duplicates("dialogue_id")[
            [
                "dialogue_id",
                "candidate_text",
                probability_col,
            ]
        ]
        .rename(
            columns={
                "candidate_text": "best_candidate",
                probability_col: "best_probability",
            }
        )
    )

    columns = [
        "dialogue_id",
        "chat_id",
        "vertical",
    ]

    if "target" in dialogues.columns:
        columns.append("target")

    result = dialogues[columns].merge(
        best_candidates,
        on="dialogue_id",
        how="left",
        validate="one_to_one",
        sort=False,
    )

    result["best_candidate"] = result["best_candidate"].fillna("NONE")

    result["best_probability"] = (
        result["best_probability"].astype(float).fillna(-np.inf)
    )

    return result
