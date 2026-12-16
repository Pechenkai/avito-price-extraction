from collections.abc import Sequence

import numpy as np
import pandas as pd

from .experiments import VERTICALS
from .submission import aligned_predictions, require_text


def evaluate_predictions(
    df: pd.DataFrame, predictions: Sequence[str] | np.ndarray | pd.Series | pd.DataFrame,
) -> tuple[float, pd.DataFrame]:
    """Score official exact matches, joining keyed predictions or using row order for OOF."""
    if df.empty:
        raise ValueError("Empty reference dataset")
    if not df["vertical"].isin(VERTICALS).all():
        raise ValueError("Unknown vertical")
    require_text(df["target"], "target")
    if isinstance(predictions, pd.DataFrame):
        predictions = aligned_predictions(df, predictions)
    elif "chat_id" in df:
        require_text(df["chat_id"], "Reference chat_id")
    predictions = np.asarray(predictions, dtype=object)
    if predictions.ndim != 1 or len(df) != len(predictions):
        raise ValueError("Invalid number of predictions")
    require_text(pd.Series(predictions), "target_price")

    data = df[["vertical", "target"]].copy()
    data["prediction"] = predictions

    results = []

    for vertical in VERTICALS:
        group = data.loc[data["vertical"].eq(vertical)]

        P = group["prediction"].ne("NONE").sum()
        T = group["target"].ne("NONE").sum()

        C = (group["prediction"].eq(group["target"]) & group["target"].ne("NONE")).sum()

        precision = C / P if P else 0.0
        recall = C / T if T else 0.0
        f1 = 2 * C / (P + T) if P + T else 0.0

        results.append(
            {
                "vertical": vertical,
                "P": P,
                "T": T,
                "C": C,
                "precision": precision,
                "recall": recall,
                "f1": f1,
            }
        )

    metrics = pd.DataFrame(results).set_index("vertical")

    macro_f1 = metrics["f1"].mean()

    return macro_f1, metrics


if __name__ == "__main__":
    example = pd.DataFrame(
        {
            "vertical": ["Goods"] * 5,
            "target": [
                "13 тысяч",
                "NONE",
                "8.5к",
                "шесть сотен",
                "NONE",
            ],
        }
    )

    example_predictions = [
        "13 тысяч",
        "1 лям",
        "8к",
        "NONE",
        "NONE",
    ]

    _, example_metrics = evaluate_predictions(
        example,
        example_predictions,
    )

    print(example_metrics.loc["Goods"])

    assert np.isclose(
        example_metrics.loc["Goods", "f1"],
        1 / 3,
    )
