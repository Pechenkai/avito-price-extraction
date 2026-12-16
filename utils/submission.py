"""Strict ID alignment and submission CSV validation."""

from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd

SUBMISSION_COLUMNS = ("chat_id", "target_price")


def require_text(values: pd.Series, name: str) -> None:
    """Reject missing, non-string and all-whitespace values without changing text."""
    if not values.map(lambda value: isinstance(value, str) and bool(value.strip())).all():
        raise ValueError(f"{name} must contain non-empty strings")


def aligned_predictions(
    dialogues: pd.DataFrame, predictions: pd.DataFrame
) -> pd.Series:
    """Validate IDs and return predictions in the reference row order."""
    reference_ids = dialogues["chat_id"]
    predicted_ids = predictions["chat_id"]
    require_text(reference_ids, "Reference chat_id")
    require_text(predicted_ids, "Prediction chat_id")
    require_text(predictions["target_price"], "target_price")
    if reference_ids.duplicated().any() or predicted_ids.duplicated().any():
        raise ValueError("Duplicate chat_id")
    if set(reference_ids) != set(predicted_ids):
        raise ValueError("Prediction IDs do not match reference IDs")
    return predictions.set_index("chat_id")["target_price"].reindex(reference_ids)


def validate_submission(test: pd.DataFrame, predictions: pd.DataFrame) -> None:
    """Validate format, full ID coverage and literal buyer spans if messages exist."""
    if tuple(predictions.columns) != SUBMISSION_COLUMNS:
        raise ValueError("Expected columns chat_id,target_price in that order")
    if test.empty:
        raise ValueError("Empty test dataset")

    ordered = aligned_predictions(test, predictions)
    if any(
        price != price.strip() or (price.casefold() == "none" and price != "NONE")
        for price in ordered
    ):
        raise ValueError("Invalid whitespace or NONE spelling in target_price")
    if "messages" in test:
        for chat_id, price, messages in zip(
            ordered.index, ordered, test["messages"], strict=True
        ):
            if price != "NONE" and not any(
                not message["side"] and price in message["text"] for message in messages
            ):
                raise ValueError(f"Prediction is not a literal buyer span for chat_id {chat_id}")


def write_submission(
    test: pd.DataFrame, predictions: pd.DataFrame, path: str | Path
) -> None:
    """Validate predictions, then replace the output with a complete UTF-8 CSV."""
    validate_submission(test, predictions)
    path = Path(path)
    temporary_path = None
    try:
        with NamedTemporaryFile(
            dir=path.parent, encoding="utf-8", mode="w", newline="", delete=False,
        ) as stream:
            temporary_path = Path(stream.name)
            predictions.to_csv(stream, index=False)
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
