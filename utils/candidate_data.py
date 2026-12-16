from typing import Literal

import pandas as pd

from .extended_features import build_dialogue_context, get_extended_candidate_features
from .features import BASE_FEATURES, get_candidate_features
from .text_features import get_candidate_context

CANDIDATE_KEYS = ["dialogue_id", "candidate_idx"]
_METADATA = [
    "dialogue_id",
    "chat_id",
    "vertical",
    "candidate_idx",
    "candidate_text",
    "message_idx",
    "start",
    "end",
]


def build_candidate_dataset(
    dialogues: pd.DataFrame,
    representation: Literal["base", "extended", "text", "combined"],
) -> pd.DataFrame:
    """Build candidates in dialogue order with optional exact-match training labels."""
    if representation not in {"base", "extended", "text", "combined"}:
        raise ValueError(f"Unknown candidate representation: {representation}")
    extended = representation in {"extended", "combined"}
    with_text = representation in {"text", "combined"}
    has_target = "target" in dialogues
    records = []
    for row in dialogues.to_dict("records"):
        # Feature builders receive only inputs also present during inference.
        inputs = {key: row[key] for key in ("messages", "candidates", "vertical")}
        context = build_dialogue_context(inputs) if extended else None
        for candidate_idx, candidate in enumerate(inputs["candidates"]):
            if extended:
                record = get_extended_candidate_features(
                    inputs, candidate, candidate_idx, context
                )
            elif representation == "base":
                record = get_candidate_features(inputs, candidate)
            else:
                record = {}
            record.update(
                dialogue_id=row["dialogue_id"],
                chat_id=row["chat_id"],
                vertical=inputs["vertical"],
                candidate_idx=candidate_idx,
                candidate_text=candidate.text,
                message_idx=candidate.message_idx,
                start=candidate.start,
                end=candidate.end,
            )
            if with_text:
                record["context"] = get_candidate_context(inputs, candidate)
            if has_target:
                record["label"] = int(
                    row["target"] != "NONE" and candidate.text == row["target"]
                )
            records.append(record)

    if records:
        return pd.DataFrame.from_records(records)
    columns = list(_METADATA)
    if representation == "base":
        columns.extend([*BASE_FEATURES, "normalized_value"])
    if with_text:
        columns.append("context")
    if has_target:
        columns.append("label")
    return pd.DataFrame(columns=columns)


def extended_feature_columns(candidates: pd.DataFrame) -> list[str]:
    """Select structured features including the original message position."""
    excluded = set(_METADATA) - {"message_idx"}
    excluded.update(["context", "label"])
    return [column for column in candidates if column not in excluded]
