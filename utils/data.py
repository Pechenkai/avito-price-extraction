import json
from pathlib import Path

import numpy as np
import pandas as pd

from .candidates import extract_candidates
from .experiments import VERTICALS


def read_dialogues(path: str | Path) -> pd.DataFrame:
    """Parse an official split and assign split-local row identifiers."""
    df = pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False,
        encoding="utf-8",
    )
    required = {"chat_id", "vertical", "payload"}
    if not required.issubset(df.columns):
        raise ValueError(f"{path}: missing columns {sorted(required - set(df.columns))}")
    if df.empty:
        raise ValueError(f"{path}: no dialogue records")
    if df["chat_id"].str.strip().eq("").any():
        raise ValueError(f"{path}: empty chat_id")
    if not df["vertical"].isin(VERTICALS).all():
        raise ValueError(f"{path}: unknown vertical")
    if "target" in df and df["target"].str.strip().eq("").any():
        raise ValueError(f"{path}: empty target")

    df["dialogue_id"] = np.arange(len(df))
    messages = []
    for row, payload in enumerate(df["payload"]):
        try:
            dialogue = json.loads(payload)
        except (json.JSONDecodeError, TypeError) as error:
            raise ValueError(f"{path}: invalid payload at dialogue_id {row}") from error
        if not isinstance(dialogue, list) or not all(
            isinstance(message, dict)
            and isinstance(message.get("text"), str)
            and isinstance(message.get("side"), bool)
            for message in dialogue
        ):
            raise ValueError(f"{path}: invalid message schema at dialogue_id {row}")
        messages.append(dialogue)
    df["messages"] = messages
    return df


def load_dialogues(path: str | Path) -> pd.DataFrame:
    """Load a split and derive candidate features for ranking experiments."""
    df = read_dialogues(path)
    df["candidates"] = df["messages"].apply(extract_candidates)
    df["n_candidates"] = df["candidates"].str.len()

    if "target" in df.columns:
        df["has_price"] = df["target"].ne("NONE")

    return df
