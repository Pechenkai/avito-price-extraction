from collections.abc import Callable, Iterator

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from .candidates import normalize_dialogue


def dialogue_groups(dialogues: pd.DataFrame) -> pd.Series:
    """Group rows connected by chat ID or normalized, role-aware dialogue text."""
    parent = list(range(len(dialogues)))

    def find(row: int) -> int:
        while row != parent[row]:
            parent[row] = parent[parent[row]]
            row = parent[row]
        return row

    seen_chat_ids = {}
    seen_dialogues = {}
    for position, row in enumerate(
        dialogues[["chat_id", "messages"]].itertuples(index=False)
    ):
        normalized = normalize_dialogue(
            tuple((message["side"], message["text"]) for message in row.messages)
        )
        for first in (
            seen_chat_ids.setdefault(row.chat_id, position),
            seen_dialogues.setdefault(normalized, position),
        ):
            left, right = sorted((find(position), find(first)))
            parent[right] = left

    return pd.Series(
        [find(row) for row in range(len(dialogues))],
        index=dialogues.index,
        dtype=int,
        name="cv_group",
    )


def candidate_groups(dialogues: pd.DataFrame, candidates: pd.DataFrame) -> pd.Series:
    """Map row-level groups onto candidates using split-local dialogue IDs."""
    by_dialogue_id = dict(
        zip(dialogues["dialogue_id"], dialogue_groups(dialogues), strict=True)
    )
    groups = candidates["dialogue_id"].map(by_dialogue_id)
    if groups.isna().any():
        raise ValueError("Candidate dialogue_id is missing from its split")
    return groups


def grouped_folds(
    X: pd.DataFrame | pd.Series,
    y: pd.Series,
    groups: pd.Series,
    n_splits: int,
    seed: int,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield disjoint positional splits covering every candidate once."""
    if not X.index.equals(y.index) or not X.index.equals(groups.index):
        raise ValueError("Features, labels and groups must have the same row order")
    if groups.isna().any():
        raise ValueError("CV groups must be present for every row")
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fit, holdout in cv.split(X, y, groups):
        if not len(fit) or not len(holdout):
            raise ValueError("Empty CV fold; reduce the number of splits")
        if set(groups.iloc[fit]).intersection(groups.iloc[holdout]):
            raise RuntimeError("CV group present in both parts of a fold")
        yield fit, holdout


def _candidate_metrics(fold: int, labels: pd.Series, probabilities: np.ndarray) -> dict:
    has_two_classes = labels.nunique() == 2
    return {
        "fold": fold,
        "roc_auc": roc_auc_score(labels, probabilities) if has_two_classes else np.nan,
        "average_precision": (
            average_precision_score(labels, probabilities)
            if has_two_classes
            else np.nan
        ),
    }


def run_candidate_cv(
    model_factory: Callable,
    X: pd.DataFrame | pd.Series,
    y: pd.Series,
    groups: pd.Series,
    n_splits: int = 5,
    seed: int = 42,
    *,
    keep_models: bool = True,
) -> tuple[np.ndarray, list, pd.DataFrame]:
    """Fit fresh estimators per grouped fold and restore original OOF row order."""
    oof = np.full(len(X), np.nan)
    models = []
    metrics = []
    for fold, (fit, holdout) in enumerate(
        grouped_folds(X, y, groups, n_splits, seed), 1
    ):
        model = model_factory()
        model.fit(X.iloc[fit], y.iloc[fit])
        probabilities = model.predict_proba(X.iloc[holdout])[:, 1]
        oof[holdout] = probabilities
        metrics.append(_candidate_metrics(fold, y.iloc[holdout], probabilities))
        if keep_models:
            models.append(model)
    if not np.isfinite(oof).all():
        raise RuntimeError("Missing or non-finite candidate OOF scores")
    return oof, models, pd.DataFrame(metrics)


def run_stacking_cv(
    candidates: pd.DataFrame,
    numeric_features: list[str],
    groups: pd.Series,
    text_factory: Callable,
    meta_factory: Callable,
    n_splits: int = 5,
    inner_splits: int = 5,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Evaluate the stack with inner OOF scores built inside each outer fit fold."""
    y = candidates["label"]
    oof = np.full(len(candidates), np.nan)
    text_oof = np.full(len(candidates), np.nan)
    metrics = []
    for fold, (fit, holdout) in enumerate(
        grouped_folds(candidates, y, groups, n_splits, seed), 1
    ):
        fit_rows = candidates.iloc[fit]
        holdout_rows = candidates.iloc[holdout]
        inner_oof, _, _ = run_candidate_cv(
            text_factory,
            fit_rows["context"],
            y.iloc[fit],
            groups.iloc[fit],
            n_splits=inner_splits,
            seed=seed,
            keep_models=False,
        )

        text_model = text_factory()
        text_model.fit(fit_rows["context"], y.iloc[fit])
        holdout_text = text_model.predict_proba(holdout_rows["context"])[:, 1]
        text_oof[holdout] = holdout_text

        meta_model = meta_factory()
        meta_model.fit(
            fit_rows[numeric_features].assign(text_probability=inner_oof), y.iloc[fit]
        )
        holdout_features = holdout_rows[numeric_features].assign(
            text_probability=holdout_text
        )
        probabilities = meta_model.predict_proba(holdout_features)[:, 1]
        oof[holdout] = probabilities
        metrics.append(_candidate_metrics(fold, y.iloc[holdout], probabilities))

    if not np.isfinite(oof).all() or not np.isfinite(text_oof).all():
        raise RuntimeError("Missing or non-finite stacking OOF scores")
    return oof, text_oof, pd.DataFrame(metrics)
