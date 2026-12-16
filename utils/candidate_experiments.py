import json
from collections.abc import Callable
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .experiments import VERTICALS, save_experiment
from .inference import aggregate_predictions
from .selection import threshold_variant_details
from .training import candidate_groups, run_candidate_cv, run_stacking_cv

CATBOOST_PARAMS = {
    "iterations": 500,
    "depth": 6,
    "learning_rate": 0.05,
    "l2_leaf_reg": 3.0,
    "loss_function": "Logloss",
    "verbose": False,
    "allow_writing_files": False,
}
CANDIDATE_CV_PROTOCOL = "grouped-chat-id-normalized-dialogue-v1"

_CANDIDATE_SCORE_COLUMNS = [
    "dialogue_id",
    "candidate_idx",
    "chat_id",
    "vertical",
    "candidate_text",
    "label",
]
_ARTIFACT_FRAMES = (
    "fold_metrics",
    "scores",
    "threshold_curve",
    "candidate_metrics",
    "feature_importance",
    "oof_candidates",
    "val_candidates",
    "oof_dialogues",
    "val_dialogues",
)
_TEXT_COLUMNS = {
    "chat_id",
    "vertical",
    "target",
    "best_candidate",
    "candidate_text",
    "variant",
    "split",
    "feature",
    "kind",
    "prediction_a",
    "prediction_b",
    "prediction_c",
}


def build_candidate_estimator(
    algorithm: str,
    seed: int,
    catboost_iterations: int = 500,
    thread_count: int = 1,
) -> Pipeline | CatBoostClassifier:
    """Construct the LR or CatBoost candidate estimator used in the experiments."""
    if algorithm == "LR":
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(C=1.0, max_iter=1000, random_state=seed)),
            ]
        )
    if algorithm == "CatBoost":
        return CatBoostClassifier(
            **(CATBOOST_PARAMS | {"iterations": catboost_iterations}),
            random_seed=seed,
            thread_count=thread_count,
        )
    raise ValueError(f"Unknown candidate algorithm: {algorithm}")


def run_candidate_experiment(
    train: pd.DataFrame,
    val: pd.DataFrame,
    train_candidates: pd.DataFrame,
    val_candidates: pd.DataFrame,
    features: str | list[str],
    model_factory: Callable,
    *,
    n_splits: int = 5,
    seed: int = 42,
    text_factory: Callable | None = None,
    inner_splits: int = 5,
) -> dict:
    """Calibrate on train OOF, fit on train, and score unchanged official val."""
    labels = train_candidates["label"]
    groups = candidate_groups(train, train_candidates)
    final_model = model_factory()
    if text_factory is None:
        oof, _, fold_metrics = run_candidate_cv(
            model_factory,
            train_candidates[features],
            labels,
            groups,
            n_splits,
            seed,
            keep_models=False,
        )
        final_model.fit(train_candidates[features], labels)
        val_features = val_candidates[features] if len(val_candidates) else None
        text_model = None
    else:
        oof, text_oof, fold_metrics = run_stacking_cv(
            train_candidates,
            features,
            groups,
            text_factory,
            model_factory,
            n_splits,
            inner_splits,
            seed,
        )
        final_model.fit(
            train_candidates[features].assign(text_probability=text_oof), labels
        )
        text_model = text_factory()
        text_model.fit(train_candidates["context"], labels)
        val_features = None
        if len(val_candidates):
            text_probability = text_model.predict_proba(val_candidates["context"])[:, 1]
            val_features = val_candidates[features].assign(
                text_probability=text_probability
            )

    val_probabilities = (
        final_model.predict_proba(val_features)[:, 1]
        if val_features is not None
        else np.array([], dtype=float)
    )
    oof_dialogues = aggregate_predictions(
        train, train_candidates.assign(probability=oof)
    )
    val_dialogues = aggregate_predictions(
        val, val_candidates.assign(probability=val_probabilities)
    )
    (
        scores,
        global_threshold,
        vertical_thresholds,
        threshold_curve,
        oof_predictions,
        val_predictions,
    ) = threshold_variant_details(oof_dialogues, val_dialogues)
    oof_candidates = _candidate_scores(train_candidates, oof)
    val_candidates_scored = _candidate_scores(val_candidates, val_probabilities)
    return {
        "model": final_model,
        "text_model": text_model,
        "fold_metrics": fold_metrics,
        "oof_dialogues": oof_dialogues,
        "val_dialogues": val_dialogues,
        "oof_candidates": oof_candidates,
        "val_candidates": val_candidates_scored,
        "candidate_metrics": pd.DataFrame(
            [
                _rank_metrics("oof", oof_candidates),
                _rank_metrics("val", val_candidates_scored),
            ]
        ),
        "scores": scores,
        "global_threshold": global_threshold,
        "vertical_thresholds": vertical_thresholds,
        "threshold_curve": threshold_curve,
        "oof_predictions": oof_predictions,
        "val_predictions": val_predictions,
    }


def _candidate_scores(
    candidates: pd.DataFrame, probabilities: np.ndarray
) -> pd.DataFrame:
    columns = [name for name in _CANDIDATE_SCORE_COLUMNS if name in candidates]
    return candidates[columns].assign(probability=probabilities)


def _rank_metrics(split: str, candidates: pd.DataFrame) -> dict:
    two_classes = "label" in candidates and candidates["label"].nunique() == 2
    return {
        "split": split,
        "roc_auc": roc_auc_score(candidates["label"], candidates["probability"])
        if two_classes
        else np.nan,
        "average_precision": average_precision_score(
            candidates["label"], candidates["probability"]
        )
        if two_classes
        else np.nan,
    }


def candidate_feature_importance(result: dict) -> pd.DataFrame:
    """Return signed LR coefficients or CatBoost feature importances, when supported."""
    if "feature_importance" in result:
        return result["feature_importance"]

    model = result["model"]
    if isinstance(model, Pipeline) and isinstance(model[-1], LogisticRegression):
        return pd.DataFrame(
            {
                "feature": model[:-1].get_feature_names_out(),
                "importance": model[-1].coef_[0],
                "kind": "lr_coefficient",
            }
        )
    if isinstance(model, CatBoostClassifier):
        return pd.DataFrame(
            {
                "feature": model.feature_names_,
                "importance": model.feature_importances_,
                "kind": "catboost_importance",
            }
        )
    return pd.DataFrame(columns=["feature", "importance", "kind"])


def _artifact_path(root: Path, experiment: str, protocol: str) -> Path:
    if not all(
        name and Path(name).name == name and name != ".."
        for name in (experiment, protocol)
    ):
        raise ValueError("Experiment and protocol must be single path components")
    return Path(root) / protocol / f"{experiment}.zip"


def save_candidate_artifacts(
    root: Path,
    experiment: str,
    result: dict,
    seed: int,
    parameters: dict,
    *,
    protocol: str = CANDIDATE_CV_PROTOCOL,
) -> Path:
    """Publish replayable diagnostics for one experiment under its protocol."""
    path = _artifact_path(root, experiment, protocol)
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "experiment": experiment,
        "protocol": protocol,
        "seed": seed,
        "parameters": parameters,
        "global_threshold": float(result["global_threshold"]),
        "vertical_thresholds": {
            name: float(value) for name, value in result["vertical_thresholds"].items()
        },
    }
    data = {key: result[key] for key in _ARTIFACT_FRAMES if key != "feature_importance"}
    data["feature_importance"] = candidate_feature_importance(result)
    for split in ("oof", "val"):
        key = f"{split}_dialogues"
        data[key] = data[key].assign(
            **{
                f"prediction_{variant}": prediction
                for variant, prediction in result[f"{split}_predictions"].items()
            }
        )

    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary_path = Path(stream.name)
    try:
        with ZipFile(temporary_path, mode="w", compression=ZIP_DEFLATED) as archive:
            archive.writestr("manifest.json", json.dumps(metadata, ensure_ascii=False))
            for name, frame in data.items():
                with archive.open(f"{name}.csv", "w") as stream:
                    frame.to_csv(stream, index=False)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return path


def load_candidate_artifacts(
    root: Path,
    experiment: str,
    *,
    protocol: str = CANDIDATE_CV_PROTOCOL,
) -> dict | None:
    """Read protocol-specific diagnostics without deserializing a trained model."""
    path = _artifact_path(root, experiment, protocol)
    if not path.exists():
        return None

    with ZipFile(path) as archive:
        metadata = json.loads(archive.read("manifest.json"))
        if metadata["protocol"] != protocol or metadata["experiment"] != experiment:
            raise ValueError(
                "Candidate artifact provenance does not match the requested run"
            )
        result = {}
        for key in _ARTIFACT_FRAMES:
            with archive.open(f"{key}.csv") as stream:
                # Preserve literal labels/candidates (including "NA") and leading-zero IDs.
                result[key] = pd.read_csv(
                    stream,
                    dtype=dict.fromkeys(_TEXT_COLUMNS, str),
                    keep_default_na=False,
                    na_values={"roc_auc": [""], "average_precision": [""]},
                    float_precision="round_trip",
                )
    for split in ("oof", "val"):
        dialogues = result[f"{split}_dialogues"]
        result[f"{split}_predictions"] = {
            variant: dialogues.pop(f"prediction_{variant}").to_numpy()
            for variant in "abc"
        }
    return {
        **result,
        "global_threshold": metadata["global_threshold"],
        "vertical_thresholds": metadata["vertical_thresholds"],
        "manifest": metadata,
    }


def save_candidate_results(
    experiment: str,
    result: dict,
    seed: int,
    parameters: dict,
    *,
    protocol: str | None = None,
    artifact: str | None = None,
) -> None:
    """Record full reruns with calibration provenance in the separate registry."""
    for row in result["scores"].to_dict("records"):
        variant = row["variant"]
        thresholds = {
            "a": None,
            "b": result["global_threshold"],
            "c": result["vertical_thresholds"],
        }[variant]
        save_experiment(
            experiment + variant + (f" [{protocol}]" if protocol is not None else ""),
            val_metrics=pd.DataFrame(
                {"f1": {vertical: row[f"val_{vertical}"] for vertical in VERTICALS}}
            ),
            oof_metrics=pd.DataFrame(
                {
                    "f1": {
                        vertical: row[f"calibration_{vertical}"]
                        for vertical in VERTICALS
                    }
                }
            ),
            threshold_source="train grouped OOF"
            if thresholds is not None
            else "no threshold",
            seed=seed,
            parameters=json.dumps(
                {
                    **parameters,
                    "thresholds": thresholds,
                    **({"protocol": protocol} if protocol else {}),
                },
                ensure_ascii=False,
            ),
            artifact=artifact,
        )
