"""Factories and diagnostics for the text-based candidate experiments."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .candidate_experiments import build_candidate_estimator

WORD_TFIDF_PARAMS = {
    "analyzer": "word",
    "ngram_range": (1, 2),
    "min_df": 2,
    "max_df": 0.95,
    "sublinear_tf": True,
    "max_features": 50_000,
    "norm": "l2",
    "token_pattern": r"(?u)\b\w+\b",
}


def text_candidate_estimator(
    algorithm: str,
    seed: int,
    iterations: int,
    threads: int,
    *,
    numeric_features: list[str] | None = None,
) -> Pipeline:
    """Create a fresh vectorizer and estimator for one fit."""
    tfidf = TfidfVectorizer(**WORD_TFIDF_PARAMS)
    if algorithm == "LR":
        estimator = LogisticRegression(C=1.0, max_iter=1000, random_state=seed)
    else:
        estimator = build_candidate_estimator(algorithm, seed, iterations, threads)
    if numeric_features is None:
        return Pipeline([("tfidf", tfidf), ("model", estimator)])
    numeric = (
        Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        if algorithm == "LR"
        else "passthrough"
    )
    transform = ColumnTransformer(
        [("text", tfidf, "context"), ("numeric", numeric, numeric_features)],
        sparse_threshold=1.0,
    )
    return Pipeline([("preprocessor", transform), ("model", estimator)])


def text_diagnostics(result: dict, contexts: pd.Series) -> None:
    """Measure the fitted final vectorizer and map model weights to feature names."""
    model = result["model"]
    text_model = result["text_model"] if result["text_model"] is not None else model
    if "preprocessor" in text_model.named_steps:
        preprocessor = text_model.named_steps["preprocessor"]
        vectorizer = preprocessor.named_transformers_["text"]
        text_names = preprocessor.get_feature_names_out()
    else:
        vectorizer = text_model.named_steps["tfidf"]
        text_names = vectorizer.get_feature_names_out()

    matrix = vectorizer.transform(contexts)
    rows, columns = matrix.shape
    result["text_statistics"] = {
        "vocabulary_size": len(vectorizer.vocabulary_),
        "rows": rows,
        "columns": columns,
        "nnz": matrix.nnz,
        "sparsity": 1.0 - matrix.nnz / (rows * columns),
    }
    if isinstance(model, Pipeline):
        final = model.named_steps["model"]
        is_lr = isinstance(final, LogisticRegression)
        result["feature_importance"] = pd.DataFrame(
            {
                "feature": text_names,
                "importance": final.coef_[0] if is_lr else final.feature_importances_,
                "kind": "lr_coefficient" if is_lr else "catboost_importance",
            }
        )
