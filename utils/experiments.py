from pathlib import Path

import pandas as pd

RESULTS_PATH = Path(__file__).resolve().parents[1] / "results" / "experiments.csv"
RERUN_RESULTS_PATH = RESULTS_PATH.with_name("experiments_rerun.csv")

VERTICALS = ["Goods", "Transport", "Realty", "Services"]


def load_results(path: str | Path = RESULTS_PATH) -> pd.DataFrame:
    """Read the historical registry by default, or an explicitly selected rerun."""
    path = Path(path)
    if not path.exists():
        return pd.DataFrame()

    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def save_experiment(
    name: str,
    val_metrics: pd.DataFrame | None = None,
    oof_metrics: pd.DataFrame | None = None,
    *,
    dev_metrics: pd.DataFrame | None = None,
    threshold_source: str | None = None,
    seed: int | None = None,
    parameters: str | None = None,
    artifact: str | None = None,
    path: str | Path = RERUN_RESULTS_PATH,
) -> pd.DataFrame:
    """Record a rerun with split-specific metrics and optional provenance."""
    path = Path(path)
    if path.resolve() == RESULTS_PATH.resolve():
        raise ValueError("Choose a results file other than the historical registry")
    record = {
        "experiment": name,
        "threshold_source": threshold_source,
        "seed": seed,
        "parameters": parameters,
        "artifact": artifact,
    }

    for split, metrics in (("val", val_metrics), ("oof", oof_metrics), ("dev", dev_metrics)):
        if metrics is None:
            continue
        record.update(
            {
                f"{split}_{vertical}": metrics.loc[vertical, "f1"]
                for vertical in VERTICALS
            }
        )
        record[f"{split}_macro_f1"] = metrics["f1"].mean()

    results = load_results(path)
    if "experiment" in results:
        results = results.loc[results["experiment"].ne(name)]
    results = pd.concat(
        [results, pd.DataFrame([record])], ignore_index=True,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(path, index=False)

    return results
