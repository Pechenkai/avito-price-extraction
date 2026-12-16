"""Provenance and cache for unlabeled RuBERT validation scores."""

import json
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile

import numpy as np
import pandas as pd
import torch

from .classical_runs import file_sha256
from .qa import _amp_dtype
from .qa_features import BASE_REVISION, DOC_STRIDE, MAX_ANSWER_LENGTH, MAX_LENGTH

QA_INPUT_KEYS = ["dialogue_id", "chat_id", "vertical"]
CHECKPOINT_FILES = (
    "adapter_config.json",
    "adapter_model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
)


def qa_replay_spec(
    root: Path, dataset: Path, checkpoint: Path, device: torch.device, batch_size: int
) -> dict:
    """Fingerprint all inputs to the full validation replay."""
    adapter = json.loads((checkpoint / "adapter_config.json").read_text())
    execution = {
        "device": device.type,
        "dtype": str(_amp_dtype(device) or torch.float32).removeprefix("torch."),
        "batch_size": batch_size,
        "threads": torch.get_num_threads(),
    }
    if device.type == "cuda":
        execution.update(
            gpu=torch.cuda.get_device_name(device),
            cuda=torch.version.cuda,
        )
    return {
        "protocol": "rubert-qa-val-v1",
        "dataset_sha256": file_sha256(dataset),
        "checkpoint_sha256": {
            name: file_sha256(checkpoint / name) for name in CHECKPOINT_FILES
        },
        "base_revision": adapter.get("revision") or BASE_REVISION,
        "code_sha256": {
            name: file_sha256(root / "utils" / name)
            for name in ("data.py", "qa.py", "qa_features.py")
        },
        "libraries": {
            name: version(name)
            for name in (
                "torch",
                "transformers",
                "peft",
                "tokenizers",
                "numpy",
                "pandas",
                "safetensors",
            )
        },
        "window": {
            "max_length": MAX_LENGTH,
            "overlap": DOC_STRIDE,
            "answer_length": MAX_ANSWER_LENGTH,
        },
        "execution": execution,
    }


def match_qa_scores(dialogues: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    """Verify split-local identity and align scores to the input dialogue order."""
    if not dialogues["dialogue_id"].is_unique or not scores["dialogue_id"].is_unique:
        raise ValueError("QA scores need one row per split-local dialogue ID")
    if scores["best_candidate"].eq("").any():
        raise ValueError("Empty QA candidate")
    aligned = dialogues[QA_INPUT_KEYS].merge(
        scores,
        on=QA_INPUT_KEYS,
        how="outer",
        sort=False,
        validate="one_to_one",
        indicator=True,
    )
    if len(aligned) != len(dialogues) or not aligned["_merge"].eq("both").all():
        raise ValueError("QA score keys differ from dialogue keys")
    aligned = aligned.drop(columns="_merge").set_index("dialogue_id")
    aligned = aligned.loc[dialogues["dialogue_id"]].reset_index()
    has_margin = np.isfinite(aligned["best_margin"])
    if (aligned["best_candidate"].ne("NONE") & ~has_margin).any():
        raise ValueError("QA candidate and margin availability differ")
    usable = aligned.loc[has_margin]
    np.testing.assert_allclose(
        usable["best_margin"],
        usable["span_score"] - usable["null_score"],
        rtol=0,
        atol=1e-10,
    )
    return aligned


def save_qa_scores(path: Path, scores: pd.DataFrame, manifest: dict) -> None:
    """Publish the score data and its manifest together."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        staged = Path(handle.name)
    try:
        with ZipFile(staged, "w", compression=ZIP_DEFLATED) as archive:
            archive.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False))
            archive.writestr("scores.csv", scores.to_csv(index=False))
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


def load_qa_scores(path: Path, dialogues: pd.DataFrame, spec: dict):
    """Load a compatible replay and return aligned rows with its measured duration."""
    if not path.is_file():
        return None
    try:
        with ZipFile(path) as archive:
            manifest = json.loads(archive.read("manifest.json"))
            if manifest["spec"] != spec:
                return None
            with archive.open("scores.csv") as stream:
                scores = pd.read_csv(
                    stream,
                    dtype={"chat_id": str, "best_candidate": str},
                    keep_default_na=False,
                    na_values={
                        key: [""]
                        for key in (
                            "start_position",
                            "end_position",
                            "char_start",
                            "char_end",
                        )
                    },
                    float_precision="round_trip",
                )
        elapsed = float(manifest["elapsed_seconds"])
        if not np.isfinite(elapsed) or elapsed <= 0:
            return None
        return match_qa_scores(dialogues, scores), elapsed
    except (AssertionError, KeyError, TypeError, ValueError, OSError, BadZipFile):
        return None
