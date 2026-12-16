"""Generate the final T01a submission from the saved adapter."""

import argparse
import json
import os
from hashlib import file_digest
from pathlib import Path

import pandas as pd
import torch

from .data import read_dialogues
from .qa import predict_saved_model
from .submission import validate_submission, write_submission

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models" / "rubert_qa_lora"
CHECKPOINT_MANIFEST = ROOT / "artifacts" / "rubert_lora_dev_provenance.json"


def _validate_supplied_checkpoint(model_dir: Path) -> None:
    manifest = json.loads(CHECKPOINT_MANIFEST.read_text(encoding="utf-8"))
    expected = manifest["checkpoint_sha256"]
    for name in (
        "adapter_config.json",
        "adapter_model.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
    ):
        path = model_dir / name
        with path.open("rb") as stream:
            actual = file_digest(stream, "sha256").hexdigest()
        if actual != expected[name]:
            raise ValueError(
                f"Checkpoint file differs from the verified T01a artifact: {path}"
            )


def generate_submission(
    test_path, output_path, *, model_dir=MODEL_DIR, device="cpu", offline=False
):
    """Run fixed-zero-margin inference and verify the resulting UTF-8 CSV."""
    output_path = Path(output_path)
    model_dir = Path(model_dir)
    if output_path.resolve() == Path(test_path).resolve():
        raise ValueError("The output must be separate from the input dataset")
    if model_dir.resolve() == MODEL_DIR.resolve():
        _validate_supplied_checkpoint(model_dir)
    test = read_dialogues(test_path)
    if test["chat_id"].duplicated().any():
        raise ValueError("Duplicate chat_id in test data")
    if device == "cpu" or (device is None and not torch.cuda.is_available()):
        torch.set_num_threads(min(8, torch.get_num_threads()))
    predictions = predict_saved_model(
        test, model_dir, device=device, local_files_only=offline
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_submission(test, predictions, output_path)
    saved = pd.read_csv(output_path, dtype=str, keep_default_na=False, encoding="utf-8")
    validate_submission(test, saved)
    if not saved.equals(predictions.reset_index(drop=True).astype(str)):
        raise ValueError("Predictions changed during CSV serialization")
    return saved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", type=Path, default=ROOT / "data" / "test.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "answer.csv")
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    saved = generate_submission(
        args.test,
        args.output,
        model_dir=args.model_dir,
        device=args.device,
        offline=os.environ.get("HF_HUB_OFFLINE") == "1",
    )
    print(
        f"{args.output} · {len(saved)} rows · {saved['target_price'].eq('NONE').sum()} NONE"
    )


if __name__ == "__main__":
    main()
