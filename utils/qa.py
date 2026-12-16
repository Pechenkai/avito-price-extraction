import math
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader, SequentialSampler

from .qa_features import (
    BASE_REVISION,
    DEFAULT_MARGIN,
    MODEL_NAME,
    WINDOW_INPUTS,
    aggregate_windows,
    apply_margin,
    build_qa_dialogues,
    decode_window,
    tokenize_windows,
)


def load_saved_model(model_dir: Path, *, device=None, local_files_only: bool = False):
    """Load the RuBERT base, saved adapter, QA head and matching tokenizer."""
    from peft import PeftConfig, PeftModel
    from safetensors import safe_open
    from transformers import AutoModelForQuestionAnswering, AutoTokenizer

    model_dir = Path(model_dir)
    if not all(
        (model_dir / name).is_file()
        for name in (
            "adapter_config.json",
            "adapter_model.safetensors",
            "tokenizer.json",
        )
    ):
        raise FileNotFoundError(
            f"Incomplete RuBERT adapter or tokenizer in {model_dir}"
        )
    with safe_open(model_dir / "adapter_model.safetensors", framework="pt") as weights:
        saved = set(weights.keys())
        head = {
            "base_model.model.qa_outputs.weight",
            "base_model.model.qa_outputs.bias",
        }
        if not head.issubset(saved):
            raise ValueError(f"Trained QA head is missing from {model_dir}")
    config = PeftConfig.from_pretrained(model_dir)
    if config.base_model_name_or_path != MODEL_NAME or "qa_outputs" not in (
        config.modules_to_save or ()
    ):
        raise ValueError(f"Unexpected RuBERT adapter configuration in {model_dir}")
    tokenizer = AutoTokenizer.from_pretrained(
        model_dir, use_fast=True, local_files_only=True
    )
    base = AutoModelForQuestionAnswering.from_pretrained(
        MODEL_NAME,
        revision=config.revision or BASE_REVISION,
        local_files_only=local_files_only,
    )
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    return PeftModel.from_pretrained(base, model_dir).to(device).eval(), tokenizer


def _collate(windows: list[dict], tokenizer, *, labeled: bool = False) -> dict:
    inputs = [
        {key: window[key] for key in WINDOW_INPUTS if key in window}
        for window in windows
    ]
    batch = tokenizer.pad(
        inputs, padding=True, pad_to_multiple_of=8, return_tensors="pt"
    )
    if labeled:
        for key in ("start_positions", "end_positions"):
            batch[key] = torch.tensor(
                [window[key] for window in windows], dtype=torch.long
            )
    return batch


def _amp_dtype(device: torch.device):
    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return None


@torch.inference_mode()
def score_qa_dialogues(
    model, tokenizer, dialogues: pd.DataFrame, *, batch_size: int = 8
) -> pd.DataFrame:
    """Decode all windows without passing labels or gold offsets to the model."""
    if batch_size < 1:
        raise ValueError("QA batch size must be positive")
    if dialogues.empty:
        raise ValueError("No QA dialogues to score")
    prepared = build_qa_dialogues(dialogues)
    lookup = prepared.set_index("dialogue_id").to_dict("index")
    windows = list(tokenize_windows(prepared, tokenizer))
    # Batch similarly padded lengths. Window ties still use original tokenizer order.
    order = sorted(
        range(len(windows)),
        key=lambda index: (len(windows[index]["input_ids"]) + 7) // 8,
    )
    loader = DataLoader(
        [windows[index] for index in order],
        batch_size=batch_size,
        collate_fn=lambda items: _collate(items, tokenizer),
    )
    assert isinstance(loader.sampler, SequentialSampler)
    scores = []
    model.eval()
    device = next(model.parameters()).device
    amp_dtype = _amp_dtype(device)
    for batch in loader:
        with torch.autocast(
            device.type, dtype=amp_dtype, enabled=amp_dtype is not None
        ):
            output = model(**batch.to(device))
        starts = output.start_logits.float().cpu().numpy()
        ends = output.end_logits.float().cpu().numpy()
        for start_logits, end_logits in zip(starts, ends, strict=True):
            window_index = order[len(scores)]
            window = windows[window_index]
            dialogue_id = window["dialogue_id"]
            decoded = decode_window(
                window, lookup[dialogue_id], start_logits, end_logits
            )
            scores.append(
                {"window_index": window_index, "dialogue_id": dialogue_id, **decoded}
            )
    if len(scores) != len(windows):
        raise ValueError("QA model did not score every sliding window")
    ordered_scores = (
        pd.DataFrame(scores).sort_values("window_index").drop(columns="window_index")
    )
    return aggregate_windows(prepared, ordered_scores)


def predict_saved_model(
    dialogues: pd.DataFrame,
    model_dir: Path,
    *,
    device=None,
    local_files_only: bool = False,
    batch_size: int = 8,
) -> pd.DataFrame:
    """Return one T01a prediction per chat using the fixed zero margin."""
    model, tokenizer = load_saved_model(
        model_dir, device=device, local_files_only=local_files_only
    )
    scores = score_qa_dialogues(model, tokenizer, dialogues, batch_size=batch_size)
    return scores[["chat_id"]].assign(target_price=apply_margin(scores, DEFAULT_MARGIN))


def build_training_windows(dialogues: pd.DataFrame, tokenizer) -> list[dict]:
    """Keep negative windows and positives with an extractable answer somewhere."""
    negatives = set(dialogues.loc[dialogues["target"].eq("NONE"), "dialogue_id"])
    windows = list(tokenize_windows(dialogues, tokenizer, labeled=True))
    usable = negatives | {
        window["dialogue_id"]
        for window in windows
        if window["start_positions"] != window["cls_index"]
    }
    return [window for window in windows if window["dialogue_id"] in usable]


def initialize_qa_model(*, device=None, local_files_only: bool = False):
    """Initialize the historical RuBERT LoRA architecture and train the QA head."""
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForQuestionAnswering

    base = AutoModelForQuestionAnswering.from_pretrained(
        MODEL_NAME, revision=BASE_REVISION, local_files_only=local_files_only
    )
    config = LoraConfig(
        task_type=TaskType.QUESTION_ANS,
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=["query", "value"],
        modules_to_save=["qa_outputs"],
        bias="none",
    )
    model = get_peft_model(base, config)
    model.peft_config["default"].revision = BASE_REVISION
    if not any(
        ".qa_outputs." in name and param.requires_grad
        for name, param in model.named_parameters()
    ):
        raise ValueError("RuBERT QA head must train alongside LoRA")
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda":
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    return model.to(device)


def _train_epoch(
    model, loader, optimizer, scheduler, scaler, *, accumulation: int, amp_dtype
) -> float:
    model.train()
    device = next(model.parameters()).device
    trainable = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    loss_sum = 0.0
    optimizer.zero_grad(set_to_none=True)
    for step, batch in enumerate(loader):
        group_start = step - step % accumulation
        group_size = min(accumulation, len(loader) - group_start)
        with torch.autocast(
            device.type, dtype=amp_dtype, enabled=amp_dtype is not None
        ):
            output = model(**batch.to(device))
            loss = output.loss / group_size
        scaler.scale(loss).backward()
        loss_sum += output.loss.item()

        if (step + 1) % accumulation == 0 or step + 1 == len(loader):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            previous_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= previous_scale:
                scheduler.step()
            optimizer.zero_grad(set_to_none=True)
    return loss_sum / len(loader)


@torch.inference_mode()
def _evaluate_loss(model, loader, *, amp_dtype) -> float:
    model.eval()
    device = next(model.parameters()).device
    loss_sum = 0.0
    for batch in loader:
        with torch.autocast(
            device.type, dtype=amp_dtype, enabled=amp_dtype is not None
        ):
            output = model(**batch.to(device))
        loss_sum += output.loss.item() * len(batch["input_ids"])
    return loss_sum / len(loader.dataset)


def train_qa(
    model,
    tokenizer,
    fit_windows: list[dict],
    dev_windows: list[dict],
    output_dir: Path,
    *,
    seed: int,
    epochs: int = 3,
    accumulation: int = 16,
    learning_rate: float = 2e-4,
) -> pd.DataFrame:
    """Train with one window per batch and save the lowest-dev-loss adapter."""
    from transformers import get_linear_schedule_with_warmup

    if not fit_windows or not dev_windows or epochs < 1 or accumulation < 1:
        raise ValueError("QA needs fit and dev windows and positive training steps")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)

    def collate(items):
        return _collate(items, tokenizer, labeled=True)

    fit_loader = DataLoader(
        fit_windows,
        batch_size=1,
        shuffle=True,
        collate_fn=collate,
        generator=torch.Generator().manual_seed(seed),
    )
    dev_loader = DataLoader(dev_windows, batch_size=1, collate_fn=collate)
    trainable = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    optimizer = torch.optim.AdamW(
        trainable, lr=learning_rate, weight_decay=0.01, foreach=False
    )
    updates = math.ceil(len(fit_loader) / accumulation) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(updates * 0.1), num_training_steps=updates
    )
    device = next(model.parameters()).device
    amp_dtype = _amp_dtype(device)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)

    history = []
    best_loss = float("inf")
    for epoch in range(1, epochs + 1):
        fit_loss = _train_epoch(
            model,
            fit_loader,
            optimizer,
            scheduler,
            scaler,
            accumulation=accumulation,
            amp_dtype=amp_dtype,
        )
        dev_loss = _evaluate_loss(model, dev_loader, amp_dtype=amp_dtype)
        if not math.isfinite(fit_loss) or not math.isfinite(dev_loss):
            raise RuntimeError(f"Non-finite QA loss in epoch {epoch}")
        history.append({"epoch": epoch, "train_loss": fit_loss, "dev_loss": dev_loss})
        if dev_loss < best_loss:
            best_loss = dev_loss
            model.save_pretrained(output_dir)
            tokenizer.save_pretrained(output_dir)
        pd.DataFrame(history).to_csv(output_dir / "training_history.csv", index=False)
    return pd.DataFrame(history)
