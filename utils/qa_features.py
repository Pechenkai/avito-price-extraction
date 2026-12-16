import re

import numpy as np
import pandas as pd

MODEL_NAME = "ai-forever/ruBert-base"
BASE_REVISION = "05f37a2ca9e333fd18f30cd0c96c68d274793c69"
MAX_LENGTH = 512
DOC_STRIDE = 128
MAX_ANSWER_LENGTH = 12
DEFAULT_MARGIN = 0.0
VERTICAL_NAMES = {
    "Goods": "Товары",
    "Transport": "Транспорт",
    "Realty": "Недвижимость",
    "Services": "Услуги",
}
WINDOW_INPUTS = ("input_ids", "attention_mask", "token_type_ids")
MASK_PATTERN = re.compile(r"<[A-Z_]+(?:-#\d+)?>")


def build_dialogue_text(messages: list[dict]) -> tuple[str, list[dict]]:
    """Render the QA context and record the original message boundaries."""
    parts = []
    message_spans = []

    position = 0

    for idx, message in enumerate(messages):
        role = "Seller" if message["side"] else "Buyer"

        prefix = f"{role}: "
        text = message["text"]

        start = position + len(prefix)
        end = start + len(text)

        message_spans.append(
            {
                "message_idx": idx,
                "side": message["side"],
                "start": start,
                "end": end,
            }
        )

        part = prefix + text + "\n"

        parts.append(part)
        position += len(part)

    return "".join(parts), message_spans


def find_answer_spans(
    context: str, message_spans: list[dict], target: str
) -> list[dict]:
    """Locate verbatim gold occurrences in unmasked buyer text."""
    if target == "NONE":
        return []

    pattern = re.compile(r"(?<!\d)" + re.escape(target) + r"(?!\d)")

    answers = []

    for span in message_spans:
        if span["side"]:
            continue

        message = context[span["start"] : span["end"]]

        masks = [
            (match.start(), match.end()) for match in MASK_PATTERN.finditer(message)
        ]

        for match in pattern.finditer(message):
            start = match.start()
            end = match.end()

            overlaps_mask = any(
                start < mask_end and end > mask_start for mask_start, mask_end in masks
            )

            if overlaps_mask:
                continue

            answers.append(
                {
                    "start": span["start"] + start,
                    "end": span["start"] + end,
                    "text": match.group(),
                    "message_idx": span["message_idx"],
                }
            )

    return answers


def find_token_spans(
    offsets: list, sequence_ids: list, answers: list[dict]
) -> list[dict]:
    """Keep gold spans whose inclusive token boundaries match the exact text."""
    start_to_token = {}
    end_to_token = {}

    for idx, ((start, end), seq_id) in enumerate(zip(offsets, sequence_ids)):
        if seq_id != 1 or start == end:
            continue

        start_to_token.setdefault(start, []).append(idx)
        end_to_token.setdefault(end, []).append(idx)

    token_spans = []

    for answer in answers:
        start_tokens = start_to_token.get(answer["start"], [])

        end_tokens = end_to_token.get(answer["end"], [])

        for start_token in start_tokens:
            for end_token in end_tokens:
                if start_token <= end_token:
                    token_spans.append(
                        {
                            "start_position": start_token,
                            "end_position": end_token,
                            "text": answer["text"],
                        }
                    )

    return token_spans


def build_qa_dialogues(
    dialogues: pd.DataFrame, *, labeled: bool = False
) -> pd.DataFrame:
    """Build the same QA context for both training and unlabeled inference."""
    records = []
    columns = ["dialogue_id", "chat_id", "vertical", "messages"]
    if labeled:
        columns.append("target")
    for row in dialogues[columns].itertuples(index=False):
        context, message_spans = build_dialogue_text(row.messages)
        record = {
            "dialogue_id": row.dialogue_id,
            "chat_id": row.chat_id,
            "vertical": row.vertical,
            "context": context,
            "message_spans": message_spans,
            "mask_spans": [match.span() for match in MASK_PATTERN.finditer(context)],
        }
        if labeled:
            record["target"] = row.target
            record["answers"] = find_answer_spans(context, message_spans, row.target)
        records.append(record)
    return pd.DataFrame(records)


def tokenize_windows(
    dialogues: pd.DataFrame,
    tokenizer,
    *,
    labeled: bool = False,
    batch_size: int = 128,
    max_length: int = MAX_LENGTH,
    stride: int = DOC_STRIDE,
):
    """Yield context windows and optionally derive exact training token spans."""
    if not tokenizer.is_fast or tokenizer.padding_side != "right":
        raise ValueError("QA needs a fast tokenizer with right padding")
    question = "Какую максимальную цену готов заплатить покупатель?"
    for start in range(0, len(dialogues), batch_size):
        batch = dialogues.iloc[start : start + batch_size]
        questions = [
            f"Категория: {VERTICAL_NAMES[v]}. {question}" for v in batch["vertical"]
        ]
        encoding = tokenizer(
            questions,
            batch["context"].tolist(),
            truncation="only_second",
            max_length=max_length,
            stride=stride,
            return_overflowing_tokens=True,
            return_offsets_mapping=True,
            padding=False,
        )
        for index, sample_index in enumerate(encoding["overflow_to_sample_mapping"]):
            row = batch.iloc[sample_index]
            offset_mapping = encoding["offset_mapping"][index]
            sequence_ids = encoding.sequence_ids(index)
            window = {
                key: encoding[key][index] for key in WINDOW_INPUTS if key in encoding
            }
            window.update(
                dialogue_id=row.dialogue_id,
                offset_mapping=offset_mapping,
                sequence_ids=sequence_ids,
                cls_index=window["input_ids"].index(tokenizer.cls_token_id),
            )
            if labeled:
                token_spans = find_token_spans(
                    offset_mapping, sequence_ids, row.answers
                )
                answer = next(
                    (
                        span
                        for span in token_spans
                        if span["end_position"] - span["start_position"]
                        < MAX_ANSWER_LENGTH
                    ),
                    None,
                )
                window.update(
                    answer_spans=token_spans,
                    start_positions=answer["start_position"]
                    if answer
                    else window["cls_index"],
                    end_positions=answer["end_position"]
                    if answer
                    else window["cls_index"],
                )
            yield window


def decode_window(window: dict, dialogue: dict, start_logits, end_logits) -> dict:
    """Return the best single-message buyer span and its margin above CLS."""
    offsets = np.asarray(window["offset_mapping"])
    starts, ends = offsets.T
    size = len(offsets)
    start_logits = np.asarray(start_logits)[:size]
    end_logits = np.asarray(end_logits)[:size]
    if len(start_logits) != size or len(end_logits) != size:
        raise ValueError("QA logits do not cover every token in the window")
    cls = window["cls_index"]
    null_score = float(start_logits[cls] + end_logits[cls])
    best = {
        "best_candidate": "NONE",
        "span_score": -np.inf,
        "null_score": null_score,
        "best_margin": -np.inf,
        "start_position": None,
        "end_position": None,
        "char_start": None,
        "char_end": None,
    }

    context_tokens = (np.asarray(window["sequence_ids"]) == 1) & (starts < ends)
    message_ids = np.full(size, -1)
    for message in dialogue["message_spans"]:
        if not message["side"]:
            inside = (
                context_tokens & (starts >= message["start"]) & (ends <= message["end"])
            )
            message_ids[inside] = message["message_idx"]

    context = dialogue["context"]
    for length in range(1, min(MAX_ANSWER_LENGTH, size) + 1):
        left = np.arange(size - length + 1)
        right = left + length - 1
        valid = (message_ids[left] >= 0) & (message_ids[left] == message_ids[right])
        for mask_start, mask_end in dialogue["mask_spans"]:
            valid &= (starts[left] >= mask_end) | (ends[right] <= mask_start)
        scores = start_logits[left] + end_logits[right]
        valid &= np.isfinite(scores) & (scores >= best["span_score"])
        indices = np.flatnonzero(valid)
        for index in indices[np.argsort(-scores[indices], kind="stable")]:
            start_index, end_index = int(left[index]), int(right[index])
            if (
                scores[index] == best["span_score"]
                and start_index >= best["start_position"]
            ):
                break
            char_start, char_end = int(starts[start_index]), int(ends[end_index])
            text = context[char_start:char_end].strip().removesuffix("?").rstrip()
            if not text:
                continue
            best.update(
                best_candidate=text,
                span_score=float(scores[index]),
                best_margin=float(scores[index]) - null_score,
                start_position=start_index,
                end_position=end_index,
                char_start=char_start,
                char_end=char_end,
            )
            break
    return best


def aggregate_windows(dialogues: pd.DataFrame, windows: pd.DataFrame) -> pd.DataFrame:
    """Select the highest span-vs-CLS margin per dialogue in input order."""
    best = windows.sort_values(
        "best_margin", ascending=False, kind="stable"
    ).drop_duplicates("dialogue_id")
    result = dialogues[["dialogue_id", "chat_id", "vertical"]].merge(
        best, on="dialogue_id", how="left", validate="one_to_one", indicator=True
    )
    if not result["_merge"].eq("both").all() or len(best) != len(result):
        raise ValueError("QA windows do not cover the same dialogues as the input")
    return result.drop(columns="_merge")


def apply_margin(
    scored: pd.DataFrame, threshold: float | dict[str, float] = DEFAULT_MARGIN
) -> pd.Series:
    """Return the best candidate when a finite margin meets the frozen threshold."""
    if isinstance(threshold, dict):
        threshold = scored["vertical"].map(threshold)
        if threshold.isna().any():
            raise ValueError("Missing QA threshold for a vertical")
    margins = scored["best_margin"]
    return scored["best_candidate"].where(
        np.isfinite(margins) & margins.ge(threshold), "NONE"
    )
