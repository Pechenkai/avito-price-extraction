"""Measure QA window geometry and the decoder's exact answer space."""

from dataclasses import dataclass

import pandas as pd

from .qa_features import DOC_STRIDE, MAX_ANSWER_LENGTH, tokenize_windows

REASON_NO_LITERAL = "Нет буквального вхождения"
REASON_ROLE_MASK = "Роль или маска"
REASON_TOKEN_BOUNDARY = "Границы токенов"
REASON_WINDOW = "Границы окна"
REASON_ANSWER_LENGTH = "Лимит длины ответа"


@dataclass
class QASpanAudit:
    dialogues: pd.DataFrame
    windows: pd.DataFrame


def _contains_buyer_literal(dialogue: dict) -> bool:
    """Check literal occurrence before imposing token or window boundaries."""
    context, target = dialogue["context"], dialogue["target"]
    for message in dialogue["message_spans"]:
        if message["side"]:
            continue
        start = context.find(target, message["start"], message["end"])
        while start != -1:
            end = start + len(target)
            if not any(start < b and end > a for a, b in dialogue["mask_spans"]):
                return True
            start = context.find(target, start + 1, message["end"])
    return False


def shortest_decoder_span(window: dict, dialogue: dict) -> tuple[int, int] | None:
    """Return one shortest exact pair under decoder rules, before the length cap.

    Offsets index original characters. The decoder permits pairs in one buyer
    message outside masks and compares the output after its boundary cleanup,
    which differs from the training answer search.
    """
    context, target = dialogue["context"], dialogue["target"]
    if target == "NONE" or target not in context:
        return None

    offsets = window["offset_mapping"]
    best = None
    for message in dialogue["message_spans"]:
        if message["side"]:
            continue
        tokens = [
            i
            for i, ((a, b), seq) in enumerate(zip(offsets, window["sequence_ids"]))
            if seq == 1 and message["start"] <= a < b <= message["end"]
        ]
        for token_index, left in enumerate(tokens):
            char_start = offsets[left][0]
            text_start = char_start
            while text_start < message["end"] and context[text_start].isspace():
                text_start += 1
            if not context.startswith(target, text_start, message["end"]):
                continue
            limit = text_start + len(target)
            while limit < message["end"] and context[limit].isspace():
                limit += 1
            if limit < message["end"] and context[limit] == "?":
                limit += 1
                while limit < message["end"] and context[limit].isspace():
                    limit += 1
            for right_index in range(token_index, len(tokens)):
                right = tokens[right_index]
                if best is not None and right - left >= best[1] - best[0]:
                    break
                char_end = offsets[right][1]
                if char_end > limit:
                    break
                text = context[char_start:char_end].strip().removesuffix("?").rstrip()
                if text != target:
                    continue
                if any(char_start < b and char_end > a for a, b in dialogue["mask_spans"]):
                    continue
                if left == right:
                    return left, right
                best = (left, right)
                break
    return best


def audit_qa_spans(dialogues: pd.DataFrame, tokenizer) -> QASpanAudit:
    """Compare untruncated tokens, production windows, and exact outputs."""
    by_id = dialogues.set_index("dialogue_id").to_dict("index")
    # UTF-8 bytes bound WordPiece token count for each context more generously
    # than characters. The extra room covers the question and special tokens.
    untruncated_length = max(len(d["context"].encode()) for d in by_id.values()) + 256
    summary = {}
    for window in tokenize_windows(
        dialogues, tokenizer, max_length=untruncated_length, stride=0,
    ):
        dialogue_id = window["dialogue_id"]
        dialogue = by_id[dialogue_id]
        assert dialogue_id not in summary
        summary[dialogue_id] = {
            "dialogue_id": dialogue_id,
            "vertical": dialogue["vertical"],
            "target": dialogue["target"],
            "pair_tokens": len(window["input_ids"]),
            "strict_matches": len(dialogue["answers"]),
            "unbounded_match": shortest_decoder_span(window, dialogue) is not None,
            "decoder_tokens": None,
        }

    window_rows = []
    previous_dialogue_id, previous_offsets = None, []
    for window in tokenize_windows(dialogues, tokenizer, labeled=True):
        dialogue_id = window["dialogue_id"]
        span = shortest_decoder_span(window, by_id[dialogue_id])
        length = None if span is None else span[1] - span[0] + 1
        row = summary[dialogue_id]
        if length is not None and (
            row["decoder_tokens"] is None or length < row["decoder_tokens"]
        ):
            row["decoder_tokens"] = length
        context_offsets = [
            (a, b) for (a, b), seq in zip(window["offset_mapping"], window["sequence_ids"])
            if seq == 1 and a < b
        ]
        overlap = DOC_STRIDE if dialogue_id == previous_dialogue_id else 0
        if overlap:
            assert context_offsets[:overlap] == previous_offsets[-overlap:]
        previous_dialogue_id, previous_offsets = dialogue_id, context_offsets
        window_rows.append({
            "dialogue_id": dialogue_id,
            "window_tokens": len(window["input_ids"]),
            "context_tokens": len(context_offsets),
            "overlap_tokens": overlap,
            "char_start": context_offsets[0][0] if context_offsets else 0,
            "char_end": context_offsets[-1][1] if context_offsets else 0,
            "strict_token_matches": len(window["answer_spans"]),
            "cls_label": window["start_positions"] == window["cls_index"],
        })

    for dialogue_id, row in summary.items():
        dialogue = by_id[dialogue_id]
        length = row["decoder_tokens"]
        covered = length is not None and length <= MAX_ANSWER_LENGTH
        row["covered"] = covered
        reason = None
        if dialogue["target"] != "NONE" and not covered:
            if dialogue["target"] not in dialogue["context"]:
                reason = REASON_NO_LITERAL
            elif not _contains_buyer_literal(dialogue):
                reason = REASON_ROLE_MASK
            elif not row["unbounded_match"]:
                reason = REASON_TOKEN_BOUNDARY
            elif length is None:
                reason = REASON_WINDOW
            else:
                reason = REASON_ANSWER_LENGTH
        row["uncovered_reason"] = reason
    windows = pd.DataFrame(window_rows)
    windows["window_index"] = windows.groupby("dialogue_id", sort=False).cumcount() + 1
    return QASpanAudit(pd.DataFrame(summary.values()), windows)
