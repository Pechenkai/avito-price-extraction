"""Report aggregate integrity and overlap checks for the official CSV splits."""

import argparse
import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher
from itertools import combinations, product
from pathlib import Path

from .candidates import MASK_PATTERN, DialogueKey, normalize_dialogue

SPLITS = ("train", "val", "test")
VERTICALS = {"Goods", "Transport", "Realty", "Services"}
SPLIT_PAIRS = tuple(zip(SPLITS, SPLITS, strict=True)) + tuple(combinations(SPLITS, 2))
TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]")
MIN_TRIGRAMS = 8
MIN_JACCARD = 0.8
MIN_TOKEN_RATIO = 0.9


@dataclass(frozen=True)
class Dialogue:
    split: str
    chat_id: str
    vertical: str
    target: str | None
    payload: str
    turns: DialogueKey


def read_split(path: Path, split: str) -> list[Dialogue]:
    """Read official fields and check the types used in duplicate detection."""
    columns = ["chat_id", "vertical", "payload"]
    if split != "test":
        columns.append("target")
    dialogues = []
    with path.open(encoding="utf-8", newline="") as stream:
        rows = csv.DictReader(stream, strict=True)
        if rows.fieldnames != columns:
            raise ValueError(f"{split} has invalid CSV columns")
        for line, row in enumerate(rows, start=2):
            if None in row or None in row.values() or row["vertical"] not in VERTICALS:
                raise ValueError(f"{split} record {line} has invalid fields")
            messages = json.loads(row["payload"])
            if not isinstance(messages, list) or not all(
                isinstance(message, dict)
                and type(message.get("side")) is bool
                and isinstance(message.get("text"), str)
                for message in messages
            ):
                raise ValueError(f"{split} record {line} has invalid messages")
            dialogues.append(
                Dialogue(
                    split,
                    row["chat_id"],
                    row["vertical"],
                    row.get("target"),
                    row["payload"],
                    tuple((message["side"], message["text"]) for message in messages),
                )
            )
    return dialogues


def duplicate_counts(values: list | Counter) -> dict[str, int]:
    counts = values if isinstance(values, Counter) else Counter(values)
    duplicates = [count for count in counts.values() if count > 1]
    return {"groups": len(duplicates), "rows": sum(duplicates)}


def split_summary(
    dialogues: list[Dialogue], path: Path, *, structure_only: bool = False
) -> dict:
    stats = dict.fromkeys(
        [
            "empty_ids",
            "leading_zero_ids",
            "empty_dialogues",
            "no_buyer_messages",
            "no_seller_messages",
            "dialogues_with_masks",
            "target_empty",
            "target_outer_whitespace",
            "target_overlaps_mask_only",
            "positive_target_not_verbatim_in_buyer",
            "positive_target_only_in_seller",
            "positive_target_in_neither_speaker",
        ],
        0,
    )
    by_vertical = defaultdict(Counter)
    masks = Counter()
    full_rows = Counter()
    full_rows_without_id = Counter()
    for dialogue in dialogues:
        by_vertical[dialogue.vertical]["rows"] += 1
        stats["empty_ids"] += not dialogue.chat_id
        stats["leading_zero_ids"] += len(
            dialogue.chat_id
        ) > 1 and dialogue.chat_id.startswith("0")
        stats["empty_dialogues"] += not dialogue.turns
        fields = (dialogue.vertical, dialogue.payload, dialogue.target)
        full_rows[(dialogue.chat_id, *fields)] += 1
        full_rows_without_id[fields] += 1
        if structure_only:
            continue
        buyer = [text for side, text in dialogue.turns if not side]
        seller = [text for side, text in dialogue.turns if side]
        stats["no_buyer_messages"] += not buyer
        stats["no_seller_messages"] += not seller
        mask_types = [
            match[0].split("-#", 1)[0][1:]
            for _, text in dialogue.turns
            for match in MASK_PATTERN.finditer(text)
        ]
        stats["dialogues_with_masks"] += bool(mask_types)
        masks.update(mask_types)
        target = dialogue.target
        if target is None:
            continue
        if target == "NONE":
            by_vertical[dialogue.vertical]["none"] += 1
            continue
        stats["target_empty"] += not target
        stats["target_outer_whitespace"] += target != target.strip()
        if not any(target in text for text in buyer):
            stats["positive_target_not_verbatim_in_buyer"] += 1
            by_vertical[dialogue.vertical]["missing_buyer_span"] += 1
            seller_contains_target = any(target in text for text in seller)
            stats["positive_target_only_in_seller"] += seller_contains_target
            stats["positive_target_in_neither_speaker"] += not seller_contains_target
        elif target:
            stats["target_overlaps_mask_only"] += not any(
                target in piece for text in buyer for piece in MASK_PATTERN.split(text)
            )

    return {
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "rows": len(dialogues),
        "duplicate_chat_ids": duplicate_counts([r.chat_id for r in dialogues]),
        "identical_rows": duplicate_counts(full_rows),
        "identical_rows_ignoring_chat_id": duplicate_counts(full_rows_without_id),
        "by_vertical": dict(by_vertical),
        "schema_and_label_observations": (
            {
                key: stats[key]
                for key in ("empty_ids", "leading_zero_ids", "empty_dialogues")
            }
            if structure_only
            else stats
        ),
        **({} if structure_only else {"mask_types": dict(masks)}),
    }


def conflicting_labels(rows: list[Dialogue]) -> bool:
    return len({row.target for row in rows if row.target is not None}) > 1


def dialogue_groups(keys: list[DialogueKey]) -> list[list[int]]:
    grouped = defaultdict(list)
    for index, key in enumerate(keys):
        grouped[key].append(index)
    return [indices for indices in grouped.values() if len(indices) > 1]


def group_summary(dialogues: list[Dialogue], groups: list[list[int]]) -> dict:
    """Summarize duplicate components across and within official splits."""
    by_pair = {}
    for first, second in SPLIT_PAIRS:
        matching = []
        number_of_pairs = 0
        for indices in groups:
            left = [dialogues[i] for i in indices if dialogues[i].split == first]
            if first == second and len(left) > 1:
                matching.append(left)
                number_of_pairs += math.comb(len(left), 2)
            elif first != second and left:
                right = [dialogues[i] for i in indices if dialogues[i].split == second]
                if right:
                    matching.append(left + right)
                    number_of_pairs += len(left) * len(right)
        by_pair[f"{first}-{second}"] = {
            "groups": len(matching),
            "pairs": number_of_pairs,
            "rows": dict(Counter(row.split for group in matching for row in group)),
            "label_conflict_groups": sum(
                conflicting_labels(group) for group in matching
            ),
        }
    rows_by_group = [[dialogues[i] for i in indices] for indices in groups]
    return {
        "groups": len(groups),
        "rows": sum(map(len, groups)),
        "label_conflict_groups": sum(
            conflicting_labels(group) for group in rows_by_group
        ),
        "mixed_vertical_groups": sum(
            len({row.vertical for row in group}) > 1 for group in rows_by_group
        ),
        "by_split_pair": by_pair,
    }


def near_pairs(keys: list[DialogueKey]) -> tuple[list[tuple[int, int]], set[int]]:
    """Find normalized-distinct pairs with similar role-aware token sequences."""
    tokens = [
        tuple(
            token
            for side, text in key
            for token in (f"\0{int(side)}", *TOKEN_PATTERN.findall(text))
        )
        for key in keys
    ]
    trigrams = {
        i: grams
        for i, sequence in enumerate(tokens)
        if len(grams := set(zip(sequence, sequence[1:], sequence[2:], strict=False)))
        >= MIN_TRIGRAMS
    }
    frequencies = Counter(gram for grams in trigrams.values() for gram in grams)
    postings = defaultdict(list)
    pairs = []
    for index, grams in trigrams.items():
        # A Jaccard match must share at least ceil(threshold * len(grams)) trigrams.
        # A rare prefix screens pairs while retaining every possible match.
        prefix_length = len(grams) - math.ceil(MIN_JACCARD * len(grams)) + 1
        prefix = sorted(grams, key=lambda gram: (frequencies[gram], gram))[
            :prefix_length
        ]
        candidates = {prior for gram in prefix for prior in postings[gram]}
        for prior in sorted(candidates):
            if keys[index] == keys[prior]:
                continue
            prior_grams = trigrams[prior]
            overlap = len(grams & prior_grams)
            union = len(grams) + len(prior_grams) - overlap
            if (
                overlap / union >= MIN_JACCARD
                and SequenceMatcher(
                    None, tokens[index], tokens[prior], autojunk=False
                ).ratio()
                >= MIN_TOKEN_RATIO
            ):
                pairs.append((prior, index))
        for gram in grams:
            postings[gram].append(index)
    return pairs, set(trigrams)


def near_summary(
    dialogues: list[Dialogue], pairs: list[tuple[int, int]], eligible: set[int]
) -> dict:
    by_pair = {}
    split_indices = {
        split: {i for i, row in enumerate(dialogues) if row.split == split}
        for split in SPLITS
    }
    for first, second in SPLIT_PAIRS:
        matching = [
            (left, right)
            for left, right in pairs
            if left in split_indices[first] and right in split_indices[second]
        ]
        by_pair[f"{first}-{second}"] = {
            "pairs": len(matching),
            "rows": dict(
                Counter(
                    dialogues[i].split for i in {i for pair in matching for i in pair}
                )
            ),
            "label_conflict_pairs": sum(
                conflicting_labels([dialogues[left], dialogues[right]])
                for left, right in matching
            ),
            "mixed_vertical_pairs": sum(
                dialogues[left].vertical != dialogues[right].vertical
                for left, right in matching
            ),
        }
    return {
        "min_distinct_role_aware_token_trigrams": MIN_TRIGRAMS,
        "min_jaccard": MIN_JACCARD,
        "min_ordered_token_match_ratio": MIN_TOKEN_RATIO,
        "eligible_rows": dict(Counter(dialogues[i].split for i in sorted(eligible))),
        "by_split_pair": by_pair,
    }


def audit_data(
    data_dir: Path,
    val_predictions: Path | None = None,
    *,
    test_structure_only: bool = False,
) -> dict:
    """Return split statistics without exposing dialogue text or IDs."""
    paths = {split: data_dir / f"{split}.csv" for split in SPLITS}
    splits = {split: read_split(paths[split], split) for split in SPLITS}
    dialogues = [dialogue for rows in splits.values() for dialogue in rows]
    ids_by_split = {
        split: {row.chat_id for row in rows} for split, rows in splits.items()
    }
    normalized_keys = [normalize_dialogue(dialogue.turns) for dialogue in dialogues]
    normalized_groups = dialogue_groups(normalized_keys)
    similar, eligible = near_pairs(normalized_keys)
    overlaps = [
        *similar,
        *[
            (left, right)
            for indices in normalized_groups
            for left, right in product(
                [i for i in indices if dialogues[i].split == "train"],
                [i for i in indices if dialogues[i].split != "train"],
            )
        ],
    ]
    overlap_rows = {
        right
        for left, right in overlaps
        if dialogues[left].split == "train" and dialogues[right].split != "train"
    }
    report = {
        "splits": {
            split: split_summary(
                rows,
                paths[split],
                structure_only=test_structure_only and split == "test",
            )
            for split, rows in splits.items()
        },
        "cross_split_chat_id_counts": {
            f"{first}-{second}": len(ids_by_split[first] & ids_by_split[second])
            for first, second in combinations(SPLITS, 2)
        },
        "exact_dialogues": group_summary(
            dialogues, dialogue_groups([dialogue.turns for dialogue in dialogues])
        ),
        "normalized_dialogues": group_summary(dialogues, normalized_groups),
        "near_dialogues_excluding_normalized_matches": near_summary(
            dialogues, similar, eligible
        ),
        "evaluation_rows_with_train_matches_by_vertical": {
            split: dict(
                Counter(
                    dialogues[i].vertical
                    for i in sorted(overlap_rows)
                    if dialogues[i].split == split
                )
            )
            for split in ("val", "test")
        },
    }
    if val_predictions is not None:
        matched_val_ids = {
            dialogues[i].chat_id for i in overlap_rows if dialogues[i].split == "val"
        }
        report["validation_sensitivity"] = validation_sensitivity(
            splits["val"], val_predictions, matched_val_ids
        )
    return report


def validation_sensitivity(
    validation: list[Dialogue], predictions_path: Path, matched_ids: set[str]
) -> dict:
    """Score official val and repeat the score without detected train overlaps."""
    import pandas as pd

    from .metrics import evaluate_predictions

    reference = pd.DataFrame.from_records(
        ((row.chat_id, row.vertical, row.target) for row in validation),
        columns=["chat_id", "vertical", "target"],
    )
    predictions = pd.read_csv(predictions_path, dtype=str, keep_default_na=False)
    full_macro, _ = evaluate_predictions(reference, predictions)
    kept = reference.loc[~reference["chat_id"].isin(matched_ids)]
    kept_predictions = predictions.loc[predictions["chat_id"].isin(kept["chat_id"])]
    filtered_macro, _ = evaluate_predictions(kept, kept_predictions)
    return {
        "official_rows": len(reference),
        "excluded_rows": len(reference) - len(kept),
        "official_macro_f1": full_macro,
        "filtered_macro_f1": filtered_macro,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir", type=Path, default=Path(__file__).resolve().parents[1] / "data"
    )
    parser.add_argument(
        "--val-predictions", type=Path, help="CSV with chat_id and target_price"
    )
    args = parser.parse_args()
    print(
        json.dumps(
            audit_data(args.data_dir, args.val_predictions), indent=2, sort_keys=True
        )
    )


if __name__ == "__main__":
    main()
