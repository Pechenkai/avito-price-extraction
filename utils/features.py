import re

import numpy as np

from .candidates import PriceCandidate
from .normalization import normalize_price

BASE_FEATURES = [
    "specificity",
    "positive_context",
    "negative_context",
    "log_value",
    "relative_position",
    "candidate_length",
]

POSITIVE_LEFT = [
    r"\bза\s*$",
    r"\bдо\s*$",
    r"\bмогу\s+(?:дать|предложить|заплатить)\s*$",
    r"\bготов[аы]?\s+(?:дать|заплатить)\s*$",
    r"\bпредлагаю\s*$",
    r"\bбюджет\s*[:—-]?\s*$",
    r"\bмаксимум\s*$",
    r"\bрассчитываю\s+на\s*$",
    r"\bбольше\s*$",
]

POSITIVE_RIGHT = [
    r"^\s*(?:заберу|возьму|куплю)",
    r"^\s*(?:отдадите|отдашь|продадите)",
    r"^\s*(?:устроит|подойдёт|подойдет)",
    r"^\s*(?:согласны|согласитесь)",
    r"^\s*(?:максимум|край)",
    r"^\s*(?:могу\s+дать)",
    r"^\s*(?:есть\s+на\s+руках)",
]

NEGATIVE_LEFT = [
    r"\b(?:скиньте|скинешь|сбросьте|сбросите)\s*$",
    r"\b(?:скидка|доплата|доставка)\s*[:—-]?\s*$",
    r"\b(?:пробег|размер|вес|длина|ширина)\s*[:—-]?\s*$",
    r"\b(?:модель|артикул|номер)\s*[:—-]?\s*$",
]

NEGATIVE_RIGHT = [
    r"^\s*(?:год(?:а|ов)?|г\.)(?!\w)",
    r"^\s*(?:км|мм|см|кг|литров)(?!\w)",
    r"^\s*(?:час(?:а|ов)?|минут[аы]?)(?!\w)",
    r"^\s*(?:человек|штук|этаж(?:а|ей)?)(?!\w)",
    r"^\s*(?:процент(?:а|ов)?|%)",
    r"^\s*(?:клапанов|клапанный)(?!\w)",
]


def compile_patterns(patterns: list[str]) -> list[re.Pattern]:
    return [re.compile(pattern, re.IGNORECASE) for pattern in patterns]


POSITIVE_LEFT = compile_patterns(POSITIVE_LEFT)
POSITIVE_RIGHT = compile_patterns(POSITIVE_RIGHT)

NEGATIVE_LEFT = compile_patterns(NEGATIVE_LEFT)
NEGATIVE_RIGHT = compile_patterns(NEGATIVE_RIGHT)

PRICE_SOURCE_WEIGHTS = {
    "integer": 0,
    "decimal": 0,
    "separator": 1,
    "verbal": 0,
    "relative": 2,
    "multiplier": 2,
    "extra_multiplier": 1,
    "currency": 3,
    "multiplier_currency": 4,
    "compound": 4,
    "compound_currency": 5,
    "verbal_currency": 3,
    "suffix": 3,
}


def get_specificity(candidate: PriceCandidate) -> int:
    return max(
        (
            PRICE_SOURCE_WEIGHTS.get(
                source.removesuffix("_stripped"),
                0,
            )
            for source in candidate.sources
        ),
        default=0,
    )


def get_candidate_context(
    messages: list[dict],
    candidate: PriceCandidate,
    window: int = 50,
) -> tuple[str, str]:

    text = messages[candidate.message_idx]["text"]

    left = text[max(0, candidate.start - window) : candidate.start]

    right = text[candidate.end : candidate.end + window]

    return left, right


def count_matches(
    text: str,
    patterns: list[re.Pattern],
) -> int:

    return sum(bool(pattern.search(text)) for pattern in patterns)


def get_candidate_features(
    row,
    candidate: PriceCandidate,
) -> dict:

    messages = row["messages"]

    left, right = get_candidate_context(
        messages,
        candidate,
    )

    value = normalize_price(candidate.text)

    positive_context = count_matches(left, POSITIVE_LEFT) + count_matches(
        right, POSITIVE_RIGHT
    )

    negative_context = count_matches(left, NEGATIVE_LEFT) + count_matches(
        right, NEGATIVE_RIGHT
    )

    return {
        "specificity": get_specificity(candidate),
        "positive_context": positive_context,
        "negative_context": negative_context,
        "normalized_value": value,
        "log_value": (np.log1p(value) if value is not None else 0),
        "relative_position": (candidate.message_idx + 1) / len(messages),
        "candidate_length": len(candidate.text),
    }
