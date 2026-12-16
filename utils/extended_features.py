import re
from collections import Counter

import numpy as np

from .features import BASE_FEATURES, get_candidate_features
from .normalization import normalize_price

VERTICALS = [
    "Goods",
    "Transport",
    "Realty",
    "Services",
]

MASK_PATTERN = re.compile(r"<[A-Z_]+-#\d+>")

SOURCE_NAMES = [
    "integer",
    "decimal",
    "separator",
    "multiplier",
    "currency",
    "multiplier_currency",
    "extra_multiplier",
    "compound",
    "compound_currency",
    "verbal",
    "verbal_currency",
    "relative",
    "suffix",
]


def get_format_features(candidate):
    text = candidate.text.lower()

    return {
        "n_digits": sum(char.isdigit() for char in text),
        "n_letters": sum(char.isalpha() for char in text),
        "n_words": len(text.split()),
        "n_spaces": sum(char.isspace() for char in text),
        "has_digit": int(any(char.isdigit() for char in text)),
        "has_letter": int(any(char.isalpha() for char in text)),
        "has_dot": int("." in text),
        "has_comma": int("," in text),
        "has_slash": int("/" in text),
        "is_integer": int(text.isdigit()),
        "is_verbal": int(not any(char.isdigit() for char in text)),
        "has_currency": int(
            bool(
                re.search(
                    r"₽|\$|€|руб|рублей|рубля|доллар|евро"
                    r"|(?<![а-яё])р\.?(?![а-яё])",
                    text,
                )
            )
        ),
        "has_multiplier": int(
            bool(
                re.search(
                    r"тыс|тысяч|млн|миллион|лям"
                    r"|(?<![а-яё])[кk](?![а-яё])",
                    text,
                )
            )
        ),
        "has_separator": int(
            bool(
                re.search(
                    r"\d[\s.,]\d",
                    text,
                )
            )
        ),
    }


def get_source_features(candidate):
    sources = {source.removesuffix("_stripped") for source in candidate.sources}

    features = {f"source_{source}": int(source in sources) for source in SOURCE_NAMES}

    features.update(
        {
            "n_sources": len(sources),
            "has_stripped_source": int(
                any(source.endswith("_stripped") for source in candidate.sources)
            ),
        }
    )

    return features


CONTEXT_PATTERNS = {
    # Предложение цены
    "ctx_offer": (
        r"\b(?:предлагаю|могу дать|готов дать|"
        r"могу предложить|могу заплатить|готов заплатить)\b"
    ),
    "ctx_budget": (
        r"\b(?:бюджет|рассчитываю|располагаю|"
        r"есть на руках|могу себе позволить)\b"
    ),
    "ctx_limit": (
        r"\b(?:максимум|предел|край|не больше|"
        r"не дороже|больше не могу)\b"
    ),
    "ctx_buy": (
        r"\b(?:куплю|заберу|возьму|приобрету|"
        r"готов купить|готов забрать)\b"
    ),
    "ctx_accept": (
        r"\b(?:устроит|устраивает|подойд[её]т|"
        r"согласен|согласна|договорились)\b"
    ),
    "ctx_sell": (
        r"\b(?:отдадите|отдашь|отдаете|"
        r"продадите|продашь)\b"
    ),
    # Отрицательный контекст
    "ctx_discount": (
        r"\b(?:скидк\w*|скин\w*|уступ\w*|"
        r"сбав\w*|торг\w*)\b"
    ),
    "ctx_delivery": (
        r"\b(?:доставк\w*|доставит\w*|"
        r"пересыл\w*|отправк\w*)\b"
    ),
    "ctx_exchange": (
        r"\b(?:обмен\w*|доплат\w*|"
        r"трейд[\s-]?ин)\b"
    ),
    "ctx_installment": (
        r"\b(?:рассроч\w*|кредит\w*|"
        r"ежемесяч\w*|плат[её]ж\w*)\b"
    ),
    "ctx_dimensions": (
        r"\b(?:размер\w*|длин\w*|ширин\w*|"
        r"высот\w*|вес\w*|площад\w*)\b"
    ),
    "ctx_model": (
        r"\b(?:модел\w*|артикул\w*|"
        r"номер\w*|серийн\w*)\b"
    ),
    "ctx_mileage": (
        r"\b(?:пробег\w*|километр\w*|"
        r"км|моточас\w*)\b"
    ),
    "ctx_quantity": (
        r"\b(?:количеств\w*|штук\w*|"
        r"комплект\w*|единиц\w*)\b"
    ),
    "ctx_price_question": (
        r"\b(?:стоит|стоимость|цен[ауе]|"
        r"поч[её]м|сколько)\b"
    ),
    "ctx_comparison": (
        r"\b(?:другой|другую|дешевле|дороже|"
        r"аналог\w*|видел|наш[её]л)\b"
    ),
    "ctx_rejection": (
        r"\b(?:дорого|не устраивает|не подходит|"
        r"не согласен|не готов)\b"
    ),
}

CONTEXT_PATTERNS = {
    name: re.compile(pattern, re.IGNORECASE)
    for name, pattern in CONTEXT_PATTERNS.items()
}

CONTEXT_WINDOW = 50


def get_context_features(row, candidate):
    text = row["messages"][candidate.message_idx]["text"]

    left = text[max(0, candidate.start - CONTEXT_WINDOW) : candidate.start]

    right = text[candidate.end : candidate.end + CONTEXT_WINDOW]

    features = {}

    for name, pattern in CONTEXT_PATTERNS.items():
        features[f"{name}_left"] = int(bool(pattern.search(left)))

        features[f"{name}_right"] = int(bool(pattern.search(right)))

    features.update(
        {
            "ctx_immediate_za": int(
                bool(
                    re.search(
                        r"\bза\s*$",
                        left,
                        re.IGNORECASE,
                    )
                )
            ),
            "ctx_immediate_do": int(
                bool(
                    re.search(
                        r"\bдо\s*$",
                        left,
                        re.IGNORECASE,
                    )
                )
            ),
            "ctx_immediate_ot": int(
                bool(
                    re.search(
                        r"\bот\s*$",
                        left,
                        re.IGNORECASE,
                    )
                )
            ),
            "ctx_immediate_range": int(
                bool(
                    re.search(r"\d\s*[-–—]\s*$", left)
                    or re.match(r"\s*[-–—]\s*\d", right)
                )
            ),
            "ctx_question_right": int("?" in right[:10]),
            "ctx_percent_right": int(bool(re.match(r"\s*%", right))),
        }
    )

    return features


def safe_normalize(text):
    value = normalize_price(text)

    if value is None:
        return None

    value = float(value)

    if not np.isfinite(value) or value < 0:
        return None

    return value


def build_dialogue_context(row):
    messages = row["messages"]
    candidates = row["candidates"]

    buyer_indices = [idx for idx, msg in enumerate(messages) if not msg["side"]]

    seller_indices = [idx for idx, msg in enumerate(messages) if msg["side"]]

    buyer_text = " ".join(messages[idx]["text"] for idx in buyer_indices)

    seller_text = " ".join(messages[idx]["text"] for idx in seller_indices)

    buyer_clean = MASK_PATTERN.sub(" ", buyer_text)
    seller_clean = MASK_PATTERN.sub(" ", seller_text)

    candidate_values = [safe_normalize(candidate.text) for candidate in candidates]

    valid_values = sorted({value for value in candidate_values if value is not None})

    text_counts = Counter(candidate.text for candidate in candidates)

    value_counts = Counter(value for value in candidate_values if value is not None)

    seller_numbers = {float(number) for number in re.findall(r"\d+", seller_clean)}

    return {
        "buyer_indices": buyer_indices,
        "buyer_positions": {
            message_idx: position for position, message_idx in enumerate(buyer_indices)
        },
        "seller_indices": seller_indices,
        "candidate_values": candidate_values,
        "valid_values": valid_values,
        "text_counts": text_counts,
        "value_counts": value_counts,
        "seller_numbers": seller_numbers,
        "dialogue_features": {
            "n_messages": len(messages),
            "n_buyer_messages": len(buyer_indices),
            "n_seller_messages": len(seller_indices),
            "dialogue_length": sum(len(msg["text"]) for msg in messages),
            "buyer_length": len(buyer_text),
            "seller_length": len(seller_text),
            "buyer_message_ratio": (len(buyer_indices) / max(len(messages), 1)),
            "buyer_text_ratio": (
                len(buyer_text) / max(len(buyer_text) + len(seller_text), 1)
            ),
            "n_candidates": len(candidates),
            "n_unique_candidates": len(text_counts),
            "n_unique_values": len(valid_values),
            "n_buyer_numbers": len(re.findall(r"\d+", buyer_clean)),
            "n_seller_numbers": len(re.findall(r"\d+", seller_clean)),
            "has_mask": int(bool(MASK_PATTERN.search(buyer_text + " " + seller_text))),
        },
    }


def get_position_features(
    row,
    candidate,
    candidate_idx,
    context,
):
    messages = row["messages"]

    text = messages[candidate.message_idx]["text"]

    buyer_position = context["buyer_positions"][candidate.message_idx]

    n_buyer_messages = len(context["buyer_indices"])

    n_candidates = len(row["candidates"])

    return {
        "message_idx": candidate.message_idx,
        "buyer_message_idx": buyer_position,
        "buyer_relative_position": ((buyer_position + 1) / max(n_buyer_messages, 1)),
        "position_in_message": (candidate.start / max(len(text), 1)),
        "end_position_in_message": (candidate.end / max(len(text), 1)),
        "messages_after": (len(messages) - candidate.message_idx - 1),
        "buyer_messages_after": (n_buyer_messages - buyer_position - 1),
        "is_first_buyer_message": int(buyer_position == 0),
        "is_last_buyer_message": int(buyer_position == n_buyer_messages - 1),
        "candidate_relative_position": (candidate_idx / max(n_candidates - 1, 1)),
        "is_first_candidate": int(candidate_idx == 0),
        "is_last_candidate": int(candidate_idx == n_candidates - 1),
    }


def get_relative_value_features(
    candidate_idx,
    context,
):
    value = context["candidate_values"][candidate_idx]
    values = context["valid_values"]

    features = {
        "has_normalized_value": int(value is not None),
        "is_max_value": 0,
        "is_min_value": 0,
        "value_rank": 0.0,
        "value_to_max_ratio": 0.0,
        "value_to_median_ratio": 0.0,
        "log_distance_to_max": 0.0,
        "log_distance_to_min": 0.0,
        "n_smaller_values": 0,
        "n_larger_values": 0,
    }

    if value is None or not values:
        return features

    min_value = values[0]
    max_value = values[-1]
    median_value = np.median(values)

    rank = values.index(value)

    features.update(
        {
            "is_max_value": int(value == max_value),
            "is_min_value": int(value == min_value),
            "value_rank": (rank / max(len(values) - 1, 1)),
            "value_to_max_ratio": (value / max(max_value, 1)),
            "value_to_median_ratio": (value / max(median_value, 1)),
            "log_distance_to_max": (np.log1p(max_value) - np.log1p(value)),
            "log_distance_to_min": (np.log1p(value) - np.log1p(min_value)),
            "n_smaller_values": rank,
            "n_larger_values": (len(values) - rank - 1),
        }
    )

    return features


def get_repetition_features(
    candidate,
    candidate_idx,
    context,
):
    value = context["candidate_values"][candidate_idx]

    text_frequency = context["text_counts"][candidate.text]

    value_frequency = context["value_counts"][value] if value is not None else 0

    return {
        "candidate_frequency": text_frequency,
        "value_frequency": value_frequency,
        "is_repeated_candidate": int(text_frequency > 1),
        "is_repeated_value": int(value_frequency > 1),
    }


def get_seller_features(
    row,
    candidate,
    candidate_idx,
    context,
):
    messages = row["messages"]

    value = context["candidate_values"][candidate_idx]

    seller_numbers = context["seller_numbers"]

    previous_seller_indices = [
        idx for idx in context["seller_indices"] if idx < candidate.message_idx
    ]

    has_previous_seller = bool(previous_seller_indices)

    previous_seller_text = (
        messages[previous_seller_indices[-1]]["text"] if has_previous_seller else ""
    )

    previous_seller_text = MASK_PATTERN.sub(
        " ",
        previous_seller_text,
    )

    seller_text = " ".join(messages[idx]["text"] for idx in context["seller_indices"])

    seller_text = MASK_PATTERN.sub(" ", seller_text)

    exact_pattern = r"(?<!\d)" + re.escape(candidate.text) + r"(?!\d)"

    return {
        "seller_has_same_text": int(bool(re.search(exact_pattern, seller_text))),
        "seller_has_same_value": int(value is not None and value in seller_numbers),
        "has_previous_seller": int(has_previous_seller),
        "previous_seller_has_number": int(
            bool(re.search(r"\d+", previous_seller_text))
        ),
        "previous_seller_has_same_text": int(
            bool(re.search(exact_pattern, previous_seller_text))
        ),
        "previous_seller_length": len(previous_seller_text),
        "distance_to_previous_seller": (
            candidate.message_idx - previous_seller_indices[-1]
            if has_previous_seller
            else 0
        ),
    }


def get_message_features(row, candidate):
    text = row["messages"][candidate.message_idx]["text"]

    clean_text = MASK_PATTERN.sub(" ", text)

    return {
        "message_length": len(text),
        "message_n_words": len(text.split()),
        "message_n_numbers": len(re.findall(r"\d+", clean_text)),
        "message_has_question": int("?" in text),
        "message_has_exclamation": int("!" in text),
        "message_has_mask": int(bool(MASK_PATTERN.search(text))),
        "candidate_message_ratio": (len(candidate.text) / max(len(text), 1)),
    }


def get_vertical_features(row):
    return {
        f"vertical_{vertical}": int(row["vertical"] == vertical)
        for vertical in VERTICALS
    }


def get_extended_candidate_features(
    row,
    candidate,
    candidate_idx,
    context,
):
    base_features = get_candidate_features(
        row,
        candidate,
    )

    return {
        **{name: base_features[name] for name in BASE_FEATURES},
        **get_format_features(candidate),
        **get_source_features(candidate),
        **get_context_features(row, candidate),
        **context["dialogue_features"],
        **get_position_features(
            row,
            candidate,
            candidate_idx,
            context,
        ),
        **get_relative_value_features(
            candidate_idx,
            context,
        ),
        **get_repetition_features(
            candidate,
            candidate_idx,
            context,
        ),
        **get_seller_features(
            row,
            candidate,
            candidate_idx,
            context,
        ),
        **get_message_features(row, candidate),
        **get_vertical_features(row),
    }
