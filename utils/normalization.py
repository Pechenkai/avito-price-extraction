import re

import pandas as pd

NUMBER_PATTERN = re.compile(r"\d+(?:[.,\u00A0\u202F ]\d+)*")

MULTIPLIER_PATTERNS = [
    (
        re.compile(
            r"млрд|миллиард",
            re.IGNORECASE,
        ),
        1_000_000_000,
    ),
    (
        re.compile(
            r"млн|миллион|мильон|миль|мил|"
            r"лям|лимон|мл|м|л",
            re.IGNORECASE,
        ),
        1_000_000,
    ),
    (
        re.compile(
            r"тыс|тысяч|тыщ|тр|[кkтt]",
            re.IGNORECASE,
        ),
        1_000,
    ),
]


def parse_number(text: str) -> float | None:
    text = re.sub(
        r"[ \u00A0\u202F]",
        "",
        text,
    )

    if text.isdigit():
        return float(text)

    if re.fullmatch(
        r"\d{1,3}(?:[.,]\d{3})+",
        text,
    ):
        return float(text.replace(".", "").replace(",", ""))

    if re.fullmatch(r"\d+[.,]\d+", text):
        return float(text.replace(",", "."))

    return None


def get_multiplier(suffix: str) -> int:
    suffix = suffix.strip()

    for pattern, multiplier in MULTIPLIER_PATTERNS:
        if pattern.match(suffix):
            return multiplier

    return 1


def normalize_price(text: str) -> float | None:
    matches = list(NUMBER_PATTERN.finditer(text))

    if not matches:
        return None

    total = 0.0

    for idx, match in enumerate(matches):
        value = parse_number(match.group())

        if value is None:
            return None

        next_start = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)

        suffix = text[match.end() : next_start]

        multiplier = get_multiplier(suffix)

        total += value * multiplier

    return total


if __name__ == "__main__":
    examples = [
        "500",
        "500 рублей",
        "15 000",
        "15.000",
        "15к",
        "300т.р",
        "1.5 млн",
        "1,5 млн",
        "2 миллиона",
        "1 млн 500 тыс",
        "1.500.000",
        "миллион",
        "пол цены",
    ]

    print(
        pd.DataFrame(
            {
                "candidate": examples,
                "normalized_value": [normalize_price(text) for text in examples],
            }
        )
    )
