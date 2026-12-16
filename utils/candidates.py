import re
import unicodedata
from dataclasses import dataclass, field


@dataclass
class PriceCandidate:
    text: str
    message_idx: int
    start: int
    end: int
    sources: set[str] = field(default_factory=set)


MASK_PATTERN = re.compile(r"<[A-Z_]+-#\d+>")
DialogueKey = tuple[tuple[bool, str], ...]

SPACE = r"[ \u00A0\u202F]*"

NUMBER = r"\d+(?:[.,\u00A0\u202F ]\d+)*"

MULTIPLIER = (
    r"(?:"
    r"тысяч(?:ами|ах|ам|ей|и|а|у)?"
    r"|тыс\.?"
    r"|млн\.?"
    r"|миллион(?:ов|а)?"
    r"|млрд\.?"
    r"|миллиард(?:ов|а)?"
    r"|лям(?:ов|а)?"
    r"|тр\.?"
    r"|[кkтt]\.?"
    r")"
)

EXTRA_MULTIPLIER = (
    r"(?:"
    r"лимон(?:ов|а)?"
    r"|мильон(?:ов|а)?"
    r"|миль"
    r"|мил"
    r"|мл"
    r"|лям(?:ов|а)?"
    r"|лямон"
    r"|тыщ(?:а|и|у)?"
    r"|м"
    r"|л"
    r")"
)

ALL_MULTIPLIERS = rf"(?:{MULTIPLIER}|{EXTRA_MULTIPLIER})"

CURRENCY = (
    r"(?:"
    r"руб(?:лей|ля|ль)?\.?"
    r"|р\.?"
    r"|₽"
    r"|доллар(?:ов|а)?"
    r"|usd"
    r"|\$"
    r"|евро"
    r"|eur"
    r"|€"
    r")"
)


VERBAL_UNITS = (
    r"(?:"
    r"один|одна|одну|одно"
    r"|два|две"
    r"|три|четыре|пять|шесть"
    r"|семь|восемь|девять"
    r"|десять|одиннадцать|двенадцать"
    r"|тринадцать|четырнадцать|пятнадцать"
    r"|шестнадцать|семнадцать|восемнадцать|девятнадцать"
    r"|двадцать|тридцать|сорок|пятьдесят"
    r"|шестьдесят|семьдесят|восемьдесят|девяносто"
    r"|сто|двести|триста|четыреста"
    r"|пятьсот|шестьсот|семьсот|восемьсот|девятьсот"
    r"|полтора|полторы"
    r"|пару"
    r")"
)

VERBAL_MULTIPLIERS = (
    r"(?:"
    r"тысяч(?:а|и|у)?"
    r"|тыщ(?:а|и|у)?"
    r"|миллион(?:а|ов)?"
    r"|мильон(?:а|ов)?"
    r"|миллиард(?:а|ов)?"
    r"|лям(?:а|ов)?"
    r"|лимон(?:а|ов)?"
    r"|полмиллиона"
    r"|полтысячи"
    r"|млн\.?"
    r"|тыс\.?"
    r")"
)

VERBAL_SLANG = (
    r"(?:"
    r"сотку|сотка|сотки"
    r"|полтинник"
    r"|десятку|десятка"
    r"|двестиписят"
    r"|лямон"
    r")"
)

VERBAL_TOKEN = (
    rf"(?:"
    rf"{VERBAL_UNITS}"
    rf"|{VERBAL_MULTIPLIERS}"
    rf"|{VERBAL_SLANG}"
    rf")"
)

VERBAL_PRICE = (
    rf"(?<!\w){VERBAL_TOKEN}"
    rf"(?:[ \u00A0\u202F]+{VERBAL_TOKEN})*"
)


PRICE_COMPONENT = rf"{NUMBER}{SPACE}{ALL_MULTIPLIERS}"

PRICE_SUFFIX = (
    r"(?:"
    r"за человека"
    r"|за квадрат"
    r"|за штуку"
    r"|за метр"
    r"|нал(?:ичными)?"
    r"|\+[ \u00A0\u202F]*(?:ку|счетчики|счётчики)"
    r")"
)


PATTERNS = {
    "integer": re.compile(r"\d+"),
    "decimal": re.compile(r"\d+(?:[.,]\d+)?"),
    "separator": re.compile(NUMBER),
    "multiplier": re.compile(
        rf"{NUMBER}{SPACE}{MULTIPLIER}(?!\w)",
        re.IGNORECASE,
    ),
    "currency": re.compile(
        rf"{NUMBER}{SPACE}{CURRENCY}(?!\w)",
        re.IGNORECASE,
    ),
    "multiplier_currency": re.compile(
        rf"{NUMBER}{SPACE}{MULTIPLIER}"
        rf"{SPACE}{CURRENCY}(?!\w)",
        re.IGNORECASE,
    ),
    "extra_multiplier": re.compile(
        rf"{NUMBER}{SPACE}{EXTRA_MULTIPLIER}(?!\w)",
        re.IGNORECASE,
    ),
    "compound": re.compile(
        rf"{PRICE_COMPONENT}"
        rf"(?:{SPACE}{PRICE_COMPONENT})+"
        rf"(?!\w)",
        re.IGNORECASE,
    ),
    "compound_currency": re.compile(
        rf"{PRICE_COMPONENT}"
        rf"(?:{SPACE}{PRICE_COMPONENT})+"
        rf"{SPACE}{CURRENCY}(?!\w)",
        re.IGNORECASE,
    ),
    "verbal": re.compile(
        rf"{VERBAL_PRICE}(?!\w)",
        re.IGNORECASE,
    ),
    "verbal_currency": re.compile(
        rf"{VERBAL_PRICE}"
        rf"{SPACE}{CURRENCY}(?!\w)",
        re.IGNORECASE,
    ),
    "relative": re.compile(
        rf"(?<!\w)пол{SPACE}цены(?!\w)",
        re.IGNORECASE,
    ),
    "suffix": re.compile(
        rf"{NUMBER}"
        rf"(?:{SPACE}{ALL_MULTIPLIERS})?"
        rf"(?:{SPACE}{CURRENCY})?"
        rf"{SPACE}{PRICE_SUFFIX}"
        rf"(?!\w)",
        re.IGNORECASE,
    ),
}


def normalize_dialogue(turns: DialogueKey) -> DialogueKey:
    """Build a duplicate-detection key that retains roles and turn boundaries."""
    normalized = []
    for side, text in turns:
        text = MASK_PATTERN.sub(lambda match: match[0].rsplit("-#", 1)[0] + ">", text)
        normalized.append(
            (side, " ".join(unicodedata.normalize("NFKC", text).casefold().split()))
        )
    return tuple(normalized)


def mask_text(text: str) -> str:
    return MASK_PATTERN.sub(
        lambda match: " " * len(match.group()),
        text,
    )


def extract_message_candidates(
    text: str,
    message_idx: int,
) -> list[PriceCandidate]:

    masked_text = mask_text(text)

    mask_spans = [match.span() for match in MASK_PATTERN.finditer(text)]

    candidates = {}

    def add_candidate(start, end, source):
        if start >= end:
            return

        overlaps_mask = any(
            start < mask_end and end > mask_start for mask_start, mask_end in mask_spans
        )

        if overlaps_mask:
            return

        key = (start, end)

        if key not in candidates:
            candidates[key] = PriceCandidate(
                text=text[start:end],
                message_idx=message_idx,
                start=start,
                end=end,
                sources={source},
            )
        else:
            candidates[key].sources.add(source)

    for source, pattern in PATTERNS.items():
        for match in pattern.finditer(masked_text):
            start, end = match.span()

            add_candidate(start, end, source)

            stripped = match.group().rstrip(".,!?;:")

            if stripped and stripped != match.group():
                add_candidate(
                    start,
                    start + len(stripped),
                    f"{source}_stripped",
                )

    return sorted(
        candidates.values(),
        key=lambda candidate: (
            candidate.start,
            candidate.end,
        ),
    )


def extract_candidates(
    messages: list[dict],
) -> list[PriceCandidate]:

    candidates = []

    for message_idx, message in enumerate(messages):
        if message["side"]:
            continue

        candidates.extend(
            extract_message_candidates(
                text=message["text"],
                message_idx=message_idx,
            )
        )

    return candidates


def get_candidate_texts(
    candidates: list[PriceCandidate],
) -> list[str]:

    return list(dict.fromkeys(candidate.text for candidate in candidates))


if __name__ == "__main__":
    text = "Привет <PERSON_NAME-#12> за 5000 заберу"

    masked = mask_text(text)

    assert len(text) == len(masked)

    messages = [
        {
            "side": False,
            "text": "Здравствуйте, за 5000 рублей отдадите?",
        },
        {
            "side": True,
            "text": "Нет, минимум 7000",
        },
        {
            "side": False,
            "text": "Тогда могу предложить 6000",
        },
    ]

    candidates = extract_candidates(messages)

    for candidate in candidates:
        print(candidate)

    for candidate in candidates:
        original_text = messages[candidate.message_idx]["text"]

        assert original_text[candidate.start : candidate.end] == candidate.text

        assert not messages[candidate.message_idx]["side"]
