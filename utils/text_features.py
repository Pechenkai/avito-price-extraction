import re

from .candidates import MASK_PATTERN, PriceCandidate
from .features import get_candidate_context as slice_candidate_context

NUMBER_PATTERN = re.compile(r"\d+(?:[\s.,]\d+)*")

UNICODE_ESCAPE_PATTERN = re.compile(r"\\u[0-9a-fA-F]{4}")


def normalize_context(text: str) -> str:
    """Normalize the model context while leaving source spans intact."""
    text = MASK_PATTERN.sub(" MASKTOKEN ", text)

    text = UNICODE_ESCAPE_PATTERN.sub(" ", text)

    text = NUMBER_PATTERN.sub(" OTHERNUMBER ", text)

    text = text.lower()

    return " ".join(text.split())


def get_candidate_context(
    row: dict,
    candidate: PriceCandidate,
    window: int = 100,
) -> str:
    """Represent the candidate by a marker and normalized neighboring text."""
    left, right = slice_candidate_context(row["messages"], candidate, window)
    return f"{normalize_context(left)} targetprice {normalize_context(right)}".strip()
