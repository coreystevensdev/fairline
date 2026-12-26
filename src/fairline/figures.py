"""Names the percentages and American prices a text cites that no source carries."""

from __future__ import annotations

import re

_UNIT = r"\s?(?:%|percent(?:age(?:[\s-]points?)?)?\b|pct\b|pp\b)"
_PERCENT = re.compile(rf"(?<![\w.])([-+]?\d+(?:\.\d+)?){_UNIT}")
_PRICE = re.compile(r"(?<![\w.])([-+]\d{3,})(?!\d|\.\d|%)")
# sources only, read as value * 100 unless a unit makes it a percentage; the \d stops 0.75% matching as 0.7
_PROBABILITY = re.compile(rf"(?<![\w.])[-+]?0?\.\d+(?!\d|{_UNIT})")
_SIGNS = str.maketrans(
    dict.fromkeys("\u2010\u2011\u2012\u2013\u2212\ufe63\uff0d", "-") | dict.fromkeys("\ufe62\uff0b", "+")
)


def _decimals(number: str) -> int:
    return len(number.partition(".")[2])


def untraced_figures(cited: str, sources: list[str]) -> list[str]:
    cited = cited.translate(_SIGNS)
    # each line stands alone, so a percentage can't trace across a line break inside one source
    text = " | ".join(line for source in sources for line in source.splitlines()).translate(_SIGNS)
    source_percents = [abs(float(m.group(1))) for m in _PERCENT.finditer(text)]
    source_percents += [abs(float(m.group(0))) * 100 for m in _PROBABILITY.finditer(text)]
    source_prices = {m.group(1) for m in _PRICE.finditer(text)}

    # keyed by start so a price-shaped number inside a percentage reports once, as the percentage
    found: dict[int, tuple[str, bool]] = {}
    for m in _PRICE.finditer(cited):
        found[m.start()] = (m.group(1), m.group(1) in source_prices)
    for m in _PERCENT.finditer(cited):
        number = m.group(1)
        tolerance = 0.5 * 10 ** -_decimals(number) + 1e-9
        traced = any(abs(s - abs(float(number))) <= tolerance for s in source_percents)
        found[m.start()] = (m.group(0), traced)

    return list(dict.fromkeys(figure for _, (figure, traced) in sorted(found.items()) if not traced))
