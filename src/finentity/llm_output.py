import json
from typing import Literal, TypedDict, cast

from finentity.config import SENTIMENTS
from finentity.data import Entity

PositionMode = Literal["direct", "python"]


class ParsedPrediction(TypedDict):
    entities: list[Entity]
    raw_names: list[str]
    invalid_entities: int
    text_mismatches: int
    valid_json: bool


def find_occurrences(text: str, name: str) -> list[tuple[int, int]]:
    if not name or "<" in name or ">" in name:
        return []

    positions: list[tuple[int, int]] = []
    start = text.find(name)
    while start != -1:
        end = start + len(name)
        before = text[start - 1] if start > 0 else ""
        after = text[end] if end < len(text) else ""
        inside_code = text.rfind("<", 0, start + 1) > text.rfind(">", 0, start + 1)
        if not inside_code and not before.isalnum() and not after.isalnum():
            positions.append((start, end))
        start = text.find(name, end)

    return positions


def parse_llm_prediction(
    raw_output: str,
    paragraph_text: str,
    position_mode: PositionMode = "direct",
) -> ParsedPrediction:
    prediction: ParsedPrediction = {
        "entities": [],
        "raw_names": [],
        "invalid_entities": 0,
        "text_mismatches": 0,
        "valid_json": False,
    }
    try:
        decoded: object = json.loads(raw_output)
    except json.JSONDecodeError:
        return prediction
    if not isinstance(decoded, list):
        return prediction

    prediction["valid_json"] = True
    for item in cast(list[object], decoded):
        if not isinstance(item, dict):
            prediction["invalid_entities"] += 1
            continue

        fields = cast(dict[str, object], item)
        text = fields.get("text")
        sentiment = fields.get("sentiment")
        if isinstance(text, str):
            prediction["raw_names"].append(text)
        if (
            not isinstance(text, str)
            or not isinstance(sentiment, str)
            or sentiment not in SENTIMENTS
        ):
            prediction["invalid_entities"] += 1
            continue

        if position_mode == "python":
            occurrence = fields.get("occurrence")
            positions = find_occurrences(paragraph_text, text)
            if type(occurrence) is not int or not 1 <= occurrence <= len(positions):
                prediction["invalid_entities"] += 1
                continue
            start, end = positions[occurrence - 1]
        else:
            start = fields.get("start")
            end = fields.get("end")

        if (
            type(start) is not int
            or type(end) is not int
            or not (0 <= start < end <= len(paragraph_text))
        ):
            prediction["invalid_entities"] += 1
            continue

        if paragraph_text[start:end] != text:
            prediction["text_mismatches"] += 1
        prediction["entities"].append(
            {"start": start, "end": end, "text": text, "sentiment": sentiment}
        )

    return prediction
