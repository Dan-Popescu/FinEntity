"""The sentiment dataset: one example per entity, with the entity marked in the text.

"Siemens is rallying" with the entity Siemens becomes
"[ENT] Siemens [/ENT] is rallying", labelled with the sentiment of Siemens.
"""

import json
from typing import TypedDict

from finentity.config import DATA_DIR
from finentity.data import Paragraph

SENTIMENT_DATASET_PATH = DATA_DIR / "processed" / "sentiment.jsonl"

# Two new tokens, added to the model vocabulary, around the entity to classify.
ENTITY_START = "[ENT]"
ENTITY_END = "[/ENT]"


class SentimentExample(TypedDict):
    paragraph_id: int
    start: int
    end: int
    entity: str
    marked_text: str
    sentiment: str


def mark_entity(text: str, start: int, end: int) -> str:
    """Put the two entity tokens around text[start:end]."""
    return f"{text[:start]}{ENTITY_START} {text[start:end]} {ENTITY_END}{text[end:]}"


def to_sentiment_examples(paragraph: Paragraph) -> list[SentimentExample]:
    """One example for each entity of the paragraph."""
    examples: list[SentimentExample] = []
    for entity in paragraph["entities"]:
        examples.append(
            {
                "paragraph_id": paragraph["id"],
                "start": entity["start"],
                "end": entity["end"],
                "entity": entity["text"],
                "marked_text": mark_entity(
                    paragraph["text"], entity["start"], entity["end"]
                ),
                "sentiment": entity["sentiment"],
            }
        )
    return examples


def save_sentiment_dataset(examples: list[SentimentExample]) -> None:
    SENTIMENT_DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(SENTIMENT_DATASET_PATH, "w", encoding="utf-8") as file:
        for example in examples:
            file.write(json.dumps(example, ensure_ascii=False) + "\n")


def load_sentiment_dataset() -> list[SentimentExample]:
    examples: list[SentimentExample] = []
    with open(SENTIMENT_DATASET_PATH, encoding="utf-8") as file:
        for line in file:
            examples.append(json.loads(line))
    return examples
