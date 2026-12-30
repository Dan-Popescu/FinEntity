"""The NER dataset: each paragraph cut into words, each word with a BIO tag.

The sentiment is left out: this dataset only says where the entities are.
"""

import json
import re
from typing import TypedDict

from finentity.config import DATA_DIR
from finentity.data import Entity, Paragraph

NER_DATASET_PATH = DATA_DIR / "processed" / "ner.jsonl"

# B: first word of an entity, I: next words of the same entity, O: outside.
TAGS = ("O", "B-ENT", "I-ENT")

# A word is a run of letters and digits, or one punctuation sign.
WORD = re.compile(r"\w+|[^\w\s]")


class NerParagraph(TypedDict):
    id: int
    words: list[str]
    # Position of each word in the text, in characters.
    starts: list[int]
    ends: list[int]
    tags: list[str]


class Span(TypedDict):
    start: int
    end: int


def to_ner_paragraph(paragraph: Paragraph) -> NerParagraph:
    """Cut the text into words and tag each word with B-ENT, I-ENT or O.

    Raises an error if an entity starts or ends inside a word.
    """
    text = paragraph["text"]
    words: list[str] = []
    starts: list[int] = []
    ends: list[int] = []
    for match in WORD.finditer(text):
        words.append(match.group())
        starts.append(match.start())
        ends.append(match.end())

    tags = ["O"] * len(words)
    for entity in paragraph["entities"]:
        if entity["start"] not in starts or entity["end"] not in ends:
            raise ValueError(
                f"{entity['text']} does not match whole words "
                f"in paragraph {paragraph['id']}"
            )
        first = starts.index(entity["start"])
        last = ends.index(entity["end"])
        tags[first] = "B-ENT"
        for position in range(first + 1, last + 1):
            tags[position] = "I-ENT"

    return {
        "id": paragraph["id"],
        "words": words,
        "starts": starts,
        "ends": ends,
        "tags": tags,
    }


def tags_to_spans(paragraph: NerParagraph, tags: list[str]) -> list[Span]:
    """Turn BIO tags back into entity positions in the text.

    An I-ENT that follows an O starts a new entity, as a B-ENT would.
    """
    spans: list[Span] = []
    current: Span | None = None
    for position, tag in enumerate(tags):
        if tag == "B-ENT" or (tag == "I-ENT" and current is None):
            if current is not None:
                spans.append(current)
            current = {
                "start": paragraph["starts"][position],
                "end": paragraph["ends"][position],
            }
        elif tag == "I-ENT" and current is not None:
            current["end"] = paragraph["ends"][position]
        else:
            if current is not None:
                spans.append(current)
            current = None
    if current is not None:
        spans.append(current)
    return spans


def entity_spans(entities: list[Entity]) -> list[Span]:
    spans: list[Span] = []
    for entity in entities:
        spans.append({"start": entity["start"], "end": entity["end"]})
    return spans


def save_ner_dataset(paragraphs: list[NerParagraph]) -> None:
    NER_DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(NER_DATASET_PATH, "w", encoding="utf-8") as file:
        for paragraph in paragraphs:
            file.write(json.dumps(paragraph, ensure_ascii=False) + "\n")


def load_ner_dataset() -> list[NerParagraph]:
    paragraphs: list[NerParagraph] = []
    with open(NER_DATASET_PATH, encoding="utf-8") as file:
        for line in file:
            paragraphs.append(json.loads(line))
    return paragraphs
