import json
from collections import Counter
from typing import TypedDict
from urllib.request import urlretrieve

from finentity.config import DATA_DIR

# FinEntity on Hugging Face, at a fixed version of the file.
RAW_DATASET_URL = (
    "https://huggingface.co/datasets/yixuantt/FinEntity/resolve/"
    "e86e5451a1fce4731fe07c710649a229d92e5cab/FinEntity.json"
)
RAW_DATASET_PATH = DATA_DIR / "raw" / "FinEntity.json"
CLEAN_DATASET_PATH = DATA_DIR / "processed" / "clean.jsonl"

# Bad encoding in the published file: one character became two unreadable ones.
# "�" is the replacement character, displayed as �.
BROKEN_SEQUENCES = {"��": "'", "�C": "-"}


class RawAnnotation(TypedDict):
    start: int
    end: int
    value: str
    tag: str
    label: str


class RawParagraph(TypedDict):
    content: str
    annotations: list[RawAnnotation]


class Entity(TypedDict):
    start: int
    end: int
    text: str
    sentiment: str


class Paragraph(TypedDict):
    id: int
    text: str
    entities: list[Entity]


def load_raw_dataset() -> list[RawParagraph]:
    if not RAW_DATASET_PATH.exists():
        RAW_DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
        urlretrieve(RAW_DATASET_URL, RAW_DATASET_PATH)
    raw_paragraphs: list[RawParagraph] = json.loads(
        RAW_DATASET_PATH.read_text(encoding="utf-8")
    )
    return raw_paragraphs


def repair_text(text: str) -> str:
    for broken_sequence, replacement in BROKEN_SEQUENCES.items():
        text = text.replace(broken_sequence, replacement)
    return text


def entity_start(entity: Entity) -> int:
    return entity["start"]


def clean_dataset(
    raw_paragraphs: list[RawParagraph],
) -> tuple[list[Paragraph], Counter[str]]:
    """Repair the text, then drop repeated paragraphs and repeated annotations.

    When one entity has two different sentiments, it becomes Neutral.
    """
    paragraphs: list[Paragraph] = []
    corrections: Counter[str] = Counter()
    texts_seen: set[str] = set()

    for paragraph_id, raw_paragraph in enumerate(raw_paragraphs):
        text = repair_text(raw_paragraph["content"])
        if text in texts_seen:
            corrections["paragraphes en double retirés"] += 1
            continue
        texts_seen.add(text)

        entities: dict[tuple[int, int], Entity] = {}
        for annotation in raw_paragraph["annotations"]:
            start = annotation["start"]
            end = annotation["end"]
            if text[start:end] != annotation["value"]:
                raise ValueError(
                    f"Wrong position for {annotation['value']} "
                    f"in paragraph {paragraph_id}"
                )

            position = (start, end)
            if position not in entities:
                entities[position] = {
                    "start": start,
                    "end": end,
                    "text": annotation["value"],
                    "sentiment": annotation["tag"],
                }
            elif entities[position]["sentiment"] == annotation["tag"]:
                corrections["annotations en double retirées"] += 1
            else:
                entities[position]["sentiment"] = "Neutral"
                corrections["annotations contradictoires mises à Neutral"] += 1

        sorted_entities = sorted(entities.values(), key=entity_start)
        paragraphs.append(
            {"id": paragraph_id, "text": text, "entities": sorted_entities}
        )

    return paragraphs, corrections


def save_clean_dataset(paragraphs: list[Paragraph]) -> None:
    CLEAN_DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CLEAN_DATASET_PATH, "w", encoding="utf-8") as file:
        for paragraph in paragraphs:
            file.write(json.dumps(paragraph, ensure_ascii=False) + "\n")


def load_clean_dataset() -> list[Paragraph]:
    paragraphs: list[Paragraph] = []
    with open(CLEAN_DATASET_PATH, encoding="utf-8") as file:
        for line in file:
            paragraphs.append(json.loads(line))
    return paragraphs
