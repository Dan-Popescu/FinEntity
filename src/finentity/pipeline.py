# pyright: basic
# transformers and torch have incomplete type information: strict type checking is
# off for this file only.
"""The whole task in one call: find the entities of a text, then give each one
its sentiment.

    pipeline = load_pipeline()
    analyze("Siemens is rallying 6% while Intel falls.", pipeline)
"""

from dataclasses import dataclass
from pathlib import Path

import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoModelForTokenClassification,
    AutoTokenizer,
    BertForSequenceClassification,
    BertForTokenClassification,
    PreTrainedTokenizerBase,
)

from finentity import ner_model, sentiment_model
from finentity.config import DATA_DIR
from finentity.data import Entity, Paragraph
from finentity.ner import NerParagraph, tags_to_spans, to_ner_paragraph
from finentity.sentiment import SentimentExample, mark_entity

# The two final models, trained on every paragraph outside the test. Not saved in
# git: about 200 MB each.
FINAL_MODELS_DIR = DATA_DIR / "models" / "final"
NER_DIR = FINAL_MODELS_DIR / "ner"
SENTIMENT_DIR = FINAL_MODELS_DIR / "sentiment"


@dataclass
class Pipeline:
    ner_model: BertForTokenClassification
    ner_tokenizer: PreTrainedTokenizerBase
    sentiment_model: BertForSequenceClassification
    sentiment_tokenizer: PreTrainedTokenizerBase


def save(model, tokenizer, directory: Path) -> None:
    # Half precision halves the size on disk; the model is read back in full
    # precision.
    model.half().save_pretrained(directory)
    tokenizer.save_pretrained(directory)


def train_final_models(
    ner_paragraphs: list[NerParagraph], examples: list[SentimentExample]
) -> None:
    """Train both models with the settings measured in cross-validation, and save
    them in FINAL_MODELS_DIR."""
    model, tokenizer = ner_model.train(
        ner_paragraphs, ner_model.TrainingSettings(), FINAL_MODELS_DIR / "work"
    )
    save(model, tokenizer, NER_DIR)
    model, tokenizer = sentiment_model.train(
        [example["marked_text"] for example in examples],
        [example["sentiment"] for example in examples],
        sentiment_model.SentimentSettings(),
        FINAL_MODELS_DIR / "work",
    )
    save(model, tokenizer, SENTIMENT_DIR)


def load_pipeline() -> Pipeline:
    sentiment_model.quiet_transformers()
    return Pipeline(
        ner_model=AutoModelForTokenClassification.from_pretrained(
            NER_DIR, dtype=torch.float32
        ),
        ner_tokenizer=AutoTokenizer.from_pretrained(NER_DIR),
        sentiment_model=AutoModelForSequenceClassification.from_pretrained(
            SENTIMENT_DIR, dtype=torch.float32
        ),
        sentiment_tokenizer=AutoTokenizer.from_pretrained(SENTIMENT_DIR),
    )


def find_entities(text: str, pipeline: Pipeline) -> list[tuple[int, int]]:
    """Positions (start, end) of the entities the NER model finds in the text."""
    paragraph: Paragraph = {"id": 0, "text": text, "entities": []}
    words = to_ner_paragraph(paragraph)
    tags = ner_model.predict_tags([words], pipeline.ner_model, pipeline.ner_tokenizer)
    return [(span["start"], span["end"]) for span in tags_to_spans(words, tags[0])]


def analyze(text: str, pipeline: Pipeline) -> list[Entity]:
    """Each entity of the text, with its position and its sentiment."""
    places = find_entities(text, pipeline)
    marked_texts = [mark_entity(text, start, end) for start, end in places]
    sentiments: list[str] = []
    if marked_texts:
        sentiments = sentiment_model.predict_sentiments(
            marked_texts, pipeline.sentiment_model, pipeline.sentiment_tokenizer
        )
    entities: list[Entity] = []
    for (start, end), sentiment in zip(places, sentiments, strict=True):
        entities.append(
            {
                "start": start,
                "end": end,
                "text": text[start:end],
                "sentiment": sentiment,
            }
        )
    return entities
