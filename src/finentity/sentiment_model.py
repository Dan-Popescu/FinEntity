# pyright: basic
# transformers and torch have incomplete type information: strict type checking is
# off for this file only.
"""bert-base-cased with two new tokens, its first layers frozen and a classification
head, to give the sentiment of the entity marked in a paragraph."""

import json
from dataclasses import dataclass
from pathlib import Path

import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    BertForSequenceClassification,
    DataCollatorWithPadding,
    PreTrainedTokenizerBase,
    Trainer,
    TrainingArguments,
    set_seed,
)
from transformers.utils import logging as transformers_logging

from finentity.config import DATA_DIR, SENTIMENTS
from finentity.ner_model import MODEL_NAME, MODEL_REVISION
from finentity.sentiment import ENTITY_END, ENTITY_START

# Sentiments predicted during cross-validation (training takes about 1 h 45 on a
# CPU): saved once, then read again.
CV_PREDICTIONS_PATH = DATA_DIR / "processed" / "sentiment_bert_cv_predictions.json"

SENTIMENT_IDS = {sentiment: label for label, sentiment in enumerate(SENTIMENTS)}


@dataclass
class SentimentSettings:
    # BERT has 12 layers: the first ones are frozen, the last ones are trained.
    frozen_layers: int = 8
    epochs: int = 4
    learning_rate: float = 5e-5
    batch_size: int = 16
    seed: int = 42


class MarkedTextDataset(torch.utils.data.Dataset):
    def __init__(self, texts: list[str], sentiments: list[str], tokenizer) -> None:
        self.items = []
        for text, sentiment in zip(texts, sentiments, strict=True):
            item = dict(tokenizer(text, truncation=True))
            item["labels"] = SENTIMENT_IDS[sentiment]
            self.items.append(item)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> dict:
        return self.items[index]


def quiet_transformers() -> None:
    """Only errors: the loading report and progress bars would flood the notebook."""
    transformers_logging.set_verbosity_error()
    transformers_logging.disable_progress_bar()


def load_tokenizer() -> PreTrainedTokenizerBase:
    """The bert-base-cased tokenizer, with the two entity tokens added."""
    quiet_transformers()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, revision=MODEL_REVISION)
    # Special tokens are never cut into pieces.
    tokenizer.add_tokens([ENTITY_START, ENTITY_END], special_tokens=True)
    return tokenizer


def build_model(
    tokenizer: PreTrainedTokenizerBase, frozen_layers: int
) -> BertForSequenceClassification:
    """bert-base-cased with a classification head and its first layers frozen.

    The word embeddings stay frozen, except the rows of the two new tokens,
    which start without meaning and must be learned.
    """
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        revision=MODEL_REVISION,
        num_labels=len(SENTIMENTS),
        id2label=dict(enumerate(SENTIMENTS)),
        label2id=SENTIMENT_IDS,
    )
    model.resize_token_embeddings(len(tokenizer))

    for parameter in model.bert.embeddings.parameters():
        parameter.requires_grad = False
    for layer in model.bert.encoder.layer[:frozen_layers]:
        for parameter in layer.parameters():
            parameter.requires_grad = False

    word_embeddings = model.bert.embeddings.word_embeddings.weight
    word_embeddings.requires_grad = True
    new_token_ids = tokenizer.convert_tokens_to_ids([ENTITY_START, ENTITY_END])
    gradient_mask = torch.zeros_like(word_embeddings)
    gradient_mask[new_token_ids] = 1.0
    word_embeddings.register_hook(lambda gradient: gradient * gradient_mask)
    return model


def count_parameters(model: BertForSequenceClassification) -> tuple[int, int]:
    """(trained parameters, all parameters). The frozen embedding rows count as
    not trained."""
    total = sum(parameter.numel() for parameter in model.parameters())
    trained = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    word_embeddings = model.bert.embeddings.word_embeddings.weight
    hidden_size = word_embeddings.shape[1]
    trained -= word_embeddings.numel() - 2 * hidden_size
    return trained, total


def train(
    texts: list[str],
    sentiments: list[str],
    settings: SentimentSettings,
    output_dir: Path,
) -> tuple[BertForSequenceClassification, PreTrainedTokenizerBase]:
    """Train the classifier on marked texts; return the model and tokenizer."""
    set_seed(settings.seed)
    tokenizer = load_tokenizer()
    model = build_model(tokenizer, settings.frozen_layers)
    arguments = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=settings.epochs,
        learning_rate=settings.learning_rate,
        per_device_train_batch_size=settings.batch_size,
        # No weight decay: it would also shrink the frozen embedding rows.
        weight_decay=0.0,
        warmup_steps=0.1,
        seed=settings.seed,
        save_strategy="no",
        logging_strategy="epoch",
        report_to="none",
        disable_tqdm=True,
    )
    trainer = Trainer(
        model=model,
        args=arguments,
        train_dataset=MarkedTextDataset(texts, sentiments, tokenizer),
        data_collator=DataCollatorWithPadding(tokenizer),
    )
    trainer.train()
    return model, tokenizer


@torch.no_grad()
def predict_sentiments(
    texts: list[str],
    model: BertForSequenceClassification,
    tokenizer: PreTrainedTokenizerBase,
    batch_size: int = 32,
) -> list[str]:
    model.eval()
    sentiments: list[str] = []
    for first in range(0, len(texts), batch_size):
        batch = tokenizer(
            texts[first : first + batch_size],
            truncation=True,
            padding=True,
            return_tensors="pt",
        ).to(model.device)
        for label in model(**batch).logits.argmax(dim=-1).tolist():
            sentiments.append(SENTIMENTS[label])
    return sentiments


def save_predictions(path: Path, predictions: dict[str, dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(predictions), encoding="utf-8")


def load_predictions(path: Path) -> dict[str, dict[str, str]]:
    return json.loads(path.read_text(encoding="utf-8"))
