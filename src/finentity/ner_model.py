# pyright: basic
# transformers and torch have incomplete type information: strict type checking is
# off for this file only.
"""Fine-tuning of bert-base-cased to tag each word with B-ENT, I-ENT or O."""

import json
from dataclasses import dataclass
from pathlib import Path

import torch
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    BertForTokenClassification,
    DataCollatorForTokenClassification,
    PreTrainedTokenizerBase,
    Trainer,
    TrainingArguments,
    set_seed,
)
from transformers.utils import logging as transformers_logging

from finentity.config import DATA_DIR
from finentity.ner import TAGS, NerParagraph

# bert-base-cased on Hugging Face, at a fixed version.
MODEL_NAME = "google-bert/bert-base-cased"
MODEL_REVISION = "cd5ef92a9fb2f889e972770a36d4ed042daf221e"

# Tags predicted for each paragraph during cross-validation (training takes about
# 45 min on a CPU): saved once, then read again.
CV_PREDICTIONS_PATH = DATA_DIR / "processed" / "ner_bert_cv_tags.json"

TAG_IDS = {tag: tag_id for tag_id, tag in enumerate(TAGS)}
# Only the first piece of each word is trained and read; the other pieces are
# ignored by the loss.
IGNORED = -100


@dataclass
class TrainingSettings:
    epochs: int = 4
    learning_rate: float = 3e-5
    batch_size: int = 16
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    seed: int = 42


class WordTaggingDataset(torch.utils.data.Dataset):
    def __init__(self, paragraphs: list[NerParagraph], tokenizer) -> None:
        self.items = [encode(paragraph, tokenizer) for paragraph in paragraphs]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> dict:
        return self.items[index]


def encode(paragraph: NerParagraph, tokenizer) -> dict:
    """Cut the words into model pieces; the first piece of a word gets its tag."""
    encoding = tokenizer(paragraph["words"], is_split_into_words=True, truncation=True)
    labels: list[int] = []
    previous_word = None
    for word in encoding.word_ids():
        if word is None or word == previous_word:
            labels.append(IGNORED)
        else:
            labels.append(TAG_IDS[paragraph["tags"][word]])
        previous_word = word
    item = dict(encoding)
    item["labels"] = labels
    return item


def load_tokenizer() -> PreTrainedTokenizerBase:
    return AutoTokenizer.from_pretrained(MODEL_NAME, revision=MODEL_REVISION)


def train(
    paragraphs: list[NerParagraph], settings: TrainingSettings, output_dir: Path
) -> tuple[BertForTokenClassification, PreTrainedTokenizerBase]:
    """Fine-tune bert-base-cased on the paragraphs; return the model and tokenizer."""
    set_seed(settings.seed)
    # Only errors: the loading report and progress bars would flood the notebook.
    transformers_logging.set_verbosity_error()
    transformers_logging.disable_progress_bar()
    tokenizer = load_tokenizer()
    model = AutoModelForTokenClassification.from_pretrained(
        MODEL_NAME,
        revision=MODEL_REVISION,
        num_labels=len(TAGS),
        id2label=dict(enumerate(TAGS)),
        label2id=TAG_IDS,
    )
    arguments = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=settings.epochs,
        learning_rate=settings.learning_rate,
        per_device_train_batch_size=settings.batch_size,
        weight_decay=settings.weight_decay,
        # A number below 1 is a share of all the training steps.
        warmup_steps=settings.warmup_ratio,
        seed=settings.seed,
        save_strategy="no",
        logging_strategy="epoch",
        report_to="none",
        disable_tqdm=True,
    )
    trainer = Trainer(
        model=model,
        args=arguments,
        train_dataset=WordTaggingDataset(paragraphs, tokenizer),
        data_collator=DataCollatorForTokenClassification(tokenizer),
    )
    trainer.train()
    return model, tokenizer


@torch.no_grad()
def predict_tags(
    paragraphs: list[NerParagraph],
    model: BertForTokenClassification,
    tokenizer: PreTrainedTokenizerBase,
) -> list[list[str]]:
    """The tag of each word: the tag the model gives to its first piece."""
    model.eval()
    all_tags: list[list[str]] = []
    for paragraph in paragraphs:
        encoding = tokenizer(
            paragraph["words"],
            is_split_into_words=True,
            truncation=True,
            return_tensors="pt",
        ).to(model.device)
        tag_ids = model(**encoding).logits[0].argmax(dim=-1).tolist()
        tags = ["O"] * len(paragraph["words"])
        previous_word = None
        for piece, word in enumerate(encoding.word_ids()):
            if word is not None and word != previous_word:
                tags[word] = TAGS[tag_ids[piece]]
            previous_word = word
        all_tags.append(tags)
    return all_tags


def save_predicted_tags(path: Path, tags_by_paragraph_id: dict[int, list[str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(tags_by_paragraph_id), encoding="utf-8")


def load_predicted_tags(path: Path) -> dict[int, list[str]]:
    saved: dict[str, list[str]] = json.loads(path.read_text(encoding="utf-8"))
    return {int(paragraph_id): tags for paragraph_id, tags in saved.items()}
