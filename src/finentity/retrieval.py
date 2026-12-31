# pyright: basic
# scikit-learn does not provide complete type information.
from typing import Literal

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from finentity.data import Paragraph
from finentity.similarity import remove_reuters_codes


def select_similar_examples(
    paragraphs: list[Paragraph],
    example_pool: list[Paragraph],
    count: int,
    related_pairs: tuple[tuple[int, int], ...] = (),
    *,
    method: Literal["tfidf", "semantic"] = "tfidf",
    embedding_model: str | None = None,
    embedding_revision: str | None = None,
) -> dict[int, list[Paragraph]]:
    """Select the most similar distinct examples using only paragraph text."""
    pool = sorted(example_pool, key=lambda paragraph: paragraph["id"])
    pool_ids = {paragraph["id"] for paragraph in pool}
    if not 1 <= count <= len(pool) or len(pool_ids) != len(pool):
        raise ValueError("Invalid example pool or example count.")
    if pool_ids & {paragraph["id"] for paragraph in paragraphs}:
        raise ValueError("Evaluation paragraphs must not appear in the example pool.")

    related_ids: dict[int, set[int]] = {}
    for first, second in related_pairs:
        related_ids.setdefault(first, set()).add(second)
        related_ids.setdefault(second, set()).add(first)

    pool_texts = [remove_reuters_codes(p["text"]) for p in pool]
    query_texts = [remove_reuters_codes(p["text"]) for p in paragraphs]

    if method == "tfidf":
        vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        pool_vectors = vectorizer.fit_transform(pool_texts)
        query_vectors = vectorizer.transform(query_texts)
    elif method == "semantic":
        from sentence_transformers import SentenceTransformer

        if embedding_model is None:
            raise ValueError("An embedding model is required.")
        encoder = SentenceTransformer(
            embedding_model, revision=embedding_revision, device="cpu"
        )
        tokens = encoder.tokenizer(
            pool_texts + query_texts, truncation=False, add_special_tokens=True
        )["input_ids"]
        max_seq_length = encoder.max_seq_length
        if max_seq_length is None:
            raise ValueError("The embedding model has no declared token limit.")
        if any(len(ids) > max_seq_length for ids in tokens):
            raise ValueError("A paragraph exceeds the embedding model's token limit.")
        pool_vectors = encoder.encode(pool_texts)
        query_vectors = encoder.encode(query_texts)
    else:
        raise ValueError("Unknown similarity method.")

    scores = cosine_similarity(query_vectors, pool_vectors)

    examples_by_id: dict[int, list[Paragraph]] = {}
    for row, paragraph in enumerate(paragraphs):
        ranked = sorted(range(len(pool)), key=lambda index: -scores[row, index])
        excluded = set(related_ids.get(paragraph["id"], set()))
        examples: list[Paragraph] = []
        for index in ranked:
            example = pool[index]
            example_id = example["id"]
            if example_id in excluded:
                continue
            examples.append(example)
            excluded.update(related_ids.get(example_id, set()))
            if len(examples) == count:
                break
        if len(examples) != count:
            raise ValueError("Not enough distinct examples.")
        examples_by_id[paragraph["id"]] = examples
    return examples_by_id
