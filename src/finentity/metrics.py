from typing import TypedDict

from finentity.data import Entity
from finentity.ner import Span


class Scores(TypedDict):
    correct: int
    predicted: int
    expected: int
    precision: float
    recall: float
    f1: float


def strict_scores(
    expected_entities: list[list[Entity]], predicted_entities: list[list[Entity]]
) -> Scores:
    """Strict F1: a predicted entity is correct only if its start, end and
    sentiment are exactly those of an annotated entity of the same paragraph."""
    correct = 0
    predicted = 0
    expected = 0
    for expected_list, predicted_list in zip(
        expected_entities, predicted_entities, strict=True
    ):
        expected_keys: set[tuple[int, int, str]] = set()
        for entity in expected_list:
            expected_keys.add((entity["start"], entity["end"], entity["sentiment"]))
        predicted_keys: set[tuple[int, int, str]] = set()
        for entity in predicted_list:
            predicted_keys.add((entity["start"], entity["end"], entity["sentiment"]))

        correct += len(expected_keys & predicted_keys)
        predicted += len(predicted_keys)
        expected += len(expected_keys)

    return scores_from_counts(correct, predicted, expected)


def span_scores(
    expected_spans: list[list[Span]], predicted_spans: list[list[Span]]
) -> Scores:
    """Strict F1 on positions only: a predicted entity is correct only if its
    start and end are exactly those of an annotated entity of the same
    paragraph. The sentiment is not looked at."""
    correct = 0
    predicted = 0
    expected = 0
    for expected_list, predicted_list in zip(
        expected_spans, predicted_spans, strict=True
    ):
        expected_keys: set[tuple[int, int]] = set()
        for span in expected_list:
            expected_keys.add((span["start"], span["end"]))
        predicted_keys: set[tuple[int, int]] = set()
        for span in predicted_list:
            predicted_keys.add((span["start"], span["end"]))

        correct += len(expected_keys & predicted_keys)
        predicted += len(predicted_keys)
        expected += len(expected_keys)

    return scores_from_counts(correct, predicted, expected)


def scores_from_counts(correct: int, predicted: int, expected: int) -> Scores:
    precision = correct / predicted if predicted > 0 else 0.0
    recall = correct / expected if expected > 0 else 0.0
    f1 = 0.0
    if precision + recall > 0:
        f1 = 2 * precision * recall / (precision + recall)
    return {
        "correct": correct,
        "predicted": predicted,
        "expected": expected,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }
