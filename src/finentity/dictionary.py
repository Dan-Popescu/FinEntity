from collections import Counter

from finentity.data import Entity, Paragraph


def build_dictionary(paragraphs: list[Paragraph]) -> dict[str, str]:
    """Each entity name seen in the paragraphs, with its most frequent sentiment."""
    sentiment_counts_by_name: dict[str, Counter[str]] = {}
    for paragraph in paragraphs:
        for entity in paragraph["entities"]:
            name = entity["text"]
            if name not in sentiment_counts_by_name:
                sentiment_counts_by_name[name] = Counter()
            sentiment_counts_by_name[name][entity["sentiment"]] += 1

    dictionary: dict[str, str] = {}
    for name, sentiment_counts in sentiment_counts_by_name.items():
        dictionary[name] = sentiment_counts.most_common(1)[0][0]
    return dictionary


def is_whole_word(text: str, start: int, end: int) -> bool:
    before_is_letter = start > 0 and text[start - 1].isalnum()
    after_is_letter = end < len(text) and text[end].isalnum()
    return not before_is_letter and not after_is_letter


def name_length(name: str) -> int:
    return len(name)


def predict_with_dictionary(text: str, dictionary: dict[str, str]) -> list[Entity]:
    """Find every dictionary name in the text, as a whole word.

    Longer names are searched first, so "Apple Inc" wins over "Apple".
    """
    taken = [False] * len(text)
    entities: list[Entity] = []
    for name in sorted(dictionary, key=name_length, reverse=True):
        start = text.find(name)
        while start != -1:
            end = start + len(name)
            if is_whole_word(text, start, end) and not any(taken[start:end]):
                entities.append(
                    {
                        "start": start,
                        "end": end,
                        "text": name,
                        "sentiment": dictionary[name],
                    }
                )
                for position in range(start, end):
                    taken[position] = True
            start = text.find(name, end)
    return entities
