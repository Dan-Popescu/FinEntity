import re

# Reuters codes such as <AAPL.O> (ticker) or [US/] (topic).
REUTERS_CODE = re.compile(r"<[^<>]*>|\[[^\[\]]*\]")
WORD = re.compile(r"\w+")


def remove_reuters_codes(text: str) -> str:
    return REUTERS_CODE.sub(" ", text)


def word_sequences(text: str, length: int) -> set[tuple[str, ...]]:
    """All sequences of `length` consecutive words, in lower case."""
    words = WORD.findall(text.lower())
    sequences: set[tuple[str, ...]] = set()
    for start in range(len(words) - length + 1):
        sequences.add(tuple(words[start : start + length]))
    return sequences


def jaccard_index(first: set[tuple[str, ...]], second: set[tuple[str, ...]]) -> float:
    """Shared elements divided by all distinct elements: 0 = nothing shared."""
    all_elements = first | second
    if not all_elements:
        return 0.0
    return len(first & second) / len(all_elements)


def similar_pairs(texts: list[str], length: int) -> list[tuple[float, int, int]]:
    """(Jaccard index, first position, second position) for each pair of texts
    sharing at least one word sequence, most similar first."""
    sequences: list[set[tuple[str, ...]]] = []
    for text in texts:
        sequences.append(word_sequences(text, length))

    pairs: list[tuple[float, int, int]] = []
    for first in range(len(texts)):
        for second in range(first + 1, len(texts)):
            index = jaccard_index(sequences[first], sequences[second])
            if index > 0:
                pairs.append((index, first, second))
    pairs.sort(reverse=True)
    return pairs
