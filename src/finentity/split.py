# pyright: basic
# scikit-learn has no type information: strict type checking is off for this file only.
import json

from sklearn.model_selection import StratifiedGroupKFold

from finentity.config import DATA_DIR

SPLIT_PATH = DATA_DIR / "processed" / "split.json"

NEAR_DUPLICATE_PAIRS = (
    (893, 914),
    (24, 39),
    (611, 637),
    (407, 437),
    (727, 822),
    (696, 746),
)


def split_into_folds(
    labels: list[str], groups: list[int], fold_count: int, seed: int
) -> list[list[int]]:
    """Positions of the items in each fold.

    Items of the same group stay in the same fold; each fold keeps about the
    same share of each label.
    """
    splitter = StratifiedGroupKFold(
        n_splits=fold_count, shuffle=True, random_state=seed
    )
    folds: list[list[int]] = []
    for _, fold_positions in splitter.split(labels, labels, groups):
        positions: list[int] = []
        for position in fold_positions:
            positions.append(int(position))
        folds.append(positions)
    return folds


def save_split(part_by_paragraph_id: dict[int, str]) -> None:
    SPLIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    SPLIT_PATH.write_text(json.dumps(part_by_paragraph_id, indent=1), encoding="utf-8")


def load_split() -> dict[int, str]:
    saved: dict[str, str] = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    part_by_paragraph_id: dict[int, str] = {}
    for paragraph_id, part in saved.items():
        part_by_paragraph_id[int(paragraph_id)] = part
    return part_by_paragraph_id
