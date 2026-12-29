"""Turniej klasyfikatorów na zbiorze Wine: dane, podział i statystyki.

Skrypt zapisuje:
- splits.csv: przynależność próbek do development/test i do 10 foldów zewnętrznych,
- data_stats.csv: statystyki danych i podziału.

Etykiety testowe służą tu wyłącznie do stratyfikacji podziału i policzenia klas.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"

TEST_SIZE = 0.2
SPLIT_SEED = 42

OUTER_SPLITS = 5
OUTER_REPEATS = 2
OUTER_SEED = 2026

# Wartości podane w instrukcji. Niezgodność oznacza inny zbiór albo inny podział.
EXPECTED_SHAPE = (178, 13)
EXPECTED_CLASSES = {
    "all": [59, 71, 48],
    "development": [47, 57, 38],
    "test": [12, 14, 10],
}


def load_data():
    """Zwraca cechy i etykiety; indeks obu obiektów to sample_id (0-177)."""
    X, y = load_wine(return_X_y=True, as_frame=True)
    X.index.name = y.index.name = "sample_id"
    assert X.shape == EXPECTED_SHAPE, X.shape
    assert class_counts(y) == EXPECTED_CLASSES["all"], class_counts(y)
    return X, y


def class_counts(y):
    return np.bincount(y, minlength=3).tolist()


def split_data(X, y):
    """Jedyny podział na development i test w całym projekcie."""
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=SPLIT_SEED
    )
    assert (len(X_dev), len(X_test)) == (142, 36), (len(X_dev), len(X_test))
    assert class_counts(y_dev) == EXPECTED_CLASSES["development"], class_counts(y_dev)
    assert class_counts(y_test) == EXPECTED_CLASSES["test"], class_counts(y_test)
    assert set(X_dev.index).isdisjoint(X_test.index)
    return X_dev, X_test, y_dev, y_test


def outer_folds(X_dev, y_dev):
    """Lista (fold, pozycje treningu, pozycje walidacji) dla zewnętrznej CV.

    Foldy mają numery 1-10: 1-5 to pierwsze powtórzenie, 6-10 drugie. Zależą od
    kolejności wierszy, dlatego X_dev i y_dev muszą pochodzić wprost ze split_data.
    """
    cv = RepeatedStratifiedKFold(
        n_splits=OUTER_SPLITS, n_repeats=OUTER_REPEATS, random_state=OUTER_SEED
    )
    folds = [(i, tr, va) for i, (tr, va) in enumerate(cv.split(X_dev, y_dev), start=1)]
    assert len(folds) == OUTER_SPLITS * OUTER_REPEATS
    assert all((len(tr), len(va)) in {(113, 29), (114, 28)} for _, tr, va in folds)
    return folds


def build_splits(X_dev, X_test, folds):
    """Jeden wiersz na próbkę: zbiór oraz fold walidacyjny w każdym powtórzeniu.

    Próbka development jest w walidacji raz na powtórzenie, a w pozostałych czterech
    foldach powtórzenia w treningu, więc dwie kolumny opisują wszystkie 10 foldów.
    Dla próbek testowych kolumny foldów są puste.
    """
    splits = pd.DataFrame(index=X_dev.index.append(X_test.index).sort_values())
    splits["set"] = "test"
    splits.loc[X_dev.index, "set"] = "development"

    fold_columns = [f"val_fold_rep{r}" for r in range(1, OUTER_REPEATS + 1)]
    for column in fold_columns:
        splits[column] = pd.array([pd.NA] * len(splits), dtype="Int64")
    for fold, _, val_idx in folds:
        column = fold_columns[(fold - 1) // OUTER_SPLITS]
        splits.loc[X_dev.index[val_idx], column] = fold

    in_dev = splits["set"] == "development"
    assert splits.index.tolist() == list(range(EXPECTED_SHAPE[0]))
    assert splits.loc[in_dev, fold_columns].notna().all(axis=None)
    assert splits.loc[~in_dev, fold_columns].isna().all(axis=None)
    return splits


def build_data_stats(X, y, X_dev, y_dev, y_test):
    """Statystyki w układzie: scope, subject, statistic, value.

    Braki, duplikaty i liczebności klas dotyczą całego zbioru. Rozkłady cech są
    liczone tylko na development, żeby test pozostał nietknięty do końcowej oceny.
    """
    rows = [
        ("all", "dataset", "n_samples", len(X)),
        ("all", "dataset", "n_features", X.shape[1]),
        ("all", "dataset", "n_classes", y.nunique()),
        ("all", "dataset", "missing_values", int(X.isna().sum().sum())),
        ("all", "dataset", "duplicate_rows", int(X.duplicated().sum())),
    ]
    for scope, labels in [("all", y), ("development", y_dev), ("test", y_test)]:
        for label, count in enumerate(class_counts(labels)):
            rows.append((scope, f"class_{label}", "count", count))

    for feature in X_dev.columns:
        values = X_dev[feature]
        q1, median, q3 = values.quantile([0.25, 0.5, 0.75])
        for statistic, value in [
            ("mean", values.mean()),
            ("sd", values.std(ddof=1)),
            ("min", values.min()),
            ("max", values.max()),
            ("q1", q1),
            ("median", median),
            ("q3", q3),
        ]:
            rows.append(("development", feature, statistic, round(float(value), 10)))

    # dtype=object zachowuje liczebności jako liczby całkowite w pliku CSV.
    return pd.DataFrame(
        rows, columns=["scope", "subject", "statistic", "value"], dtype=object
    )


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--out", type=Path, default=RESULTS_DIR, help="katalog na wyniki (domyślnie results)"
    )
    return parser.parse_args()


def main():
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    X, y = load_data()
    X_dev, X_test, y_dev, y_test = split_data(X, y)
    folds = outer_folds(X_dev, y_dev)

    splits = build_splits(X_dev, X_test, folds)
    splits.to_csv(args.out / "splits.csv", lineterminator="\n")

    stats = build_data_stats(X, y, X_dev, y_dev, y_test)
    stats.to_csv(args.out / "data_stats.csv", index=False, lineterminator="\n")

    print(f"Development: {len(X_dev)} próbek, klasy {class_counts(y_dev)}")
    print(f"Test:        {len(X_test)} próbek, klasy {class_counts(y_test)}")
    print(f"Zapisano splits.csv i data_stats.csv w {args.out}")


if __name__ == "__main__":
    main()
