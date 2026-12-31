"""Turniej klasyfikatorów na zbiorze Wine: dane, rejestr modeli i zagnieżdżona CV.

Etapy (--stage):
- prepare: splits.csv, data_stats.csv, registry.csv i configs.csv, bez uczenia modeli,
- cv:      to samo oraz zagnieżdżona CV (folds.csv, predictions.csv, warnings.txt),
           eksperyment skalowania (scaling.csv), ranking (ranking.csv) i zamrożenie
           wyboru modeli do testu (frozen_selection.json),
- final:   jednorazowa ocena na teście (jeszcze niezaimplementowana),
- all:     cv, a potem final.

Etykiety testowe służą w etapach prepare i cv wyłącznie do stratyfikacji podziału
i policzenia klas.
"""

import argparse
import json
import os
import sys
import time
import warnings
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.datasets import load_wine
from sklearn.discriminant_analysis import (
    LinearDiscriminantAnalysis,
    QuadraticDiscriminantAnalysis,
)
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    AdaBoostClassifier,
    BaggingClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
    VotingClassifier,
)
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import RBF
from sklearn.linear_model import (
    LogisticRegression,
    PassiveAggressiveClassifier,
    Perceptron,
    RidgeClassifier,
    SGDClassifier,
)
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import (
    GridSearchCV,
    ParameterGrid,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    train_test_split,
)
from sklearn.multiclass import OneVsOneClassifier, OneVsRestClassifier, OutputCodeClassifier
from sklearn.naive_bayes import (
    BernoulliNB,
    CategoricalNB,
    ComplementNB,
    GaussianNB,
    MultinomialNB,
)
from sklearn.neighbors import KNeighborsClassifier, NearestCentroid, RadiusNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import KBinsDiscretizer, MinMaxScaler, StandardScaler
from sklearn.semi_supervised import LabelPropagation, LabelSpreading, SelfTrainingClassifier
from sklearn.svm import SVC, LinearSVC, NuSVC
from sklearn.tree import DecisionTreeClassifier, ExtraTreeClassifier
from sklearn.utils import all_estimators
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
SMOKE_DIR = ROOT / "smoke_results"

TEST_SIZE = 0.2
SPLIT_SEED = 42

OUTER_SPLITS = 5
OUTER_REPEATS = 2
OUTER_SEED = 2026

INNER_SPLITS = 3
INNER_SEED = 2027
SCORING = "f1_macro"

MODEL_SEED = 42  # random_state wszystkich modeli z losowością

# Lista do testu: najlepsze z rankingu oraz stałe punkty odniesienia (prosty model i Dummy).
TEST_TOP_N = 5
TEST_REFERENCES = ["LogisticRegression", "Dummy"]
RANKING_DECIMALS = 10  # remisy nie mogą zależeć od błędu zmiennoprzecinkowego

CLASSES = [0, 1, 2]
SMOKE_FOLDS = 2
SMOKE_CONFIGS = [
    "LogisticRegression",
    "PassiveAggressive",
    "KNeighbors",
    "CategoricalNB",
    "DecisionTree",
    "Voting",
    "Dummy",
]

# Wartości podane w instrukcji. Niezgodność oznacza inny zbiór, podział albo wersję biblioteki.
EXPECTED_SHAPE = (178, 13)
EXPECTED_CLASSES = {
    "all": [59, 71, 48],
    "development": [47, 57, 38],
    "test": [12, 14, 10],
}
EXPECTED_API_CLASSES = 44
EXPECTED_TESTED_CLASSES = 38
EXPECTED_CONFIGS = 42


# --- Dane i podział ---------------------------------------------------------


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


# --- Konfiguracje -----------------------------------------------------------


@dataclass(frozen=True)
class Config:
    """Jedna pozycja turnieju: model bazowy, przygotowanie danych i siatka strojenia.

    Model bazowy to `pipeline()` bez zmian, a strojony to ten sam Pipeline w GridSearchCV.
    Ustawienia bazowe są jednym z punktów siatki, więc obie wersje różni tylko wybór
    parametrów.
    """

    name: str
    group: str
    model: BaseEstimator
    grid: dict
    rationale: str
    prep: BaseEstimator | None = None
    prep_note: str | None = None  # opis, gdy przygotowanie jest poza krokiem `prep`

    @property
    def estimator_name(self):
        return type(self.model).__name__

    @property
    def n_candidates(self):
        return len(ParameterGrid(self.grid))

    @property
    def preprocessing(self):
        steps = [one_line_repr(self.prep).removesuffix("()")] if self.prep is not None else []
        if self.prep_note:
            steps.append(self.prep_note)
        return " + ".join(steps) or "brak"

    def pipeline(self):
        steps = [("prep", clone(self.prep))] if self.prep is not None else []
        return Pipeline([*steps, ("model", clone(self.model))])


def one_line_repr(estimator):
    return " ".join(repr(estimator).split()).replace("( ", "(")


def scaled(model):
    """Model bazowy metody zespołowej z własnym skalowaniem."""
    return Pipeline([("prep", StandardScaler()), ("model", model)])


def build_configs():
    """42 konfiguracje. Siatki ustalono przed obejrzeniem jakichkolwiek wyników."""
    seed = {"random_state": MODEL_SEED}
    std = StandardScaler()
    minmax = MinMaxScaler(clip=True)
    logreg = LogisticRegression(max_iter=5000)
    # Wewnętrzny podział stackingu i kalibracji, niezależny od wewnętrznej CV strojenia.
    ensemble_cv = StratifiedKFold(n_splits=3, shuffle=True, **seed)
    # Wspólny, zróżnicowany zestaw dla Voting i Stacking; każdy model ma predict_proba.
    base_models = [
        ("logreg", scaled(logreg)),
        ("knn", scaled(KNeighborsClassifier())),
        ("gnb", GaussianNB()),
    ]
    tree_grid = {"model__max_depth": [2, 4, None], "model__min_samples_leaf": [1, 3]}
    forest_grid = {"model__max_depth": [None, 5], "model__min_samples_leaf": [1, 3]}

    return [
        # Liniowe
        Config(
            "LogisticRegression", "Liniowe", logreg,
            {"model__C": [0.01, 0.1, 1, 10]},
            "Prosty, interpretowalny punkt odniesienia; C steruje siłą regularyzacji L2.",
            prep=std,
        ),
        Config(
            "RidgeClassifier", "Liniowe", RidgeClassifier(),
            {"model__alpha": [0.1, 1, 10, 100]},
            "Regresja grzbietowa na etykietach zakodowanych jako −1/1.",
            prep=std,
        ),
        Config(
            "LinearSVC", "Liniowe", LinearSVC(max_iter=20000, **seed),
            {"model__C": [0.01, 0.1, 1, 10]},
            "Liniowy SVM (liblinear) w schemacie jeden kontra reszta.",
            prep=std,
        ),
        Config(
            "SGD", "Liniowe", SGDClassifier(**seed),
            {"model__alpha": [0.0001, 0.001, 0.01, 0.1]},
            "Liniowy SVM uczony stochastycznym spadkiem gradientu; wrażliwy na skalę cech.",
            prep=std,
        ),
        Config(
            "Perceptron", "Liniowe", Perceptron(penalty="l2", **seed),
            {"model__alpha": [0.00001, 0.0001, 0.001, 0.01]},
            "Najprostszy klasyfikator liniowy, bez marginesu; kara L2 daje parametr do strojenia.",
            prep=std,
        ),
        Config(
            "PassiveAggressive", "Liniowe", PassiveAggressiveClassifier(**seed),
            {"model__C": [0.01, 0.1, 1]},
            "Uczenie online; klasa przestarzała w 1.8 (FutureWarning), zachowana dla kompletności.",
            prep=std,
        ),
        # SVM
        Config(
            "SVC (linear)", "SVM", SVC(kernel="linear"),
            {"model__C": [0.1, 1, 10]},
            "Liniowy SVM (libsvm) w schemacie jeden kontra jeden; odpowiednik dla LinearSVC.",
            prep=std,
        ),
        Config(
            "SVC (RBF)", "SVM", SVC(kernel="rbf"),
            {"model__C": [0.1, 1, 10], "model__gamma": ["scale", 0.01]},
            "Nieliniowa granica zależna od odległości; C i gamma decydują o jej złożoności.",
            prep=std,
        ),
        Config(
            "SVC (poly)", "SVM", SVC(kernel="poly"),
            {"model__C": [0.1, 1, 10], "model__degree": [2, 3]},
            "Jądro wielomianowe: interakcje cech niskiego stopnia.",
            prep=std,
        ),
        Config(
            "SVC (sigmoid)", "SVM", SVC(kernel="sigmoid"),
            {"model__C": [0.1, 1, 10], "model__gamma": ["scale", 0.01]},
            "Jądro sigmoidalne dla kompletności przeglądu jąder SVC.",
            prep=std,
        ),
        Config(
            "NuSVC (linear)", "SVM", NuSVC(kernel="linear"),
            {"model__nu": [0.1, 0.3, 0.5]},
            "SVM z parametrem nu, który ogranicza udział błędów marginesu, zamiast C.",
            prep=std,
        ),
        Config(
            "NuSVC (RBF)", "SVM", NuSVC(kernel="rbf"),
            {"model__nu": [0.1, 0.3, 0.5], "model__gamma": ["scale", 0.01]},
            "Parametryzacja nu dla granicy nieliniowej; porównanie z SVC (RBF).",
            prep=std,
        ),
        # Sąsiedztwo
        Config(
            "KNeighbors", "Sąsiedztwo", KNeighborsClassifier(),
            {"model__n_neighbors": [3, 5, 9], "model__weights": ["uniform", "distance"]},
            "Podstawowy model oparty na odległości; pokazuje znaczenie skalowania.",
            prep=std,
        ),
        Config(
            "RadiusNeighbors", "Sąsiedztwo",
            RadiusNeighborsClassifier(radius=4, outlier_label="most_frequent"),
            {"model__radius": [3, 4, 5], "model__weights": ["uniform", "distance"]},
            "Sąsiedzi w stałym promieniu, dobranym do 13 standaryzowanych cech (typowa odległość "
            "to około √26 ≈ 5,1); bez sąsiadów zwraca najczęstszą klasę treningową.",
            prep=std,
        ),
        Config(
            "NearestCentroid", "Sąsiedztwo", NearestCentroid(),
            {"model__shrink_threshold": [None, 0.1, 0.5, 1]},
            "Jeden środek na klasę; bardzo mało parametrów przy małej próbie.",
            prep=std,
        ),
        # Dyskryminacyjne
        Config(
            "LDA", "Dyskryminacyjne", LinearDiscriminantAnalysis(solver="lsqr"),
            {"model__shrinkage": [None, "auto", 0.5]},
            "Rozkłady normalne ze wspólną kowariancją; solver lsqr pozwala stroić shrinkage.",
            prep=std,
        ),
        Config(
            "QDA", "Dyskryminacyjne", QuadraticDiscriminantAnalysis(),
            {"model__reg_param": [0.0, 0.1, 0.5]},
            "Osobna kowariancja każdej klasy; przy małych klasach potrzebuje regularyzacji.",
            prep=std,
        ),
        # Bayes
        Config(
            "GaussianNB", "Bayes", GaussianNB(),
            {"model__var_smoothing": [1e-9, 1e-7, 1e-5]},
            "Naturalny wariant NB dla cech ciągłych; wariancje liczone osobno dla każdej cechy, "
            "więc skalowanie nie jest potrzebne.",
        ),
        Config(
            "BernoulliNB", "Bayes", BernoulliNB(binarize=0.0),
            {"model__alpha": [0.1, 1, 10]},
            "Wariant dydaktyczny: cechy binaryzowane po standaryzacji (powyżej lub poniżej "
            "średniej), z utratą informacji.",
            prep=std, prep_note="binaryzacja (próg 0)",
        ),
        Config(
            "MultinomialNB", "Bayes", MultinomialNB(),
            {"model__alpha": [0.1, 1, 10]},
            "Wariant dydaktyczny: model zliczeń na cechach przeskalowanych do [0, 1].",
            prep=minmax,
        ),
        Config(
            "ComplementNB", "Bayes", ComplementNB(),
            {"model__alpha": [0.1, 1, 10]},
            "Wariant dydaktyczny: odmiana MultinomialNB dla niezrównoważonych klas.",
            prep=minmax,
        ),
        Config(
            "CategoricalNB", "Bayes", CategoricalNB(),
            {"prep__n_bins": [3, 5, 8], "model__alpha": [0.1, 1]},
            "Wariant dydaktyczny: cechy zdyskretyzowane w Pipeline; liczba przedziałów jest "
            "strojona.",
            # Jawna metoda kwantyli odpowiada przyszłej wartości domyślnej i usuwa FutureWarning.
            prep=KBinsDiscretizer(
                encode="ordinal", quantile_method="averaged_inverted_cdf"
            ),
        ),
        # Inne
        Config(
            "GaussianProcess", "Inne",
            GaussianProcessClassifier(kernel=RBF(length_scale=3), optimizer=None, **seed),
            {"model__kernel__length_scale": [1, 3, 10]},
            "Model probabilistyczny z jądrem RBF; bez optymalizacji jądra, bo skalę wybiera "
            "wspólna wewnętrzna CV.",
            prep=std,
        ),
        Config(
            "MLP", "Inne",
            MLPClassifier(hidden_layer_sizes=(50,), solver="lbfgs", max_iter=5000, **seed),
            {"model__hidden_layer_sizes": [(20,), (50,)], "model__alpha": [0.0001, 0.1]},
            "Mała sieć neuronowa; solver lbfgs dobrze nadaje się do małych zbiorów.",
            prep=std,
        ),
        # Drzewa
        Config(
            "DecisionTree", "Drzewa", DecisionTreeClassifier(**seed), tree_grid,
            "Pojedyncze, interpretowalne drzewo; siatka ogranicza jego złożoność.",
        ),
        Config(
            "ExtraTree", "Drzewa", ExtraTreeClassifier(**seed), tree_grid,
            "Drzewo z losowymi progami podziału; składnik ExtraTrees.",
        ),
        # Zespoły
        Config(
            "RandomForest", "Zespoły", RandomForestClassifier(n_estimators=200, **seed),
            forest_grid,
            "Uśrednianie drzew uczonych na próbach bootstrap i losowych podzbiorach cech.",
        ),
        Config(
            "ExtraTrees", "Zespoły", ExtraTreesClassifier(n_estimators=200, **seed),
            forest_grid,
            "Las z losowymi progami; porównanie z RandomForest.",
        ),
        Config(
            "Bagging", "Zespoły", BaggingClassifier(n_estimators=100, max_samples=1.0, **seed),
            # 1.0 to cały zbiór; liczba całkowita 1 oznaczałaby jedną próbkę lub cechę.
            {"model__max_samples": [0.6, 1.0], "model__max_features": [0.6, 1.0]},
            "Bagging drzew; siatka steruje losowością próbek i cech.",
        ),
        Config(
            "AdaBoost", "Zespoły", AdaBoostClassifier(**seed),
            {"model__n_estimators": [50, 100], "model__learning_rate": [0.1, 1]},
            "Boosting drzew o jednym podziale przez zmianę wag próbek.",
        ),
        Config(
            "GradientBoosting", "Zespoły", GradientBoostingClassifier(**seed),
            {"model__learning_rate": [0.05, 0.1], "model__max_depth": [2, 3]},
            "Boosting gradientowy płytkich drzew.",
        ),
        Config(
            "HistGradientBoosting", "Zespoły", HistGradientBoostingClassifier(**seed),
            {"model__learning_rate": [0.05, 0.1], "model__min_samples_leaf": [5, 20]},
            "Boosting na histogramach; domyślne 20 próbek w liściu to dużo przy 113 próbkach, "
            "stąd wariant 5.",
        ),
        # Meta
        Config(
            "OneVsOne", "Meta", OneVsOneClassifier(logreg),
            {"model__estimator__C": [0.1, 1, 10]},
            "Dekompozycja na pary klas z regresją logistyczną; porównanie z wersją wieloklasową.",
            prep=std,
        ),
        Config(
            "OneVsRest", "Meta", OneVsRestClassifier(logreg),
            {"model__estimator__C": [0.1, 1, 10]},
            "Dekompozycja jeden kontra reszta z regresją logistyczną.",
            prep=std,
        ),
        Config(
            "OutputCode", "Meta", OutputCodeClassifier(logreg, code_size=2, **seed),
            {"model__code_size": [2, 4, 8]},
            "Kody korekcyjne z regresją logistyczną; strojona jest długość losowego kodu.",
            prep=std,
        ),
        Config(
            "SelfTraining", "Meta", SelfTrainingClassifier(logreg),
            {"model__estimator__C": [0.1, 1, 10]},
            "Brak próbek bez etykiet, więc sprowadza się do regresji logistycznej; demonstracja "
            "API.",
            prep=std,
        ),
        Config(
            "Calibrated", "Meta",
            CalibratedClassifierCV(scaled(LinearSVC(max_iter=20000, **seed)), cv=ensemble_cv),
            {"model__estimator__model__C": [0.1, 1, 10]},
            "Kalibracja LinearSVC metodą sigmoid; daje prawdopodobieństwa, których LinearSVC "
            "nie ma.",
            prep_note="StandardScaler wewnątrz modelu bazowego",
        ),
        Config(
            "Stacking", "Meta",
            StackingClassifier(base_models, final_estimator=logreg, cv=ensemble_cv),
            {"model__final_estimator__C": [0.1, 1, 10]},
            "Regresja logistyczna łączy predykcje LogisticRegression, KNeighbors i GaussianNB.",
            prep_note="StandardScaler wewnątrz logreg i knn",
        ),
        Config(
            "Voting", "Meta", VotingClassifier(base_models),
            {"model__voting": ["hard", "soft"]},
            "Głosowanie twarde lub miękkie tych samych modeli bazowych co w Stacking.",
            prep_note="StandardScaler wewnątrz logreg i knn",
        ),
        # Półnadzorowane
        Config(
            "LabelPropagation", "Półnadzorowane", LabelPropagation(gamma=0.1),
            {"model__gamma": [0.01, 0.1, 1]},
            "Wszystkie etykiety dostępne, więc działa jak głosowanie ważone jądrem RBF; gamma "
            "dobrana do 13 standaryzowanych cech (domyślne 20 daje wagi bliskie zera).",
            prep=std,
        ),
        Config(
            "LabelSpreading", "Półnadzorowane", LabelSpreading(gamma=0.1, max_iter=1000),
            {"model__gamma": [0.01, 0.1, 1], "model__alpha": [0.2, 0.8]},
            "Wszystkie etykiety dostępne; alpha pozwala częściowo zmienić etykiety treningowe.",
            prep=std,
        ),
        # Odniesienie
        Config(
            "Dummy", "Odniesienie", DummyClassifier(strategy="most_frequent"),
            {"model__strategy": ["most_frequent"]},
            "Punkt odniesienia: zawsze najczęstsza klasa treningowa; celowo bez strojenia.",
        ),
    ]


def check_configs(configs):
    names = [c.name for c in configs]
    assert len(configs) == EXPECTED_CONFIGS, len(configs)
    assert len(set(names)) == len(names), "nazwy konfiguracji muszą być unikalne"
    assert set(SMOKE_CONFIGS) <= set(names)
    for config in configs:
        params = config.pipeline().get_params()
        for key, values in config.grid.items():
            assert params[key] in values, f"{config.name}: {key}={params[key]} poza siatką"


def format_grid(grid):
    return "; ".join(f"{key}: {', '.join(map(str, values))}" for key, values in grid.items())


def build_configs_table(configs):
    return pd.DataFrame(
        {
            "config": c.name,
            "group": c.group,
            "estimator": c.estimator_name,
            "preprocessing": c.preprocessing,
            "grid": format_grid(c.grid),
            "n_candidates": c.n_candidates,
            "rationale": c.rationale,
            "base_model": one_line_repr(c.model),
        }
        for c in configs
    )


# --- Rejestr klas API -------------------------------------------------------

TESTED, EXCLUDED = "przetestowana", "poza rankingiem"

EXCLUDED_CLASSES = {
    "ClassifierChain": "Zadanie wieloetykietowe; Wine ma jedną etykietę z trzech klas.",
    "MultiOutputClassifier": "Wiele zmiennych docelowych; Wine ma jedną.",
    "FixedThresholdClassifier": "Stały próg klasyfikacji binarnej; Wine ma trzy klasy.",
    "TunedThresholdClassifierCV": "Optymalizacja progu klasyfikacji binarnej; Wine ma trzy klasy.",
    "LogisticRegressionCV": "Wewnętrzny dobór C; odpowiada mu LogisticRegression w Pipeline "
    "z GridSearchCV.",
    "RidgeClassifierCV": "Wewnętrzny dobór alpha; odpowiada mu RidgeClassifier w Pipeline "
    "z GridSearchCV.",
}
# Klasy z kilkoma konfiguracjami; pozostałe dziedziczą uzasadnienie swojej konfiguracji.
CLASS_NOTES = {
    "SVC": "Cztery konfiguracje: jądra linear, RBF, poly i sigmoid.",
    "NuSVC": "Dwie konfiguracje: jądra linear i RBF; parametr nu zamiast C.",
}


def build_registry(configs):
    """Status każdej klasy klasyfikatora dostępnej w zainstalowanej wersji scikit-learn."""
    api_classes = [name for name, _ in all_estimators(type_filter="classifier")]
    by_class = {}
    for config in configs:
        by_class.setdefault(config.estimator_name, []).append(config)

    assert len(api_classes) == EXPECTED_API_CLASSES, len(api_classes)
    assert len(by_class) == EXPECTED_TESTED_CLASSES, len(by_class)
    assert by_class.keys().isdisjoint(EXCLUDED_CLASSES)
    assert set(api_classes) == by_class.keys() | EXCLUDED_CLASSES.keys()

    rows = []
    for name in api_classes:
        used = by_class.get(name, [])
        rows.append(
            {
                "class": name,
                "status": TESTED if used else EXCLUDED,
                "configs": "; ".join(c.name for c in used),
                "justification": EXCLUDED_CLASSES.get(name)
                or CLASS_NOTES.get(name)
                or used[0].rationale,
            }
        )
    return pd.DataFrame(rows)


# --- Zagnieżdżona walidacja krzyżowa ----------------------------------------


def compute_metrics(y_true, y_pred):
    # zero_division=0: Dummy nie przewiduje części klas, więc ich precision jest nieokreślone.
    macro = {"labels": CLASSES, "average": "macro", "zero_division": 0}
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, **macro),
        "recall_macro": recall_score(y_true, y_pred, **macro),
        "f1_macro": f1_score(y_true, y_pred, **macro),
    }


def fit_and_evaluate(model, X_train, y_train, X_val, y_val):
    """Dopasowanie na treningu, ocena na walidacji i F1 na treningu."""
    start = time.perf_counter()
    model.fit(X_train, y_train)
    fit_s = time.perf_counter() - start

    start = time.perf_counter()
    y_pred = model.predict(X_val)
    predict_s = time.perf_counter() - start

    row = compute_metrics(y_val, y_pred)
    row["train_f1_macro"] = compute_metrics(y_train, model.predict(X_train))["f1_macro"]
    row["fit_s"] = fit_s
    row["predict_s"] = predict_s
    return row, y_pred


def inner_cv():
    return StratifiedKFold(n_splits=INNER_SPLITS, shuffle=True, random_state=INNER_SEED)


def tune(pipeline, grid, cv):
    return GridSearchCV(
        pipeline,
        grid,
        scoring=SCORING,
        cv=cv,
        n_jobs=1,  # równoległość jest tylko na poziomie par (konfiguracja, fold)
        error_score="raise",
    )


def evaluate_fold(config, fold, X_train, y_train, X_val, y_val):
    """Model bazowy i strojony jednej konfiguracji na jednym foldzie zewnętrznym.

    Strojenie widzi tylko X_train i y_train. Ostrzeżenia są przechwytywane tutaj, bo
    ostrzeżenia z procesów równoległych nie docierają do procesu głównego.
    """
    row = {
        "config": config.name,
        "fold": fold,
        "repeat": (fold - 1) // OUTER_SPLITS + 1,
        "n_train": len(X_train),
        "n_val": len(X_val),
    }
    caught = Counter()
    # Jeden wątek na proces: wyniki i czasy nie zależą od liczby rdzeni.
    with threadpool_limits(limits=1):
        for variant in ["base", "tuned"]:
            with warnings.catch_warnings(record=True) as records:
                warnings.simplefilter("always")
                model = config.pipeline()
                if variant == "tuned":
                    model = tune(model, config.grid, inner_cv())
                scores, y_pred = fit_and_evaluate(model, X_train, y_train, X_val, y_val)
            row |= {f"{variant}_{key}": value for key, value in scores.items()}
            caught.update(
                (variant, r.category.__name__, " ".join(str(r.message).split()))
                for r in records
            )

    # Dla modelu strojonego fit_s obejmuje całe przeszukiwanie siatki, refit_s tylko
    # końcowe dopasowanie wybranych parametrów na treningu zewnętrznym.
    row["tuned_refit_s"] = model.refit_time_
    row["inner_f1_macro"] = model.best_score_
    row["best_params"] = json.dumps(model.best_params_)

    predictions = pd.DataFrame(
        {
            "config": config.name,
            "set": "oof",
            "fold": fold,
            "sample_id": X_val.index,
            "y_true": y_val.to_numpy(),
            "y_pred": y_pred,
        }
    )
    return row, predictions, caught


def run_cv(X_dev, y_dev, folds, configs, jobs, out):
    """Ocena wszystkich konfiguracji na tych samych foldach i zapis wyników."""
    tasks = (
        delayed(evaluate_fold)(
            config, fold,
            X_dev.iloc[tr], y_dev.iloc[tr], X_dev.iloc[va], y_dev.iloc[va],
        )
        for config in configs
        for fold, tr, va in folds
    )
    start = time.perf_counter()
    rows, predictions, warning_lines = [], [], []
    for row, fold_predictions, caught in Parallel(n_jobs=jobs, return_as="generator")(tasks):
        rows.append(row)
        predictions.append(fold_predictions)
        warning_lines += [
            f"{row['config']} | fold {row['fold']} | {variant} | {category} | {count}x | {message}"
            for (variant, category, message), count in caught.items()
        ]
        if len(rows) % len(folds) == 0:
            done = len(rows) // len(folds)
            elapsed = time.perf_counter() - start
            print(f"[{done:2d}/{len(configs)}] {row['config']} ({elapsed:.0f} s)", flush=True)

    folds_table = pd.DataFrame(rows)
    predictions = pd.concat(predictions, ignore_index=True)
    assert len(folds_table) == len(configs) * len(folds)
    assert not folds_table.isna().any(axis=None)
    assert len(predictions) == len(configs) * sum(len(va) for _, _, va in folds)

    save_csv(folds_table, out / "folds.csv")
    save_csv(predictions, out / "predictions.csv")
    header = "konfiguracja | fold | wariant | kategoria | liczba wystąpień | komunikat"
    (out / "warnings.txt").write_text(
        "\n".join([header, *(warning_lines or ["Brak ostrzeżeń."])]) + "\n",
        encoding="utf-8", newline="\n",
    )
    return folds_table


# --- Eksperyment skalowania -------------------------------------------------


def run_scaling(X_dev, y_dev, folds, out):
    """KNN (k=5) i SVC RBF (C=1) ze StandardScaler i bez, na tych samych foldach."""
    models = {
        "KNeighbors (k=5)": KNeighborsClassifier(n_neighbors=5),
        "SVC RBF (C=1)": SVC(kernel="rbf", C=1, gamma="scale"),
    }
    rows = []
    for name, model in models.items():
        for with_scaler in [False, True]:
            for fold, tr, va in folds:
                pipeline = scaled(clone(model)) if with_scaler else clone(model)
                scores, _ = fit_and_evaluate(
                    pipeline, X_dev.iloc[tr], y_dev.iloc[tr], X_dev.iloc[va], y_dev.iloc[va]
                )
                del scores["fit_s"], scores["predict_s"]
                rows.append({"model": name, "scaled": with_scaler, "fold": fold, **scores})
    save_csv(pd.DataFrame(rows), out / "scaling.csv")


# --- Ranking i zamrożenie wyboru --------------------------------------------


def build_ranking(folds_table, configs):
    """Średnie i SD (ddof=1) z foldów; o kolejności decydują wyniki modeli strojonych.

    Reguła: F1 macro malejąco, accuracy malejąco, nazwa alfabetycznie (bez rozróżniania
    wielkości liter).
    """
    metrics = ["f1_macro", "accuracy", "precision_macro", "recall_macro", "train_f1_macro"]
    columns = [f"{variant}_{m}" for variant in ["tuned", "base"] for m in metrics]
    grouped = folds_table.groupby("config")[columns]
    mean, sd = grouped.mean(), grouped.std(ddof=1)

    ranking = pd.DataFrame({"group": {c.name: c.group for c in configs}})
    for column in columns:
        ranking[f"{column}_mean"] = mean[column].round(RANKING_DECIMALS)
        ranking[f"{column}_sd"] = sd[column].round(RANKING_DECIMALS)
    ranking = ranking.rename_axis("config").reset_index()
    ranking["name_key"] = ranking["config"].str.casefold()
    ranking = ranking.sort_values(
        ["tuned_f1_macro_mean", "tuned_accuracy_mean", "name_key"], ascending=[False, False, True]
    ).drop(columns="name_key")
    ranking.insert(0, "rank", range(1, len(ranking) + 1))
    assert len(ranking) == len(configs) and not ranking.isna().any(axis=None)
    return ranking


def freeze_selection(ranking, out):
    """Zapisuje zwycięzcę i listę modeli do testu, zanim test zostanie użyty.

    Istniejącego pliku nigdy nie nadpisuje: ponowne obliczenia mogą tylko potwierdzić
    zamrożony wybór albo przerwać działanie.
    """
    path = out / "frozen_selection.json"
    chosen = set(ranking["config"].head(TEST_TOP_N)) | set(TEST_REFERENCES)
    selected = ranking[ranking["config"].isin(chosen)]
    winner, test_models = selected["config"].iloc[0], selected["config"].tolist()

    if path.exists():
        frozen = json.loads(path.read_text(encoding="utf-8"))
        if (frozen["winner"], frozen["test_models"]) != (winner, test_models):
            sys.exit(f"Ranking nie zgadza się z wyborem zamrożonym {frozen['frozen_at']}.")
        print(f"Wybór zamrożony {frozen['frozen_at']} jest zgodny z rankingiem.")
        return

    selection = {
        "winner": winner,
        "test_models": test_models,
        "frozen_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "ranking_rule": "średnie F1 macro modeli strojonych z 10 foldów zewnętrznych (malejąco), "
        "accuracy (malejąco), nazwa (alfabetycznie)",
        "selection_rule": f"{TEST_TOP_N} najlepszych z rankingu oraz "
        f"{' i '.join(TEST_REFERENCES)}, w kolejności rankingu CV",
        "cv_results": [
            {
                "rank": int(r["rank"]),
                "config": r["config"],
                "f1_macro": r["tuned_f1_macro_mean"],
                "accuracy": r["tuned_accuracy_mean"],
            }
            for r in selected.to_dict("records")
        ],
        "versions": {
            "python": sys.version.split()[0],
            **{name: version(name) for name in ["scikit-learn", "numpy", "pandas"]},
        },
    }
    path.write_text(
        json.dumps(selection, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"Zamrożono wybór: zwycięzca {winner}, do testu {', '.join(test_models)}")


# --- Uruchomienie -----------------------------------------------------------


def save_csv(table, path, index=False):
    table.to_csv(path, index=index, encoding="utf-8", lineterminator="\n")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--jobs", type=int, default=1, help="liczba procesów równoległych (domyślnie 1)"
    )
    parser.add_argument(
        "--out", type=Path,
        help="katalog na wyniki (domyślnie results, a z --smoke smoke_results)",
    )
    parser.add_argument(
        "--stage", choices=["prepare", "cv", "final", "all"], default="all",
        help="etap obliczeń (domyślnie all)",
    )
    parser.add_argument(
        "--smoke", action="store_true",
        help="szybka kontrola instalacji: kilka modeli, 2 foldy, bez testu",
    )
    args = parser.parse_args()
    if args.out is None:
        args.out = SMOKE_DIR if args.smoke else RESULTS_DIR
    if args.smoke and args.out.resolve() == RESULTS_DIR:
        parser.error("--smoke nadpisałby pełne wyniki w results; podaj inny katalog --out")
    if args.smoke and args.stage == "final":
        parser.error("--smoke nie dotyka testu, więc nie łączy się z --stage final")
    return args


def main():
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    # Ostrzeżenie pada przy każdym utworzeniu lub przesłaniu obiektu do innego procesu. Na
    # konsoli jest wyciszone (zmienna środowiskowa działa na procesy robocze), a z uczenia
    # modeli trafia do warnings.txt, bo evaluate_fold włącza wszystkie ostrzeżenia.
    message = "Class PassiveAggressiveClassifier"
    warnings.filterwarnings("ignore", message, FutureWarning)
    os.environ["PYTHONWARNINGS"] = f"ignore:{message}:FutureWarning"

    X, y = load_data()
    X_dev, X_test, y_dev, y_test = split_data(X, y)
    folds = outer_folds(X_dev, y_dev)
    configs = build_configs()
    check_configs(configs)

    save_csv(build_splits(X_dev, X_test, folds), args.out / "splits.csv", index=True)
    save_csv(build_data_stats(X, y, X_dev, y_dev, y_test), args.out / "data_stats.csv")
    save_csv(build_registry(configs), args.out / "registry.csv")
    save_csv(build_configs_table(configs), args.out / "configs.csv")

    n_classes = len({c.estimator_name for c in configs})
    print(f"Development: {len(X_dev)} próbek, klasy {class_counts(y_dev)}")
    print(f"Test:        {len(X_test)} próbek, klasy {class_counts(y_test)}")
    print(
        f"Rejestr:     {EXPECTED_API_CLASSES} klasy API, {n_classes} testowanych, "
        f"{len(configs)} konfiguracje, {sum(c.n_candidates for c in configs)} kandydatów"
    )

    if args.smoke:
        configs = [c for c in configs if c.name in SMOKE_CONFIGS]
        folds = folds[:SMOKE_FOLDS]
    if args.stage in ("cv", "all"):
        folds_table = run_cv(X_dev, y_dev, folds, configs, args.jobs, args.out)
        run_scaling(X_dev, y_dev, folds, args.out)
        ranking = build_ranking(folds_table, configs)
        save_csv(ranking, args.out / "ranking.csv")
        if not args.smoke:
            freeze_selection(ranking, args.out)
    print(f"Wyniki zapisano w {args.out}")

    if args.stage in ("final", "all") and not args.smoke:
        sys.exit("Etap final (ocena na teście) nie jest jeszcze zaimplementowany.")


if __name__ == "__main__":
    main()
