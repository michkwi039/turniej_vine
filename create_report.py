"""Tabele, wykresy i raport PDF na podstawie plików z katalogu results.

Najpierw uruchom benchmark.py. Analiza wstępna korzysta wyłącznie z development:
z części testowej do raportu trafiają tylko liczebności klas.
"""

import json
import platform
from datetime import datetime
from decimal import ROUND_HALF_UP, Decimal
from importlib.metadata import version
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Table,
    TableStyle,
)
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from benchmark import (
    CLASSES,
    EXCLUDED,
    INNER_SEED,
    INNER_SPLITS,
    MODEL_SEED,
    OUTER_REPEATS,
    OUTER_SEED,
    OUTER_SPLITS,
    RESULTS_DIR,
    ROOT,
    SCORING,
    SPLIT_SEED,
    TEST_TOP_N,
    load_data,
)

FIGURES_DIR = ROOT / "figures"
REPORT_PATH = ROOT / "Turniej_Wine_Nazwisko.pdf"

# Stałe kolory i znaczniki klas na wszystkich wykresach (zestaw czytelny też przy
# zaburzeniach widzenia barw).
CLASS_COLORS = ["#257de0", "#f47230", "#00b894"]
CLASS_MARKERS = ["o", "s", "^"]
DIVERGING = LinearSegmentedColormap.from_list(
    "blue_gray_red", ["#257de0", "#efefef", "#ec4647"]
)
SEQUENTIAL = LinearSegmentedColormap.from_list("blues", ["#f3f8fe", "#84b9f3", "#1b64be"])
INK, INK_SECONDARY, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

FIGURE_WIDTH_IN = 6.7  # szerokość kolumny tekstu, żeby czcionki nie były skalowane
TEXT_WIDTH = 17 * cm


def num(value, digits=2):
    """Liczba w polskim zapisie, z połówkami zaokrąglanymi w górę (2,775 -> 2,78)."""
    exact = Decimal(str(round(float(value), 10)))
    rounded = exact.quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP)
    return f"{rounded:f}".replace(".", ",").replace("-", "−")


def pct(value, digits=2):
    """Udział jako procent (albo różnica udziałów w punktach procentowych)."""
    return num(100 * value, digits)


def signed_pp(value):
    """Zmiana w punktach procentowych ze znakiem; zero bez znaku."""
    text = pct(value)
    return f"+{text}" if value > 0 and text != "0,00" else text.replace("−0,00", "0,00")


def by_class(series, digits=2):
    """Trzy wartości dla klas 0 / 1 / 2 rozdzielone ukośnikami."""
    return " / ".join(num(series[c], digits) for c in CLASSES)


# --- Dane -------------------------------------------------------------------


def load_development():
    """Cechy i etykiety development według zapisanego podziału."""
    splits = pd.read_csv(RESULTS_DIR / "splits.csv", index_col="sample_id")
    dev_ids = splits.index[splits["set"] == "development"]
    X, y = load_data()
    return X.loc[dev_ids], y.loc[dev_ids]


def load_stats():
    """Słownik (scope, subject, statistic) -> wartość z data_stats.csv."""
    stats = pd.read_csv(RESULTS_DIR / "data_stats.csv")
    return stats.set_index(["scope", "subject", "statistic"])["value"].to_dict()


def counts(stats, scope):
    return [int(stats[scope, f"class_{c}", "count"]) for c in CLASSES]


# --- Wykresy ----------------------------------------------------------------


def setup_matplotlib():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "text.color": INK,
            "axes.labelcolor": INK_SECONDARY,
            "axes.edgecolor": AXIS,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.axisbelow": True,
            "xtick.color": INK_SECONDARY,
            "ytick.color": INK_SECONDARY,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "legend.frameon": False,
        }
    )


def save_figure(fig, name):
    FIGURES_DIR.mkdir(exist_ok=True)
    path = FIGURES_DIR / name
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)
    return path


def plot_class_distribution(stats):
    fig, ax = plt.subplots(figsize=(FIGURE_WIDTH_IN, 2.7), layout="constrained")
    width = 0.13
    groups = [("development", "development"), ("test", "test")]
    for c in CLASSES:
        heights = [counts(stats, scope)[c] for scope, _ in groups]
        positions = np.arange(len(groups)) + (c - 1) * (width + 0.02)
        bars = ax.bar(positions, heights, width, color=CLASS_COLORS[c], label=f"klasa {c}")
        ax.bar_label(bars, padding=2, color=INK)
    ax.set_xticks(
        range(len(groups)),
        [f"{label} (n = {sum(counts(stats, scope))})" for scope, label in groups],
    )
    ax.tick_params(axis="x", length=0)
    ax.set_xlabel("Zbiór")
    ax.set_ylabel("Liczba próbek")
    ax.set_xlim(-0.5, len(groups) - 0.5)
    ax.margins(y=0.1)
    ax.legend(loc="upper right")
    return save_figure(fig, "rys1_rozklad_klas.png")


def plot_feature_boxplots(X_dev, y_dev):
    fig, axes = plt.subplots(4, 4, figsize=(FIGURE_WIDTH_IN, 7.4), layout="constrained")
    axes = axes.ravel()
    for ax, feature in zip(axes, X_dev.columns):
        boxes = ax.boxplot(
            [X_dev.loc[y_dev == c, feature] for c in CLASSES],
            tick_labels=[str(c) for c in CLASSES],
            widths=0.55,
            patch_artist=True,
            medianprops={"color": INK, "linewidth": 1.4},
            whiskerprops={"color": INK_SECONDARY, "linewidth": 0.8},
            capprops={"color": INK_SECONDARY, "linewidth": 0.8},
            boxprops={"linewidth": 0},
            flierprops={
                "marker": "o",
                "markersize": 3,
                "markerfacecolor": INK_SECONDARY,
                "markeredgecolor": "white",
                "markeredgewidth": 0.3,
            },
        )
        for box, color in zip(boxes["boxes"], CLASS_COLORS):
            box.set_facecolor(color)
        ax.set_title(feature.replace("_of_diluted_wines", "\n_of_diluted_wines"), fontsize=7.5)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))
        ax.tick_params(labelsize=7)
        ax.tick_params(axis="x", length=0)
        ax.grid(axis="y")
    for ax in axes[len(X_dev.columns) :]:
        ax.axis("off")
    axes[len(X_dev.columns)].legend(
        handles=[
            Line2D([], [], marker="s", linestyle="", markersize=8, color=color, label=f"klasa {c}")
            for c, color in zip(CLASSES, CLASS_COLORS)
        ],
        loc="center",
        fontsize=8,
    )
    fig.supxlabel("Klasa", fontsize=8, color=INK_SECONDARY)
    fig.supylabel(
        "Wartość cechy (oryginalna skala, osobna oś dla każdej cechy)",
        fontsize=8,
        color=INK_SECONDARY,
    )
    return save_figure(fig, "rys2_boxploty_cech.png")


def plot_correlation_heatmap(corr):
    fig, ax = plt.subplots(figsize=(FIGURE_WIDTH_IN, 5.6), layout="constrained")
    n = len(corr)
    lower = np.ma.masked_where(np.triu(np.ones((n, n), dtype=bool), k=1), corr.to_numpy())
    image = ax.imshow(lower, cmap=DIVERGING, vmin=-1, vmax=1)
    for i in range(n):
        for j in range(i + 1):
            ax.text(j, i, num(corr.iat[i, j]), ha="center", va="center", fontsize=6.5)
    ax.set_xticks(range(n), corr.columns, rotation=45, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(n), corr.columns)
    ax.set_xticks(np.arange(n + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(n + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5)
    ax.tick_params(which="both", length=0, labelsize=7)
    ax.spines[:].set_visible(False)
    ax.set_xlabel("Cecha")
    ax.set_ylabel("Cecha")
    bar = fig.colorbar(image, ax=ax, shrink=0.7, ticks=[-1, -0.5, 0, 0.5, 1])
    bar.ax.set_yticklabels(["−1", "−0,5", "0", "0,5", "1"])
    bar.set_label("Współczynnik korelacji Pearsona r", color=INK_SECONDARY)
    bar.outline.set_visible(False)
    return save_figure(fig, "rys3_korelacje.png")


def plot_pca(scores, y_dev, explained):
    fig, ax = plt.subplots(figsize=(5.2, 4.7), layout="constrained")
    for c in CLASSES:
        points = scores[(y_dev == c).to_numpy()]
        ax.scatter(
            points[:, 0], points[:, 1], s=34, color=CLASS_COLORS[c], marker=CLASS_MARKERS[c],
            edgecolors="white", linewidths=0.8, label=f"klasa {c} (n = {len(points)})",
        )
    ax.set_aspect("equal")
    ax.set_xlabel(f"PC1 ({num(100 * explained[0], 1)}% wariancji)")
    ax.set_ylabel(f"PC2 ({num(100 * explained[1], 1)}% wariancji)")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: num(v, 0)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: num(v, 0)))
    ax.grid()
    ax.legend(loc="lower left")
    return save_figure(fig, "rys4_pca_2d.png")


def plot_ranking(ranking, test_models):
    """Ranking CV; Dummy leży daleko poza zakresem osi, więc jest opisany słownie."""
    shown = ranking[ranking["config"] != "Dummy"]
    dummy = ranking[ranking["config"] == "Dummy"].iloc[0]
    positions = np.arange(len(shown))
    mean, sd = 100 * shown["tuned_f1_macro_mean"], 100 * shown["tuned_f1_macro_sd"]
    chosen = shown["config"].isin(test_models).to_numpy()
    threshold = mean.iloc[0] - sd.iloc[0]

    fig, ax = plt.subplots(figsize=(FIGURE_WIDTH_IN, 7.6), layout="constrained")
    for mask, color, label in [
        (chosen, CLASS_COLORS[0], "wybrane do testu"),
        (~chosen, "#8c8c8c", "pozostałe konfiguracje"),
    ]:
        ax.errorbar(
            mean[mask], positions[mask], xerr=sd[mask], fmt="o", color=color, markersize=5,
            elinewidth=1.3, markeredgecolor="white", markeredgewidth=0.6, label=label,
        )
    ax.axvline(threshold, color=INK_SECONDARY, linewidth=1, linestyle=(0, (6, 4)), zorder=0)
    ax.annotate(
        f"zwycięzca − 1 SD: {num(threshold, 1)}%", (threshold, -0.8),
        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7,
        color=INK_SECONDARY,
    )
    ax.set_yticks(positions, [f"{r}. {c}" for r, c in zip(shown["rank"], shown["config"])])
    ax.set_ylim(len(shown) - 0.2, -0.8)
    ax.tick_params(axis="y", length=0, labelsize=7)
    ax.set_xlabel(
        "Średnie F1 macro z 10 foldów [%], słupki ±1 SD. Oś nie zaczyna się od zera.\n"
        f"Poza zakresem: {dummy['rank']}. Dummy, {pct(dummy['tuned_f1_macro_mean'], 1)} ± "
        f"{pct(dummy['tuned_f1_macro_sd'], 1)}"
    )
    ax.set_ylabel("Konfiguracja (miejsce w rankingu)")
    ax.grid(axis="x")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 0.06))
    return save_figure(fig, "rys5_ranking_cv.png")


def plot_scaling(summary):
    models = list(dict.fromkeys(model for model, _ in summary.index))
    fig, ax = plt.subplots(figsize=(5.2, 3.0), layout="constrained")
    width = 0.2
    for offset, with_scaler, color, label in [
        (-0.11, False, "#8c8c8c", "bez skalowania"),
        (0.11, True, CLASS_COLORS[0], "ze StandardScaler"),
    ]:
        mean = [100 * summary.at[(m, with_scaler), "mean"] for m in models]
        sd = [100 * summary.at[(m, with_scaler), "std"] for m in models]
        positions = np.arange(len(models)) + offset
        ax.bar(positions, mean, width, color=color, label=label)
        ax.errorbar(positions, mean, yerr=sd, fmt="none", ecolor=INK, elinewidth=1, capsize=3)
        for x, m, s in zip(positions, mean, sd):
            ax.annotate(
                num(m, 1), (x, m + s), xytext=(0, 3), textcoords="offset points",
                ha="center", va="bottom",
            )
    ax.set_xticks(range(len(models)), models)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.5, len(models) - 0.5)
    ax.set_ylim(0, 112)
    ax.set_yticks(range(0, 101, 20))
    ax.set_xlabel("Model (te same parametry i foldy)")
    ax.set_ylabel("Średnie F1 macro [%], ±1 SD")
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5))
    return save_figure(fig, "rys7_skalowanie.png")


def plot_confusion(matrix, name):
    fig, ax = plt.subplots(figsize=(3.6, 3.1), layout="constrained")
    shares = matrix / matrix.sum(axis=1, keepdims=True)
    ax.imshow(shares, cmap=SEQUENTIAL, vmin=0, vmax=1)
    for i in CLASSES:
        for j in CLASSES:
            ax.text(
                j, i, f"{matrix[i, j]}\n({pct(shares[i, j], 1)}%)", ha="center", va="center",
                color="white" if shares[i, j] > 0.5 else INK,
            )
    ax.set_xticks(CLASSES)
    ax.set_yticks(CLASSES)
    ax.set_xticks(np.arange(4) - 0.5, minor=True)
    ax.set_yticks(np.arange(4) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="both", length=0)
    ax.spines[:].set_visible(False)
    ax.set_xlabel("Klasa przewidziana")
    ax.set_ylabel("Klasa prawdziwa")
    return save_figure(fig, name)


# --- Elementy raportu -------------------------------------------------------


def register_fonts():
    """DejaVu z pakietu matplotlib: standardowe czcionki reportlab nie mają polskich znaków."""
    fonts = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    for name in ["DejaVuSans", "DejaVuSans-Bold", "DejaVuSans-Oblique", "DejaVuSansMono"]:
        pdfmetrics.registerFont(TTFont(name, str(fonts / f"{name}.ttf")))
    pdfmetrics.registerFontFamily(
        "DejaVuSans",
        normal="DejaVuSans",
        bold="DejaVuSans-Bold",
        italic="DejaVuSans-Oblique",
        boldItalic="DejaVuSans-Bold",
    )


NAVY = colors.HexColor("#1f4e79")
STYLES = {
    "title": ParagraphStyle(
        "title", fontName="DejaVuSans-Bold", fontSize=17, leading=23, alignment=TA_CENTER
    ),
    "subtitle": ParagraphStyle(
        "subtitle", fontName="DejaVuSans", fontSize=11, leading=16, alignment=TA_CENTER,
        spaceAfter=16,
    ),
    "h1": ParagraphStyle(
        "h1", fontName="DejaVuSans-Bold", fontSize=14, leading=19, textColor=NAVY,
        spaceBefore=12, spaceAfter=6, keepWithNext=1,
    ),
    "h2": ParagraphStyle(
        "h2", fontName="DejaVuSans-Bold", fontSize=10.5, leading=15, textColor=NAVY,
        spaceBefore=8, spaceAfter=3, keepWithNext=1,
    ),
    "body": ParagraphStyle(
        "body", fontName="DejaVuSans", fontSize=9, leading=13.5, alignment=TA_JUSTIFY,
        spaceAfter=6,
    ),
    "bullet": ParagraphStyle(
        "bullet", fontName="DejaVuSans", fontSize=9, leading=13.5, leftIndent=14,
        bulletIndent=3, spaceAfter=3,
    ),
    "cell": ParagraphStyle("cell", fontName="DejaVuSans", fontSize=6.8, leading=9),
    "cell_header": ParagraphStyle(
        "cell_header", fontName="DejaVuSans-Bold", fontSize=6.8, leading=9
    ),
    "caption": ParagraphStyle(
        "caption", fontName="DejaVuSans", fontSize=8, leading=11.5, alignment=TA_CENTER,
        spaceBefore=4, spaceAfter=12,
    ),
}


def paragraph(text, style="body"):
    return Paragraph(text, STYLES[style])


def code(text):
    return f'<font name="DejaVuSansMono">{text}</font>'


def data_table(header, rows, col_widths, caption, compact=False):
    """Tabela: pierwsza kolumna to nazwy, pozostałe to liczby.

    Wersja zwarta mieści 42 konfiguracje na jednej stronie.
    """
    size, padding = (7, 1.1) if compact else (8, 2.5)
    name_font = "DejaVuSans" if compact else "DejaVuSansMono"
    table = Table([header, *rows], colWidths=col_widths, repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("FONT", (0, 0), (-1, 0), "DejaVuSans-Bold", size),
                ("FONT", (0, 1), (0, -1), name_font, size),
                ("FONT", (1, 1), (-1, -1), "DejaVuSans", size),
                ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
                ("LINEABOVE", (0, 0), (-1, 0), 1, colors.black),
                ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.black),
                ("LINEBELOW", (0, -1), (-1, -1), 1, colors.black),
                ("TOPPADDING", (0, 0), (-1, -1), padding),
                ("BOTTOMPADDING", (0, 0), (-1, -1), padding),
            ]
        )
    )
    return KeepTogether([table, paragraph(caption, "caption")])


def bullets(items):
    return [Paragraph(item, STYLES["bullet"], bulletText="•") for item in items]


def text_table(header, rows, col_widths, caption):
    """Długa tabela tekstowa: zawija wiersze w komórkach i dzieli się między strony."""
    cells = [[paragraph(h, "cell_header") for h in header]]
    cells += [[paragraph(str(value), "cell") for value in row] for row in rows]
    table = Table(cells, colWidths=col_widths, repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LINEABOVE", (0, 0), (-1, 0), 1, colors.black),
                ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.black),
                ("LINEBELOW", (0, 1), (-1, -2), 0.25, colors.HexColor(AXIS)),
                ("LINEBELOW", (0, -1), (-1, -1), 1, colors.black),
                ("LEFTPADDING", (0, 0), (-1, -1), 3),
                ("RIGHTPADDING", (0, 0), (-1, -1), 3),
                ("TOPPADDING", (0, 0), (-1, -1), 1.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
            ]
        )
    )
    return [table, paragraph(caption, "caption")]


def figure(path, caption, width=TEXT_WIDTH):
    image = Image(str(path))
    image.drawHeight *= width / image.drawWidth
    image.drawWidth = width
    return KeepTogether([image, paragraph(caption, "caption")])


def draw_page_number(canvas, doc):
    canvas.saveState()
    canvas.setFont("DejaVuSans", 8)
    canvas.setFillColor(colors.HexColor(INK_SECONDARY))
    canvas.drawCentredString(A4[0] / 2, 1.1 * cm, str(doc.page))
    canvas.restoreState()


# --- Sekcja 1: dane i analiza wstępna ---------------------------------------


def build_section_1(X_dev, y_dev, stats):
    features = list(X_dev.columns)
    n_dev, n_test = sum(counts(stats, "development")), sum(counts(stats, "test"))

    def feature_stat(feature, statistic):
        return stats["development", feature, statistic]

    def shares(scope):
        c = counts(stats, scope)
        return " / ".join(num(100 * x / sum(c), 1) for x in c)

    # Korelacje: na całym development oraz po odjęciu średnich klas.
    corr = X_dev.corr()
    within = (X_dev - X_dev.groupby(y_dev).transform("mean")).corr()
    pairs = corr.where(np.tril(np.ones(corr.shape, dtype=bool), k=-1)).stack()
    strong = int((pairs.abs() > 0.7).sum())
    od280 = "od280/od315_of_diluted_wines"

    # Skalowanie i PCA są dopasowane wyłącznie na development.
    pca = make_pipeline(StandardScaler(), PCA(n_components=2)).fit(X_dev)
    explained = pca[-1].explained_variance_ratio_
    explained_raw = PCA(n_components=2).fit(X_dev).explained_variance_ratio_
    proline_share = X_dev["proline"].var() / X_dev.var().sum()
    medians = X_dev.groupby(y_dev).median()

    fig1 = plot_class_distribution(stats)
    fig2 = plot_feature_boxplots(X_dev, y_dev)
    fig3 = plot_correlation_heatmap(corr)
    fig4 = plot_pca(pca.transform(X_dev), y_dev, explained)

    all_counts = counts(stats, "all")
    return [
        paragraph("1. Dane i analiza wstępna", "h1"),
        paragraph("1.1. Zbiór i podział", "h2"),
        paragraph(
            f"Zbiór Wine ({code('sklearn.datasets.load_wine')}) zawiera "
            f"{int(stats['all', 'dataset', 'n_samples'])} próbek, "
            f"{int(stats['all', 'dataset', 'n_features'])} cech liczbowych i "
            f"{int(stats['all', 'dataset', 'n_classes'])} klasy o liczebnościach "
            f"{all_counts[0]}, {all_counts[1]} i {all_counts[2]}. Klasy oznaczają pochodzenie "
            "od odmian winorośli, a nie ocenę jakości wina."
        ),
        paragraph(
            "Podział na development i test wykonano raz, ze stratyfikacją "
            f"({code('test_size=0.2, stratify=y, random_state=42')}), a indeksy zapisano w "
            f"{code('results/splits.csv')}. Część development ma {n_dev} próbki, a test {n_test} "
            "próbek. Rysunek 1 pokazuje, że proporcje klas w obu częściach są zbliżone. "
            "Na całym zbiorze sprawdzono tylko braki, duplikaty i liczebności klas. Statystyki "
            "cech, korelacje i PCA policzono wyłącznie na development, żeby test pozostał "
            "nietknięty do końcowej oceny."
        ),
        figure(
            fig1,
            "<b>Rysunek 1.</b> Rozkład klas w development i w teście. Udziały klas 0 / 1 / 2 "
            f"wynoszą {shares('development')}% w development i {shares('test')}% w teście, "
            "więc stratyfikacja zachowała proporcje.",
        ),
        paragraph("1.2. Jakość danych i przygotowanie", "h2"),
        paragraph(
            f"Liczba brakujących wartości w zbiorze: "
            f"{int(stats['all', 'dataset', 'missing_values'])}. Liczba powtórzonych wierszy cech: "
            f"{int(stats['all', 'dataset', 'duplicate_rows'])}. Na tej podstawie przyjęto trzy "
            "decyzje:"
        ),
        paragraph(
            "<b>Brak imputacji.</b> Nie ma brakujących wartości, więc nie ma czego uzupełniać."
        ),
        paragraph(
            "<b>Brak usuwania obserwacji.</b> Nie ma duplikatów. Punkty poza wąsami na rysunku 2 "
            "to wartości nietypowe na tle swojej klasy, ale nie ma podstaw, by uznać je za błędy "
            "pomiaru. Ich usunięcie zmniejszyłoby i tak małą próbę i mogłoby sztucznie ułatwić "
            "zadanie."
        ),
        paragraph(
            f"<b>Brak selekcji cech.</b> Cech jest tylko {len(features)}, a wszystkie modele mają "
            "być porównane na tym samym wejściu. Selekcja byłaby dodatkowym krokiem uczenia, "
            "który trzeba by dopasowywać osobno w każdym foldzie, i mogłaby faworyzować "
            "wybrane rodziny modeli."
        ),
        paragraph("1.3. Statystyki opisowe i skala cech", "h2"),
        paragraph(
            "Tabele 1 i 2 podają statystyki każdej cechy w oryginalnych jednostkach. Odchylenie "
            f"standardowe policzono z {code('ddof=1')}."
        ),
        data_table(
            ["Cecha", "Średnia", "SD", "Minimum", "Maksimum"],
            [
                [f, *(num(feature_stat(f, s)) for s in ("mean", "sd", "min", "max"))]
                for f in features
            ],
            [6.2 * cm] + [2.4 * cm] * 4,
            f"<b>Tabela 1.</b> Statystyki opisowe cech w części development (n = {n_dev}).",
        ),
        data_table(
            ["Cecha", "Q1", "Mediana", "Q3"],
            [[f, *(num(feature_stat(f, s)) for s in ("q1", "median", "q3"))] for f in features],
            [6.2 * cm] + [2.4 * cm] * 3,
            f"<b>Tabela 2.</b> Kwartyle cech w części development (n = {n_dev}).",
        ),
        paragraph(
            f"Cechy mają bardzo różne skale. {code('proline')} przyjmuje wartości od "
            f"{num(feature_stat('proline', 'min'), 0)} do {num(feature_stat('proline', 'max'), 0)} "
            f"(SD {num(feature_stat('proline', 'sd'), 1)}), a {code('hue')} od "
            f"{num(feature_stat('hue', 'min'))} do {num(feature_stat('hue', 'max'))} "
            f"(SD {num(feature_stat('hue', 'sd'))}). Na {code('proline')} przypada "
            f"{num(100 * proline_share, 1)}% sumy wariancji wszystkich cech i taki sam udział ma ona "
            "w średnim kwadracie odległości euklidesowej między próbkami. Bez skalowania modele "
            "oparte na odległości (np. KNN, SVC z jądrem RBF) praktycznie porównywałyby więc "
            "próbki według jednej cechy. Skala wpływa też na modele liniowe z regularyzacją, bo "
            "kara zależy od wielkości współczynników. Drzewa dzielą dane progami na pojedynczych "
            f"cechach, więc standaryzacja nie jest im potrzebna. {code('StandardScaler')} jest "
            f"częścią {code('Pipeline')} i jest dopasowywany tylko na danych treningowych "
            "danego foldu (punkt 3.3)."
        ),
        paragraph(
            f"Na rysunku 2 klasy najwyraźniej różnią się pod względem {code('flavanoids')} "
            f"(mediany klas 0 / 1 / 2: {by_class(medians['flavanoids'])}), "
            f"{code('color_intensity')} ({by_class(medians['color_intensity'])}) oraz "
            f"{code('proline')} ({by_class(medians['proline'], 1)}). W każdej cesze zakresy "
            "co najmniej dwóch klas zachodzą na siebie, więc żadna pojedyncza cecha nie rozdziela "
            "wszystkich trzech klas."
        ),
        figure(
            fig2,
            "<b>Rysunek 2.</b> Rozkłady 13 cech w klasach (development). Pudełko obejmuje "
            "Q1–Q3, linia to mediana, wąsy sięgają do 1,5 rozstępu ćwiartkowego, a punkty to "
            "wartości poza wąsami. Klasy różnią się położeniem wielu cech, ale zakresy "
            "częściowo się pokrywają.",
        ),
        paragraph("1.4. Korelacje", "h2"),
        paragraph(
            f"Najsilniej skorelowane są {code('total_phenols')} i {code('flavanoids')} "
            f"(r = {num(corr.at['total_phenols', 'flavanoids'])}) oraz {code('flavanoids')} i "
            f"{code(od280)} (r = {num(corr.at['flavanoids', od280])}). Są to jedyne "
            f"{strong} z {len(pairs)} par, dla których |r| przekracza 0,7. Najsilniejszą "
            f"korelację ujemną mają {code('malic_acid')} i {code('hue')} "
            f"(r = {num(corr.at['malic_acid', 'hue'])}). Część cech powiela więc "
            "informację, ale żadna para nie jest całkowicie redundantna."
        ),
        paragraph(
            "Korelacja nie oznacza związku przyczynowego. Dobrze widać to na parze "
            f"{code('alcohol')} i {code('proline')}: na całym development r = "
            f"{num(corr.at['alcohol', 'proline'])}, ale po odjęciu średnich klas zostaje tylko "
            f"r = {num(within.at['alcohol', 'proline'])}. Zależność odzwierciedla więc głównie "
            "różnice między klasami (klasa 0 ma wysokie wartości obu cech), a sam współczynnik nic "
            "nie mówi o wpływie jednej cechy na drugą. Dla pary "
            f"{code('total_phenols')} i {code('flavanoids')} korelacja wewnątrz klas pozostaje "
            f"wysoka (r = {num(within.at['total_phenols', 'flavanoids'])}), co jest zgodne z tym, że "
            "flawonoidy należą do fenoli. Również to nie jest dowodem przyczynowości."
        ),
        figure(
            fig3,
            "<b>Rysunek 3.</b> Macierz korelacji Pearsona 13 cech (development, dolny trójkąt). "
            f"Najsilniejszy blok dodatnich korelacji tworzą {code('total_phenols')}, "
            f"{code('flavanoids')} i {code(od280)}.",
            width=16 * cm,
        ),
        paragraph("1.5. PCA jako wizualizacja", "h2"),
        paragraph(
            "PCA wykonano po standaryzacji, a oba kroki dopasowano wyłącznie na development. "
            f"Dwie pierwsze składowe wyjaśniają {num(100 * explained[0], 1)}% i "
            f"{num(100 * explained[1], 1)}% wariancji, razem {num(100 * explained.sum(), 1)}%. "
            "Na rysunku 4 próbki tworzą trzy skupienia odpowiadające klasom, z nielicznymi "
            "próbkami na granicach klasy 1 z pozostałymi. Sugeruje to, że już proste modele mogą "
            "dobrze radzić sobie z tym zadaniem, ale rozstrzygnie to dopiero walidacja krzyżowa. "
            f"Rzut pomija {num(100 * (1 - explained.sum()), 1)}% wariancji, więc nakładanie się "
            "punktów w 2D nie musi oznaczać, że klasy nakładają się w 13 wymiarach."
        ),
        paragraph(
            "PCA służy tu wyłącznie do wizualizacji. Klasyfikatory uczą się na wszystkich 13 "
            "cechach. Bez standaryzacji pierwsza składowa wyjaśniałaby "
            f"{num(100 * explained_raw[0], 1)}% wariancji i niemal pokrywała się z "
            f"{code('proline')}, co potwierdza obserwację z punktu 1.3."
        ),
        figure(
            fig4,
            "<b>Rysunek 4.</b> Projekcja PCA 2D części development, wyłącznie wizualizacja. "
            "Klasy 0 i 2 leżą po przeciwnych stronach PC1, a klasa 1 oddziela się od nich głównie "
            "wzdłuż PC2.",
            width=13 * cm,
        ),
    ]


# --- Sekcja 3: klasyfikatory i protokół -------------------------------------


def build_section_3(registry, configs, stats, frozen):
    frozen_at = datetime.fromisoformat(frozen["frozen_at"])
    n_dev, n_test = sum(counts(stats, "development")), sum(counts(stats, "test"))
    n_excluded = int((registry["status"] == EXCLUDED).sum())
    n_tested = len(registry) - n_excluded
    per_class = configs["estimator"].value_counts()
    n_candidates = int(configs["n_candidates"].sum())
    n_folds = OUTER_SPLITS * OUTER_REPEATS
    # Na fold: model bazowy, każdy kandydat na foldach wewnętrznych i końcowe dopasowanie.
    n_fits = n_folds * (2 * len(configs) + INNER_SPLITS * n_candidates)

    return [
        paragraph("3. Klasyfikatory i protokół", "h1"),
        paragraph("3.1. Rejestr klas", "h2"),
        paragraph(
            f"Rejestr zbudowano funkcją {code('all_estimators(type_filter="classifier")')} z "
            f"scikit-learn {version('scikit-learn')}. Zwraca ona {len(registry)} klasy. "
            f"Przetestowano {n_tested} z nich w {len(configs)} konfiguracjach, a {n_excluded} jest "
            f"poza rankingiem, bo dotyczą innego typu zadania albo powielają strojenie wykonywane "
            f"przez {code('GridSearchCV')}. {code('SVC')} ma {per_class['SVC']} konfiguracje, "
            f"{code('NuSVC')} {per_class['NuSVC']}, a pozostałe klasy po jednej. Tabela 4 podaje "
            f"status i uzasadnienie każdej klasy (plik {code('results/registry.csv')})."
        ),
        *text_table(
            ["Klasa API", "Status", "Uzasadnienie"],
            [
                [code(r["class"]), r["status"], r["justification"]]
                for r in registry.to_dict("records")
            ],
            [4.9 * cm, 2.4 * cm, 9.7 * cm],
            f"<b>Tabela 4.</b> Rejestr {len(registry)} klas klasyfikatorów scikit-learn "
            f"{version('scikit-learn')}.",
        ),
        paragraph(
            f"{len(configs)} pozycje turnieju to nie {len(configs)} niezależne rodziny algorytmów. "
            f"Sześć konfiguracji to warianty SVM z różnymi jądrami, a {code('LinearSVC')} i "
            f"{code('SGD')} to kolejne liniowe SVM. {code('OneVsOne')}, "
            f"{code('OneVsRest')}, {code('OutputCode')} i {code('SelfTraining')} opakowują tę samą "
            f"regresję logistyczną, która jest też składnikiem {code('Stacking')} i "
            f"{code('Voting')}. {code('BernoulliNB')}, {code('MultinomialNB')}, "
            f"{code('ComplementNB')} i {code('CategoricalNB')} są wariantami dydaktycznymi, bo ich "
            "założenia nie pasują do ciągłych pomiarów chemicznych. Liczba wierszy nie jest więc "
            "miarą różnorodności."
        ),
        paragraph("3.2. Model bazowy i strojony", "h2"),
        paragraph(
            "<b>Model bazowy</b> to jawna konfiguracja z rejestru przed strojeniem, razem z "
            "przygotowaniem danych i ustawieniami technicznymi. Nie zawsze są to ustawienia "
            f"domyślne biblioteki. Na przykład {code('RadiusNeighbors')} ma promień 4 zamiast 1, "
            "bo po standaryzacji 13 cech w domyślnym promieniu zwykle nie ma żadnych sąsiadów. "
            f"<b>Model strojony</b> to ten sam {code('Pipeline')} umieszczony w "
            f"{code('GridSearchCV')}. Ustawienia bazowe są zawsze jednym z punktów siatki, więc "
            "różnica między wersjami wynika wyłącznie z wyboru parametrów."
        ),
        paragraph(
            f"Tabela 5 zawiera wszystkie konfiguracje. Łącznie siatki mają {n_candidates} "
            f"kandydatów i zostały ustalone przed obejrzeniem wyników. {code('Dummy')} ma celowo "
            "jednego kandydata, bo jako punkt odniesienia nie powinien być strojony. Uzasadnienie "
            "wyboru każdej konfiguracji i pełne ustawienia modeli bazowych są w "
            f"{code('results/configs.csv')}."
        ),
        *text_table(
            ["Nazwa", "Estymator", "Preprocessing", "Siatka parametrów", "Kandydaci"],
            [
                [
                    r["config"],
                    code(r["estimator"]),
                    # Metoda kwantyli to szczegół techniczny; zostaje w configs.csv.
                    r["preprocessing"]
                    .replace(", quantile_method='averaged_inverted_cdf'", "")
                    .replace("KBinsDiscretizer(", "KBinsDiscretizer<br/>("),
                    code(r["grid"].replace("; ", ";<br/>")),
                    r["n_candidates"],
                ]
                for r in configs.to_dict("records")
            ],
            [2.8 * cm, 4.6 * cm, 3.3 * cm, 4.55 * cm, 1.75 * cm],
            f"<b>Tabela 5.</b> {len(configs)} konfiguracje i ich siatki parametrów (razem "
            f"{n_candidates} kandydatów).",
        ),
        paragraph("3.3. Pipeline i ochrona przed przeciekiem", "h2"),
        paragraph(
            "Przeciek powstaje, gdy informacja z danych oceniających trafia do uczenia, na przykład "
            "przez średnią i SD policzone przed podziałem na foldy. Dlatego każda transformacja "
            f"jest krokiem {code('Pipeline')}, który {code('GridSearchCV')} dopasowuje od nowa "
            "wyłącznie na części treningowej danego podziału, także wewnętrznego. Foldy "
            "walidacyjne i test są tylko przekształcane gotową transformacją. W szczególności:"
        ),
        *bullets(
            [
                f"modele zależne od skali mają {code('StandardScaler')}, a drzewa, ich zespoły i "
                f"{code('GaussianNB')} dostają surowe cechy,",
                f"{code('MultinomialNB')} i {code('ComplementNB')} wymagają wartości nieujemnych, "
                f"więc używają {code('MinMaxScaler(clip=True)')}: bez obcięcia próbka walidacyjna "
                "poniżej minimum treningowego dałaby wartość ujemną,",
                f"{code('CategoricalNB')} dostaje cechy podzielone na przedziały, których granice "
                "też są wyznaczane na treningu,",
                f"w {code('Calibrated')}, {code('Stacking')} i {code('Voting')} skalowanie jest "
                "wewnątrz modeli bazowych, bo kalibracja i stacking same dzielą dane na foldy,",
                "modele półnadzorowane uczą się na treningu z kompletem etykiet i nie dostają cech "
                f"próbek walidacyjnych. {code('SelfTraining')} sprowadza się wtedy do "
                "opakowanej regresji logistycznej, więc jest demonstracją API, a nie oceną korzyści z danych "
                "nieetykietowanych.",
            ]
        ),
        paragraph("3.4. Protokół oceny", "h2"),
        *bullets(
            [
                f"<b>Test odłożony:</b> {n_test} próbek, {code(f'random_state={SPLIT_SEED}')}. Nie "
                "bierze udziału w strojeniu ani w wyborze modelu.",
                f"<b>Zewnętrzna CV:</b> {code('RepeatedStratifiedKFold')}, {OUTER_SPLITS} foldów × "
                f"{OUTER_REPEATS} powtórzenia, {code(f'random_state={OUTER_SEED}')}. Trening ma 113 "
                "lub 114 próbek, a walidacja 29 lub 28. Foldy są identyczne dla wszystkich "
                "konfiguracji oraz dla modeli bazowych i strojonych.",
                f"<b>Wewnętrzna CV:</b> {code('StratifiedKFold')}, {INNER_SPLITS} foldy z "
                f"przemieszaniem, {code(f'random_state={INNER_SEED}')}. {code('GridSearchCV')} "
                f"wybiera parametry według {code(f'scoring="{SCORING}"')}, po czym dopasowuje "
                "wybrany wariant na całym treningu zewnętrznym.",
                f"<b>Losowość modeli:</b> {code(f'random_state={MODEL_SEED}')} wszędzie, gdzie model "
                "ma ten parametr. To jedna inicjalizacja, więc jej wpływu na wynik nie badano.",
                f"<b>Skala obliczeń:</b> {n_folds} foldów × (2 × {len(configs)} + {INNER_SPLITS} × "
                f"{n_candidates}) = {n_fits} dopasowań.",
            ]
        ),
        paragraph(
            "Zagnieżdżenie oddziela dobór parametrów od oceny: fold zewnętrzny nie uczestniczy w "
            "strojeniu modelu, który ocenia. Nie usuwa to jednak optymizmu wynikającego z wybrania "
            f"najlepszego z {len(configs)} wyników, a foldy współdzielą próbki, więc nie są "
            "niezależne."
        ),
        paragraph("3.5. Ranking i zamrożenie wyboru", "h2"),
        paragraph(
            "Ranking powstaje z wyników modeli strojonych. O kolejności decyduje średnie F1 macro z "
            f"{n_folds} foldów zewnętrznych, przy remisie średnia accuracy, a na końcu nazwa "
            "konfiguracji (alfabetycznie). Średnie są przed sortowaniem zaokrąglane do 10 miejsc "
            "po przecinku, żeby o remisie nie decydował błąd zmiennoprzecinkowy. Zwycięzca i lista "
            "modeli do oceny na teście są zapisywane w "
            f"{code('results/frozen_selection.json')} przed uruchomieniem testu, a kolejne "
            "uruchomienia nie mogą tego pliku nadpisać."
        ),
        paragraph(
            f"Wybór zamrożono {frozen_at:%d.%m.%Y} o godz. {frozen_at:%H:%M}. Zwycięzcą jest "
            f"{code(frozen['winner'])}, a do testu trafia {TEST_TOP_N} najlepszych konfiguracji oraz "
            f"dwa punkty odniesienia: {code('LogisticRegression')} jako prosty model i "
            f"{code('Dummy')}. Kolejność na teście jest kolejnością z rankingu CV: "
            f"{', '.join(frozen['test_models'])}."
        ),
        paragraph("3.6. Model końcowy", "h2"),
        paragraph(
            f"Po zamrożeniu wyboru parametry są strojone ponownie na wszystkich {n_dev} próbkach "
            "development z 5-krotną CV, a model jest dopasowywany na całym development. Następnie "
            f"jest oceniany jeden raz na {n_test} próbkach testu. Wynik testu nie zmienia "
            "zwycięzcy, siatek ani kolejności modeli."
        ),
        paragraph("3.7. Odtwarzalność", "h2"),
        paragraph(
            f"Użyto Pythona {platform.python_version()}, scikit-learn {version('scikit-learn')}, "
            f"numpy {version('numpy')} i pandas {version('pandas')}; pełna lista wersji jest w "
            f"{code('requirements.txt')}. Każde dopasowanie działa na jednym wątku, a "
            f"{code('--jobs')} zrównolegla tylko pary (konfiguracja, fold), więc liczba procesów "
            f"nie zmienia wyników. Wyniki odtwarzają polecenia {code('python benchmark.py --jobs 4')} "
            f"i {code('python create_report.py')}, a instalację szybko sprawdza "
            f"{code('python benchmark.py --smoke --out smoke_results')}. Pliki CSV trafiają do "
            f"{code('results/')}, a wykresy do {code('figures/')}."
        ),
    ]


# --- Sekcja 4: porównanie wyników -------------------------------------------


def build_section_4(ranking, folds, predictions, frozen):
    f1, sd = ranking["tuned_f1_macro_mean"], ranking["tuned_f1_macro_sd"]
    by_name = ranking.set_index("config")
    winner, second = ranking["config"].iloc[0], ranking["config"].iloc[1]
    dummy = by_name.loc["Dummy"]

    within_sd = ranking["config"][f1 >= f1[0] - sd[0]].tolist()
    errors = (
        predictions[predictions["y_true"] != predictions["y_pred"]].groupby("config").size()
    )
    per_fold = folds.pivot(index="fold", columns="config", values="tuned_f1_macro")
    same_folds = int(np.isclose(per_fold[winner], per_fold[second]).sum())

    # Remis na ostatnim miejscu listy do testu, rozstrzygnięty nazwą.
    last = ranking.iloc[TEST_TOP_N - 1]
    tied = ranking["config"][
        (f1 == last["tuned_f1_macro_mean"])
        & (ranking["tuned_accuracy_mean"] == last["tuned_accuracy_mean"])
    ].tolist()

    # Tezy z tekstu: jeśli wyniki się zmienią, raport się nie zbuduje.
    assert winner == frozen["winner"]
    assert "LogisticRegression" in within_sd
    weakest = ["BernoulliNB", "DecisionTree", "ComplementNB", "ExtraTree"]
    assert ranking["config"].iloc[-5:].tolist() == [*weakest, "Dummy"]
    assert all(f1[0] - by_name.at[c, "tuned_f1_macro_mean"] > by_name.at[c, "tuned_f1_macro_sd"]
               for c in weakest)
    assert tied == ["ExtraTrees", "OneVsRest", "RandomForest"]

    # Środek stawki: poza zasięgiem 1 SD od zwycięzcy, ale przed najsłabszą grupą.
    middle = ranking[
        ~ranking["config"].isin(within_sd) & ~ranking["config"].isin([*weakest, "Dummy"])
    ]
    middle_loss = f1[0] - middle["tuned_f1_macro_mean"]
    # O ile strata do zwycięzcy przekracza własne SD konfiguracji.
    excess = (f1[0] - by_name["tuned_f1_macro_mean"] - by_name["tuned_f1_macro_sd"])
    assert excess[middle["config"]].max() < 0.01 < 0.025 < excess[weakest].min()

    def f1_of(config):
        return pct(by_name.at[config, "tuned_f1_macro_mean"], 1)

    return [
        paragraph("4. Porównanie wyników", "h1"),
        paragraph("4.1. Metryki", "h2"),
        *bullets(
            [
                "<b>Accuracy:</b> odsetek trafnych odpowiedzi.",
                "<b>Precision macro:</b> dla każdej klasy udział trafnych wśród próbek "
                "przypisanych do tej klasy, uśredniony po klasach z równymi wagami.",
                "<b>Recall macro:</b> dla każdej klasy udział jej próbek rozpoznanych poprawnie, "
                "uśredniony po klasach z równymi wagami.",
                "<b>F1 macro:</b> średnia harmoniczna precision i recall liczona osobno dla każdej "
                "klasy, a dopiero potem uśredniona z równymi wagami.",
            ]
        ),
        paragraph(
            "F1 macro nie jest na ogół średnią harmoniczną precision macro i recall macro, bo "
            "kolejność uśredniania ma znaczenie. Przykład: jeśli klasa A ma precision 1 i recall "
            "0,5, a klasa B odwrotnie, to obie mają F1 równe 0,67 i tyle wynosi F1 macro. "
            "Precision macro i recall macro są wtedy równe 0,75, a ich średnia harmoniczna też "
            "0,75."
        ),
        paragraph(
            "Accuracy waży klasy ich liczebnością, a F1 macro traktuje je jednakowo i karze za "
            f"pominięcie którejkolwiek. Najlepiej widać to na {code('Dummy')}, który zawsze "
            f"przewiduje najczęstszą klasę: accuracy wynosi {pct(dummy['tuned_accuracy_mean'], 1)}%, "
            f"ale F1 dwóch pominiętych klas to 0, więc F1 macro spada do "
            f"{pct(dummy['tuned_f1_macro_mean'], 1)}%. Dla dobrych modeli obie metryki są prawie "
            "równe, bo klasy są dość zrównoważone, a błędów jest mało."
        ),
        paragraph("4.2. Wyniki walidacji krzyżowej", "h2"),
        paragraph(
            f"Tabela 6 i rysunek 5 pokazują wyniki modeli strojonych w kolejności rankingu. Wygrywa "
            f"{code(winner)} ze średnim F1 macro {pct(f1[0], 1)}% (SD {pct(sd[0], 1)} pp)."
        ),
        data_table(
            ["Model", "Accuracy [%]", "Precision macro [%]", "Recall macro [%]", "F1 macro [%]",
             "SD F1 [pp]"],
            [
                [
                    f"{r['rank']}. {r['config']}",
                    *(pct(r[f"tuned_{m}_mean"])
                      for m in ("accuracy", "precision_macro", "recall_macro", "f1_macro")),
                    pct(r["tuned_f1_macro_sd"]),
                ]
                for r in ranking.to_dict("records")
            ],
            [4.4 * cm, 2.2 * cm, 3.2 * cm, 2.7 * cm, 2.4 * cm, 2.1 * cm],
            f"<b>Tabela 6.</b> Wyniki zewnętrznej CV modeli strojonych: średnie z {len(per_fold)} "
            f"foldów, SD z {code('ddof=1')}. SD pozostałych metryk są w "
            f"{code('results/ranking.csv')}.",
            compact=True,
        ),
        paragraph("4.3. Które różnice są duże", "h2"),
        paragraph(
            "<b>Czołówka jest nierozróżnialna.</b> "
            f"{len(within_sd)} z {len(ranking)} konfiguracji ma średnie F1 macro nie niższe niż "
            f"wynik zwycięzcy minus 1 SD ({pct(f1[0] - sd[0], 1)}%), w tym {code('LogisticRegression')} "
            f"({f1_of('LogisticRegression')}%). Fold walidacyjny ma 28 lub 29 próbek, więc jedna "
            f"pomyłka zmienia w nim accuracy o około 3,5 pp. {code(winner)} myli się "
            f"{errors[winner]} razy na 284 predykcje, {code(second)} {errors[second]} razy, a "
            f"{code('LogisticRegression')} {errors['LogisticRegression']} razy. W {same_folds} z "
            f"{len(per_fold)} foldów dwa pierwsze modele mają identyczne F1 macro. Przewaga lidera "
            "to pojedyncze próbki, a nie dowód, że model jest lepszy."
        ),
        paragraph(
            f"<b>Środek stawki</b> to miejsca {middle['rank'].min()}–{middle['rank'].max()}. Te "
            f"konfiguracje tracą do zwycięzcy {pct(middle_loss.min(), 1)}–{pct(middle_loss.max(), 1)} "
            f"pp przy własnym SD {pct(middle['tuned_f1_macro_sd'].min(), 1)}–"
            f"{pct(middle['tuned_f1_macro_sd'].max(), 1)} pp. Strata przekracza własne SD najwyżej "
            f"o {pct(excess[middle['config']].max(), 1)} pp, więc jest porównywalna ze zmiennością "
            "foldów i na tych danych nie da się jej pewnie ocenić."
        ),
        paragraph(
            f"<b>Wyraźnie słabsze są:</b> {code('ExtraTree')} ({f1_of('ExtraTree')}%), "
            f"{code('ComplementNB')} ({f1_of('ComplementNB')}%), {code('DecisionTree')} "
            f"({f1_of('DecisionTree')}%) i {code('BernoulliNB')} ({f1_of('BernoulliNB')}%). Ich "
            f"strata do zwycięzcy przekracza własne SD o {pct(excess[weakest].min(), 1)}–"
            f"{pct(excess[weakest].max(), 1)} pp. Pojedyncze drzewa są też "
            f"najbardziej niestabilne (SD {pct(by_name.at['ExtraTree', 'tuned_f1_macro_sd'], 1)} i "
            f"{pct(by_name.at['DecisionTree', 'tuned_f1_macro_sd'], 1)} pp), a uśrednienie wielu "
            f"drzew w {code('ExtraTrees')} i {code('RandomForest')} daje {f1_of('ExtraTrees')}%. "
            f"{code('BernoulliNB')} widzi tylko, czy cecha jest powyżej średniej, więc traci "
            f"informację. {code('ComplementNB')} i {code('MultinomialNB')} dostają te same dane i "
            "oba są modelami zliczeń, a mimo to drugi ma "
            f"{f1_of('MultinomialNB')}%, więc samo to założenie nie tłumaczy słabego wyniku "
            f"pierwszego; przyczyny nie badano. {code('Dummy')} "
            "potwierdza, że wszystkie modele nauczyły się znacznie więcej niż częstości klas."
        ),
        paragraph(
            f"<b>Remis na granicy listy do testu.</b> {code(tied[0])}, {code(tied[1])} i "
            f"{code(tied[2])} mają identyczne średnie F1 macro i accuracy. O tym, że do testu "
            f"trafia {code(tied[0])}, zdecydowała dopiero kolejność alfabetyczna, czyli reguła "
            "ustalona przed obliczeniami, a nie jakość modelu."
        ),
        figure(
            plot_ranking(ranking, frozen["test_models"]),
            "<b>Rysunek 5.</b> Ranking CV. Słupki to ±1 SD między foldami, a nie przedział ufności "
            "ani wynik testu istotności, dlatego mogą sięgać powyżej 100%. "
            f"{len(within_sd)} z {len(ranking)} konfiguracji mieści się w odległości 1 SD od "
            "zwycięzcy.",
        ),
        paragraph("4.4. Ograniczenia porównania", "h2"),
        paragraph(
            "Foldy współdzielą próbki, a każda próbka jest oceniana dwa razy, więc 10 wyników nie "
            "jest niezależnych i SD może zaniżać rzeczywistą niepewność. Zwycięzca jest maksimum z "
            f"{len(ranking)} wyników, więc jego średnia jest prawdopodobnie zbyt optymistyczna. Nie "
            "wykonano testów istotności, dlatego raport nie twierdzi, że któraś różnica jest "
            "istotna statystycznie."
        ),
    ]


# --- Sekcja 5: strojenie i wpływ skalowania ---------------------------------


def build_section_5(X_dev, ranking, folds, scaling):
    change = ranking["tuned_f1_macro_mean"] - ranking["base_f1_macro_mean"]
    change.index = ranking["config"]
    sd = ranking.set_index("config")["tuned_f1_macro_sd"]
    base = ranking.set_index("config")["base_f1_macro_mean"]
    winner, top = ranking["config"].iloc[0], ranking["tuned_f1_macro_mean"].iloc[0]
    tolerance = 1e-9
    better, worse = int((change > tolerance).sum()), int((change < -tolerance).sum())
    best_gains, worst = change.nlargest(2), change.nsmallest(2)

    chosen = folds[folds["config"] == winner]["best_params"].map(json.loads)
    reg_params = chosen.map(lambda p: p["model__reg_param"]).value_counts()
    svc_choices = folds[folds["config"] == "SVC (RBF)"]["best_params"].map(json.loads)
    svc_base = int((svc_choices == {"model__C": 1, "model__gamma": "scale"}).sum())

    summary = scaling.groupby(["model", "scaled"])["f1_macro"].agg(["mean", "std"])
    gains = summary["mean"].unstack()
    gains = gains[True] - gains[False]
    raw_variance = float(X_dev.to_numpy().var())
    n_features = X_dev.shape[1]

    # Tezy z tekstu: jeśli wyniki się zmienią, raport się nie zbuduje.
    assert (change.abs() < sd).all()
    assert sorted(base[base > top + tolerance].index) == ["NuSVC (linear)", "OneVsOne"]
    assert abs(base["SVC (RBF)"] - top) < tolerance
    assert reg_params.to_dict() == {0.1: 6, 0.5: 4}

    return [
        paragraph("5. Strojenie i wpływ skalowania", "h1"),
        paragraph("5.1. Model bazowy a strojony", "h2"),
        paragraph(
            "Tabela 8 porównuje obie wersje każdej konfiguracji na tych samych 10 foldach "
            f"zewnętrznych. Strojenie podniosło średnie F1 macro w {better} konfiguracjach, "
            f"obniżyło w {worse}, a w {len(change) - better - worse} nic nie zmieniło. Mediana "
            f"zmiany to {signed_pp(change.median())} pp. Najwięcej zyskały {code(best_gains.index[0])} "
            f"({signed_pp(best_gains.iloc[0])} pp) i {code(best_gains.index[1])} "
            f"({signed_pp(best_gains.iloc[1])} pp), a straciły {code(worst.index[0])} "
            f"({signed_pp(worst.iloc[0])} pp) i {code(worst.index[1])} ({signed_pp(worst.iloc[1])} "
            "pp). Każda z tych zmian jest mniejsza niż SD między foldami, więc opisuje ten "
            "eksperyment, a nie trwały zysk lub stratę."
        ),
        paragraph("Strojenie nie musi poprawić wyniku z kilku powodów:"),
        *bullets(
            [
                "<b>Mała wewnętrzna walidacja.</b> Wynik kandydata to średnia z 3 foldów po około "
                "38 próbek, więc jedna pomyłka zmienia go o około 0,9 pp. To ten sam rząd "
                "wielkości co większość zmian w tabeli 8, więc o wyborze parametrów często "
                "decydują pojedyncze próbki.",
                f"<b>Niestabilne parametry.</b> {code(winner)} wybiera "
                f"{code('reg_param=0.1')} w {reg_params[0.1]} foldach, a {code('0.5')} w "
                f"{reg_params[0.5]}. {code('SVC (RBF)')} trafia na swoje ustawienia bazowe w "
                f"{svc_base} foldach, a w pozostałych wybiera inne, co obniża średnią z 10 foldów o "
                f"{pct(-change['SVC (RBF)'], 1)} pp.",
                "<b>Mniej danych przy wyborze.</b> Kandydaci uczą się na około 75 próbkach, a model "
                "końcowy foldu na 113 lub 114, więc najlepsze ustawienia mogą być inne.",
                "<b>Ograniczone siatki.</b> Siatka ma od 1 do 6 punktów i zawiera ustawienia bazowe. "
                "Jeśli one już są dobre, strojenie może tylko je potwierdzić albo pogorszyć.",
            ]
        ),
        paragraph(
            f"Bazowe wersje {code('OneVsOne')} i {code('NuSVC (linear)')} mają średnią "
            f"{pct(base['OneVsOne'])}%, a {code('SVC (RBF)')} {pct(base['SVC (RBF)'])}%, czyli nie "
            f"mniej niż strojony zwycięzca ({pct(top)}%). Ranking opiera się jednak na modelach "
            "strojonych, bo tak ustalono przed obliczeniami. Zmiana reguły po zobaczeniu tabeli "
            "byłaby dopasowaniem do wyników."
        ),
        data_table(
            ["Model", "Bazowe F1 CV [%]", "Strojone F1 CV [%]", "Zmiana [pp]"],
            [
                [f"{r['rank']}. {r['config']}", pct(r["base_f1_macro_mean"]),
                 pct(r["tuned_f1_macro_mean"]), signed_pp(change[r["config"]])]
                for r in ranking.to_dict("records")
            ],
            [4.6 * cm, 3.3 * cm, 3.5 * cm, 2.6 * cm],
            "<b>Tabela 8.</b> Porównanie modeli bazowych i strojonych na tych samych foldach, w "
            "kolejności rankingu.",
            compact=True,
        ),
        paragraph("5.2. Wpływ skalowania", "h2"),
        paragraph(
            f"W osobnym eksperymencie {code('KNeighborsClassifier(n_neighbors=5)')} i "
            f"{code('SVC(kernel="rbf", C=1)')} oceniono ze {code('StandardScaler')} i bez niego, z "
            "identycznymi parametrami i foldami. Skalowanie jest dopasowywane tylko na treningu "
            f"foldu. Bez skalowania KNN traci {pct(gains.iloc[0], 1)} pp, a SVC "
            f"{pct(gains.iloc[1], 1)} pp (tabela 9, rysunek 7). To wielokrotnie więcej niż "
            f"{pct(sd.iloc[0], 1)} pp, w których mieści się cała czołówka rankingu, więc dla tych "
            "modeli przygotowanie danych znaczy więcej niż wybór algorytmu z czołówki."
        ),
        data_table(
            ["Model", "Bez skalowania [%]", "Ze skalowaniem [%]", "Zmiana [pp]"],
            [
                [
                    model,
                    *(f"{pct(summary.at[(model, s), 'mean'])} ± {pct(summary.at[(model, s), 'std'])}"
                      for s in (False, True)),
                    signed_pp(gains[model]),
                ]
                for model in gains.index
            ],
            [4.6 * cm, 3.7 * cm, 3.7 * cm, 2.6 * cm],
            "<b>Tabela 9.</b> Eksperyment ze skalowaniem: średnie F1 macro ± SD z 10 foldów przy "
            "tych samych parametrach i podziałach.",
        ),
        figure(
            plot_scaling(summary),
            "<b>Rysunek 7.</b> Wpływ skalowania na F1 macro. Oba modele oparte na odległości bez "
            "skalowania wypadają znacznie gorzej, a różnica wielokrotnie przekracza SD między "
            "foldami.",
            width=13 * cm,
        ),
        paragraph(
            f"<b>Zależność {code('gamma="scale"')} od wariancji.</b> Jądro RBF to exp(−γ·d²), gdzie "
            f"d jest odległością euklidesową, a {code('gamma="scale"')} oznacza γ = 1 / (liczba cech "
            "· Var(X)), z wariancją liczoną po wszystkich wartościach macierzy treningowej. Po "
            f"standaryzacji Var(X) = 1, więc γ = 1/{n_features} ≈ {num(1 / n_features, 3)}. Dla "
            f"surowych danych development Var(X) ≈ {num(raw_variance, 0)}, głównie przez "
            f"{code('proline')}, i γ ≈ {num(1e6 / (n_features * raw_variance), 1)}·10<super>−6</super>. "
            f"{code('scale')} dopasowuje więc γ do łącznej skali danych, ale nie wyrównuje proporcji "
            f"między cechami. O podobieństwie próbek nadal decyduje prawie wyłącznie "
            f"{code('proline')}, a pozostałe 12 cech prawie nie ma znaczenia."
        ),
    ]


# --- Sekcja 6: przeuczenie i błędy ------------------------------------------


def build_section_6(ranking, predictions):
    winner = ranking["config"].iloc[0]
    by_name = ranking.set_index("config")
    train, val = by_name["tuned_train_f1_macro_mean"], by_name["tuned_f1_macro_mean"]
    gap = train - val
    perfect = train.index[train > 1 - 1e-9]
    boosting = ["AdaBoost", "GradientBoosting", "HistGradientBoosting"]

    oof = predictions[(predictions["config"] == winner) & (predictions["set"] == "oof")]
    matrix = confusion_matrix(oof["y_true"], oof["y_pred"], labels=CLASSES)
    wrong = oof[oof["y_true"] != oof["y_pred"]]
    per_sample = wrong.groupby(["sample_id", "y_true", "y_pred"]).size()
    others = predictions[(predictions["config"] != "Dummy") & (predictions["sample_id"] == 83)]
    missed_83 = int((others["y_true"] != others["y_pred"]).sum())

    # Tezy z tekstu: jeśli wyniki się zmienią, raport się nie zbuduje.
    assert per_sample.to_dict() == {(25, 0, 1): 1, (83, 1, 2): 2}
    assert gap.nlargest(5).index.tolist()[:2] == ["ExtraTree", "DecisionTree"]
    assert set(gap.nlargest(5).index[2:]) == set(boosting) <= set(perfect)
    assert {"RandomForest", "MLP"} <= set(perfect)

    return [
        paragraph("6. Przeuczenie i błędy", "h1"),
        paragraph("6.1. Luka trening–walidacja", "h2"),
        paragraph(
            "Tabela 11 porównuje F1 macro modeli strojonych na części treningowej foldu i na "
            f"walidacji. Największą lukę mają pojedyncze drzewa: {code('ExtraTree')} "
            f"({pct(gap['ExtraTree'], 1)} pp) i {code('DecisionTree')} "
            f"({pct(gap['DecisionTree'], 1)} pp), a po nich trzy metody boostingu "
            f"({pct(gap[boosting].min(), 1)}–{pct(gap[boosting].max(), 1)} pp). U zwycięzcy luka "
            f"wynosi {pct(gap[winner], 1)} pp."
        ),
        paragraph(
            "Luka jest jednym z sygnałów przeuczenia, ale nie jego dowodem. "
            f"{len(perfect)} konfiguracji ma 100% na treningu, a ich luki są bardzo różne: "
            f"{code('RandomForest')} {pct(gap['RandomForest'], 1)} pp i {code('MLP')} "
            f"{pct(gap['MLP'], 1)} pp przy wynikach z czołówki, a {code('AdaBoost')} "
            f"{pct(gap['AdaBoost'], 1)} pp przy wyraźnie niższym. Wynik 100% na treningu niczego "
            "więc nie przesądza. Mała luka też nie oznacza dobrego modelu: "
            f"{code('ComplementNB')} ma {pct(gap['ComplementNB'], 1)} pp, bo słabo dopasowuje się "
            f"już do treningu ({pct(train['ComplementNB'], 1)}%), a {code('Dummy')} ma lukę bliską "
            "zera. Różnice rzędu 1–2 pp są porównywalne ze zmiennością między foldami."
        ),
        data_table(
            ["Model", "F1 trening [%]", "F1 walidacja [%]", "Luka [pp]"],
            [
                [f"{r['rank']}. {r['config']}", pct(r["tuned_train_f1_macro_mean"]),
                 pct(r["tuned_f1_macro_mean"]), pct(gap[r["config"]])]
                for r in ranking.to_dict("records")
            ],
            [4.6 * cm, 3.1 * cm, 3.3 * cm, 2.4 * cm],
            "<b>Tabela 11.</b> Luka trening–walidacja modeli strojonych (średnie z 10 foldów), w "
            "kolejności rankingu.",
            compact=True,
        ),
        paragraph("6.2. Błędy zwycięzcy poza treningiem", "h2"),
        paragraph(
            f"Macierz na rysunku 8 zawiera {matrix.sum()} predykcje, ale każda próbka development "
            f"występuje w niej dwa razy, więc nie są to {matrix.sum()} niezależne obserwacje. "
            f"{len(wrong)} błędy dotyczą dwóch próbek: {code('sample_id')} 83 (klasa 1 rozpoznana "
            f"jako 2, w obu powtórzeniach) i {code('sample_id')} 25 (klasa 0 rozpoznana jako 1, w "
            f"jednym). Klasy 0 i 2 nie są ze sobą mylone, co zgadza się z rysunkiem 4, na którym "
            f"klasa 1 leży wzdłuż PC1 pomiędzy nimi. Próbka 83 jest trudna nie tylko dla zwycięzcy: błędnie "
            f"klasyfikuje ją {missed_83} z {len(others)} predykcji wszystkich konfiguracji poza "
            f"{code('Dummy')}. Większość modeli widzi ją więc jako podobną do klasy 2, ale to nie "
            "wskazuje przyczyny i nie dowodzi, że etykieta jest błędna."
        ),
        figure(
            plot_confusion(matrix, "rys8_macierz_oof.png"),
            f"<b>Rysunek 8.</b> Macierz pomyłek OOF modelu {winner}: {matrix.sum()} predykcje dla "
            f"{oof['sample_id'].nunique()} unikalnych próbek, w nawiasach udział w klasie "
            f"prawdziwej. Model myli się {len(wrong)} razy, tylko na granicach klasy 1.",
            width=9.2 * cm,
        ),
    ]


def main():
    setup_matplotlib()
    register_fonts()

    stats = load_stats()
    X_dev, y_dev = load_development()
    registry = pd.read_csv(RESULTS_DIR / "registry.csv")
    configs = pd.read_csv(RESULTS_DIR / "configs.csv")
    ranking = pd.read_csv(RESULTS_DIR / "ranking.csv")
    folds = pd.read_csv(RESULTS_DIR / "folds.csv")
    predictions = pd.read_csv(RESULTS_DIR / "predictions.csv")
    scaling = pd.read_csv(RESULTS_DIR / "scaling.csv")
    frozen = json.loads((RESULTS_DIR / "frozen_selection.json").read_text(encoding="utf-8"))

    story = [
        paragraph("Turniej algorytmów uczenia maszynowego<br/>Wine — porównanie klasyfikatorów", "title"),
        paragraph("Raport projektowy", "subtitle"),
        *build_section_1(X_dev, y_dev, stats),
        *build_section_3(registry, configs, stats, frozen),
        *build_section_4(ranking, folds, predictions, frozen),
        *build_section_5(X_dev, ranking, folds, scaling),
        *build_section_6(ranking, predictions),
    ]
    # invariant=1 pomija datę utworzenia, więc ten sam wynik daje identyczny plik PDF.
    document = SimpleDocTemplate(
        str(REPORT_PATH),
        pagesize=A4,
        # Ramka strony ma własny odstęp 6 pt; po odjęciu tekst ma dokładnie TEXT_WIDTH.
        leftMargin=(A4[0] - TEXT_WIDTH) / 2 - 6,
        rightMargin=(A4[0] - TEXT_WIDTH) / 2 - 6,
        topMargin=1.8 * cm,
        bottomMargin=2 * cm,
        title="Turniej Wine: porównanie klasyfikatorów",
        invariant=1,
    )
    document.build(story, onFirstPage=draw_page_number, onLaterPages=draw_page_number)
    print(f"Zapisano {REPORT_PATH.name} i wykresy w {FIGURES_DIR.name}/")


if __name__ == "__main__":
    main()
