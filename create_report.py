"""Tabele, wykresy i raport PDF na podstawie plików z katalogu results.

Najpierw uruchom benchmark.py. Analiza wstępna korzysta wyłącznie z development:
z części testowej do raportu trafiają tylko liczebności klas.
"""

import platform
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
INK, INK_SECONDARY, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

FIGURE_WIDTH_IN = 6.7  # szerokość kolumny tekstu, żeby czcionki nie były skalowane
TEXT_WIDTH = 17 * cm


def num(value, digits=2):
    """Liczba w polskim zapisie, z połówkami zaokrąglanymi w górę (2,775 -> 2,78)."""
    exact = Decimal(str(round(float(value), 10)))
    rounded = exact.quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP)
    return f"{rounded:f}".replace(".", ",").replace("-", "−")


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


def data_table(header, rows, col_widths, caption):
    """Tabela: pierwsza kolumna to nazwy w kodzie, pozostałe to liczby."""
    table = Table([header, *rows], colWidths=col_widths, repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("FONT", (0, 0), (-1, 0), "DejaVuSans-Bold", 8),
                ("FONT", (0, 1), (0, -1), "DejaVuSansMono", 8),
                ("FONT", (1, 1), (-1, -1), "DejaVuSans", 8),
                ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
                ("LINEABOVE", (0, 0), (-1, 0), 1, colors.black),
                ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.black),
                ("LINEBELOW", (0, -1), (-1, -1), 1, colors.black),
                ("TOPPADDING", (0, 0), (-1, -1), 2.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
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


def build_section_3(registry, configs, stats):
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
            f"{code('results/frozen_selection.json')} przed uruchomieniem testu."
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


def main():
    setup_matplotlib()
    register_fonts()

    stats = load_stats()
    X_dev, y_dev = load_development()
    registry = pd.read_csv(RESULTS_DIR / "registry.csv")
    configs = pd.read_csv(RESULTS_DIR / "configs.csv")

    story = [
        paragraph("Turniej algorytmów uczenia maszynowego<br/>Wine — porównanie klasyfikatorów", "title"),
        paragraph("Raport projektowy", "subtitle"),
        *build_section_1(X_dev, y_dev, stats),
        *build_section_3(registry, configs, stats),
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
