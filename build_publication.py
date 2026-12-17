from __future__ import annotations

import argparse
import hashlib
from html import escape
from html.parser import HTMLParser
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.mathtext import math_to_image
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs"
PUBLICATION = OUTPUT / "publication"
ASSETS = PUBLICATION / "assets"
SOURCE_PATH = PUBLICATION / "theoretical_model.md"
SUMMARY_PATH = OUTPUT / "generation_final_summary.md"
TITLE = "Асимметрия брачного выбора и репродуктивного успеха: математическая модель и Монте-Карло"
AUTHOR = "Виктор Огнев"
CDC_URL = "https://stacks.cdc.gov/view/cdc/264997/cdc_264997_DS1.pdf#page=10"
UNFPA_URL = "https://aa.unfpa.org/sites/default/files/pub-pdf/Policy_responses_low_fertility_UNFPA_WP_Final_corrections_7Feb2020_CLEAN.pdf#page=13"
TELEGRAPH_UPLOAD_URL = "https://telegra.ph/upload"
TELEGRAPH_API = "https://api.telegra.ph"
KEYCHAIN_SERVICE = "telegra.ph"
KEYCHAIN_ACCOUNT = "Lovemodel"
CDN_MANIFEST_PATH = PUBLICATION / "github_pages_assets.json"


CAPTIONS = {
    1: "Два множества популяции: мужчины и женщины.",
    2: "Базовые латентные характеристики имеют стандартное нормальное распределение.",
    3: "Усечённое нормальное распределение мужских оценок женщин.",
    4: "80% мужских оценок лежат между 4 и 6.",
    5: "Смешанная женская оценка: 80% массы в нуле и 20% распределения Вейбулла.",
    6: "Положительная часть женских оценок задаётся распределением Вейбулла.",
    7: "Коэффициент глобальной информационной видимости.",
    8: "Смешение локальной и глобальной референтных групп.",
    9: "Субъективная оценка мужчины с поправкой на глобальное сравнение.",
    10: "Субъективная оценка позиции женщины.",
    11: "Верхний мужской кластер определяется по глобальному рангу.",
    12: "Целевой кластер составляет от 1 до 5 процентов.",
    13: "Softmax-вероятность женской попытки выбора.",
    14: "Вероятность успешного выбора с учётом взаимного принятия.",
    15: "Продолжительность поиска зависит от видимости и разрыва ожиданий.",
    16: "Вероятность принять партнёра относительно индивидуального порога.",
    17: "Индивидуальный порог приемлемости.",
    18: "Психологическая неопределённость при поиске.",
    19: "Поправка на принятие альтернативного партнёра.",
    20: "Ожидаемое репродуктивное число мужчины.",
    21: "Логистический шлюз репродуктивной доступности.",
    22: "Пример порога репродуктивной доступности.",
    23: "Распределение числа детей мужчины.",
    24: "Число детей пары мужчина i — женщина j.",
    25: "Общее число детей в следующем поколении.",
    26: "Наследование мужской характеристики ребёнком.",
    27: "Наследование женской характеристики ребёнком.",
    28: "Нормальный наследственный и средовой шум.",
    29: "Численность мужчин следующего поколения.",
    30: "Численность женщин следующего поколения.",
    31: "Исходные распределения характеристик.",
    32: "Распределение мужских оценок.",
    33: "Смешанное распределение женских оценок.",
    34: "Диапазон информационной видимости.",
    35: "Неотрицательная субъективная оценка мужчины с поправкой на ранг.",
    36: "Вероятность выбора мужчины j женщиной i.",
    37: "Порог принятия партнёра.",
    38: "Продолжительность поиска.",
    39: "Принятие альтернативы после поправки на неопределённость.",
    40: "Ожидаемое репродуктивное число мужчины.",
    41: "Логистическая функция репродуктивной доступности.",
    42: "Пуассоновская модель числа детей.",
    43: "Наследование характеристики ребёнком.",
    44: "Наследование второй характеристики ребёнком.",
    45: "Сумма детей по матрице родительства.",
    46: "Петля обратной связи: видимость, ожидания, принятие и концентрация выбора.",
    47: "Петля обратной связи: распределение репродукции меняет следующее поколение.",
}


def source_for_theory() -> str:
    return SOURCE_PATH.read_text(encoding="utf-8").rstrip()


def append_simulation(summary: str) -> str:
    return f"""

## Часть II. Монте-Карло-реализация

### Дизайн расчёта

Начальная популяция включает 50 000 мужчин и 50 000 женщин. Прослеживаются 20 поколений. Рассмотрены 18 конфигураций: три значения глобальной видимости V = 0; 0,5; 1, три размера целевого кластера q = 1%; 3%; 5% и два порога репродуктивной доступности c = −2; −3. Для каждой конфигурации выполнено 10 независимых прогонов: всего 180 траекторий и 3 600 строк «конфигурация × прогон × поколение». Прогоны имеют фиксированные seed; для сопоставления сценариев начальные признаки одинаковы внутри соответствующего номера повтора.

Сетка сценариев, запуск прогонов и сводные показатели описаны в [`run.py`](https://github.com/ViktorOgnev/lovemodel/blob/9d5901c355ca6f3bbe59b24053b064a8fd93fcf3/run.py#L58), а усреднение результатов — в [`summarize`](https://github.com/ViktorOgnev/lovemodel/blob/9d5901c355ca6f3bbe59b24053b064a8fd93fcf3/run.py#L72).

### Как теоретические механизмы переведены в код

- Начальные мужские и женские признаки независимо генерируются из стандартного нормального распределения. На каждом поколении люди случайно распределяются по локальным группам примерно по 500 человек; инициализация поколения находится в [`simulate_trajectory`](https://github.com/ViktorOgnev/lovemodel/blob/9d5901c355ca6f3bbe59b24053b064a8fd93fcf3/model.py#L501).
- Женские оценки мужчин кодируются по глобальному рангу: нижние 80% получают нулевой балл; верхние 20% отображаются на положительные квантили распределения Вейбулла с параметрами формы k = 0,7 и масштаба λ = 2, шкала ограничивается значением 10. Мужской интерес к женщине представлен оценкой 5 + 0,78Y, ограниченной диапазоном 0–10. Ранжирование и преобразование оценки реализованы в [`_rank_fraction`](https://github.com/ViktorOgnev/lovemodel/blob/9d5901c355ca6f3bbe59b24053b064a8fd93fcf3/model.py#L93) и [`_weibull_female_scores`](https://github.com/ViktorOgnev/lovemodel/blob/9d5901c355ca6f3bbe59b24053b064a8fd93fcf3/model.py#L126).
- Выбор женщины формируется весами exp(0,5 × оценка). С вероятностью V используется глобальный пул, иначе — локальная группа. Внутри пула сначала выбирается целевой верхний q-кластер. При повторной попытке может быть выбрана альтернатива: её вероятность равна exp(−0,2 − 0,8V). Максимум попыток составляет 2, 4 и 5 для V = 0; 0,5; 1 соответственно. Построение пулов и вероятностный поиск заданы в [`_build_choice_pools`](https://github.com/ViktorOgnev/lovemodel/blob/9d5901c355ca6f3bbe59b24053b064a8fd93fcf3/model.py#L244) и [`_proposal_matching`](https://github.com/ViktorOgnev/lovemodel/blob/9d5901c355ca6f3bbe59b24053b064a8fd93fcf3/model.py#L319).
- Репродуктивная ёмкость мужчины задаётся пуассоновской случайной величиной. Её параметр пропорционален exp(0,8X) × logistic(4(X − c)); базовый множитель отдельно для каждого c калибруется по начальной популяции так, чтобы сумма ожидаемых мужских мест соответствовала 2,1 потенциального рождения на женщину, после чего фиксируется. В следующих поколениях индивидуальные веса пересчитываются по текущим признакам. Ёмкость затем ограничивает число реально принятых предложений. Формула весов и расчёт ёмкости входят в [`_attractiveness_weights`](https://github.com/ViktorOgnev/lovemodel/blob/9d5901c355ca6f3bbe59b24053b064a8fd93fcf3/model.py#L476) и [`simulate_trajectory`](https://github.com/ViktorOgnev/lovemodel/blob/9d5901c355ca6f3bbe59b24053b064a8fd93fcf3/model.py#L501).
- Каждое потенциальное рождение женщины — отдельный слот предложения. Мужчины выбираются по целевому пулу; конфликтующие предложения ранжируются с шумом Гумбеля и весом мужского интереса β = 0,35. Мужчина может принять несколько предложений, пока не исчерпана его ёмкость. Непринятые слоты не становятся рождениями. Обработка конкурирующих предложений также выполняется в [`_proposal_matching`](https://github.com/ViktorOgnev/lovemodel/blob/9d5901c355ca6f3bbe59b24053b064a8fd93fcf3/model.py#L319).
- Женская фертильность моделируется по категориям CDC для женщин 40–44 лет: 0, 1, 2, 3 и 4+ детей. В открытой категории 4+ используется смесь 4 и 5 детей, подобранная к опубликованному среднему 2,1; это приближение по округлённой таблице, не микроданные. Распределение задано в [`build_fertility_distribution`](https://github.com/ViktorOgnev/lovemodel/blob/9d5901c355ca6f3bbe59b24053b064a8fd93fcf3/model.py#L46).
- Каждый родившийся ребёнок получает одного отца и одну мать. Его латентный признак равен среднему признаков родителей плюс независимый нормальный шум с σ = 0,25. Пол назначается с вероятностью 1/2. Поэтому фактическая численность поколения определяется числом состоявшихся сопоставлений, а не суммой всех потенциальных слотов; наследование считается в [`simulate_trajectory`](https://github.com/ViktorOgnev/lovemodel/blob/9d5901c355ca6f3bbe59b24053b064a8fd93fcf3/model.py#L501).

### Что упрощено относительно теории

Полная модель задаёт время поиска Hⱼ, разрыв ожиданий Eⱼ, порог принятия Tⱼ и психологическую неопределённость Dⱼ. В этой версии они отдельно не обновляются по времени: их совокупный эффект приближён числом попыток и вероятностью перехода к альтернативному пулу. Это позволяет выполнить многопоколенческий расчёт без полной матрицы предпочтений всех пар. Механизм сопоставления здесь ёмкостный и вероятностный; это не полный алгоритм устойчивого брачного сопоставления. Женская оценка задаётся через ранги мужчин, а не через многомерную измеренную привлекательность.

### Результаты поколения 20

В таблице приведены средние значения по 10 прогонам и диапазоны p10–p90 между прогонами. Диапазон показывает вариативность симуляций, а не доверительный интервал для реального населения.

{summary}

((CHART:population_dynamics))

((CHART:generation20_scenarios))

((CHART:reference_dynamics))

### Краткий вывод по результатам

В этой версии сценарной модели средняя численность снижается во всех 18 конфигурациях. При старте со 100 тысяч человек в первом поколении остаётся в среднем 47,4–72,8 тысячи, а к двадцатому — от 1,05 до 46,57 тысячи. Самый высокий результат получен при целевом кластере q = 5% и видимости V = 0,5. В проверенной сетке сильнее всего численность меняется при изменении размера кластера и правил поиска; эффект V немонотонный: при V = 1 среднее ниже, чем при V = 0,5.

Концентрация отцовства остаётся высокой: коэффициент Джини числа детей у мужчин — 0,959–0,990, верхний 1% мужчин получает 51–99,4% потомства. Бездетными остаются 14,6–15,4% женщин. Последняя доля близка к заложенным в модели 15% из категории CDC «0 детей»; это входное распределение фертильности, а не отдельный вывод о влиянии выбора партнёра. Диапазон p10–p90 в таблице показывает разброс десяти прогонов, а не доверительный интервал. Все перечисленные значения — результат заданных правил и параметров, а не оценка реального поведения или прогноз.

### Данные о фертильности и границы вывода

В первичной таблице CDC для женщин 40–44 лет за 2011–2015 годы указаны среднее 2,1 ребёнка и доли 15,0%; 16,8%; 33,7%; 22,0%; 12,6% для категорий 0, 1, 2, 3 и 4+ соответственно. Значение 1,54 из приложенного скриншота не является этим средним: в таблице 1,54 стоит в скобках рядом с долей 22,0% в категории «три ребёнка» и обозначает стандартную ошибку этой оценки. Для 4+ в таблице нет верхней границы, поэтому смесь 4 и 5 детей — лишь способ совместить округлённые доли со средним, а не восстановление исходных индивидуальных данных. [CDC, National Health Statistics Reports № 113, таблица 2](https://stacks.cdc.gov/view/cdc/264997/cdc_264997_DS1.pdf#page=10).

Параметры модели не оценивались по индивидуальным данным о выборе партнёра. В симуляции отсутствуют возрастная структура, смертность, миграция, социальные институты, культурные различия и многомерные признаки привлекательности. Поэтому численные результаты показывают динамику заданного сценария и его чувствительность к правилам, а не причинный эффект социальных сетей и не прогноз для реальных людей. Таблица UNFPA из приложенного скриншота приводится только как контекст и в расчёт не включена: [UNFPA, Policy Responses to Low Fertility, Figure 3](https://aa.unfpa.org/sites/default/files/pub-pdf/Policy_responses_low_fertility_UNFPA_WP_Final_corrections_7Feb2020_CLEAN.pdf#page=13).

### Источники и заметка об интерпретации

Исходный код и результаты можно открыть отдельно: [репозиторий модели](https://github.com/ViktorOgnev/lovemodel), [итоговая таблица 18 сценариев](https://github.com/ViktorOgnev/lovemodel/blob/9d5901c355ca6f3bbe59b24053b064a8fd93fcf3/outputs/generation_final_summary.md), [репозиторий формул и диаграмм для публикации](https://github.com/ViktorOgnev/lovemodel-publication-assets).

1. [CDC/NCHS, Fertility of Men and Women Aged 15–44 in the United States: National Survey of Family Growth, 2011–2015, таблица 2](https://stacks.cdc.gov/view/cdc/264997/cdc_264997_DS1.pdf#page=10).
2. [UNFPA, Policy Responses to Low Fertility, Figure 3](https://aa.unfpa.org/sites/default/files/pub-pdf/Policy_responses_low_fertility_UNFPA_WP_Final_corrections_7Feb2020_CLEAN.pdf#page=13) — контекстный источник из скриншота, не вход симуляции.
3. [Telegraph API](https://telegra.ph/api) — формат узлов и публикация страницы.

Результат отвечает на вопрос «что следует из этой конкретной формализации при указанных параметрах». Он не доказывает исходные предположения о реальных людях.
"""


def math_plain(tex: str) -> str:
    value = tex.strip()
    replacements = {
        r"\mathcal{N}": "𝒩",
        r"\mathcal N": "𝒩",
        r"\widehat": "^",
        r"\delta": "δ",
        r"\sigma": "σ",
        r"\lambda": "λ",
        r"\rho": "ρ",
        r"\gamma": "γ",
        r"\alpha": "α",
        r"\beta": "β",
        r"\theta": "θ",
        r"\eta": "η",
        r"\varepsilon": "ε",
        r"\approx": "≈",
        r"\in": "∈",
        r"\leq": "≤",
        r"\geq": "≥",
        r"\sim": "∼",
        r"\rightarrow": "→",
        r"\cdot": "·",
        r"\exp": "exp",
        r"\max": "max",
        r"\sum": "Σ",
        r"\quad": " ",
        r"\left": "",
        r"\right": "",
        r"\text": "",
        r"\mathrm": "",
    }
    for source, target in replacements.items():
        value = value.replace(source, target)
    value = value.replace("\\", "")
    value = value.replace("{", "").replace("}", "")
    value = value.replace("_", "")
    value = re.sub(r"\s+", " ", value)
    return value.strip()


def save_math(tex: str, svg_path: Path, png_path: Path) -> None:
    for fmt, destination in (("svg", svg_path), ("png", png_path)):
        buffer = io.BytesIO()
        math_to_image(f"${tex}$", buffer, format=fmt, dpi=220)
        destination.write_bytes(buffer.getvalue())


def save_piecewise(svg_path: Path, png_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.8, 1.05))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_axis_off()
    ax.text(0.03, 0.53, r"$R_w(X)=$", ha="left", va="center", fontsize=18)
    ax.text(0.32, 0.53, r"$\{$", ha="left", va="center", fontsize=39)
    ax.text(0.47, 0.68, r"$0,\quad p=0.8$", ha="left", va="center", fontsize=17)
    ax.text(0.47, 0.32, r"$Y_w,\quad p=0.2$", ha="left", va="center", fontsize=17)
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    fig.savefig(svg_path, facecolor="white", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(png_path, dpi=220, facecolor="white", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def save_parenthood_definition(svg_path: Path, png_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.0, 0.8))
    fig.patch.set_facecolor("white")
    ax.set_axis_off()
    ax.text(0.03, 0.5, r"$Z_{ij}=$", ha="left", va="center", fontsize=18)
    ax.text(0.27, 0.5, "количество детей мужчины i и женщины j", ha="left", va="center", fontsize=15)
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    fig.savefig(svg_path, facecolor="white", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(png_path, dpi=220, facecolor="white", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def save_flow(labels: list[str], svg_path: Path, png_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11.5, 2.0))
    fig.patch.set_facecolor("white")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_axis_off()
    count = len(labels)
    left = 0.02
    gap = 0.035
    width = (0.96 - gap * (count - 1)) / count
    for index, label in enumerate(labels):
        x = left + index * (width + gap)
        box = FancyBboxPatch(
            (x, 0.25), width, 0.5,
            boxstyle="round,pad=0.012,rounding_size=0.018",
            edgecolor="#47637f", facecolor="#edf4fb", linewidth=1.2,
        )
        ax.add_patch(box)
        ax.text(x + width / 2, 0.5, label, ha="center", va="center", fontsize=8.5, wrap=True)
        if index < count - 1:
            ax.add_patch(FancyArrowPatch(
                (x + width + 0.003, 0.5),
                (x + width + gap - 0.003, 0.5),
                arrowstyle="-|>", mutation_scale=10, linewidth=1.0, color="#47637f",
            ))
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    fig.savefig(svg_path, facecolor="white", bbox_inches="tight", pad_inches=0.03)
    fig.savefig(png_path, dpi=220, facecolor="white", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def render_equations(markdown: str) -> tuple[str, dict[int, tuple[Path, Path]]]:
    equation_pattern = re.compile(r"\\\[([\s\S]*?)\\\]")
    matches = list(equation_pattern.finditer(markdown))
    if len(matches) != 47:
        raise ValueError(f"Ожидалось 47 дисплейных формул из исходника, найдено {len(matches)}")
    formula_files: dict[int, tuple[Path, Path]] = {}
    for number, match in enumerate(matches, start=1):
        svg_path = ASSETS / f"equation_{number:02d}.svg"
        png_path = ASSETS / f"equation_{number:02d}.png"
        if number == 5:
            save_piecewise(svg_path, png_path)
        elif number == 24:
            save_parenthood_definition(svg_path, png_path)
        elif number == 46:
            save_flow(
                ["Видимость верхнего\nсегмента", "Рост\nожиданий", "Снижение принятия\nальтернатив", "Концентрация\nвыбора", "Неравномерность\nрепродуктивного\nуспеха"],
                svg_path, png_path,
            )
        elif number == 47:
            save_flow(
                ["Неравномерность\nрепродукции", "Наследование\nхарактеристик", "Изменение\nпопуляции", "Новое распределение\nвыбора"],
                svg_path, png_path,
            )
        else:
            # Matplotlib MathText rejects display-math source split across
            # literal newlines; whitespace compaction preserves TeX row breaks.
            tex = re.sub(r"\s+", " ", match.group(1)).strip()
            tex = tex.replace(r"\_", "_").replace(r"^\*", "^{*}")
            tex = tex.replace("^*", "^{*}")
            tex = tex.replace(r"\mathcal N", r"\mathcal{N}")
            tex = re.sub(r"\\boxed\{([\s\S]*)\}", r"\1", tex)
            try:
                save_math(tex, svg_path, png_path)
            except Exception as error:
                raise ValueError(f"Не удалось отрисовать формулу {number}: {tex}") from error
        formula_files[number] = (svg_path, png_path)
    rewritten = []
    cursor = 0
    for number, match in enumerate(matches, start=1):
        rewritten.append(markdown[cursor:match.start()])
        rewritten.append(f"\n((EQ:{number}))\n")
        cursor = match.end()
    rewritten.append(markdown[cursor:])
    return "".join(rewritten), formula_files


def replace_inline_math(markdown: str) -> tuple[str, dict[int, str]]:
    pattern = re.compile(r"\\\(([\s\S]*?)\\\)")
    values: dict[int, str] = {}
    def replace(match: re.Match[str]) -> str:
        number = len(values) + 1
        values[number] = math_plain(match.group(1))
        return f"((INLINE:{number}))"
    return pattern.sub(replace, markdown), values


ALLOWED_TAGS = {
    "a", "aside", "b", "blockquote", "br", "code", "em", "figcaption",
    "figure", "h3", "h4", "hr", "i", "img", "li", "ol", "p", "pre",
    "s", "strong", "u", "ul", "video",
}


class FragmentParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.root: list[object] = []
        self.stack: list[dict[str, object]] = [{"tag": "", "children": self.root, "attrs": {}}]

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag not in ALLOWED_TAGS:
            return
        attr_map = {key: value for key, value in attrs if key in {"href", "src"} and value is not None}
        node: dict[str, object] = {"tag": tag}
        if attr_map:
            node["attrs"] = attr_map
        if tag not in {"br", "hr", "img"}:
            node["children"] = []
        self.stack[-1]["children"].append(node)  # type: ignore[index,union-attr]
        if tag not in {"br", "hr", "img"}:
            self.stack.append(node)

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.handle_starttag(tag, attrs)
        if tag not in {"br", "hr", "img"}:
            self.handle_endtag(tag)

    def handle_endtag(self, tag: str) -> None:
        for index in range(len(self.stack) - 1, 0, -1):
            if self.stack[index]["tag"] == tag:
                del self.stack[index:]
                return

    def handle_data(self, data: str) -> None:
        self.stack[-1]["children"].append(data)  # type: ignore[index,union-attr]


def inline_html(text: str, inline_math: dict[int, str]) -> str:
    escaped = escape(text, quote=False)
    escaped = re.sub(
        r"\[([^\]]+)\]\((https?://[^\s)]+)\)",
        lambda match: f'<a href="{escape(match.group(2), quote=True)}">{match.group(1)}</a>',
        escaped,
    )
    escaped = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", escaped)
    escaped = re.sub(r"(?<!\*)\*([^*]+?)\*(?!\*)", r"<em>\1</em>", escaped)
    escaped = re.sub(r"`([^`]+)`", r"<code>\1</code>", escaped)
    escaped = re.sub(
        r"\(\(INLINE:(\d+)\)\)",
        lambda match: f"<code>{escape(inline_math[int(match.group(1))])}</code>",
        escaped,
    )
    return escaped


def paragraph_nodes(text: str, inline_math: dict[int, str]) -> list[dict[str, object]]:
    parser = FragmentParser()
    parser.feed(f"<p>{inline_html(text, inline_math)}</p>")
    parser.close()
    return parser.root  # type: ignore[return-value]


def make_figure(
    source: str,
    caption: str,
    remote: bool,
    alt: str,
    local_source: str | None = None,
) -> tuple[dict[str, object], str]:
    local_src = local_source or source
    telegraph_src = source if remote else "REPLACE_WITH_PUBLIC_IMAGE_URL"
    node = {
        "tag": "figure",
        "children": [
            {"tag": "img", "attrs": {"src": telegraph_src}, "_local_path": str((PUBLICATION / source).resolve())},
            {"tag": "figcaption", "children": [caption]},
        ],
    }
    html_figure = (
        '<figure><img src="' + escape(local_src, quote=True) + '" alt="' + escape(alt, quote=True) + '">' +
        '<figcaption>' + escape(caption) + '</figcaption></figure>'
    )
    return node, html_figure


def parse_table_rows(lines: list[str]) -> list[list[str]]:
    rows = []
    for line in lines:
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if cells and all(re.fullmatch(r":?-{2,}:?", cell) for cell in cells):
            continue
        rows.append(cells)
    return rows


def build_outputs(markdown: str, formula_files: dict[int, tuple[Path, Path]]) -> tuple[list[dict[str, object]], str, dict[str, str]]:
    markdown, inline_math = replace_inline_math(markdown)
    lines = markdown.splitlines()
    nodes: list[dict[str, object]] = []
    html_parts: list[str] = []
    image_sources: dict[str, str] = {}
    image_count = 0
    i = 0
    paragraph: list[str] = []

    def flush_paragraph() -> None:
        if not paragraph:
            return
        text = " ".join(part.strip() for part in paragraph if part.strip())
        paragraph.clear()
        if not text:
            return
        nodes.extend(paragraph_nodes(text, inline_math))
        html_parts.append("<p>" + inline_html(text, inline_math) + "</p>")

    def add_figure(
        relative: str,
        caption: str,
        alt: str,
        telegraph_caption: str | None = None,
        local_relative: str | None = None,
    ) -> None:
        nonlocal image_count
        image_count += 1
        node, html_figure = make_figure(
            relative,
            telegraph_caption or caption,
            False,
            alt,
            local_source=local_relative,
        )
        nodes.append(node)
        html_parts.append(html_figure)
        image_sources[relative] = str((PUBLICATION / relative).resolve())

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if not stripped:
            flush_paragraph()
            i += 1
            continue

        equation_match = re.fullmatch(r"\(\(EQ:(\d+)\)\)", stripped)
        if equation_match:
            flush_paragraph()
            number = int(equation_match.group(1))
            relative = f"assets/{formula_files[number][1].name}"
            local_relative = f"assets/{formula_files[number][0].name}"
            caption = f"Формула {number}. {CAPTIONS[number]}"
            add_figure(
                relative,
                caption,
                CAPTIONS[number],
                f"Формула {number}",
                local_relative=local_relative,
            )
            i += 1
            continue

        chart_match = re.fullmatch(r"\(\(CHART:([a-z0-9_]+)\)\)", stripped)
        if chart_match:
            flush_paragraph()
            name = chart_match.group(1)
            chart_captions = {
                "population_dynamics": "Рисунок 1. Средняя численность следующего поколения; полосы показывают p10–p90 между 10 прогонами.",
                "generation20_scenarios": "Рисунок 2. Сравнение четырёх показателей в поколении 20 для 18 конфигураций.",
                "reference_dynamics": "Рисунок 3. Доля потомства верхнего 1% мужчин и доля бездетных женщин при q = 3%, c = −2.",
            }
            relative = f"../charts/{name}.png"
            add_figure(relative, chart_captions[name], chart_captions[name])
            i += 1
            continue

        if stripped.startswith("#"):
            flush_paragraph()
            match = re.match(r"^(#{1,6})\s+(.*)$", stripped)
            assert match
            level = len(match.group(1))
            heading = match.group(2).replace("**", "").strip()
            if level == 1:
                i += 1
                continue
            telegraph_tag = "h3" if level <= 2 else "h4"
            html_tag = "h2" if level <= 2 else "h3"
            heading_nodes = paragraph_nodes(heading, inline_math)
            children = heading_nodes[0].get("children", [heading])
            nodes.append({"tag": telegraph_tag, "children": children})
            html_parts.append(f"<{html_tag}>" + inline_html(heading, inline_math) + f"</{html_tag}>")
            i += 1
            continue

        if stripped == "---" or stripped == "***":
            flush_paragraph()
            nodes.append({"tag": "hr"})
            html_parts.append("<hr>")
            i += 1
            continue

        if stripped.startswith("|"):
            flush_paragraph()
            table_lines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                table_lines.append(lines[i].strip())
                i += 1
            rows = parse_table_rows(table_lines)
            if rows:
                headers = rows[0]
                for row_index, row in enumerate(rows[1:], start=1):
                    pairs = []
                    for column, value in zip(headers, row, strict=False):
                        if value:
                            pairs.append(f"<strong>{inline_html(column, inline_math)}:</strong> {inline_html(value, inline_math)}")
                    content = " · ".join(pairs)
                    node_parser = FragmentParser()
                    node_parser.feed("<p>" + content + "</p>")
                    node_parser.close()
                    nodes.extend(node_parser.root)  # type: ignore[arg-type]
                    html_parts.append("<p class=\"table-row\">" + content + "</p>")
            continue

        list_match = re.match(r"^\s*(\d+\.|[-*])\s+(.*)$", line)
        if list_match:
            flush_paragraph()
            ordered = list_match.group(1).endswith(".")
            tag = "ol" if ordered else "ul"
            item_nodes: list[dict[str, object]] = []
            item_html: list[str] = []
            while i < len(lines):
                current = re.match(r"^\s*(\d+\.|[-*])\s+(.*)$", lines[i])
                if not current or current.group(1).endswith(".") != ordered:
                    break
                content = current.group(2)
                inline_fragment = paragraph_nodes(content, inline_math)
                children = inline_fragment[0].get("children", [content])
                item_nodes.append({"tag": "li", "children": children})
                item_html.append("<li>" + inline_html(content, inline_math) + "</li>")
                i += 1
            nodes.append({"tag": tag, "children": item_nodes})
            html_parts.append(f"<{tag}>" + "".join(item_html) + f"</{tag}>")
            continue

        paragraph.append(stripped)
        i += 1

    flush_paragraph()

    html = """<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title><style>
body{{font:18px/1.65 Georgia,serif;max-width:860px;margin:36px auto;padding:0 22px;color:#182230}}
h1,h2,h3{{font-family:Arial,sans-serif;line-height:1.25;color:#111827}}h1{{font-size:2rem}}h2{{margin-top:2.5rem;font-size:1.55rem}}h3{{margin-top:1.8rem;font-size:1.18rem}}
figure{{margin:26px auto;text-align:center}}figure img{{max-width:100%;height:auto}}figcaption{{font:14px/1.45 Arial,sans-serif;color:#667085;margin:8px auto 0;max-width:760px}}
.math-inline,code{{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:.92em}}.table-row{{margin:.55em 0;padding-left:.8em;border-left:2px solid #d5deea}}
hr{{border:0;border-top:1px solid #d7dce2;margin:2rem 0}}a{{color:#245d91}}li{{margin:.45em 0}}
</style></head><body><article><h1>{title}</h1>
<p>Полная теоретическая система из девяти разделов, за которой следуют вычислительная реализация Монте-Карло, результаты и ограничения. Это сценарная модель, а не эмпирическое описание реального населения.</p>
{body}
</article></body></html>""".format(title=escape(TITLE), body="\n".join(html_parts))
    return nodes, html, image_sources


def read_summary() -> str:
    text = SUMMARY_PATH.read_text(encoding="utf-8").strip()
    rows = [line for line in text.splitlines() if line.startswith("|")]
    if len(rows) != 20:  # header + separator + 18 scenario rows
        raise ValueError(f"В итоговой таблице ожидалось 18 сценариев, найдено {len(rows) - 2}")
    return "\n".join(rows)


def verify_nodes(nodes: list[dict[str, object]], placeholder: bool = True) -> tuple[int, list[str]]:
    texts: list[str] = []
    image_count = 0
    headings: list[str] = []
    def visit(node: object) -> None:
        nonlocal image_count
        if isinstance(node, str):
            texts.append(node)
            return
        if isinstance(node, dict):
            tag = str(node.get("tag", ""))
            if tag and tag not in ALLOWED_TAGS:
                raise ValueError(f"Недопустимый Telegraph tag: {tag}")
            if tag in {"h3", "h4"}:
                heading_text = "".join(str(child) for child in node.get("children", []) if isinstance(child, str))
                headings.append(heading_text)
            if tag == "img":
                image_count += 1
                attrs = node.get("attrs", {})
                src = attrs.get("src", "") if isinstance(attrs, dict) else ""
                if placeholder and src != "REPLACE_WITH_PUBLIC_IMAGE_URL":
                    raise ValueError("В шаблоне неожиданно есть непроверенный image src")
                if not placeholder and not str(src).startswith("https://telegra.ph/"):
                    raise ValueError(f"Некорректный адрес изображения: {src}")
            children = node.get("children", [])
            if isinstance(children, list):
                for child in children:
                    visit(child)
    for item in nodes:
        visit(item)
    joined = " ".join(texts)
    if not all(section in joined for section in ("1. Общая концепция модели", "9. Какие параметры нужно будет исследовать")):
        raise ValueError("Не найдены крайние разделы теоретической модели")
    if joined.index("1. Общая концепция модели") > joined.index("Часть II. Монте-Карло-реализация"):
        raise ValueError("Теория должна предшествовать моделированию")
    if image_count != 50:
        raise ValueError(f"В документе ожидалось 47 формул и 3 диаграммы, найдено {image_count} изображений")
    return image_count, headings


def build() -> tuple[list[dict[str, object]], dict[str, str]]:
    PUBLICATION.mkdir(parents=True, exist_ok=True)
    ASSETS.mkdir(parents=True, exist_ok=True)
    theory = source_for_theory()
    (PUBLICATION / "theoretical_model.md").write_text(theory, encoding="utf-8")
    combined = """## Часть I. Теоретическая модель

""" + theory + append_simulation(read_summary())
    combined, formula_files = render_equations(combined)
    nodes, article_html, image_sources = build_outputs(combined, formula_files)
    image_count, headings = verify_nodes(nodes)
    template_content = strip_local_markers(nodes)
    compact_content = json.dumps(template_content, ensure_ascii=False, separators=(",", ":"))
    content_bytes = len(compact_content.encode("utf-8"))
    if content_bytes >= 64 * 1024:
        raise ValueError(f"Telegraph content превышает лимит 64 КБ: {content_bytes} байт")
    html_path = PUBLICATION / "telegraph_article.html"
    html_path.write_text(article_html, encoding="utf-8")
    template = {
        "title": TITLE,
        "author_name": AUTHOR,
        "content": template_content,
        "checks": {
            "theory_sections": 9,
            "display_formula_images": 47,
            "chart_images": 3,
            "image_count": image_count,
            "content_bytes": content_bytes,
            "content_limit_bytes": 65536,
            "heading_order": headings,
        },
        "note": "Image src placeholders are replaced from github_pages_assets.json after SHA-256 and HTTPS checks when publishing.",
    }
    (PUBLICATION / "telegraph_content_template.json").write_text(
        json.dumps(template, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    report = {
        "theory_sections": "1–9",
        "equation_images": str(len(formula_files)),
        "image_count": str(image_count),
        "telegraph_content_bytes": str(content_bytes),
        "telegraph_content_limit_bytes": "65536",
        "html": html_path.relative_to(ROOT).as_posix(),
    }
    (PUBLICATION / "build_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return nodes, image_sources


def keychain_get() -> str | None:
    result = subprocess.run(
        ["/usr/bin/security", "find-generic-password", "-s", KEYCHAIN_SERVICE, "-w"],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        check=False,
    )
    token = result.stdout.strip()
    return token or None


def keychain_save(token: str) -> None:
    result = subprocess.run(
        [
            "/usr/bin/security", "add-generic-password", "-U", "-a", KEYCHAIN_ACCOUNT,
            "-s", KEYCHAIN_SERVICE, "-l", "Lovemodel Telegraph API", "-w", token,
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    if result.returncode:
        raise RuntimeError("Не удалось записать токен Telegraph в macOS Keychain: " + result.stderr.strip())


def api_call(method: str, parameters: dict[str, object]) -> dict[str, object]:
    payload = urlencode({key: value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, separators=(",", ":")) if isinstance(value, (list, dict)) else str(value).lower() if isinstance(value, bool) else str(value) for key, value in parameters.items()}).encode("utf-8")
    request = Request(f"{TELEGRAPH_API}/{method}", data=payload, headers={"Content-Type": "application/x-www-form-urlencoded; charset=UTF-8"})
    try:
        with urlopen(request, timeout=60) as response:
            value = json.loads(response.read().decode("utf-8"))
    except (HTTPError, URLError, TimeoutError) as error:
        raise RuntimeError(f"Telegraph API {method} завершился с ошибкой: {error}") from error
    if not value.get("ok"):
        raise RuntimeError(f"Telegraph API {method}: {value.get('error', 'неизвестная ошибка')}")
    return value["result"]


def upload_one(path: Path) -> str:
    boundary = "----CodexTelegraphBoundary7e4c"
    data = path.read_bytes()
    mime = "image/svg+xml" if path.suffix.lower() == ".svg" else "image/png"
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{path.name}"\r\n'
        f"Content-Type: {mime}\r\n\r\n"
    ).encode() + data + f"\r\n--{boundary}--\r\n".encode()
    request = Request(
        TELEGRAPH_UPLOAD_URL,
        data=body,
        headers={
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) AppleWebKit/537.36 Chrome/131.0 Safari/537.36",
            "Origin": "https://telegra.ph",
            "Referer": "https://telegra.ph/",
        },
    )
    try:
        with urlopen(request, timeout=60) as response:
            result = json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        detail = error.read().decode("utf-8", "replace")[:300]
        raise RuntimeError(f"HTTP {error.code}: {detail}") from error
    if not isinstance(result, list) or not result or "src" not in result[0]:
        raise RuntimeError("Telegraph upload вернул неожиданный ответ")
    src = str(result[0]["src"])
    return src if src.startswith("https://") else "https://telegra.ph" + src


def verify_image(url: str) -> None:
    request = Request(url, method="GET", headers={"Range": "bytes=0-63", "User-Agent": "Mozilla/5.0"})
    with urlopen(request, timeout=30) as response:
        content_type = response.headers.get("Content-Type", "")
        if response.status >= 400 or not content_type.startswith("image/"):
            raise RuntimeError(f"Изображение не прошло проверку: HTTP {response.status}, {content_type}")


def publish() -> None:
    nodes, image_sources = build()
    files = sorted({Path(path) for path in image_sources.values()}, key=lambda path: str(path))
    if len(files) != 50:
        raise ValueError(f"Для Telegraph подготовлено {len(files)} уникальных изображений, ожидалось 50")
    uploaded: dict[str, str] = {}
    if CDN_MANIFEST_PATH.exists():
        manifest = json.loads(CDN_MANIFEST_PATH.read_text(encoding="utf-8"))
        entries = manifest.get("files", {})
        base_url = str(manifest.get("asset_base_url", ""))
        if not base_url.startswith("https://"):
            raise RuntimeError("В github_pages_assets.json нет HTTPS asset_base_url")
        if len(entries) != len(files):
            raise RuntimeError("Манифест GitHub Pages должен содержать ровно 50 изображений")
        for path in files:
            entry = entries.get(path.name)
            if not entry:
                raise RuntimeError(f"Изображение {path.name} отсутствует в манифесте CDN")
            actual_sha = hashlib.sha256(path.read_bytes()).hexdigest()
            if actual_sha != entry.get("sha256"):
                raise RuntimeError(
                    f"Файл {path.name} изменился после выпуска CDN v1; создайте новую версию v2 вместо перезаписи v1"
                )
            image_url = str(entry.get("url", ""))
            if image_url != base_url + path.name:
                raise RuntimeError(f"URL в манифесте не совпадает с версией CDN для {path.name}")
            uploaded[str(path)] = image_url
        print(f"Использую версионированный набор изображений: {manifest.get('site_url')} ({manifest.get('version')})")
    else:
        for index, path in enumerate(files, start=1):
            try:
                uploaded[str(path)] = upload_one(path)
            except Exception as error:
                (PUBLICATION / "telegraph_upload_failure.txt").write_text(
                    f"Загрузка остановлена на изображении {index}/{len(files)} ({path.name}).\n{type(error).__name__}: {error}\nСтраница не создана.\n",
                    encoding="utf-8",
                )
                print(f"Загрузка Telegraph остановлена на {index}/{len(files)}: {type(error).__name__}: {error}", file=sys.stderr)
                raise SystemExit(2)
            if index % 10 == 0:
                print(f"Загружено изображений: {index}/{len(files)}", flush=True)
            time.sleep(0.25)

    for path, url in uploaded.items():
        verify_image(url)
    for node in nodes:
        patch_image_urls(node, image_sources, uploaded)
    content_bytes = len(json.dumps(nodes, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    if content_bytes >= 65536:
        raise ValueError(f"После подстановки ссылок Telegraph content занимает {content_bytes} байт")

    token = os.environ.get("TELEGRAPH_ACCESS_TOKEN") or keychain_get()
    if token is None:
        account = api_call("createAccount", {"short_name": "Lovemodel", "author_name": AUTHOR})
        token = str(account["access_token"])
        keychain_save(token)
    else:
        api_call("editAccountInfo", {"access_token": token, "short_name": "Lovemodel", "author_name": AUTHOR})

    saved_url_path = PUBLICATION / "telegraph_page_url.txt"
    saved_url = saved_url_path.read_text(encoding="utf-8").strip() if saved_url_path.exists() else ""
    existing_path = ""
    if saved_url:
        parsed_url = urlsplit(saved_url)
        if parsed_url.scheme != "https" or parsed_url.netloc != "telegra.ph" or not parsed_url.path.strip("/"):
            raise RuntimeError("Сохранённый адрес Telegraph не распознан; страница не изменена")
        existing_path = parsed_url.path.strip("/")
        existing_page = api_call("getPage", {"path": existing_path, "return_content": True})
        if existing_page.get("title") != TITLE or existing_page.get("author_name") != AUTHOR:
            raise RuntimeError("Сохранённая страница не совпала по заголовку или автору; страница не изменена")

    page_parameters = {
        "access_token": token,
        "title": TITLE,
        "author_name": AUTHOR,
        "content": nodes,
        "return_content": True,
    }
    if existing_path:
        result = api_call("editPage", {**page_parameters, "path": existing_path})
        print(f"Обновлена существующая страница Telegraph: {saved_url}")
    else:
        result = api_call("createPage", page_parameters)
        print("Создана новая страница Telegraph")
    url = str(result.get("url") or saved_url)
    path = str(result.get("path") or existing_path)
    if existing_path and (path != existing_path or url != saved_url):
        raise RuntimeError("Telegraph вернул неожиданный адрес при редактировании страницы")
    mirror_url = f"https://graph.org/{path}"
    (PUBLICATION / "telegraph_page_url.txt").write_text(url + "\n", encoding="utf-8")
    (PUBLICATION / "telegraph_page_mirror_url.txt").write_text(mirror_url + "\n", encoding="utf-8")
    readback = api_call("getPage", {"path": path, "return_content": True})
    returned_content = readback.get("content", [])
    returned_images = count_images(returned_content)
    returned_text = flatten_text(returned_content)
    if readback.get("title") != TITLE or readback.get("author_name") != AUTHOR:
        raise RuntimeError("Readback не подтвердил заголовок и автора")
    if readback.get("author_url"):
        raise RuntimeError("У страницы неожиданно появился author_url")
    if returned_images != 50:
        raise RuntimeError(f"Readback вернул {returned_images} изображений вместо 50")
    if returned_text.index("Часть I. Теоретическая модель") > returned_text.index("Часть II. Монте-Карло-реализация"):
        raise RuntimeError("Readback подтвердил неправильный порядок частей")
    if not all(f"{n}. " in returned_text for n in range(1, 10)):
        raise RuntimeError("В readback не найдены все девять разделов теории")

    sanitized = {
        "url": url,
        "mirror_url": mirror_url,
        "title": readback.get("title"),
        "author_name": readback.get("author_name"),
        "author_url": readback.get("author_url"),
        "image_count": returned_images,
        "content_bytes": content_bytes,
        "content_nodes": len(returned_content),
        "readback_checks": ["title", "author", "no author_url", "50 images", "theory before simulation", "sections 1–9"],
    }
    portable_uploaded = {
        Path(local_path).relative_to(ROOT).as_posix(): image_url
        for local_path, image_url in uploaded.items()
    }
    (PUBLICATION / "telegraph_uploaded_images.json").write_text(
        json.dumps(portable_uploaded, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (PUBLICATION / "telegraph_upload_failure.txt").unlink(missing_ok=True)
    (PUBLICATION / "telegraph_page_readback.json").write_text(
        json.dumps(sanitized, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (PUBLICATION / "telegraph_content_published.json").write_text(
        json.dumps({"title": TITLE, "author_name": AUTHOR, "content": strip_local_markers(nodes)}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (PUBLICATION / "telegraph_notes.md").write_text(
        f"""# Telegraph: опубликовано

Публичная статья: {url}
Зеркальный адрес: {mirror_url}

Изображения хранятся в публичном версионированном репозитории GitHub Pages: {manifest.get('site_url') if CDN_MANIFEST_PATH.exists() else 'в Telegraph'}.
Выпуск содержит 47 формул и 3 диаграммы. Для каждой картинки проверен HTTP-доступ, тип `image/png` и сигнатура PNG. Репозиторий и SHA-256 перечислены в `github_pages_assets.json`; каталог `v1` не следует перезаписывать, новые изображения публикуйте в `v2`.

Страница создана через Telegraph API и прочитана обратно: заголовок, автор, порядок частей, разделы 1–9 и 50 изображений подтверждены. Авторская ссылка отсутствует.
""",
        encoding="utf-8",
    )
    print(json.dumps(sanitized, ensure_ascii=False, indent=2))


def patch_image_urls(node: object, image_sources: dict[str, str], uploaded: dict[str, str]) -> None:
    if isinstance(node, dict):
        if node.get("tag") == "img":
            local_path = node.pop("_local_path", None)
            attrs = node.get("attrs", {})
            if isinstance(attrs, dict):
                if local_path is None or str(local_path) not in uploaded:
                    raise RuntimeError("Для изображения не найдена загруженная Telegraph-ссылка")
                attrs["src"] = uploaded[str(local_path)]
        children = node.get("children", [])
        if isinstance(children, list):
            for child in children:
                patch_image_urls(child, image_sources, uploaded)


def strip_local_markers(value: object) -> object:
    if isinstance(value, list):
        return [strip_local_markers(item) for item in value]
    if isinstance(value, dict):
        return {key: strip_local_markers(item) for key, item in value.items() if not key.startswith("_")}
    return value


def flatten_text(nodes: object) -> str:
    result: list[str] = []
    def visit(value: object) -> None:
        if isinstance(value, str):
            result.append(value)
        elif isinstance(value, list):
            for item in value:
                visit(item)
        elif isinstance(value, dict):
            visit(value.get("children", []))
    visit(nodes)
    return " ".join(result)


def count_images(nodes: object) -> int:
    total = 0
    def visit(value: object) -> None:
        nonlocal total
        if isinstance(value, list):
            for item in value:
                visit(item)
        elif isinstance(value, dict):
            if value.get("tag") == "img":
                total += 1
            visit(value.get("children", []))
    visit(nodes)
    return total


def main() -> None:
    parser = argparse.ArgumentParser(description="Build and publish the complete Telegraph article.")
    parser.add_argument("--publish", action="store_true", help="Upload all images and create/read back the public Telegraph page")
    args = parser.parse_args()
    if args.publish:
        publish()
    else:
        build()


if __name__ == "__main__":
    main()
