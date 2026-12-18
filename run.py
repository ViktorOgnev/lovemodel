from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from model import (
    BASE_SEED,
    FERTILITY_PROBABILITIES,
    FERTILITY_VALUES,
    GENERATIONS,
    INITIAL_FEMALES,
    INITIAL_MALES,
    REPLICATES,
    Scenario,
    scenarios,
    simulate_trajectory,
)


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs"
CHARTS = OUTPUT / "charts"
PUBLICATION = OUTPUT / "publication"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 9,
        "figure.dpi": 150,
        "savefig.dpi": 180,
    }
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the lovemodel Monte Carlo scenario grid."
    )
    parser.add_argument("--replicates", type=int, default=REPLICATES)
    parser.add_argument("--generations", type=int, default=GENERATIONS)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--initial-males", type=int, default=INITIAL_MALES)
    parser.add_argument("--initial-females", type=int, default=INITIAL_FEMALES)
    parser.add_argument("--output-dir", default="outputs")
    return parser.parse_args()


def all_scenarios() -> list[Scenario]:
    return scenarios()


def run_one(
    scenario: Scenario,
    replicate: int,
    generations: int,
    initial_males: int = INITIAL_MALES,
    initial_females: int = INITIAL_FEMALES,
) -> tuple[str, int, list[dict[str, float | int | str]]]:
    return (
        scenario.scenario_id,
        replicate,
        simulate_trajectory(
            scenario, replicate, generations, initial_males, initial_females
        ),
    )


def summarize(raw: pl.DataFrame) -> pl.DataFrame:
    keys = [
        "scenario_id",
        "visibility",
        "target_share",
        "cutoff",
        "generation",
    ]
    metrics = [
        "population_start",
        "population_next",
        "births",
        "female_potential_slots",
        "male_capacity_slots",
        "unmatched_female_slots",
        "unused_male_slots",
        "female_childless_share",
        "male_childless_share",
        "mean_children_per_female",
        "mean_children_per_male",
        "male_children_gini",
        "male_top_1_share",
        "male_top_5_share",
        "male_top_20_share",
        "mean_search_attempts",
        "mean_male_trait_start",
        "sd_male_trait_start",
        "mean_female_trait_start",
        "sd_female_trait_start",
        "mean_trait_next",
    ]
    aggregations: list[pl.Expr] = []
    for metric in metrics:
        aggregations.extend(
            [
                pl.col(metric).mean().alias(f"{metric}_mean"),
                pl.col(metric).std(ddof=1).alias(f"{metric}_sd"),
                pl.col(metric).quantile(0.1).alias(f"{metric}_p10"),
                pl.col(metric).quantile(0.9).alias(f"{metric}_p90"),
            ]
        )
    return raw.group_by(keys).agg(aggregations).sort(
        ["cutoff", "target_share", "visibility", "generation"]
    )


def write_final_summary_markdown(summary: pl.DataFrame, generations: int) -> None:
    final = summary.filter(pl.col("generation") == generations).sort(
        ["target_share", "cutoff", "visibility"]
    )
    lines = [
        f"# Итоговые результаты: поколение {generations}",
        "",
        "Среднее и p10–p90 по случайным прогонам; p10–p90 показывает межпрогонный разброс.",
        "",
        "| V | q | c | Численность | Женщины без детей | Джини детей мужчин | Потомство верхнего 1% мужчин |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in final.iter_rows(named=True):
        population = (
            f"{row['population_next_mean']:,.0f} "
            f"({row['population_next_p10']:,.0f}–{row['population_next_p90']:,.0f})"
        )
        lines.append(
            f"| {row['visibility']:g} | {row['target_share']:.0%} | "
            f"{row['cutoff']:g} | {population} | "
            f"{row['female_childless_share_mean']:.1%} | "
            f"{row['male_children_gini_mean']:.3f} | "
            f"{row['male_top_1_share_mean']:.1%} |"
        )
    (OUTPUT / "generation_final_summary.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def draw_population_trajectories(
    summary: pl.DataFrame, replicates: int
) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.8), sharex=True)
    colors = {0.0: "#64748b", 0.5: "#e08a27", 1.0: "#2878b5"}
    for row, cutoff in enumerate((-2.0, -3.0)):
        for col, target_share in enumerate((0.01, 0.03, 0.05)):
            ax = axes[row, col]
            subset = summary.filter(
                (pl.col("cutoff") == cutoff)
                & (pl.col("target_share") == target_share)
            )
            for visibility in (0.0, 0.5, 1.0):
                group = subset.filter(pl.col("visibility") == visibility)
                x = group.get_column("generation").to_numpy()
                median = group.get_column("population_next_mean").to_numpy()
                lower = group.get_column("population_next_p10").to_numpy()
                upper = group.get_column("population_next_p90").to_numpy()
                ax.plot(
                    x,
                    median,
                    color=colors[visibility],
                    label=f"V={visibility:g}",
                    linewidth=1.8,
                )
                ax.fill_between(x, lower, upper, color=colors[visibility], alpha=0.12)
            ax.set_title(f"q={target_share:.0%}, c={cutoff:g}")
            ax.grid(axis="y", alpha=0.2)
            if col == 0:
                ax.set_ylabel("Численность следующего поколения")
            if row == 1:
                ax.set_xlabel("Поколение")
            if row == 0 and col == 2:
                ax.legend(frameon=False, loc="best")
    fig.suptitle(
        "Динамика численности по сценариям\n"
        f"линия — среднее {replicates} прогонов, полоса — p10–p90 между прогонами",
        y=1.02,
        fontsize=13,
    )
    fig.tight_layout()
    fig.savefig(CHARTS / "population_dynamics.png", bbox_inches="tight")
    fig.savefig(CHARTS / "population_dynamics.svg", bbox_inches="tight")
    plt.close(fig)


def draw_final_heatmaps(summary: pl.DataFrame) -> None:
    final = summary.filter(pl.col("generation") == summary.get_column("generation").max())
    metrics = [
        ("population_next_mean", "Численность потомков"),
        ("female_childless_share_mean", "Женщины без детей"),
        ("male_children_gini_mean", "Джини числа детей мужчин"),
        ("male_top_1_share_mean", "Доля детей у верхнего 1% мужчин"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.0))
    for ax, (metric, title) in zip(axes.flat, metrics, strict=True):
        for cutoff, marker, color in ((-2.0, "o", "#2878b5"), (-3.0, "s", "#e08a27")):
            for visibility in (0.0, 0.5, 1.0):
                points = final.filter(
                    (pl.col("cutoff") == cutoff)
                    & (pl.col("visibility") == visibility)
                ).sort("target_share")
                ax.plot(
                    points.get_column("target_share").to_numpy() * 100.0,
                    points.get_column(metric).to_numpy(),
                    marker=marker,
                    color=color,
                    alpha=0.45 + 0.25 * visibility,
                    linestyle={0.0: ":", 0.5: "--", 1.0: "-"}[visibility],
                    label=f"c={cutoff:g}, V={visibility:g}",
                )
        ax.set_title(title)
        ax.set_xlabel("Целевой кластер q (%)")
        ax.set_xticks([1, 3, 5])
        ax.grid(alpha=0.2)
        ax.legend(fontsize=7, frameon=False, ncol=2)
        if "share" in metric or "childless" in metric or "gini" in metric:
            ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.1%}"))
    generation = int(final.get_column("generation").max())
    fig.suptitle(f"Сравнение сценариев в поколении {generation}", fontsize=13)
    fig.tight_layout()
    fig.savefig(CHARTS / "generation20_scenarios.png", bbox_inches="tight")
    fig.savefig(CHARTS / "generation20_scenarios.svg", bbox_inches="tight")
    plt.close(fig)


def draw_reference_dynamics(summary: pl.DataFrame) -> None:
    reference = summary.filter(
        (pl.col("target_share") == 0.03) & (pl.col("cutoff") == -2.0)
    )
    colors = {0.0: "#64748b", 0.5: "#e08a27", 1.0: "#2878b5"}
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    for visibility in (0.0, 0.5, 1.0):
        group = reference.filter(pl.col("visibility") == visibility)
        x = group.get_column("generation").to_numpy()
        for ax, metric, title in (
            (axes[0], "male_top_1_share", "Доля детей у верхнего 1% мужчин"),
            (axes[1], "female_childless_share", "Доля женщин без детей"),
        ):
            mean = group.get_column(f"{metric}_mean").to_numpy()
            low = group.get_column(f"{metric}_p10").to_numpy()
            high = group.get_column(f"{metric}_p90").to_numpy()
            ax.plot(x, mean, color=colors[visibility], label=f"V={visibility:g}")
            ax.fill_between(x, low, high, color=colors[visibility], alpha=0.13)
            ax.set_title(title)
            ax.set_xlabel("Поколение")
            ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.1%}"))
            ax.grid(alpha=0.2)
    axes[0].legend(frameon=False)
    fig.suptitle("Динамика концентрации и бездетности при q=3%, c=−2")
    fig.tight_layout()
    fig.savefig(CHARTS / "reference_dynamics.png", bbox_inches="tight")
    fig.savefig(CHARTS / "reference_dynamics.svg", bbox_inches="tight")
    plt.close(fig)


def metric_value(final: pl.DataFrame, metric: str, scenario: Scenario) -> float:
    value = final.filter(
        (pl.col("visibility") == scenario.visibility)
        & (pl.col("target_share") == scenario.target_share)
        & (pl.col("cutoff") == scenario.cutoff)
    ).get_column(f"{metric}_mean")
    return float(value[0])


def metric_percentile(
    final: pl.DataFrame, metric: str, scenario: Scenario, percentile: str
) -> float:
    value = final.filter(
        (pl.col("visibility") == scenario.visibility)
        & (pl.col("target_share") == scenario.target_share)
        & (pl.col("cutoff") == scenario.cutoff)
    ).get_column(f"{metric}_{percentile}")
    return float(value[0])


def write_formula_svgs() -> None:
    formulas = {
        "reproductive_capacity": r"$\lambda_i=\lambda_0 e^{\rho X_i}\,\frac{1}{1+e^{-a(X_i-c)}}$",
        "choice_weight": r"$w_{ji}=\exp\!\left(\beta_w\,\widehat R_{ji}\right)$",
        "inheritance": r"$X_{child},Y_{child}=\frac{X_f+Y_m}{2}+\varepsilon,\quad \varepsilon\sim\mathcal{N}(0,\sigma_e^2)$",
        "population": r"$N_{t+1}=\sum_{i,j}Z_{ij},\qquad Z_{ij}=\text{число детей пары }(i,j)$",
    }
    for name, formula in formulas.items():
        fig = plt.figure(figsize=(10.5, 1.0))
        fig.text(0.02, 0.52, formula, fontsize=22, va="center")
        fig.patch.set_alpha(0)
        fig.savefig(PUBLICATION / "assets" / f"{name}.svg", transparent=True, bbox_inches="tight")
        fig.savefig(PUBLICATION / "assets" / f"{name}.png", dpi=240, transparent=True, bbox_inches="tight")
        plt.close(fig)


def write_publication(summary: pl.DataFrame, args: argparse.Namespace) -> None:
    assets = PUBLICATION / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    final = summary.filter(pl.col("generation") == args.generations)
    reference = Scenario(1.0, 0.03, -2.0)
    middle = Scenario(0.5, 0.03, -2.0)
    local = Scenario(0.0, 0.03, -2.0)
    pop_v1 = round(metric_value(final, "population_next", reference))
    pop_v05 = round(metric_value(final, "population_next", middle))
    pop_v0 = round(metric_value(final, "population_next", local))
    pop_v1_p10 = round(metric_percentile(final, "population_next", reference, "p10"))
    pop_v1_p90 = round(metric_percentile(final, "population_next", reference, "p90"))
    gini_v1 = metric_value(final, "male_children_gini", reference)
    female_childless_v1 = metric_value(final, "female_childless_share", reference)
    top1_v1 = metric_value(final, "male_top_1_share", reference)
    top1_v1_p10 = metric_percentile(final, "male_top_1_share", reference, "p10")
    top1_v1_p90 = metric_percentile(final, "male_top_1_share", reference, "p90")
    generations_phrase = f"{args.generations} поколений"
    initial_males_text = f"{args.initial_males:,}".replace(",", " ")
    initial_females_text = f"{args.initial_females:,}".replace(",", " ")
    telegram = f"""*Что происходит с репродуктивным успехом в модели выбора партнёров?*

Я запустил Монте-Карло: {initial_males_text} мужчин и {initial_females_text} женщин в начальной популяции, {generations_phrase}, 18 сочетаний параметров и {args.replicates} случайных прогонов на каждый сценарий — всего {18 * args.replicates} траекторий.

В сценарии q=3%, c=−2 средняя численность поколения {args.generations} составила: V=0 — *{pop_v0:,}*, V=0,5 — *{pop_v05:,}*, V=1 — *{pop_v1:,}* человек. Связь с видимостью здесь немонотонная. Для V=1 разброс p10–p90 между прогонами — {pop_v1_p10:,}–{pop_v1_p90:,}.

При V=1 доля женщин без детей — *{female_childless_v1:.1%}*, Джини числа детей у мужчин — *{gini_v1:.3f}*, доля потомства у верхнего 1% мужчин — *{top1_v1:.1%}* (p10–p90: {top1_v1_p10:.1%}–{top1_v1_p90:.1%}).

Пик при V=0,5 возникает из правил числа попыток и перехода к альтернативам. Результаты показывают работу выбранного механизма поиска; оценка эффекта видимости в реальном обществе потребует эмпирических данных. Женская фертильность взята из распределения CDC; каждый ребёнок получает одного отца и мать; характеристики наследуются с шумом.

Полный разбор, уравнения, диаграммы и таблица сценариев: [ссылка на статью Telegraph после публикации]."""
    (PUBLICATION / "telegram_post.md").write_text(telegram, encoding="utf-8")
    (PUBLICATION / "telegram_post.txt").write_text(
        telegram.replace("*", ""), encoding="utf-8"
    )
    telegram_html = (
        f"<b>Что происходит с репродуктивным успехом в модели выбора партнёров?</b>\n\n"
        f"Я запустил Монте-Карло: {initial_males_text} мужчин и {initial_females_text} женщин в начальной популяции, {generations_phrase}, 18 сочетаний параметров и {args.replicates} случайных прогонов на каждый сценарий — всего {18 * args.replicates} траекторий.\n\n"
        f"При q=3%, c=−2 средняя численность поколения {args.generations}: V=0 — <b>{pop_v0:,}</b>, V=0,5 — <b>{pop_v05:,}</b>, V=1 — <b>{pop_v1:,}</b> человек. Для V=1 разброс p10–p90 — {pop_v1_p10:,}–{pop_v1_p90:,}.\n"
        "Пик при V=0,5 возникает из правил числа попыток и перехода к альтернативам. Цифры показывают динамику при выбранных правилах; оценка эффекта видимости потребует эмпирических данных.\n\n"
        f"В сценарии V=1: доля женщин без детей — <b>{female_childless_v1:.1%}</b>, Джини числа детей мужчин — <b>{gini_v1:.3f}</b>, доля потомства верхнего 1% мужчин — <b>{top1_v1:.1%}</b> (p10–p90: {top1_v1_p10:.1%}–{top1_v1_p90:.1%}).\n\n"
        "Показатели отражают выбранную формализацию. Для выводов о реальном обществе нужны эмпирические данные. Полный разбор, уравнения и диаграммы: [ссылка на статью Telegraph после публикации]."
    )
    (PUBLICATION / "telegram_post.html").write_text(
        telegram_html, encoding="utf-8"
    )

    chart_assets = [
        ("population_dynamics.png", "Рисунок 1. Численность поколения по сценариям; полоса показывает p10–p90 между прогонами."),
        ("generation20_scenarios.png", "Рисунок 2. Итоговые показатели сценариев в последнем рассчитанном поколении."),
        ("reference_dynamics.png", "Рисунок 3. Концентрация потомства и бездетность при q=3%, c=−2."),
    ]
    for filename, _ in chart_assets:
        (assets / filename).write_bytes((CHARTS / filename).read_bytes())
    write_formula_svgs()

    complete_article = PUBLICATION / "telegraph_article.html"
    if complete_article.exists() and "Часть I. Теоретическая модель" in complete_article.read_text(encoding="utf-8"):
        print(
            "Сохранена полная статья Telegraph. Чтобы обновить в ней результаты после нового прогона, "
            "запустите: uv run python build_publication.py"
        )
        return

    article = f"""<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Асимметрия брачного выбора: Монте-Карло-модель</title>
<style>body{{font:18px/1.6 Georgia,serif;max-width:820px;margin:40px auto;padding:0 20px;color:#172033}}h1,h2{{line-height:1.2}}figure{{margin:28px 0}}figure img{{max-width:100%;height:auto}}figcaption{{font:14px/1.4 Arial,sans-serif;color:#667085;margin-top:8px}}.formula{{display:block;max-width:100%;margin:24px auto}}.note{{background:#f2f5f9;padding:14px 18px;border-radius:8px}}</style></head>
<body><article>
<h1>Асимметрия брачного выбора и репродуктивный успех: Монте-Карло-модель</h1>
<p>Симуляция показывает, как заданная концентрация выбора, информационная видимость и неодинаковый репродуктивный успех меняют динамику популяции при выбранных предпосылках. Для оценки реального поведения нужны эмпирические данные и отдельная калибровка.</p>
<p>Старт: {initial_males_text} мужчин и {initial_females_text} женщин. Рассчитано {args.generations} поколений, 18 конфигураций и {args.replicates} случайных прогонов на конфигурацию — {18 * args.replicates} траекторий.</p>
<h2>Как устроена симуляция</h2>
<p>У мужчин и женщин есть отдельные латентные признаки привлекательности. Женская оценка мужчин имеет заданную массу у нуля и положительную часть с распределением Вейбулла; мужские оценки женщин сосредоточены вокруг 5/10. Сценарий V задаёт вероятность обращаться к глобальному пулу выбора вместо локального, q — размер целевого верхнего кластера, c — порог в функции репродуктивной доступности мужчины.</p>
<ul><li>Стартовые признаки: стандартное нормальное распределение; группы локального знакомства — по 500 человек.</li><li>Женская оценка мужчин: 80% массы на нуле, верхние 20% рангов преобразованы квантилями Weibull(k=0,7; λ=2) и ограничены 10 баллами.</li><li>Мужская оценка женщин: нормальный шум с σ=0,78 вокруг 5/10, ограниченный шкалой 0–10; при каждом предложении мужчины с большей оценкой женщины имеют больший приоритет.</li><li>Женский выбор: β<sub>w</sub>=0,5; глобальное сравнение уменьшает оценку кандидатов ниже топ-кластера с коэффициентом γ=1.</li><li>Вероятность глобального поиска равна V; целевой кластер q составляет 1%, 3% или 5%. После первой неудачи вероятность перейти к альтернативе — exp(−0,2−0,8V); число попыток — 2, 4 или 5 для V=0, 0,5 и 1. В этой версии время поиска и готовность принять альтернативу учитываются через число попыток и вероятность перехода между пулами.</li><li>Репродуктивная ёмкость: ρ=0,8, наклон логистического порога a=4, c=−2 или −3; число потенциальных детей мужчины генерируется распределением Пуассона.</li><li>Наследственный и средовой шум: σ<sub>e</sub>=0,25; каждый ребёнок случайно относится к одному из двух полов с вероятностью 1/2.</li></ul>
<figure><img class="formula" src="assets/choice_weight.svg"><figcaption>Вес кандидата в выборе; оценка зависит от ранга и видимости верхнего кластера.</figcaption></figure>
<figure><img class="formula" src="assets/reproductive_capacity.svg"><figcaption>Ожидаемая репродуктивная ёмкость мужчины: экспоненциальная часть и логистический порог.</figcaption></figure>
<p>Параметр λ<sub>0</sub> калибруется отдельно для каждого c так, чтобы в начальной популяции сумма ожидаемых мужских ёмкостей совпадала со средним числом потенциальных детских мест у женщин (2,1 на женщину). Далее калибровка фиксируется; её нельзя трактовать как оценку реального числа детей мужчин.</p>
<p>Симуляция не строит полную матрицу всех пар. Каждая потенциальная детская позиция конкретной женщины предлагает кандидата, а мужчина принимает ограниченное число предложений. Незаполненные материнские позиции означают, что в сценарии не все потенциальные рождения реализовались.</p>
<p>Каждый ребёнок имеет одного отца и одну мать. Для каждого пола признак следующего поколения рассчитывается как среднее родительских признаков плюс независимый нормальный шум наследования.</p>
<figure><img class="formula" src="assets/inheritance.svg"><figcaption>Наследование с отдельной случайной вариацией.</figcaption></figure>
<figure><img class="formula" src="assets/population.svg"><figcaption>Общая численность поколения определяется числом сформированных родительских связей.</figcaption></figure>
<h2>Что получилось</h2>
<p>При q=3%, c=−2 средняя численность поколения {args.generations} составила: V=0 — <strong>{pop_v0:,}</strong>, V=0,5 — <strong>{pop_v05:,}</strong>, V=1 — <strong>{pop_v1:,}</strong>. Для V=1 диапазон p10–p90 по прогонам — <strong>{pop_v1_p10:,}–{pop_v1_p90:,}</strong>. Пик при V=0,5 возникает из дискретных правил числа попыток и вероятности перехода к альтернативам; он показывает динамику этой формализации.</p>
<p>В этом же сценарии V=1 бездетными остались <strong>{female_childless_v1:.1%}</strong> женщин, Джини числа детей у мужчин составил <strong>{gini_v1:.3f}</strong>, а верхний 1% мужчин получил <strong>{top1_v1:.1%}</strong> потомства (p10–p90: {top1_v1_p10:.1%}–{top1_v1_p90:.1%}). Для прогноза по реальной популяции потребуются эмпирические данные и калибровка параметров.</p>
<p>В первом поколении фактических рождений меньше потенциальных детских мест: не все предложения находят мужчину с оставшейся ёмкостью. Численность в графике показывает фактическое число родившихся детей, затем распределённых между полами.</p>
<p>Полосы на графиках показывают разброс p10–p90 между {args.replicates} случайными прогонами и характеризуют вариативность повторов.</p>
"""
    for filename, caption in chart_assets:
        article += f'<figure><img src="assets/{filename}"><figcaption>{caption}</figcaption></figure>\n'
    article += f"""<h2>Ограничения интерпретации</h2>
<p>Среднее число детей и распределение семейных размеров применены к каждой моделируемой когорте. Категория 4+ в исходной таблице CDC открытая; в расчёте её представили смесью 4 и 5 детей, подобранной к указанному CDC среднему 2,1. Использованы опубликованные доли и среднее; индивидуальные микроданные не применялись. В показанном на исходном скриншоте значении 1,54 обнаружено расхождение с <a href="https://stacks.cdc.gov/view/cdc/264997/cdc_264997_DS1.pdf#page=10">таблицей CDC</a>: в статье приведены значение и распределение из первичного источника.</p>
<p>Параметры симуляции не оценивались по индивидуальным данным. Поведение меняется при изменении шкал выбора, наследственного шума, женской фертильности и механизма принятия предложений. Для выводов о реальном поведении необходимы наблюдаемые данные и эмпирическая калибровка модели.</p>
<p>Для сопоставимости сценариев в каждом повторе использованы одинаковые начальные популяции. Результаты всех 18 конфигураций и {args.replicates} повторов приложены в таблицах CSV и Parquet.</p>
<h2>Источники</h2>
<ul><li><a href="https://stacks.cdc.gov/view/cdc/264997/cdc_264997_DS1.pdf#page=10">CDC, таблица 2</a>: женщины 40–44 лет по числу рождённых детей, США, 2011–2015. Среднее в первичном отчёте — 2,1; таблица использована для приближённого распределения фертильности.</li><li><a href="https://aa.unfpa.org/sites/default/files/pub-pdf/Policy_responses_low_fertility_UNFPA_WP_Final_corrections_7Feb2020_CLEAN.pdf#page=13">UNFPA, Figure 3</a>: распределение числа детей в когортах 1971–1975 годов по странам; источник из приложенного скриншота, в симуляцию не включён.</li></ul>
<p class="note">Модель показывает чувствительность результатов к предпосылкам. Оценка причинных эффектов и статистическое описание населения требуют отдельного эмпирического исследования.</p>
</article></body></html>"""
    (PUBLICATION / "telegraph_article.html").write_text(article, encoding="utf-8")

    def paragraph(text: str) -> dict[str, object]:
        return {"tag": "p", "children": [text]}

    def image_figure(filename: str, caption: str) -> dict[str, object]:
        return {
            "tag": "figure",
            "children": [
                {
                    "tag": "img",
                    "attrs": {
                        "src": f"https://REPLACE_WITH_PUBLIC_IMAGE_URL/{filename}"
                    },
                },
                {"tag": "figcaption", "children": [caption]},
            ],
        }

    telegraph_content: list[dict[str, object]] = [
        {"tag": "h3", "children": ["Асимметрия брачного выбора и репродуктивный успех"]},
        paragraph(
            f"Монте-Карло-модель: старт {initial_males_text} мужчин и {initial_females_text} женщин, "
            f"{args.generations} поколений, 18 конфигураций, {args.replicates} "
            f"прогонов на конфигурацию — {18 * args.replicates} траекторий. "
            "Результаты показывают сценарную динамику при выбранных предпосылках; выводы о реальном населении требуют эмпирических данных."
        ),
        {"tag": "h3", "children": ["Правила модели"]},
        {
            "tag": "ul",
            "children": [
                {"tag": "li", "children": ["V — вероятность поиска в глобальном пуле; q — целевая доля верхнего кластера (1%, 3%, 5%)."]},
                {"tag": "li", "children": ["c = −2 или −3 задаёт логистический порог мужской репродуктивной ёмкости; её реализация — распределение Пуассона."]},
                {"tag": "li", "children": ["Фертильность женщин основана на таблице CDC. Открытая категория 4+ приближена смесью 4 и 5 детей к среднему 2,1."]},
                {"tag": "li", "children": ["Каждый ребёнок имеет одного отца и одну мать; число рождений ограничивают потенциальные детские места женщин и мужская ёмкость."]},
                {"tag": "li", "children": ["Характеристики следующего поколения наследуют среднее родительских признаков плюс нормальный шум σₑ=0,25."]},
            ],
        },
        image_figure("choice_weight.png", "Вес кандидата в выборе."),
        image_figure("reproductive_capacity.png", "Репродуктивная ёмкость мужчины."),
        image_figure("inheritance.png", "Наследование признака с шумом."),
        image_figure("population.png", "Число рождений определяет следующее поколение."),
        {"tag": "h3", "children": ["Результаты"]},
        paragraph(
            f"При q=3%, c=−2 средняя численность поколения {args.generations}: "
            f"V=0 — {pop_v0:,}; V=0,5 — {pop_v05:,}; V=1 — {pop_v1:,}. "
            "В этом сценарии эффект видимости немонотонный. Для V=1 разброс p10–p90 "
            f"среди прогонов — {pop_v1_p10:,}–{pop_v1_p90:,}."
        ),
        paragraph(
            "Промежуточный пик при V=0,5 частично задан самим правилом числа "
            "попыток и перехода к альтернативам. Этот пик показывает реакцию "
            "механики поиска на заданную видимость в данной формализации."
        ),
        paragraph(
            f"При V=1 доля женщин без детей — {female_childless_v1:.1%}; "
            f"Джини числа детей мужчин — {gini_v1:.3f}; доля потомства верхнего "
            f"1% мужчин — {top1_v1:.1%} (p10–p90: {top1_v1_p10:.1%}–{top1_v1_p90:.1%})."
        ),
        paragraph(
            "Результаты чувствительны к вероятности перехода к альтернативам, числу "
            "попыток, фертильности, функции выбора и наследственному шуму. Параметры "
            "не оценивались по индивидуальным данным; модель не устанавливает причинность."
        ),
    ]
    telegraph_content.extend(
        image_figure(filename, caption) for filename, caption in chart_assets
    )
    telegraph_content.extend(
        [
            {"tag": "h3", "children": ["Источники"]},
            {
                "tag": "p",
                "children": [
                    {"tag": "a", "attrs": {"href": "https://stacks.cdc.gov/view/cdc/264997/cdc_264997_DS1.pdf#page=10"}, "children": ["CDC, таблица 2"]},
                    ": распределение числа рождённых детей и опубликованное среднее 2,1. ",
                    {"tag": "a", "attrs": {"href": "https://aa.unfpa.org/sites/default/files/pub-pdf/Policy_responses_low_fertility_UNFPA_WP_Final_corrections_7Feb2020_CLEAN.pdf#page=13"}, "children": ["UNFPA, Figure 3"]},
                    ": источник из приложенного скриншота, в симуляцию не включён.",
                ],
            },
        ]
    )
    telegraph_template = {
        "title": "Асимметрия брачного выбора: результаты Монте-Карло",
        "content": telegraph_content,
        "image_files_to_upload": sorted(
            [path.name for path in assets.glob("*.png")]
        ),
        "note": "Replace image URL placeholders with public HTTPS image URLs before createPage. The official Telegraph API documents page creation and img src nodes, but no image-upload method.",
    }
    (PUBLICATION / "telegraph_content_template.json").write_text(
        json.dumps(telegraph_template, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (PUBLICATION / "telegraph_notes.md").write_text(
        """# Подготовка к Telegraph

Локальный HTML сохраняет формулы как SVG и диаграммы как PNG. JSON-шаблон `telegraph_content_template.json` содержит структуру content для Telegraph; уравнения переданы как PNG. В документированном API `createPage` принимает DOM-подобные узлы с `img src`; загрузка файлов не описана как отдельный API-метод. Перед публикацией замените `REPLACE_WITH_PUBLIC_IMAGE_URL` на публичные HTTPS-адреса изображений.

Описание API: https://telegra.ph/api

Внешняя публикация не выполнялась. Числа и подписи сформированы из `generation_summary.csv`.
""",
        encoding="utf-8",
    )


def main() -> None:
    global OUTPUT, CHARTS, PUBLICATION
    args = parse_args()
    if (
        args.replicates < 2
        or args.generations < 1
        or args.workers < 1
        or args.initial_males < 1
        or args.initial_females < 1
    ):
        raise SystemExit(
            "Задайте минимум 2 повтора, 1 поколение, 1 worker и по одному человеку каждого пола."
        )
    output_dir = Path(args.output_dir).expanduser()
    OUTPUT = output_dir if output_dir.is_absolute() else ROOT / output_dir
    CHARTS = OUTPUT / "charts"
    PUBLICATION = OUTPUT / "publication"
    OUTPUT.mkdir(parents=True, exist_ok=True)
    CHARTS.mkdir(parents=True, exist_ok=True)
    PUBLICATION.mkdir(parents=True, exist_ok=True)

    scenarios_list = all_scenarios()
    results: list[dict[str, float | int | str]] = []
    total = len(scenarios_list) * args.replicates
    completed = 0
    checkpoint_path = OUTPUT / "trajectory_checkpoint.jsonl"
    checkpoint_meta_path = OUTPUT / "trajectory_checkpoint_meta.json"
    checkpoint_config = {
        "replicates": args.replicates,
        "generations": args.generations,
        "initial_males": args.initial_males,
        "initial_females": args.initial_females,
        "scenario_count": len(scenarios_list),
        "base_seed": BASE_SEED,
    }
    if checkpoint_path.exists():
        if not checkpoint_meta_path.exists():
            raise SystemExit(
                f"Найден checkpoint без метаданных: {checkpoint_path}"
            )
        saved_config = json.loads(checkpoint_meta_path.read_text(encoding="utf-8"))
        if saved_config != checkpoint_config:
            raise SystemExit(
                "Параметры запуска отличаются от незавершённого checkpoint. "
                f"Проверьте файлы checkpoint в {OUTPUT}."
            )
        with checkpoint_path.open(encoding="utf-8") as checkpoint:
            for line in checkpoint:
                record = json.loads(line)
                results.extend(record["rows"])
                completed += 1
    else:
        checkpoint_meta_path.write_text(
            json.dumps(checkpoint_config, indent=2), encoding="utf-8"
        )

    completed_keys = {
        (str(row["scenario_id"]), int(row["replicate"])) for row in results
    }
    tasks = [
        (scenario, replicate)
        for scenario in scenarios_list
        for replicate in range(args.replicates)
        if (scenario.scenario_id, replicate) not in completed_keys
    ]
    print(
        f"Запуск: {len(tasks)} траекторий осталось, "
        f"workers={args.workers}.",
        flush=True,
    )
    with checkpoint_path.open("a", encoding="utf-8") as checkpoint:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = {
                executor.submit(
                    run_one,
                    scenario,
                    replicate,
                    args.generations,
                    args.initial_males,
                    args.initial_females,
                ): (
                    scenario.scenario_id,
                    replicate,
                )
                for scenario, replicate in tasks
            }
            for future in as_completed(futures):
                scenario_id, replicate, trajectory = future.result()
                results.extend(trajectory)
                checkpoint.write(
                    json.dumps(
                        {
                            "scenario_id": scenario_id,
                            "replicate": replicate,
                            "rows": trajectory,
                        },
                        separators=(",", ":"),
                    )
                    + "\n"
                )
                checkpoint.flush()
                completed += 1
                print(
                    f"[{completed}/{total}] {scenario_id}, "
                    f"replicate={replicate + 1}",
                    flush=True,
                )

    raw = pl.DataFrame(results).sort(
        ["scenario_id", "replicate", "generation"]
    )
    summary = summarize(raw)
    raw.write_parquet(OUTPUT / "simulation_raw.parquet", compression="zstd")
    raw.write_csv(OUTPUT / "simulation_raw.csv")
    summary.write_parquet(OUTPUT / "generation_summary.parquet", compression="zstd")
    summary.write_csv(OUTPUT / "generation_summary.csv")
    summary.filter(pl.col("generation") == args.generations).write_csv(
        OUTPUT / "generation_final_summary.csv"
    )
    write_final_summary_markdown(summary, args.generations)
    pl.DataFrame(
        {
            "children": FERTILITY_VALUES,
            "probability": FERTILITY_PROBABILITIES,
        }
    ).write_csv(OUTPUT / "fertility_profile.csv")

    draw_population_trajectories(summary, args.replicates)
    draw_final_heatmaps(summary)
    draw_reference_dynamics(summary)
    write_publication(summary, args)
    config = {
        "initial_males": args.initial_males,
        "initial_females": args.initial_females,
        "generations": args.generations,
        "replicates_per_scenario": args.replicates,
        "scenario_count": len(scenarios_list),
        "trajectory_count": total,
        "workers": args.workers,
        "output_dir": args.output_dir,
        "scenarios": [scenario.__dict__ for scenario in scenarios_list],
        "base_seed": BASE_SEED,
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "polars": pl.__version__,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (OUTPUT / "config_used.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    checkpoint_path.unlink(missing_ok=True)
    checkpoint_meta_path.unlink(missing_ok=True)
    print(f"\nГотово: {total} траекторий, {raw.height} строк.")
    print(f"Результаты: {OUTPUT}")


if __name__ == "__main__":
    main()
