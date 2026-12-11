"""Разведочный анализ: проверки гипотез, сводные таблицы и графики.

Функции модуля соответствуют разделам 2.3 (проверка географических
признаков и CLTV) и 2.5 (разведочный анализ) отчёта. Все функции
возвращают новые объекты и не изменяют переданные таблицы.
"""

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from scipy.stats import chi2_contingency, mannwhitneyu
from sklearn.base import BaseEstimator
from sklearn.cluster import KMeans
from sklearn.model_selection import cross_val_score

from churn.data import TARGET

CLASS_LABELS = {0: "остался", 1: "ушёл"}
CLASS_PALETTE = {"остался": "tab:blue", "ушёл": "tab:orange"}
_FONT_SIZE = 12


def geo_chi2_pvalues(
    df: pd.DataFrame, n_groups: int = 8, random_state: int = 42
) -> pd.Series:
    """Проверяет критерием χ², зависит ли отток от региона клиента.

    Клиенты делятся на ``n_groups`` равных по численности групп по широте
    и по долготе, а также на кластеры KMeans по обеим координатам. Для
    каждого разбиения проверяется гипотеза «доля оттока одинакова во всех
    группах». Малое p-value (меньше 0,05) указывало бы на связь.

    Аргументы:
        df: таблица со столбцами ``Latitude``, ``Longitude``, целевой.
        n_groups: число групп (и кластеров).
        random_state: зерно генератора для KMeans.

    Возвращает:
        Серию p-value с индексом «широта», «долгота», «KMeans».
    """
    clusters = KMeans(
        n_groups, n_init=10, random_state=random_state
    ).fit_predict(df[["Latitude", "Longitude"]])
    groupings = {
        "широта": pd.qcut(df["Latitude"], n_groups),
        "долгота": pd.qcut(df["Longitude"], n_groups, duplicates="drop"),
        "KMeans": pd.Series(clusters, index=df.index),
    }
    return pd.Series(
        {
            name: chi2_contingency(pd.crosstab(groups, df[TARGET]))[1]
            for name, groups in groupings.items()
        },
        name="p_value",
    )


def make_noise_columns(
    n_rows: int,
    n_cols: int = 2,
    seed: int = 0,
    index: pd.Index | None = None,
) -> pd.DataFrame:
    """Создаёт столбцы случайного шума для контрольного эксперимента.

    Если «признак» из случайных чисел даёт такой же прирост качества, как
    проверяемый признак, то прирост не связан с информацией в признаке.

    Аргументы:
        n_rows: число строк.
        n_cols: число столбцов шума.
        seed: зерно генератора (используется ``RandomState``, чтобы
            воспроизводились числа, приведённые в отчёте).
        index: индекс результата (чтобы таблицу можно было присоединить).

    Возвращает:
        Таблицу из нормально распределённых случайных чисел.
    """
    rng = np.random.RandomState(seed)
    return pd.DataFrame(
        rng.normal(size=(n_rows, n_cols)),
        columns=[f"noise{i}" for i in range(1, n_cols + 1)],
        index=index,
    )


def compare_with_base(
    variants: Mapping[str, pd.DataFrame],
    model: BaseEstimator,
    cv: Any,
    base: str = "base",
    target: str = TARGET,
) -> pd.DataFrame:
    """Сравнивает ROC-AUC модели на наборах признаков с базовым набором.

    Все наборы оцениваются на одних и тех же фолдах, поэтому разности
    вычисляются парно. Категориальные признаки кодируются ``get_dummies``.

    Аргументы:
        variants: словарь «название набора: таблица с целевой переменной».
        model: модель scikit-learn.
        cv: объект кросс-валидации (одни и те же фолды для всех наборов).
        base: название базового набора в ``variants``.
        target: имя целевой переменной.

    Возвращает:
        Таблицу со столбцами ``auc`` (среднее по фолдам), ``delta_mean`` и
        ``delta_std`` (среднее и стандартное отклонение ``ddof=0`` разности
        с базовым набором по фолдам).
    """
    scores = {}
    for name, frame in variants.items():
        features = pd.get_dummies(frame.drop(columns=target), drop_first=True)
        scores[name] = cross_val_score(
            model, features, frame[target], cv=cv, scoring="roc_auc"
        )

    rows = {}
    for name, values in scores.items():
        diff = values - scores[base]
        rows[name] = {
            "auc": values.mean(),
            "delta_mean": diff.mean(),
            "delta_std": diff.std(),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def churn_rate_table(
    df: pd.DataFrame, columns: Sequence[str], target: str = TARGET
) -> pd.DataFrame:
    """Считает долю оттока и число клиентов по значениям признаков.

    Аргументы:
        df: таблица с целевой переменной 0/1.
        columns: категориальные и бинарные признаки.
        target: имя целевой переменной.

    Возвращает:
        Таблицу со столбцами ``feature``, ``value``, ``churn_rate``,
        ``n_clients`` (по строке на каждое значение каждого признака).
    """
    frames = []
    for column in columns:
        stats = df.groupby(column, observed=True)[target].agg(
            churn_rate="mean", n_clients="count"
        )
        stats.index.name = "value"
        frames.append(stats.reset_index().assign(feature=column))
    result = pd.concat(frames, ignore_index=True)
    return result[["feature", "value", "churn_rate", "n_clients"]]


def iqr_outlier_counts(
    df: pd.DataFrame, columns: Sequence[str], k: float = 1.5
) -> pd.DataFrame:
    """Считает выбросы по правилу межквартильного размаха.

    Выбросом считается значение вне интервала
    ``[Q1 - k * IQR, Q3 + k * IQR]``.

    Аргументы:
        df: таблица с числовыми столбцами.
        columns: проверяемые столбцы.
        k: множитель размаха (классическое значение 1,5).

    Возвращает:
        Таблицу: квартили, границы интервала, число выбросов и диапазон
        фактических значений по каждому столбцу.
    """
    quantiles = df[list(columns)].quantile([0.25, 0.75])
    q1, q3 = quantiles.loc[0.25], quantiles.loc[0.75]
    iqr = q3 - q1
    lower, upper = q1 - k * iqr, q3 + k * iqr
    values = df[list(columns)]
    return pd.DataFrame(
        {
            "q1": q1,
            "q3": q3,
            "lower": lower,
            "upper": upper,
            "min": values.min(),
            "max": values.max(),
            "n_outliers": ((values < lower) | (values > upper)).sum(),
        }
    )


def chi2_association(
    df: pd.DataFrame, columns: Sequence[str], target: str = TARGET
) -> pd.DataFrame:
    """Проверяет критерием χ² связь категориальных признаков с оттоком.

    Дополнительно считается коэффициент Крамера V (сила связи от 0 до 1;
    для двух бинарных признаков равен модулю коэффициента корреляции).
    Поправка Йейтса не применяется, чтобы V был классическим.

    Аргументы:
        df: таблица с целевой переменной.
        columns: категориальные и бинарные признаки.
        target: имя целевой переменной.

    Возвращает:
        Таблицу со столбцами ``feature``, ``chi2``, ``dof``, ``p_value``,
        ``cramers_v``, отсортированную по убыванию V.
    """
    rows = []
    for column in columns:
        table = pd.crosstab(df[column], df[target])
        chi2, p_value, dof, _ = chi2_contingency(table, correction=False)
        n_obs = table.to_numpy().sum()
        cramers_v = math.sqrt(chi2 / (n_obs * (min(table.shape) - 1)))
        rows.append(
            {
                "feature": column,
                "chi2": chi2,
                "dof": dof,
                "p_value": p_value,
                "cramers_v": cramers_v,
            }
        )
    result = pd.DataFrame(rows)
    return result.sort_values("cramers_v", ascending=False, ignore_index=True)


def mannwhitney_by_class(
    df: pd.DataFrame, columns: Sequence[str], target: str = TARGET
) -> pd.DataFrame:
    """Сравнивает числовые признаки у ушедших и оставшихся клиентов.

    Используется критерий Манна-Уитни: он не требует нормальности
    распределения. Значение ``auc``
    это вероятность того, что у случайного ушедшего клиента значение
    признака больше, чем у случайного оставшегося (0,5 означает отсутствие
    различий).

    Аргументы:
        df: таблица с числовыми признаками и целевой переменной.
        columns: числовые признаки.
        target: имя целевой переменной.

    Возвращает:
        Таблицу со столбцами ``feature``, ``u_statistic``, ``p_value``,
        ``auc``.
    """
    churned = df[target] == 1
    n_pairs = churned.sum() * (~churned).sum()
    rows = []
    for column in columns:
        result = mannwhitneyu(
            df.loc[churned, column],
            df.loc[~churned, column],
            alternative="two-sided",
        )
        rows.append(
            {
                "feature": column,
                "u_statistic": result.statistic,
                "p_value": result.pvalue,
                "auc": result.statistic / n_pairs,
            }
        )
    return pd.DataFrame(rows)


def _make_grid(
    n_panels: int, ncols: int, panel_size: tuple[float, float]
) -> tuple[Figure, list[Axes]]:
    """Создаёт сетку графиков и скрывает лишние оси."""
    nrows = math.ceil(n_panels / ncols)
    width, height = panel_size
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(width * ncols, height * nrows),
        squeeze=False,
    )
    flat = list(axes.ravel())
    for ax in flat[n_panels:]:
        ax.set_visible(False)
    return fig, flat[:n_panels]


def plot_numeric_by_class(
    df: pd.DataFrame,
    columns: Sequence[str],
    target: str = TARGET,
    bins: int = 30,
    ncols: int = 3,
) -> Figure:
    """Строит гистограммы числовых признаков по классам.

    Плотность нормируется внутри каждого класса отдельно: сравниваются
    формы распределений, а не численности классов.

    Аргументы:
        df: таблица с числовыми признаками и целевой переменной.
        columns: признаки (по одному графику на признак).
        target: имя целевой переменной.
        bins: число интервалов гистограммы.
        ncols: число графиков в строке.

    Возвращает:
        Рисунок matplotlib.
    """
    data = df[list(columns)].join(
        df[target].map(CLASS_LABELS).rename("Клиент")
    )
    with (
        sns.axes_style("whitegrid"),
        plt.rc_context({"font.size": _FONT_SIZE}),
    ):
        fig, axes = _make_grid(len(columns), ncols, (3.6, 3.2))
        for ax, column in zip(axes, columns, strict=False):
            sns.histplot(
                data=data,
                x=column,
                hue="Клиент",
                hue_order=list(CLASS_PALETTE),
                palette=CLASS_PALETTE,
                bins=bins,
                stat="density",
                common_norm=False,
                legend=False,
                ax=ax,
            )
            ax.set_ylabel("плотность")
        handles = [
            Patch(facecolor=color, alpha=0.5, label=label)
            for label, color in CLASS_PALETTE.items()
        ]
        fig.legend(
            handles=handles,
            loc="upper center",
            ncol=len(handles),
            frameon=False,
        )
        fig.tight_layout(rect=(0, 0, 1, 0.93))
    return fig


def plot_churn_rate_bars(
    df: pd.DataFrame,
    columns: Sequence[str],
    target: str = TARGET,
    ncols: int = 2,
) -> Figure:
    """Строит столбчатые диаграммы доли оттока по значениям признаков.

    Аргументы:
        df: таблица с признаками и целевой переменной 0/1.
        columns: категориальные признаки (по одному графику на признак).
        target: имя целевой переменной.
        ncols: число графиков в строке.

    Возвращает:
        Рисунок matplotlib.
    """
    with (
        sns.axes_style("whitegrid"),
        plt.rc_context({"font.size": _FONT_SIZE}),
    ):
        fig, axes = _make_grid(len(columns), ncols, (4.6, 3.2))
        for ax, column in zip(axes, columns, strict=False):
            rate = (
                df.groupby(column, observed=True)[target].mean().sort_values()
                * 100
            )
            bars = ax.barh(
                rate.index.astype(str), rate.to_numpy(), color="tab:blue"
            )
            ax.bar_label(bars, fmt="%.1f%%", padding=2)
            ax.set_xlim(0, rate.max() * 1.35)
            ax.grid(axis="y", visible=False)
            ax.set_title(column)
            ax.set_xlabel("доля оттока, %")
        fig.tight_layout()
    return fig


def save_figure(
    fig: Figure, name: str, directory: str | Path, dpi: int = 200
) -> Path:
    """Сохраняет рисунок в PNG и возвращает путь к файлу.

    Аргументы:
        fig: рисунок matplotlib.
        name: имя файла без расширения.
        directory: папка для рисунков (создаётся при отсутствии).
        dpi: разрешение.

    Возвращает:
        Путь к сохранённому файлу.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.png"
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    return path
