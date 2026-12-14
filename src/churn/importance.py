"""Оценка важности признаков и отбор признаков (раздел 3 отчёта).

Модуль содержит корреляции с целевой переменной и VIF, перестановочную
важность (одиночную и групповую), SHAP-значения, таблицу коэффициентов
логистической регрессии, ранжирование признаков и парное сравнение
конвейеров на повторной кросс-валидации.
"""

from collections.abc import Mapping, Sequence
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from matplotlib.figure import Figure
from sklearn.base import BaseEstimator, clone
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_score
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools import add_constant

from churn.data import CAT_COLS

_FONT_SIZE = 12


def target_correlations(
    features: pd.DataFrame, target: pd.Series
) -> pd.Series:
    """Считает корреляцию Пирсона каждого столбца с целевой переменной.

    Аргументы:
        features: числовые (в том числе закодированные) признаки.
        target: целевая переменная.

    Возвращает:
        Серию корреляций, отсортированную по возрастанию.
    """
    return features.corrwith(target).sort_values()


def vif_table(df: pd.DataFrame, columns: Sequence[str]) -> pd.Series:
    """Считает факторы инфляции дисперсии (VIF) числовых признаков.

    VIF = 1 / (1 - R²), где R² получен регрессией признака на остальные.
    Значения выше 5-10 указывают на заметную мультиколлинеарность.

    Аргументы:
        df: таблица с числовыми столбцами.
        columns: проверяемые признаки.

    Возвращает:
        Серию VIF с именами признаков в индексе.
    """
    exog = add_constant(df[list(columns)])
    values = [
        variance_inflation_factor(exog.to_numpy(), position)
        for position in range(1, exog.shape[1])
    ]
    return pd.Series(values, index=list(columns), name="VIF")


def original_feature_name(
    column: str, cat_cols: Sequence[str] | None = None
) -> str:
    """Возвращает исходное имя признака для столбца после One-Hot.

    Например, ``Contract_Two year`` превращается в ``Contract``.

    Аргументы:
        column: имя столбца после кодирования.
        cat_cols: категориальные признаки (по умолчанию ``CAT_COLS``).

    Возвращает:
        Имя исходного признака или само имя столбца.
    """
    cat_cols = CAT_COLS if cat_cols is None else cat_cols
    for name in cat_cols:
        if column.startswith(f"{name}_"):
            return name
    return column


def to_feature_level(
    values: pd.Series,
    how: str = "max",
    cat_cols: Sequence[str] | None = None,
) -> pd.Series:
    """Сворачивает оценки столбцов One-Hot к уровню исходных признаков.

    Аргументы:
        values: оценки по столбцам после кодирования.
        how: способ агрегирования (``"max"``, ``"sum"`` и другие).
        cat_cols: категориальные признаки (по умолчанию ``CAT_COLS``).

    Возвращает:
        Оценки по исходным признакам.
    """
    keys = [original_feature_name(col, cat_cols) for col in values.index]
    return values.groupby(keys).agg(how)


def cv_perm_importance(
    pipe: BaseEstimator,
    features: pd.DataFrame,
    labels: pd.Series,
    cv: Any,
    n_repeats: int = 10,
    random_state: int = 42,
) -> pd.Series:
    """Считает перестановочную важность признаков по фолдам.

    На каждом фолде конвейер обучается на обучающей части, а важность
    (падение ROC-AUC при перемешивании признака) вычисляется на
    проверочной. Перемешиваются исходные столбцы до кодирования, поэтому
    столбцы One-Hot одного признака оцениваются вместе.

    Аргументы:
        pipe: необученный конвейер.
        features: признаки обучающей выборки.
        labels: целевая переменная.
        cv: объект кросс-валидации.
        n_repeats: число перестановок на каждом фолде.
        random_state: зерно перестановок.

    Возвращает:
        Серию средней по фолдам важности для каждого признака.
    """
    importances = []
    for train_idx, valid_idx in cv.split(features, labels):
        fitted = clone(pipe).fit(
            features.iloc[train_idx], labels.iloc[train_idx]
        )
        result = permutation_importance(
            fitted,
            features.iloc[valid_idx],
            labels.iloc[valid_idx],
            scoring="roc_auc",
            n_repeats=n_repeats,
            random_state=random_state,
            n_jobs=1,
        )
        importances.append(result.importances_mean)
    return pd.Series(np.mean(importances, axis=0), index=features.columns)


def cv_group_perm(
    pipe: BaseEstimator,
    features: pd.DataFrame,
    labels: pd.Series,
    groups: Mapping[str, Sequence[str]],
    cv: Any,
    n_repeats: int = 10,
    random_state: int = 42,
) -> pd.Series:
    """Считает групповую перестановочную важность по фолдам.

    Столбцы группы перемешиваются одной и той же перестановкой строк,
    поэтому связи внутри группы сохраняются. Это нужно для коррелирующих
    признаков (стаж и платежи), у которых важность при поштучной
    перестановке «размазывается».

    Аргументы:
        pipe: необученный конвейер.
        features: признаки обучающей выборки.
        labels: целевая переменная.
        groups: словарь «название: список столбцов».
        cv: объект кросс-валидации.
        n_repeats: число перестановок на каждом фолде.
        random_state: зерно перестановок.

    Возвращает:
        Серию средней по фолдам важности для каждой группы.
    """
    drops: dict[str, list[float]] = {name: [] for name in groups}
    rng = np.random.RandomState(random_state)
    for train_idx, valid_idx in cv.split(features, labels):
        fitted = clone(pipe).fit(
            features.iloc[train_idx], labels.iloc[train_idx]
        )
        x_valid, y_valid = features.iloc[valid_idx], labels.iloc[valid_idx]
        base = roc_auc_score(y_valid, fitted.predict_proba(x_valid)[:, 1])
        for name, columns in groups.items():
            repeats = []
            for _ in range(n_repeats):
                shuffled = x_valid.copy()
                order = rng.permutation(len(shuffled))
                shuffled[list(columns)] = (
                    shuffled[list(columns)].iloc[order].to_numpy()
                )
                score = roc_auc_score(
                    y_valid, fitted.predict_proba(shuffled)[:, 1]
                )
                repeats.append(base - score)
            drops[name].append(np.mean(repeats))
    return pd.Series({name: np.mean(values) for name, values in drops.items()})


def explain_linear(model: BaseEstimator, features: pd.DataFrame) -> Any:
    """Считает SHAP-значения линейной модели (фон: вся выборка).

    Аргументы:
        model: обученная логистическая регрессия.
        features: признаки, для которых строится объяснение.

    Возвращает:
        Объект ``shap.Explanation``.
    """
    masker = shap.maskers.Independent(features, max_samples=len(features))
    return shap.LinearExplainer(model, masker)(features)


def explain_tree(model: BaseEstimator, features: pd.DataFrame) -> Any:
    """Считает SHAP-значения древовидной модели.

    Аргументы:
        model: обученная модель на деревьях (XGBoost).
        features: признаки, для которых строится объяснение.

    Возвращает:
        Объект ``shap.Explanation``.
    """
    return shap.TreeExplainer(model)(features)


def grouped_shap(
    values: np.ndarray,
    columns: Sequence[str],
    cat_cols: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Суммирует SHAP-значения столбцов One-Hot по исходным признакам.

    SHAP-значения аддитивны, поэтому вклад признака с несколькими
    категориями равен сумме вкладов его столбцов.

    Аргументы:
        values: матрица SHAP-значений (строки: клиенты).
        columns: имена столбцов после кодирования.
        cat_cols: категориальные признаки (по умолчанию ``CAT_COLS``).

    Возвращает:
        Таблицу вкладов по исходным признакам.
    """
    keys = [original_feature_name(col, cat_cols) for col in columns]
    frame = pd.DataFrame(values, columns=list(columns))
    return frame.T.groupby(keys).sum().T


def coefficient_table(
    model: BaseEstimator, columns: Sequence[str]
) -> pd.DataFrame:
    """Строит таблицу коэффициентов логистической регрессии.

    Аргументы:
        model: обученная логистическая регрессия.
        columns: имена признаков в порядке столбцов обучения.

    Возвращает:
        Таблицу коэффициентов и отношений шансов (``exp(coef)``),
        отсортированную по коэффициенту.
    """
    coef = pd.Series(model.coef_[0], index=list(columns)).sort_values()
    return pd.DataFrame({"coef": coef, "odds ratio": np.exp(coef)})


def rank_features(importances: pd.DataFrame) -> pd.DataFrame:
    """Ранжирует признаки по каждому методу и считает средний ранг.

    Ранг 1 получает самый важный признак. Столбцы таблицы методы
    оценки, строки признаки.

    Аргументы:
        importances: таблица важности (чем больше, тем важнее).

    Возвращает:
        Таблицу рангов со столбцом «средний ранг», отсортированную по нему.
    """
    ranks = importances.rank(ascending=False).astype(int)
    ranks["средний ранг"] = ranks.mean(axis=1).round(1)
    return ranks.sort_values("средний ранг")


def compare_pipelines(
    variants: Mapping[str, tuple[BaseEstimator, pd.DataFrame]],
    labels: pd.Series,
    cv: Any,
    base: str,
) -> pd.DataFrame:
    """Парно сравнивает конвейеры по ROC-AUC на одних и тех же фолдах.

    Аргументы:
        variants: словарь «название: (конвейер, таблица признаков)».
        labels: целевая переменная.
        cv: объект кросс-валидации (одни и те же фолды для всех).
        base: название базового варианта.

    Возвращает:
        Таблицу со столбцами ``auc`` и ``auc_std`` (среднее и стандартное
        отклонение по фолдам), ``delta_mean`` и ``delta_std`` (среднее и
        стандартное отклонение разности с базовым вариантом по фолдам),
        ``wins`` (число фолдов, где вариант лучше базового). Стандартные
        отклонения считаются с ``ddof=0``.
    """
    scores = {
        name: cross_val_score(pipe, features, labels, cv=cv, scoring="roc_auc")
        for name, (pipe, features) in variants.items()
    }
    rows = {}
    for name, values in scores.items():
        diff = values - scores[base]
        rows[name] = {
            "auc": values.mean(),
            "auc_std": values.std(),
            "delta_mean": diff.mean(),
            "delta_std": diff.std(),
            "wins": int((diff > 0).sum()),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def lasso_path_table(
    features: pd.DataFrame,
    labels: pd.Series,
    c_values: Sequence[float] = (0.003, 0.01, 0.03, 0.1, 1.0),
    random_state: int = 42,
) -> pd.DataFrame:
    """Показывает, какие признаки обнуляет L1-регуляризация (Lasso).

    Чем сильнее штраф (меньше ``C``), тем больше коэффициентов обращается
    в ноль. Признаки, обнуляющиеся первыми, наименее важны; признаки,
    сохраняющиеся дольше всех, наиболее важны.

    Аргументы:
        features: преобразованные (числовые) признаки обучающей выборки.
        labels: целевая переменная.
        c_values: значения ``C`` (обратная сила регуляризации).
        random_state: зерно генератора.

    Возвращает:
        Таблицу со столбцами ``C``, ``n_nonzero``, ``n_total`` и ``zeroed``
        (список обнулённых столбцов).
    """
    rows = []
    for c_value in c_values:
        model = LogisticRegression(
            penalty="l1",
            solver="liblinear",
            C=c_value,
            class_weight="balanced",
            max_iter=2000,
            random_state=random_state,
        ).fit(features, labels)
        coef = pd.Series(model.coef_[0], index=features.columns)
        rows.append(
            {
                "C": c_value,
                "n_nonzero": int((coef != 0).sum()),
                "n_total": len(coef),
                "zeroed": ", ".join(coef.index[coef == 0]),
            }
        )
    return pd.DataFrame(rows)


def plot_correlations(corr: pd.Series) -> Figure:
    """Строит столбчатую диаграмму корреляций с целевой переменной.

    Аргументы:
        corr: корреляции, отсортированные по возрастанию.

    Возвращает:
        Рисунок matplotlib.
    """
    with plt.rc_context({"font.size": _FONT_SIZE}):
        fig, ax = plt.subplots(figsize=(7, 8))
        corr.plot.barh(color=np.where(corr > 0, "tab:red", "tab:blue"), ax=ax)
        ax.axvline(0, color="k", lw=0.8)
        ax.set_xlabel("коэффициент корреляции Пирсона")
        ax.set_title("Корреляция признаков с оттоком (train)")
        fig.tight_layout()
    return fig


def plot_importance_bars(
    importances: pd.DataFrame, sort_by: str, xlabel: str, title: str
) -> Figure:
    """Строит сгруппированную столбчатую диаграмму важности признаков.

    Аргументы:
        importances: таблица важности (столбцы методы, строки признаки).
        sort_by: столбец, по которому сортируются признаки.
        xlabel: подпись оси X.
        title: заголовок.

    Возвращает:
        Рисунок matplotlib.
    """
    with plt.rc_context({"font.size": _FONT_SIZE}):
        fig, ax = plt.subplots(figsize=(8, 8))
        importances.sort_values(sort_by).plot.barh(ax=ax)
        ax.set_xlabel(xlabel)
        ax.set_title(title)
        fig.tight_layout()
    return fig


def plot_shap_beeswarm(
    explanation: Any, features: pd.DataFrame, max_display: int = 15
) -> Figure:
    """Строит «рой» SHAP-значений для наиболее важных признаков.

    Аргументы:
        explanation: результат ``explain_tree`` или ``explain_linear``.
        features: признаки, для которых считались значения.
        max_display: число показываемых признаков.

    Возвращает:
        Рисунок matplotlib.
    """
    shap.summary_plot(
        explanation.values,
        features,
        max_display=max_display,
        show=False,
        plot_size=(8, 6),
    )
    return plt.gcf()


def plot_shap_dependence(
    explanation: Any, feature: str, color_feature: str | None = None
) -> Figure:
    """Строит зависимость SHAP-значения признака от его значения.

    Аргументы:
        explanation: результат ``explain_tree`` или ``explain_linear``.
        feature: имя признака (столбца после кодирования).
        color_feature: признак для раскраски точек (необязательно).

    Возвращает:
        Рисунок matplotlib.
    """
    with plt.rc_context({"font.size": _FONT_SIZE}):
        fig, ax = plt.subplots(figsize=(6, 4.5))
        color = None
        if color_feature is not None:
            color = explanation[:, color_feature]
        shap.plots.scatter(
            explanation[:, feature], color=color, ax=ax, show=False
        )
        fig.tight_layout()
    return fig
