"""Разбиение выборки, преобразование признаков и балансировка классов.

Модуль соответствует разделам 2.6-2.8 отчёта. Все параметры, зависящие
от данных (среднее и стандартное отклонение, список категорий), находятся
только по обучающей выборке: преобразователь входит в конвейер, поэтому
при кросс-валидации обучается заново на обучающей части каждого фолда.
"""

from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import BaseEstimator, clone
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    SplineTransformer,
    StandardScaler,
)

from churn.data import BINARY_COLS, CAT_COLS, NUM_COLS, TARGET

# Метрики сравнения способов балансировки: две не зависят от порога
# (ROC-AUC, PR-AUC), три считаются при пороге 0,5.
BALANCE_SCORING = {
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
    "f1": "f1",
    "precision": "precision",
    "recall": "recall",
}
_STD_METRICS = ("roc_auc", "f1")


def split_data(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
    target: str = TARGET,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Делит данные на обучающую и тестовую выборки со стратификацией.

    Стратификация сохраняет долю оттока в обеих выборках.

    Аргументы:
        df: таблица признаков и целевой переменной.
        test_size: доля тестовой выборки.
        random_state: зерно генератора случайных чисел.
        target: имя целевой переменной.

    Возвращает:
        Кортеж ``X_train, X_test, y_train, y_test``.
    """
    features = df.drop(columns=target)
    labels = df[target]
    return train_test_split(
        features,
        labels,
        test_size=test_size,
        stratify=labels,
        random_state=random_state,
    )


def check_feature_groups(
    columns: Sequence[str],
    num_cols: Sequence[str] | None = None,
    cat_cols: Sequence[str] | None = None,
    binary_cols: Sequence[str] | None = None,
) -> None:
    """Проверяет, что каждый признак входит ровно в одну группу.

    Аргументы:
        columns: столбцы таблицы признаков.
        num_cols: числовые признаки (по умолчанию ``NUM_COLS``).
        cat_cols: категориальные признаки (по умолчанию ``CAT_COLS``).
        binary_cols: бинарные признаки (по умолчанию ``BINARY_COLS``).

    Исключения:
        ValueError: если группы не покрывают столбцы или пересекаются.
    """
    num_cols = NUM_COLS if num_cols is None else num_cols
    cat_cols = CAT_COLS if cat_cols is None else cat_cols
    binary_cols = BINARY_COLS if binary_cols is None else binary_cols

    grouped = [*num_cols, *cat_cols, *binary_cols]
    if sorted(grouped) != sorted(columns):
        missing = sorted(set(columns) - set(grouped))
        extra = sorted(set(grouped) - set(columns))
        duplicated = sorted({c for c in grouped if grouped.count(c) > 1})
        raise ValueError(
            "Группы признаков не совпадают со столбцами таблицы. "
            f"Не вошли в группы: {missing}; лишние: {extra}; "
            f"повторяются: {duplicated}."
        )


def build_preprocessor(
    num_cols: Sequence[str] | None = None,
    cat_cols: Sequence[str] | None = None,
) -> ColumnTransformer:
    """Создаёт преобразователь признаков (ещё не обученный).

    - числовые признаки: ``StandardScaler`` (среднее 0, СО 1);
    - категориальные признаки: One-Hot (все категории сохраняются,
      неизвестные при применении кодируются нулями);
    - остальные (бинарные 0/1) столбцы проходят без изменений.

    Аргументы:
        num_cols: числовые признаки (по умолчанию ``NUM_COLS``).
        cat_cols: категориальные признаки (по умолчанию ``CAT_COLS``).

    Возвращает:
        ``ColumnTransformer``, возвращающий ``DataFrame``.
    """
    num_cols = list(NUM_COLS if num_cols is None else num_cols)
    cat_cols = list(CAT_COLS if cat_cols is None else cat_cols)
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                cat_cols,
            ),
        ],
        remainder="passthrough",
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")


def build_spline_preprocessor(
    cat_cols: Sequence[str] | None = None,
    n_knots: int = 6,
) -> ColumnTransformer:
    """Создаёт преобразователь с гибкой формой зависимости от стажа.

    ``Tenure Months`` раскладывается на кубические сплайны (узлы по
    квантилям): линейная модель с такими признаками может описать
    нелинейную зависимость от стажа. Остальные числовые признаки
    стандартизуются, категориальные кодируются One-Hot.

    Аргументы:
        cat_cols: категориальные признаки (по умолчанию ``CAT_COLS``).
        n_knots: число узлов сплайна.

    Возвращает:
        ``ColumnTransformer``, возвращающий ``DataFrame``.
    """
    cat_cols = list(CAT_COLS if cat_cols is None else cat_cols)
    return ColumnTransformer(
        transformers=[
            (
                "tenure",
                SplineTransformer(n_knots=n_knots, degree=3, knots="quantile"),
                ["Tenure Months"],
            ),
            (
                "num",
                StandardScaler(),
                ["Monthly Charges", "Total Charges"],
            ),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                cat_cols,
            ),
        ],
        remainder="passthrough",
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")


def make_pipe(
    model: BaseEstimator,
    use_smote: bool = False,
    num_cols: Sequence[str] | None = None,
    cat_cols: Sequence[str] | None = None,
    random_state: int = 42,
    preprocessor: ColumnTransformer | None = None,
) -> Pipeline:
    """Собирает конвейер: преобразование признаков, (SMOTE), модель.

    SMOTE срабатывает только при обучении, поэтому при кросс-валидации
    синтетические примеры создаются только по обучающей части фолда и не
    попадают в проверочную.

    Аргументы:
        model: модель (не обученная).
        use_smote: добавить ли генерацию синтетических примеров SMOTE.
        num_cols: числовые признаки (по умолчанию ``NUM_COLS``).
        cat_cols: категориальные признаки (по умолчанию ``CAT_COLS``).
        random_state: зерно SMOTE.
        preprocessor: готовый преобразователь (по умолчанию создаётся
            ``build_preprocessor``; ``num_cols`` и ``cat_cols`` тогда
            не используются).

    Возвращает:
        Конвейер с шагами ``prep``, (``smote``), ``model``.
    """
    if preprocessor is None:
        preprocessor = build_preprocessor(num_cols, cat_cols)
    steps = [("prep", preprocessor)]
    if use_smote:
        steps.append(("smote", SMOTE(random_state=random_state)))
        return ImbPipeline([*steps, ("model", model)])
    return Pipeline([*steps, ("model", model)])


def compare_balancing(
    features: pd.DataFrame,
    labels: pd.Series,
    models: Mapping[str, BaseEstimator],
    cv: Any,
    random_state: int = 42,
    num_cols: Sequence[str] | None = None,
    cat_cols: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Сравнивает способы балансировки классов кросс-валидацией.

    Для каждой модели оцениваются три варианта: без балансировки, с весом
    классов (``class_weight="balanced"``) и с SMOTE.

    Аргументы:
        features: признаки обучающей выборки.
        labels: целевая переменная обучающей выборки.
        models: словарь «название: модель». У модели должен быть параметр
            ``class_weight``.
        cv: объект кросс-валидации.
        random_state: зерно SMOTE.
        num_cols: числовые признаки (по умолчанию ``NUM_COLS``).
        cat_cols: категориальные признаки (по умолчанию ``CAT_COLS``).

    Возвращает:
        Таблицу: строка на каждое сочетание «модель | способ», столбцы
        со средними метриками по фолдам и стандартными отклонениями
        ROC-AUC и F1 (``roc_auc_std``, ``f1_std``).
    """
    pipe_args = {"num_cols": num_cols, "cat_cols": cat_cols}
    results = {}
    for model_name, model in models.items():
        variants = {
            "без балансировки": make_pipe(clone(model), **pipe_args),
            "class_weight": make_pipe(
                clone(model).set_params(class_weight="balanced"), **pipe_args
            ),
            "SMOTE": make_pipe(
                clone(model),
                use_smote=True,
                random_state=random_state,
                **pipe_args,
            ),
        }
        for label, pipe in variants.items():
            scores = cross_validate(
                pipe, features, labels, cv=cv, scoring=BALANCE_SCORING
            )
            row = {
                metric: scores[f"test_{metric}"].mean()
                for metric in BALANCE_SCORING
            }
            row.update(
                {
                    f"{metric}_std": scores[f"test_{metric}"].std()
                    for metric in _STD_METRICS
                }
            )
            results[f"{model_name} | {label}"] = row
    return pd.DataFrame(results).T
