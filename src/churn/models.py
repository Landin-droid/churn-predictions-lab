"""Модели и подбор их гиперпараметров (раздел 4 отчёта).

Модуль содержит фабрики моделей, подбор гиперпараметров логистической
регрессии (перебор по сетке) и XGBoost (байесовский поиск Optuna),
вспомогательные таблицы, рисунки и сохранение результатов подбора.

Примечание: в scikit-learn 1.8 параметр ``penalty`` объявлен устаревшим
(удаление в 1.10), поэтому в новых версиях библиотеки возможно
предупреждение ``FutureWarning``. Версии зафиксированы в
``requirements.txt``.
"""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import optuna
import optuna.visualization.matplotlib as optuna_mpl
import pandas as pd
from matplotlib.figure import Figure
from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_score,
    cross_validate,
)
from xgboost import XGBClassifier

from churn.preprocessing import make_pipe

# Умеренные параметры XGBoost (до подбора гиперпараметров).
XGB_DEFAULTS = {
    "n_estimators": 300,
    "max_depth": 3,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
}

# Сетка логистической регрессии: 11 значений C и два вида штрафа.
LR_GRID = {
    "model__C": np.logspace(-3, 2, 11),
    "model__penalty": ["l1", "l2"],
}

_FONT_SIZE = 12
_LEGEND_NAMES = {
    "Objective Value": "значение запуска",
    "Best Value": "лучшее значение",
}


def make_lr(random_state: int = 42, **params) -> LogisticRegression:
    """Создаёт логистическую регрессию.

    Аргументы:
        random_state: зерно генератора.
        **params: параметры, переопределяющие значения по умолчанию
            (``max_iter=2000``).

    Возвращает:
        Необученную ``LogisticRegression``.
    """
    settings = {"max_iter": 2000, "random_state": random_state, **params}
    return LogisticRegression(**settings)


def make_rf(random_state: int = 42, **params) -> RandomForestClassifier:
    """Создаёт случайный лес (вспомогательная модель для проверок).

    Аргументы:
        random_state: зерно генератора.
        **params: параметры, переопределяющие значения по умолчанию
            (300 деревьев, все ядра процессора).

    Возвращает:
        Необученный ``RandomForestClassifier``.
    """
    settings = {
        "n_estimators": 300,
        "n_jobs": -1,
        "random_state": random_state,
        **params,
    }
    return RandomForestClassifier(**settings)


def make_xgb(random_state: int = 42, **params) -> XGBClassifier:
    """Создаёт градиентный бустинг XGBoost.

    Аргументы:
        random_state: зерно генератора.
        **params: параметры, переопределяющие ``XGB_DEFAULTS``
            (например, результат подбора гиперпараметров).

    Возвращает:
        Необученный ``XGBClassifier``.
    """
    settings = {
        "eval_metric": "logloss",
        "tree_method": "hist",
        "n_jobs": -1,
        "random_state": random_state,
        **XGB_DEFAULTS,
        **params,
    }
    return XGBClassifier(**settings)


def tune_logistic_regression(
    features: pd.DataFrame,
    labels: pd.Series,
    cv: Any,
    random_state: int = 42,
    num_cols: Sequence[str] | None = None,
    cat_cols: Sequence[str] | None = None,
) -> GridSearchCV:
    """Подбирает штраф и силу регуляризации логистической регрессии.

    Полный перебор ``LR_GRID`` (22 сочетания) по ROC-AUC. Модель
    обучается с весом классов ``balanced`` и решателем ``liblinear``
    (он поддерживает оба штрафа).

    Аргументы:
        features: признаки обучающей выборки.
        labels: целевая переменная.
        cv: объект кросс-валидации.
        random_state: зерно генератора.
        num_cols: числовые признаки (по умолчанию ``NUM_COLS``).
        cat_cols: категориальные признаки (по умолчанию ``CAT_COLS``).

    Возвращает:
        Обученный ``GridSearchCV`` (лучшая модель переобучена на всех
        обучающих данных и доступна как ``best_estimator_``).
    """
    model = make_lr(random_state, solver="liblinear", class_weight="balanced")
    pipe = make_pipe(model, num_cols=num_cols, cat_cols=cat_cols)
    search = GridSearchCV(
        pipe,
        LR_GRID,
        scoring="roc_auc",
        cv=cv,
        n_jobs=-1,
        return_train_score=True,
    )
    return search.fit(features, labels)


def lr_grid_results(search: GridSearchCV) -> pd.DataFrame:
    """Приводит результаты перебора по сетке к удобной таблице.

    Аргументы:
        search: обученный ``GridSearchCV`` из ``tune_logistic_regression``.

    Возвращает:
        Таблицу со столбцами ``penalty``, ``C``, ``mean_train_score``,
        ``mean_test_score``, ``std_test_score`` (по убыванию качества).
    """
    results = pd.DataFrame(search.cv_results_)
    table = pd.DataFrame(
        {
            "penalty": results["param_model__penalty"],
            "C": results["param_model__C"].astype(float),
            "mean_train_score": results["mean_train_score"],
            "mean_test_score": results["mean_test_score"],
            "std_test_score": results["std_test_score"],
        }
    )
    return table.sort_values(
        "mean_test_score", ascending=False, ignore_index=True
    )


def suggest_xgb_params(
    trial: optuna.Trial, positive_weight: float
) -> dict[str, float | int]:
    """Предлагает набор гиперпараметров XGBoost для одного запуска Optuna.

    Аргументы:
        trial: текущий запуск Optuna.
        positive_weight: вес положительного класса (отношение числа
            оставшихся клиентов к числу ушедших); второй вариант
            ``scale_pos_weight`` наряду с 1,0.

    Возвращает:
        Словарь гиперпараметров для ``make_xgb``.
    """
    return {
        "n_estimators": trial.suggest_int("n_estimators", 100, 600, step=50),
        "learning_rate": trial.suggest_float(
            "learning_rate", 0.01, 0.2, log=True
        ),
        "max_depth": trial.suggest_int("max_depth", 2, 6),
        "min_child_weight": trial.suggest_float(
            "min_child_weight", 1, 20, log=True
        ),
        "gamma": trial.suggest_float("gamma", 0, 5),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.01, 30, log=True),
        "reg_alpha": trial.suggest_float("reg_alpha", 0.001, 10, log=True),
        "scale_pos_weight": trial.suggest_categorical(
            "scale_pos_weight", [1.0, positive_weight]
        ),
    }


def tune_xgboost(
    features: pd.DataFrame,
    labels: pd.Series,
    n_trials: int = 50,
    search_seed: int = 7,
    random_state: int = 42,
    num_cols: Sequence[str] | None = None,
    cat_cols: Sequence[str] | None = None,
    show_progress_bar: bool = True,
) -> optuna.Study:
    """Подбирает гиперпараметры XGBoost байесовским поиском (Optuna, TPE).

    Каждый запуск оценивается средним ROC-AUC по 5-кратной стратифицированной
    кросс-валидации. Поиск идёт на отдельном разбиении (``search_seed``),
    чтобы параметры не подгонялись под фолды, которые затем используются для
    сравнения моделей.

    Аргументы:
        features: признаки обучающей выборки.
        labels: целевая переменная.
        n_trials: число запусков.
        search_seed: зерно разбиения на фолды при поиске.
        random_state: зерно модели и алгоритма TPE.
        num_cols: числовые признаки (по умолчанию ``NUM_COLS``).
        cat_cols: категориальные признаки (по умолчанию ``CAT_COLS``).
        show_progress_bar: показывать ли индикатор выполнения.

    Возвращает:
        Завершённое исследование ``optuna.Study``.
    """
    ratio = (labels == 0).sum() / (labels == 1).sum()
    positive_weight = float(round(ratio, 2))
    cv_search = StratifiedKFold(
        n_splits=5, shuffle=True, random_state=search_seed
    )

    def objective(trial: optuna.Trial) -> float:
        params = suggest_xgb_params(trial, positive_weight)
        model = make_xgb(random_state, **params)
        pipe = make_pipe(model, num_cols=num_cols, cat_cols=cat_cols)
        scores = cross_val_score(
            pipe, features, labels, cv=cv_search, scoring="roc_auc"
        )
        return scores.mean()

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=random_state),
    )
    study.optimize(
        objective, n_trials=n_trials, show_progress_bar=show_progress_bar
    )
    return study


def train_validation_gap(
    pipe: BaseEstimator,
    features: pd.DataFrame,
    labels: pd.Series,
    cv: Any,
) -> dict[str, float]:
    """Сравнивает ROC-AUC на обучающих и проверочных фолдах.

    Большой разрыв указывает на переобучение.

    Аргументы:
        pipe: необученный конвейер.
        features: признаки обучающей выборки.
        labels: целевая переменная.
        cv: объект кросс-валидации.

    Возвращает:
        Словарь: средний ROC-AUC на обучающих (``train``) и проверочных
        (``validation``) фолдах и их разность (``gap``).
    """
    scores = cross_validate(
        pipe,
        features,
        labels,
        cv=cv,
        scoring="roc_auc",
        return_train_score=True,
    )
    train = float(scores["train_score"].mean())
    validation = float(scores["test_score"].mean())
    return {
        "train": train,
        "validation": validation,
        "gap": train - validation,
    }


def save_tuning_results(
    search: GridSearchCV, study: optuna.Study, directory: str | Path
) -> None:
    """Сохраняет лучшие гиперпараметры и историю поиска Optuna.

    Создаёт файлы ``best_params.json`` (параметры обеих моделей и их
    CV ROC-AUC) и ``optuna_trials.csv`` (все запуски Optuna).

    Аргументы:
        search: результат ``tune_logistic_regression``.
        study: результат ``tune_xgboost``.
        directory: папка для файлов (создаётся при отсутствии).
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    best = {
        "lr": {
            "params": {
                "C": float(search.best_params_["model__C"]),
                "penalty": search.best_params_["model__penalty"],
            },
            "cv_roc_auc": float(search.best_score_),
        },
        "xgb": {
            "params": dict(study.best_params),
            "cv_roc_auc": float(study.best_value),
        },
    }
    text = json.dumps(best, indent=2, ensure_ascii=False)
    (directory / "best_params.json").write_text(text + "\n", encoding="utf-8")
    trials = study.trials_dataframe()
    trials.to_csv(directory / "optuna_trials.csv", index=False)


def plot_c_curve(grid_results: pd.DataFrame) -> Figure:
    """Строит зависимость ROC-AUC логистической регрессии от ``C``.

    Сплошные линии это проверочные фолды, пунктир обучающие.

    Аргументы:
        grid_results: результат ``lr_grid_results``.

    Возвращает:
        Рисунок matplotlib.
    """
    with plt.rc_context({"font.size": _FONT_SIZE}):
        fig, ax = plt.subplots(figsize=(7, 4.2))
        for penalty, group in grid_results.groupby("penalty"):
            group = group.sort_values("C")
            name = penalty.upper()
            ax.semilogx(
                group["C"],
                group["mean_test_score"],
                marker="o",
                label=f"{name}: проверка",
            )
            ax.semilogx(
                group["C"],
                group["mean_train_score"],
                ls="--",
                alpha=0.5,
                label=f"{name}: обучение",
            )
        ax.set_xlabel("C (меньше значит сильнее регуляризация)")
        ax.set_ylabel("ROC-AUC")
        ax.set_title("Подбор C для логистической регрессии")
        ax.legend()
        fig.tight_layout()
    return fig


def _translate_legend(ax: Any) -> None:
    """Переводит подписи легенды Optuna на русский язык."""
    legend = ax.get_legend()
    if legend is None:
        return
    for text in legend.get_texts():
        text.set_text(_LEGEND_NAMES.get(text.get_text(), text.get_text()))


def plot_optuna_history(study: optuna.Study) -> Figure:
    """Строит историю оптимизации Optuna (значение каждого запуска).

    Аргументы:
        study: результат ``tune_xgboost``.

    Возвращает:
        Рисунок matplotlib.
    """
    ax = optuna_mpl.plot_optimization_history(study)
    ax.set_title("История оптимизации Optuna")
    ax.set_xlabel("номер запуска")
    ax.set_ylabel("CV ROC-AUC")
    _translate_legend(ax)
    ax.figure.tight_layout()
    return ax.figure


def plot_optuna_importances(study: optuna.Study) -> Figure:
    """Строит важность гиперпараметров по оценке Optuna.

    Аргументы:
        study: результат ``tune_xgboost``.

    Возвращает:
        Рисунок matplotlib.
    """
    ax = optuna_mpl.plot_param_importances(study)
    ax.set_title("Важность гиперпараметров XGBoost")
    ax.set_xlabel("важность")
    ax.set_ylabel("гиперпараметр")
    _translate_legend(ax)
    ax.figure.tight_layout()
    return ax.figure
