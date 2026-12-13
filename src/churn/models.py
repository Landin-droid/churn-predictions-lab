"""Фабрики моделей, используемые в работе.

Каждая функция возвращает новую необученную модель. Параметры по умолчанию
совпадают с теми, что использованы при получении результатов отчёта;
любой из них можно переопределить через ``**params``.
"""

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

# Умеренные параметры XGBoost (до подбора гиперпараметров).
XGB_DEFAULTS = {
    "n_estimators": 300,
    "max_depth": 3,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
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
