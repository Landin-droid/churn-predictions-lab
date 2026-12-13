"""Загрузка и очистка набора данных IBM Telco Customer Churn.

Модуль содержит константы с группами столбцов и функции подготовки данных.
Все функции возвращают новые таблицы и не изменяют переданные.
Порядок обработки повторяет разделы 2.1-2.4 отчёта:

1. ``load_raw``: чтение исходного файла;
2. ``drop_leaky_columns``: удаление утечек, идентификаторов и констант;
3. ``fix_total_charges``: исправление скрытых пропусков;
4. ``prepare_features``: удаление отложенных столбцов, объединение
   дублирующих категорий, приведение типов.
"""

from collections.abc import Sequence
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score

TARGET = "Churn Value"

# Утечки (известны только после ухода клиента или рассчитаны по оттоку),
# идентификатор, константы и склейка координат: удаляются сразу.
DROP_ALWAYS = [
    "Churn Label",
    "Churn Reason",
    "Churn Score",
    "CustomerID",
    "Count",
    "Country",
    "State",
    "Lat Long",
]

# Столбцы, отложенные для эксперимента (раздел 2.3) и затем удалённые.
GEO_COLS = ["Latitude", "Longitude", "Zip Code", "City"]
EXTRA_COLS = ["CLTV"]

# Услуги с третьим значением «No internet service» / «No phone service».
SERVICE_COLS = [
    "Multiple Lines",
    "Online Security",
    "Online Backup",
    "Device Protection",
    "Tech Support",
    "Streaming TV",
    "Streaming Movies",
]
YES_NO_COLS = [
    "Senior Citizen",
    "Partner",
    "Dependents",
    "Phone Service",
    "Paperless Billing",
] + SERVICE_COLS
BINARY_COLS = ["Gender"] + YES_NO_COLS
CAT_COLS = ["Internet Service", "Contract", "Payment Method"]
NUM_COLS = ["Tenure Months", "Monthly Charges", "Total Charges"]

# Признаки без вклада в качество (результат раздела 3): исключаются из
# моделей, остаётся 15 признаков.
WEAK_FEATURES = [
    "Gender",
    "Senior Citizen",
    "Device Protection",
    "Online Backup",
]

_NO_SERVICE_LABELS = {
    "No internet service": "No",
    "No phone service": "No",
}


def load_raw(path: str | Path) -> pd.DataFrame:
    """Читает исходный файл набора данных без каких-либо изменений.

    Аргументы:
        path: путь к файлу ``Telco_customer_churn.xlsx``.

    Возвращает:
        Таблицу из 7 043 строк и 33 столбцов.

    Исключения:
        FileNotFoundError: если файла нет (см. ``data/README.md``).
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Файл данных не найден: {path}. "
            "Инструкция по получению: data/README.md"
        )
    return pd.read_excel(path)


def quality_summary(df: pd.DataFrame) -> dict:
    """Возвращает базовые показатели качества исходной таблицы.

    Аргументы:
        df: исходная таблица.

    Возвращает:
        Словарь: число строк и столбцов, дубликаты, число уникальных
        ``CustomerID``, константные столбцы и доля ушедших клиентов.
    """
    return {
        "rows": len(df),
        "columns": df.shape[1],
        "duplicates": int(df.duplicated().sum()),
        "unique_ids": int(df["CustomerID"].nunique()),
        "constant_columns": df.columns[df.nunique().eq(1)].tolist(),
        "churn_share": float(df[TARGET].mean()),
    }


def single_feature_auc(
    df: pd.DataFrame, columns: Sequence[str], target: str = TARGET
) -> pd.Series:
    """Считает ROC-AUC каждого столбца как «готового прогноза» оттока.

    Значение около 0,5 означает отсутствие связи, около 1 (или около 0)
    признак почти самостоятельно предсказывает целевую переменную,
    то есть подозрение на утечку.

    Аргументы:
        df: исходная таблица.
        columns: проверяемые числовые столбцы.
        target: имя целевой переменной.

    Возвращает:
        Серию ``AUC`` с именами столбцов в индексе.
    """
    return pd.Series(
        {col: roc_auc_score(df[target], df[col]) for col in columns},
        name="AUC",
    )


def drop_leaky_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Удаляет утечки, идентификатор, константы и склейку координат.

    Столбцы из ``GEO_COLS`` и ``EXTRA_COLS`` остаются: они нужны для
    эксперимента в разделе 2.3 и удаляются в ``prepare_features``.

    Аргументы:
        df: исходная таблица.

    Возвращает:
        Новую таблицу без столбцов из ``DROP_ALWAYS``.
    """
    return df.drop(columns=DROP_ALWAYS)


def hidden_missing_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Находит строки, где ``Total Charges`` нельзя прочитать как число.

    В исходном файле у части клиентов вместо числа стоит пустая строка,
    которую ``isna`` пропуском не считает.

    Аргументы:
        df: таблица со столбцом ``Total Charges``.

    Возвращает:
        Строки с нечисловым значением и столбцами, нужными для разбора.
    """
    numeric = pd.to_numeric(df["Total Charges"], errors="coerce")
    columns = ["Tenure Months", "Monthly Charges", "Total Charges"]
    if "CustomerID" in df.columns:
        columns.insert(0, "CustomerID")
    return df.loc[numeric.isna(), columns]


def fix_total_charges(df: pd.DataFrame) -> pd.DataFrame:
    """Приводит ``Total Charges`` к числу, заполняя скрытые пропуски нулём.

    Пустые значения встречаются только у клиентов со стажем 0 (они ещё
    ничего не заплатили), поэтому правило «нет стажа, нет платежей» верно
    по смыслу и не использует статистику по данным (утечки нет).

    Аргументы:
        df: таблица со столбцами ``Total Charges`` и ``Tenure Months``.

    Возвращает:
        Новую таблицу, где ``Total Charges`` имеет тип ``float64``.

    Исключения:
        ValueError: если нечисловое значение встретилось у клиента
            со стажем больше нуля (правило заполнения неприменимо).
    """
    result = df.copy()
    numeric = pd.to_numeric(result["Total Charges"], errors="coerce")
    missing = numeric.isna()
    if (missing & (result["Tenure Months"] != 0)).any():
        raise ValueError(
            "Нечисловой Total Charges у клиента со стажем больше нуля: "
            "заполнение нулём неприменимо."
        )
    result["Total Charges"] = numeric.mask(missing, 0.0)
    return result


def merge_no_service_categories(df: pd.DataFrame) -> pd.DataFrame:
    """Заменяет «No internet service» и «No phone service» на «No».

    Информация об отсутствии услуги уже содержится в признаках
    ``Internet Service`` и ``Phone Service``, отдельные категории только
    дублируют её и создают лишнюю мультиколлинеарность.

    Аргументы:
        df: таблица со столбцами из ``SERVICE_COLS``.

    Возвращает:
        Новую таблицу с объединёнными категориями.
    """
    result = df.copy()
    result[SERVICE_COLS] = result[SERVICE_COLS].replace(_NO_SERVICE_LABELS)
    return result


def encode_binary(df: pd.DataFrame) -> pd.DataFrame:
    """Переводит бинарные признаки в 0/1 (тип ``int8``).

    ``Gender``: Male = 1, Female = 0. Остальные признаки: Yes = 1, No = 0.

    Аргументы:
        df: таблица после ``merge_no_service_categories``.

    Возвращает:
        Новую таблицу с числовыми бинарными признаками.

    Исключения:
        ValueError: если в столбцах встретились неожиданные значения.
    """
    result = df.copy()

    unexpected_gender = set(result["Gender"].unique()) - {"Male", "Female"}
    if unexpected_gender:
        raise ValueError(f"Неожиданные значения Gender: {unexpected_gender}")
    result["Gender"] = (result["Gender"] == "Male").astype("int8")

    unexpected = set(pd.unique(result[YES_NO_COLS].to_numpy().ravel()))
    unexpected -= {"Yes", "No"}
    if unexpected:
        raise ValueError(f"Неожиданные значения в Yes/No: {unexpected}")
    result[YES_NO_COLS] = (result[YES_NO_COLS] == "Yes").astype("int8")
    return result


def cast_types(df: pd.DataFrame) -> pd.DataFrame:
    """Приводит категориальные признаки к ``category``, цель к ``int8``.

    Аргументы:
        df: таблица после ``encode_binary``.

    Возвращает:
        Новую таблицу с рабочими типами данных.
    """
    result = df.copy()
    result[CAT_COLS] = result[CAT_COLS].astype("category")
    result[TARGET] = result[TARGET].astype("int8")
    return result


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Строит итоговую таблицу: 19 признаков и целевая переменная.

    Аргументы:
        df: таблица после ``drop_leaky_columns`` и ``fix_total_charges``.

    Возвращает:
        Таблицу без географических признаков и ``CLTV``, с объединёнными
        категориями, бинарными признаками 0/1 и рабочими типами.
    """
    result = df.drop(columns=GEO_COLS + EXTRA_COLS)
    result = merge_no_service_categories(result)
    result = encode_binary(result)
    return cast_types(result)


def build_clean_dataset(path: str | Path) -> pd.DataFrame:
    """Выполняет всю очистку одним вызовом: от файла до итоговой таблицы.

    Аргументы:
        path: путь к файлу ``Telco_customer_churn.xlsx``.

    Возвращает:
        Таблицу из 7 043 строк и 20 столбцов (19 признаков и цель).
    """
    raw = load_raw(path)
    return prepare_features(fix_total_charges(drop_leaky_columns(raw)))
