# Данные

## Источник

Набор данных **Telco Customer Churn (IBM)**, опубликован на платформе
Kaggle: https://www.kaggle.com/datasets/yeanzc/telco-customer-churn-ibm-dataset

- Автор публикации на Kaggle: [TanKY](https://www.kaggle.com/yeanzc)
- Первоисточник: [IBM Cognos Analytics](https://accelerator.ca.analytics.ibm.com/bi/?perspective=authoring&pathRef=.public_folders%2FIBM%2BAccelerator%2BCatalog%2FContent%2FDAT00148&id=i9710CF25EF75468D95FFFC7D57D45204&objRef=i9710CF25EF75468D95FFFC7D57D45204&action=run&format=HTML&cmPropStr=%7B%22id%22%3A%22i9710CF25EF75468D95FFFC7D57D45204%22%2C%22type%22%3A%22reportView%22%2C%22defaultName%22%3A%22DAT00148%22%2C%22permissions%22%3A%5B%22execute%22%2C%22read%22%2C%22traverse%22%5D%7D)
- Лицензия: Other
- Дата обращения: 11.12.2026

## Файл

- Имя: `Telco_customer_churn.xlsx`
- Размер таблицы: 7 043 строки, 33 столбца
- SHA-256: `1bcbc0ccc9b352175216979102628e579cfbde2c3ff57b005de168a433122640`

Набор описывает клиентов телекоммуникационной компании из Калифорнии
за один квартал: демографию, подключённые услуги, условия договора и
оплаты, а также факт ухода клиента. Целевая переменная: `Churn Value`
(1 – клиент ушёл, 0 – остался). Подробное описание признаков приведено в
отчёте (таблица 1).

## Как получить данные

Получить его можно двумя способами.

1. Вручную: нажать *Download* на странице набора, распаковать архив
   и положить файл `Telco_customer_churn.xlsx` в эту папку.
2. Через код (нужен аккаунт Kaggle и токен `kaggle.json`):

   ```python
   import kagglehub

   path = kagglehub.dataset_download(
       "yeanzc/telco-customer-churn-ibm-dataset"
   )
   print(path)  # папка с файлами; нужный файл скопировать сюда
   ```

## Как проверить

```bash
python -c "import pandas as pd; print(pd.read_excel('data/Telco_customer_churn.xlsx').shape)"
```

Ожидаемый результат: `(7043, 33)`.

## Примечания

- Из 33 столбцов в моделях используются 15 признаков; остальные удалены
  по причинам, описанным в отчёте (утечки данных, идентификаторы,
  константы, признаки, не прошедшие проверку).
- Данные не изменяются: вся очистка выполняется кодом из `src/churn/`.
