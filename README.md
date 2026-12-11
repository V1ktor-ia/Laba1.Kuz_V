# Lab5.Kuz_V
# Лабораторная работа №5: Pandas + Apache Arrow, работа с большими данными.

## Задачи

1. **Потребление памяти** — NumPy vs Arrow на 1 млн строк
2. **Arrow-типы** — int64[pyarrow], pd.ArrowDtype, round-trip через Parquet
3. **Внешние источники** — PyArrow Table → pandas через types_mapper
4. **PyArrow-бэкенд** — чтение CSV с dtype_backend="pyarrow", оценка памяти
5. **Arrow Table** — конвертация, фильтрация через pyarrow.compute, агрегация
6. **Parquet Dataset** — партиционирование, pushdown-фильтрация
7. **Dask** — обработка данных больше RAM, ленивые вычисления
8. **Modin** — drop-in замена pandas, ускорение без изменения кода
9. **Комплексный сценарий** — Arrow + Dask, сравнение трёх подходов

## Установка

```bash
pip install -r requirements.txt
