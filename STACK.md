# Сборка ансамбля

Скрипты сборки принимают сохранённые предсказания. Все массивы `.npy` содержат по одному значению на кандидата и отсортированы по `search_id, item_id`. Входные CSV содержат эти ключи и `score`. Скрипты сохраняют порядок строк исходного CSV.

```bash
python assemble_temporal.py \
  --tabular artifacts/base.csv \
  --neural artifacts/nn_a.npy artifacts/nn_b.npy \
  --plr artifacts/plr.npy --market artifacts/market.npy \
  --pctr-pretrain artifacts/pctr_pretrain.npy --output artifacts/v6.csv

python assemble_anchor.py --base artifacts/v6.csv \
  --snapshots artifacts/market_{71,191,231,433}.npy \
  --pair-delta artifacts/pair_delta.npy --output artifacts/v8.csv
```

Веса v6 подобраны по предсказаниям на будущих днях относительно обучения моделей первого уровня. Для v8 вес v6 равен 0,75, а вес четырёх нормированных снимков в сумме равен 0,25. Попарная поправка добавляется с коэффициентом 2. Сборка из сохранённых компонентов совпала с локальными скорами v8.

В `rank.py` задаются состав списка из 14 кандидатов, ветка запросов от трёх слов и вес финальной поправки. Сдаётся тот же набор пар, который указан в шаблоне задания.

## Попарная модель

Для этой части нужны пакеты из `requirements-training.txt`. Признаки строятся из исходных таблиц задания. Для выдачи дня D статистики по действиям берутся по день D−2 включительно.

```bash
pip install -r requirements-training.txt
python prepare_features.py --train data/train.csv.gz --test data/test.csv.gz \
  --output artifacts/features
python fit_pairwise.py \
  --train-features artifacts/features/train_features.parquet \
  --oof-anchor artifacts/teacher_oof.csv \
  --test-features artifacts/features/test_features.parquet \
  --test-anchor artifacts/v3.csv --output artifacts/pair_delta.npy
```

`teacher_oof.csv` содержит предсказания первого уровня, полученные для обучающих выдач на временных разбиениях. `v3.csv` задаёт исходный порядок кандидатов на тесте. CatBoost учится сравнивать пары внутри одной выдачи. Разные направления одной пары дают антисимметричное предпочтение. Поправка равна усреднённой разнице между этим предпочтением и оценкой пары по исходным скорам.
