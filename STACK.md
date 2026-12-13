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
