# Ранжирование объявлений в поиске Avito

NDCG@10 на Stepik — **0,30862088**.

Сначала [обучаю CatBoost и нейросеть](train_first_level.py) на признаках объявления и его окружения в выдаче. Например, для цены важна и сама сумма, и отклонение от медианы по выдаче. Затем [попарная модель](fit_pairwise.py) сравнивает первые 17 объявлений между собой.

Для запросов из трёх и более слов дополнительно оцениваю, насколько заголовок соответствует запросу. При выборе десятки учитываю повторные просмотры и время публикации похожих объявлений. [Подробности и результаты на валидации](STACK.md).

## Запуск

В папку `data/` положите четыре файла из задания — `train.csv.gz`, `test.csv.gz`, `sample_submission.csv` и `pack_submission.py`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-training.txt
bash reproduce.sh data outputs
```

По умолчанию модели обучаются на CPU. Для нейросетей можно задать `AVITO_DEVICE=cuda` или `AVITO_DEVICE=mps` перед командой запуска. При первом запуске понадобится доступ к Hugging Face для загрузки [модели Trendyol](https://huggingface.co/Trendyol/TY-ecomm-asure-relevance). Путь к локальной копии можно задать через `AVITO_MODEL_DIR`.

## Результат

- `outputs/v10/submission.csv` — по одному `score` на каждую пару `search_id, item_id` в порядке шаблона.
- **`outputs/v10/submission-top10.txt`** — файл для отправки на Stepik.

[verify.py](verify.py) сверяет пары с шаблоном и проверяет порядок объявлений в упакованном файле.
