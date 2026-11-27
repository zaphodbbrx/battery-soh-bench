# Как воспроизвести сабмит

Понадобится Python 3.12. Контрольный запуск выполнен на Windows с Python 3.12.10.
Обучение выполняется на CPU в один поток. Данные входят в репозиторий и
лежат в `data/fragments/`. Файлы `train.parquet` и `val.parquet`
используются для обучения и оценки, а `test_unlabeled.parquet` — для
предсказания. Скрипт обучения сам создаёт модель и отчёты.

## Запуск через uv

Выполните команды из корня репозитория. `uv` установит зависимости из
корневого `uv.lock`.

```sh
uv sync --locked --python 3.12
uv run --locked --no-sync python -B submissions/vibe-team/train.py
uv run --locked --no-sync python -B submissions/vibe-team/predict.py
uv run --locked --no-sync bsb --config configs/benchmark.yaml validate --submission submissions/vibe-team/submission.csv
```

`train.py` подбирает параметры по 168 комбинациям, оценивает выбранную
модель на `val` и обучает финальную модель на `train + val`. `predict.py`
загружает эту модель и записывает `submissions/vibe-team/submission.csv`.

## Запуск в отдельном окружении через pip

Выполните команды в PowerShell из корня репозитория. Команда `python`
должна запускать Python 3.12.

```powershell
python -m venv submissions/vibe-team/.venv
$py = "./submissions/vibe-team/.venv/Scripts/python.exe"
& $py -m pip install -r submissions/vibe-team/requirements.txt
& $py -B submissions/vibe-team/train.py
& $py -B submissions/vibe-team/predict.py
```

В Linux или macOS интерпретатор в таком окружении находится по пути
`submissions/vibe-team/.venv/bin/python`. Для локальной проверки в этом же
окружении установите пакет организаторов из корня репозитория. Флаг `-c`
сохраняет версии из `requirements.txt` при установке пакета.

```powershell
& $py -m pip install -c submissions/vibe-team/requirements.txt -e .
& ./submissions/vibe-team/.venv/Scripts/bsb.exe --config configs/benchmark.yaml validate --submission submissions/vibe-team/submission.csv
```

## Результаты запуска

Пути в таблице указаны относительно `submissions/vibe-team/`.

| Путь | Содержимое |
| --- | --- |
| `artifacts/model.joblib` | Финальная модель, порядок признаков, границы прогноза и метаданные |
| `selected_model.json` | Выбранные гиперпараметры |
| `validation_metrics.json` | Метрики, версии библиотек и SHA-256 обучающих данных |
| `research/cv_folds.csv`, `research/cv_results.csv` | Состав фолдов и результаты подбора |
| `research/oof_predictions.csv`, `research/validation_predictions.csv` | Отложенные прогнозы на `train` и `val` |
| `research/coefficients.csv` | Коэффициенты модели, обученной на `train` для оценки на `val` |
| `submission.csv` | Прогнозы для официальной оценки |

Повторное обучение обновляет модель и отчёты. Повторный запуск
`predict.py` по умолчанию перезаписывает `submission.csv`. Для прогона
с сохранением исходного файла передайте `--output submissions/vibe-team/artifacts/reproduced.csv`
и укажите этот путь в команде `bsb validate`.

Пути по умолчанию определяются относительно скриптов. `data_dir` в
`config.yaml` считается относительно файла конфигурации. Пути, переданные
через `--config`, `--model`, `--input` и `--output`, можно задать
относительно рабочей папки.

## Проверка результата

Готовый CSV содержит заголовок `fragment_id,soh_pred` и 2015 прогнозов
в порядке строк `test_unlabeled.parquet`. `bsb validate` проверяет формат,
полноту и уникальность идентификаторов, а также диапазон прогноза
`(0, 1.2]`. При записи `predict.py` проверяет лимит оценщика в
250 000 байт. Размер опубликованного файла — 60 471 байт.

В таблице приведены контрольные суммы исходных данных и опубликованного сабмита.

| Файл | SHA-256 |
| --- | --- |
| `train.parquet` | `c04bdc4114a530995cc1d9ca0a1615010767936a33132d6d5c088239e6b8ad30` |
| `val.parquet` | `bc0ac9af6536688476c738ef11877d2ead84723878fb6406ef31042fe2cce65a` |
| `test_unlabeled.parquet` | `fbf7b5a34f1e8143c24e59cdc0f69f7ca27de2b5c09917304e306d683310ea1e` |
| `submission.csv` | `8ab79713dc2c8529d4173db015a2160072cf48a85eb1fd8987eff0b2f23d8f7f` |

В PowerShell хеш можно проверить командой
`Get-FileHash -Algorithm SHA256 submissions/vibe-team/submission.csv`.
При повторном запуске в контрольном окружении CSV совпал побайтно.
На другой ОС или с другими численными библиотеками последние знаки прогнозов
могут отличаться.

[Краткое описание решения](README.md) · [Метод и результаты](METHOD.md) ·
[Правила сдачи](../../docs/03-сабмит-и-метрики.md)
