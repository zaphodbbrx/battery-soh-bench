# Как воспроизвести решение

## Текущее третье решение — агрессивный кандидат переноса

Параметры всех компонентов зафиксированы в
[config](experiments/configs/selected_transfer.json). Обучение использует только
публичные `train.parquet` и `val.parquet`. Базы Optuna, сохранённые OOF-прогнозы
и артефакты прежних экспериментов для воспроизведения не требуются.

Выполните из корня репозитория в отдельном окружении Python 3.11+.
Контрольный прогон выполнен с Python 3.11 и четырьмя потоками CPU.

```sh
python -m pip install -r submissions/vibe-team/experiments/requirements.txt
python -m pip install -c submissions/vibe-team/experiments/requirements.txt -e .
python -B submissions/vibe-team/experiments/transfer_model.py train
python -B submissions/vibe-team/experiments/transfer_model.py predict
bsb --config configs/benchmark.yaml validate --submission submissions/vibe-team/submission.csv
```

Модель сохраняется в `experiments/reports/selected_transfer/model.joblib`.
В ней находятся три обученных компонента (FULL, FULL P95 и новый CatBoost),
параметры смеси и масштабировщики. Путь к модели можно указать с `--model`,
каталог данных с `--data-dir`, путь CSV с `--output` в команде `predict`.
Для контрольного прогона без изменения конкурсного CSV передайте:

```sh
python -B submissions/vibe-team/experiments/transfer_model.py predict --output submissions/vibe-team/experiments/reports/selected_transfer/reproduced.csv
```

SHA-256 конкурсного CSV текущего решения — `11914402e80fc1ce8cdffa6cf385a984aa832147ee701e76420ab6455b26da86`.

## Воспроизведение исходного решения SVR

Дальнейшие команды и контрольные суммы относятся к предшествующему ансамблю SVR.

Для запуска нужны Python 3.12 и публичные данные из [data/fragments](../../data/fragments/). Контрольный прогон выполнен на Windows с Python 3.12.10. Модель обучается на CPU. Версии библиотек зафиксированы в [uv.lock](../../uv.lock) и [requirements.txt](requirements.txt).

## Быстрый запуск через uv

Выполните команды из корня репозитория. Первая команда создаёт окружение и устанавливает пакет организаторов вместе с командой `bsb`.

```sh
uv sync --locked --python 3.12
uv run --locked --no-sync python -B submissions/vibe-team/train.py
uv run --locked --no-sync python -B submissions/vibe-team/predict.py
uv run --locked --no-sync bsb --config configs/benchmark.yaml validate --submission submissions/vibe-team/submission.csv
```

Обычный запуск `train.py` читает готовую конфигурацию `selected_model.json`, пересчитывает локальные метрики и обучает финальные модели на `train + val`. Готовая модель сохраняется в `reports/model.joblib`. Скрипт `predict.py` загружает её и записывает `submission.csv`. Повторные запуски обновляют эти файлы.

## Отдельное окружение через pip

В PowerShell из корня репозитория можно использовать отдельное окружение команды. Здесь `python` должен запускать Python 3.12.

```powershell
python -m venv submissions/vibe-team/.venv
$teamPython = './submissions/vibe-team/.venv/Scripts/python.exe'
& $teamPython -m pip install -r submissions/vibe-team/requirements.txt
& $teamPython -m pip install -c submissions/vibe-team/requirements.txt -e .
& $teamPython -B submissions/vibe-team/train.py
& $teamPython -B submissions/vibe-team/predict.py
& ./submissions/vibe-team/.venv/Scripts/bsb.exe --config configs/benchmark.yaml validate --submission submissions/vibe-team/submission.csv
```

В Linux и macOS используйте `submissions/vibe-team/.venv/bin/python` и `submissions/vibe-team/.venv/bin/bsb`. Установка `-e .` добавляет команду официальной проверки. Параметр `-c` сохраняет закреплённые в `requirements.txt` версии при этой установке.

Если команда `bsb` недоступна, запустите проверку из исходников в том же окружении.

```sh
python -B -c "import sys; sys.path.insert(0, 'src'); from bsb.cli import main; raise SystemExit(main())" --config configs/benchmark.yaml validate --submission submissions/vibe-team/submission.csv
```

## Данные и файлы запуска

`train.py` читает `train.parquet` и `val.parquet` для оценки и обучения. `predict.py` читает `test_unlabeled.parquet` и сохраняет порядок его строк в сабмите. Оба скрипта используют каталог `data/fragments/` по умолчанию.

Пути в следующей таблице указаны относительно `submissions/vibe-team/`.

| Путь | Что появляется при запуске |
|---|---|
| `reports/model.joblib` | Обученные регрессоры, преобразования признаков и веса ансамбля |
| `reports/validation.json` | Метрики ансамбля, контрольной смеси 50/50, линейной регрессии, публичного бейзлайна и модели по условиям заряда |
| `reports/search.json` | Варианты, оценки и результаты подбора блока прямого прогноза SVR при `--search` |
| `submission.csv` | Прогнозы для официальной проверки |

Файл `model.joblib` содержит обученную линейную регрессию с регуляризацией Elastic Net и восемь SVR с прямым прогнозом SOH в поле `models`. Поле `shape_start` отмечает границу между первыми 52 и дополнительными 15 признаками. Поле `extended` содержит четыре SVR с учётом прироста заряда, SVR для поправки к линейному прогнозу, SVR с балансировкой и веса всех компонентов. Итоговый прогноз рассчитывается по этим весам. Для чтения файла модели нужны исходный код и совместимые версии библиотек. [Сохранение модели](train.py) · [Расчёт прогноза](predict.py)

В `validation.json` ключ `selected` относится к итоговому ансамблю. Отдельно сохраняются оценки контрольной смеси 50/50 и линейной регрессии. Ключи `public_baseline` и `context_probe` относятся к публичному бейзлайну и контрольной модели по условиям заряда. Под `val` записана оценка обучения на исходном `train` с проверкой на `val`. Ключи `chem/...` и `source/...` описывают исключение химии или источника из объединённых данных. `window_mae` усредняет ошибки по окнам. `cell_mae` сначала усредняет ошибки внутри каждой ячейки. `aged_cell_mae` считает такую же ошибку на окнах с SOH ниже 0,90 и получает значение `null`, если таких окон в срезе нет.

[Обучение](train.py) · [Признаки](features.py) · [Модули решения](README.md#файлы-решения)

## Запуск с другими путями и повтор поиска

| Команда | Параметры |
|---|---|
| `train.py` | `--data-dir` задаёт каталог с `train.parquet` и `val.parquet`. `--output-dir` меняет каталог модели и метрик. `--selection` выбирает файл настроек. `--search` подбирает SVR с прямым прогнозом. `--jobs` задаёт число параллельных задач этого поиска, по умолчанию 4 |
| `predict.py` | `--data-dir` задаёт каталог с `test_unlabeled.parquet`. `--model` выбирает сохранённую модель. `--output` задаёт путь к CSV |

Пути по умолчанию считаются от расположения скриптов. Относительные пути, переданные явно, считаются от рабочей папки. При смене `--output-dir` передайте полученный `model.joblib` в `predict.py` через `--model`.

`--search` проверяет 140 исходных и 64 уточнённых набора для прямой SVR на `train`. Он обновляет `settings` и долю линейного прогноза в контрольной смеси. Для итогового расчёта нужен раздел `extended` из полной конфигурации. Его параметры и веса подобраны отдельно и при запуске остаются фиксированными. [Происхождение чисел](METHOD.md#происхождение-чисел)

Пример повторного поиска из корня репозитория в PowerShell. Конфигурация для эксперимента и полученные артефакты сохраняются в одном каталоге внутри `reports/`.

```powershell
$searchRun = 'submissions/vibe-team/reports/search-replay'
New-Item -ItemType Directory -Force -Path $searchRun | Out-Null
Copy-Item -LiteralPath submissions/vibe-team/selected_model.json -Destination "$searchRun/selected_model.json"
uv run --locked --no-sync python -B submissions/vibe-team/train.py --search --selection "$searchRun/selected_model.json" --output-dir $searchRun
```

Путь `$searchRun/model.joblib` можно передать в `predict.py` через `--model`, а путь для отдельного CSV задать через `--output`.

## Проверка точного воспроизведения

Эти команды записывают контрольный прогон в отдельный каталог. Опубликованный `submission.csv` остаётся эталоном для сравнения.

```sh
uv run --locked --no-sync python -B submissions/vibe-team/train.py --output-dir submissions/vibe-team/reports/reproduce
uv run --locked --no-sync python -B submissions/vibe-team/predict.py --model submissions/vibe-team/reports/reproduce/model.joblib --output submissions/vibe-team/reports/reproduce/submission.csv
uv run --locked --no-sync bsb --config configs/benchmark.yaml validate --submission submissions/vibe-team/reports/reproduce/submission.csv
```

В CSV по одной строке на каждое из 2 015 тестовых окон. Для повторяемости записи выбрали десять знаков после точки. Модель ограничивает прогнозы диапазоном `[0.40, 1.10]`, валидатор принимает `(0, 1.2]`. [Скрипт проверки PR](../../scripts/score_pull_requests.py) задаёт предел в 250 000 байт для CSV. Он не относится к размеру модели.

На контрольном запуске повторное обучение дало побайтно тот же CSV размером 60 471 байт. Ниже контрольные суммы SHA-256. Для CSV приведён хеш версии с окончанием строк LF.

| Файл | SHA-256 |
|---|---|
| `train.parquet` | `c04bdc4114a530995cc1d9ca0a1615010767936a33132d6d5c088239e6b8ad30` |
| `val.parquet` | `bc0ac9af6536688476c738ef11877d2ead84723878fb6406ef31042fe2cce65a` |
| `test_unlabeled.parquet` | `fbf7b5a34f1e8143c24e59cdc0f69f7ca27de2b5c09917304e306d683310ea1e` |
| `submission.csv` | `fcdfc8583667c2c07804f39024cf67caa1745003db47b5af6af83ad1ed8bc36d` |

В PowerShell сравните хеши обоих CSV.

```powershell
Get-FileHash -Algorithm SHA256 submissions/vibe-team/submission.csv, submissions/vibe-team/reports/reproduce/submission.csv
```

Если при клонировании Git преобразовал окончания строк, сравните записанные прогнозы и идентификаторы после приведения окончаний строк обоих CSV к LF. На другой ОС или с другими численными библиотеками последние цифры прогнозов могут отличаться. Для диагностики проверьте версии установленных пакетов и локальные метрики в `reports/reproduce/validation.json`.
