# Исследование моделей оценки SOH

Рабочая ветка `experiment/catboost-xgboost`, исходный коммит `f8e8655` (`dev_branch_v2`). Все выходные данные хранятся в `reports/` и исключены корневым `.gitignore`.

## Воспроизведение

Из корня репозитория в PowerShell. Эксперименты проверены на Python 3.11.15; зависимости закреплены по фактическому окружению.

```powershell
python -m venv submissions/vibe-team/experiments/.venv
$p = 'submissions/vibe-team/experiments'
$py = "$p/.venv/Scripts/python.exe"
& $py -m pip install -r "$p/requirements.txt"
& $py -m pytest "$p/tests" -q
& $py "$p/benchmark.py"
& $py "$p/run.py" --smoke
& $py "$p/run.py" --mode QUICK
& $py "$p/run.py" --mode STANDARD
& $py "$p/report.py" --mode standard
& $py "$p/robust_blend.py" --mode standard
```

Возобновление — повтор команды с тем же режимом, каталогом и бюджетом. История Optuna хранится в SQLite, законченные попытки не повторяются, сохраненные прогнозы исходного ансамбля используются повторно. Для дополнительного поиска увеличьте `--trials`. Модели и оценки вычисляются повторно по актуальным лучшим параметрам. `--seconds` ограничивает время каждой основной Optuna study; одна уже начатая попытка может закончиться после лимита. `--threads` ограничивает число потоков обучения (1–4).

Контрольный Random Search и early stopping:

```powershell
& $py "$p/run.py" --mode QUICK --sampler random --trials 10 --threads 2
& $py "$p/run.py" --mode QUICK --early-stop --trials 10 --seconds 900
```

FULL требует положительный явный бюджет. Он не запускается автоматически.

```powershell
& $py "$p/run.py" --mode FULL --seconds 3600 --trials 300
```

Дополнительные эксперименты, результаты которых не участвуют в выборе основной модели автоматически:

```powershell
& $py "$p/analyze_data.py"
& $py "$p/screen_augmentation.py"
& $py "$p/screen_interpolation.py"
& $py "$p/screen_resampling.py"
& $py "$p/screen_features.py"
& $py "$p/nested_blend.py"
& $py "$p/residual_original.py"
& $py "$p/quantiles.py"
& $py "$p/stress.py"
& $py "$p/resources.py"
```

PyBaMM используется в отдельном исследовательском окружении. Эти симуляции используют внешние параметризации и не включаются в конкурсный сабмит.

```powershell
python -m venv "$p/augmentation/.venv"
$sim = "$p/augmentation/.venv/Scripts/python.exe"
& $sim -m pip install pybamm==26.12.0.0
& $sim "$p/augmentation/pybamm_screen.py"
& $py "$p/screen_pybamm.py"
```

Официальная проверка экспериментального CSV:

```powershell
$env:PYTHONIOENCODING = 'utf-8'
& $py -c "import sys; sys.path.insert(0,'src'); from bsb.cli import main; raise SystemExit(main())" --config configs/benchmark.yaml validate --submission "$p/reports/quick/submission.csv"
```

## Протокол

- 67 исходных признаков извлекаются функцией команды из доступных на inference измерений. Идентификаторы, химия, источник и индекс цикла не входят в признаки.
- Внутри `train` применяются 4 LOCO, 3 LOSO и 3 GroupKFold, без пересечения ячеек. Официальный `val` используется только для оценки. Повторные train-фолды пересекаются между схемами валидации, поэтому они не являются независимыми статистическими выборками.
- Балансировка, масштабирование, отбор признаков, генерация и метаобучение в nested-эксперименте используют соответствующие обучающие части. Оценка гиперпараметров и весов на одних train OOF фолдах оптимистична; независимая оценка на официальном val и отдельные внешние фолды представлены в отчетах.
- Синтетическая стресс-выборка создается из других, validation-ячеек и выделена отдельным каталогом. Она не участвует в подборе.
- В исследовании SMOTER/SMOGN применены адаптированные непрерывные варианты в признаковом пространстве, а не утверждение о физически достоверной зарядной кривой. Физическая модель OCV использует условные параметры; PyBaMM — конкретные опубликованные параметризации, соответствие ячейкам соревнования не установлено.
- `robust_blend.py` требует, чтобы Cell MAE NCA, NMC, Aged Cell MAE NCA и Sandia не ухудшались относительно исходного ансамбля на train-фолдах. Если условия не выполнены, веса могут свестись к исходной модели.

## Артефакты

`reports/quick/` и `reports/standard/` содержат рейтинг, метрики, SQLite, OOF, параметры, сериализованные модели, CSV, прогнозы val, bootstrap, SHAP и графики. Остальные подкаталоги содержат промежуточные измерения, provenance синтетики и отдельные исследовательские отчеты. Исходный `submissions/vibe-team/submission.csv` не изменяется.

Единый CLI также поддерживает отдельные этапы, например `run.py --stage augmentation`, `--stage nested`, `--stage report --mode STANDARD`. Для финального переобучения после выбора по train OOF:

```powershell
& $py "$p/final_fit.py" --mode standard --candidate screen
& $py "$p/final_fit.py" --mode standard --candidate robust
& $py "$p/summarize.py" --mode standard
```

Финальный refit использует 3977 публичных окон (train+val), а оценки качества берутся из моделей, обученных только на train. Оба экспериментальных CSV проверяются официальной функцией валидатора. `screen_gpr.py` выполняет ограниченный GPR-бенчмарк без оптимизации кубически дорогого ядра.

Для полного исследования с единым лимитом времени и возобновлением этапов доступен `run.py --stage suite --mode FULL --seconds 3600`. Для финального сравнения завершённых режимов и сохранения выбранной модели:

```powershell
& $py "$p/report.py" --mode standard
& $py "$p/diagnostics.py" --mode standard
& $py "$p/component_blend.py" --mode standard
& $py "$p/component_blend.py" --mode standard --strict-p95
& $py "$p/finalize.py"
& $py "$p/bootstrap_final.py"
& $py "$p/summarize.py" --mode standard
& $py "$p/predict_final.py" --model "$p/reports/final/model.joblib" --output "$p/reports/final/reloaded.csv"
```

Финальный `reports/final/submission.csv` выбран по train OOF критерию, с ограничениями на Cell MAE NCA/NMC и Aged Cell MAE NCA/Sandia. Альтернативный `reports/standard/final_screen/submission.csv` сформирован основным поиском STANDARD. Оба refit использовали train+val только после фиксации весов. Для сравнения результатов используют независимые официальные val-прогнозы до refit.

Дополнительный совместный поиск: `run.py --stage joint`, разбор пяти компонентов исходного ансамбля: `run.py --stage components`. В режиме GPU CatBoost ограничивается `gpu_ram_part=0.25`; измеренные данные общего VRAM до и после ограничения находятся в `reports/benchmark_warm.json` и `reports/benchmark_warm_capped.json`.

## FULL с приоритетом переноса на NCA/NMC

Для продолжения STANDARD предусмотрен `full_targeted.py`. Запуск с 3-часовым лимитом:

```powershell
& $py "$p/full_targeted.py" --seconds 10800 --trials 500 --threads 4
```

Скрипт стартует с сохраненных параметров CatBoost/XGBoost, OOF-прогнозов исходного ансамбля и итоговой смеси STANDARD. Исследует прямую регрессию и коррекцию остатков, опирающуюся на вложенные групповые прогнозы, взвешивание SOH и редких химий, PCA и ограниченные OOD-поправки. Химия используется только для весов и оценивания, не как признак. Целевая функция повышает цену ошибок NCA/NMC и aged-групп и штрафует ухудшение относительно исходной модели и STANDARD. Финальный выбор требует не ухудшать ключевые cell/aged метрики относительно STANDARD более чем на 0.05 п.п. При отсутствии подходящей конфигурации сохраняется STANDARD.

Бюджет включает подготовку, поиск и финальное обучение, с резервом на экспорт. История и состояние сохраняются в `reports/full_targeted/optuna.db`, `status.json`, `best_so_far.json`. Повтор той же команды продолжает завершённые попытки, если предыдущий процесс завершён. По окончании формируются `SUMMARY.md`, `transfer_comparison.csv`, `metrics.json`, `model.joblib`, `submission.csv` в том же каталоге. Закрытая тестовая разметка не используется.

## Целевой поиск P95 после FULL

```powershell
& $py "$p/full_p95.py" --seconds 8100 --trials 1500 --threads 4
```

Скрипт продолжает выбранный FULL, повторно использует его групповые OOF и cache, инициализирует Optuna лидерами ранее выполненных 500 попыток и ищет альтернативные регрессоры для смешивания с FULL. Коэффициент смеси может зависеть от прогнозируемого SOH, доступного на inference. Целевой показатель — взвешенный P95 на объединенных group folds, LOCO NCA/NMC/LFP и LOSO Sandia. Защищены Cell MAE NCA/NMC, Aged Cell MAE NCA/Sandia и объединенных group folds, P95 NCA/NMC. Допуск в алгоритме — только численная погрешность 1e-6 п.п. После фиксации одного кандидата по train OOF официальный validation используется для однократной проверки принятия. Итоговый CSV заменяет предыдущий FULL только если на validation P95 уменьшилась и Aged Cell MAE не выросла. При невыполнении условий прежний FULL сохраняется. Кандидат и его метрики сохраняются отдельно. История и результат находятся в `reports/full_p95/`.
