# Progress

- 2026-12-18: cloned `dev_branch_v2` at `f8e8655`; created local `experiment/catboost-xgboost`.
- Public data files are present. Original code and submission have been preserved.
- Host: Python 3.11.15, 12 logical CPUs, 32 GB RAM, RTX 5060 Ti (16 GB VRAM). Experiment environment separate.
- First stage: reproduce original solution, test and screen tree models using original 67 features and training-only group/domain folds. Official validation reserved for evaluation.

## Завершенные этапы

- EXP-01: воспроизведено 1.883868 MAE и 7.263810 P95 на официальной validation. Исходный submission сохранен.
- CPU/GPU: обе библиотеки работают на GPU, CPU быстрее на небольшом исходном наборе.
- QUICK: 10 попыток CatBoost + 10 XGBoost, 10 train-фолдов; группа обязательных и дополнительных моделей, смеси и bootstrap. CSV прошел официальный валидатор.
- EXP-03–09: проведены тесты веса, ресемплинга, аугментации пяти объемов, интерполяции, физической синтетики и pretrain/fine-tune; PyBaMM 27 независимых симуляций в отдельном исследовательском окружении.
- EXP-10–13: расширенные признаки, ablation, вложенная оценка смешивания, residual correction, интервалы и независимый синтетический стресс-тест.
- STANDARD: запущено 100 попыток на каждую основную модель; база `reports/standard/optuna.db` обновляется после каждой попытки.
- FULL: отдельный явно бюджетируемый запуск; не запущен.
- Проверка PR через GitHub: PR #2 открыт, head `dev_branch_v2` = `f8e8655ba92ac78f1795bc99f6ce2e30d237af0c`, совпадает с исходной веткой.
- Повтор исходных `train.py` и `predict.py` в `reports/reproduction/` на 3977 окнах успешно сформировал 2015 прогнозов. Порядок ID совпал; максимальное численное отличие от опубликованного CSV 0.0001167977 SOH (0.01168 п.п.). Побайтное равенство не достигнуто при другом Python/версиях библиотек.
- Тесты: 10 пройдены, включая provenance, физические ограничения, resume SQLite, сериализацию моделей, официальный валидатор и early stopping.
- QUICK Random Search завершён, 10+10 попыток. Для CatBoost первые 10, как и TPE по умолчанию, являются стартовым случайным исследованием; XGBoost дополнительно проявил зависимость от числа потоков. Для сравнения алгоритмов поиска нужны результаты после стартовой стадии.
- STANDARD CatBoost: 100 попыток завершены (28 полных, 72 pruning); XGBoost запущен. Промежуточный лучший результат CatBoost сохранён в SQLite.

## Итоги STANDARD и финальный этап

- STANDARD завершён: CatBoost 100 попыток (28 полных, 72 pruning), XGBoost 100 (40 полных, 60 pruning). Измерена официальная validation и все train-фолды. Основная смесь получила MAE 1.721745, P95 6.560700, Cell MAE 2.277884, Aged Cell MAE 1.928799 п.п. Вес XGBoost практически равен нулю.
- Совместный Optuna-поиск параметров балансировки, синтетического веса, количества, шума и состава признаков завершён: 10 попыток. Лучший вариант выбрал PCA 15 без синтетики.
- Дополнительные эксперименты: GPR, original component ablation, вложенная переоценка весов, PCHIP/B-spline/functional PCA, устойчивый feature selection, физический и ML residual learning. Оптимизированы смеси отдельных исходных блоков и деревьев с ограничениями по NCA/NMC и aged-группам.
- Финальный результат выбран по score train OOF, а не официальному val: `standard/component`, score 5.955855, MAE 1.767113, P95 6.990830, Cell MAE 2.233253, Aged Cell MAE 1.957500. Веса 22.22% CatBoost и 77.78% отдельные блоки исходного ансамбля. XGBoost и ExtraTrees получили нулевой вклад. Финальная модель refit на 3977 окнах, экспорт 2015 строк официально проходит валидацию и совпадает побайтно при загрузке модели.
- Парный bootstrap 2000 повторов по validation-ячейкам: улучшение финальной MAE −0.11676 п.п., 95% ДИ [−0.16813; −0.01865]. Снижение P95 и Cell MAE также измерено, Aged Cell MAE не имеет убедительного улучшения. Полные интервалы в `reports/final/bootstrap.csv`.
- Измеренный warm GPU CatBoost первоначально достигал 16024 МиБ общего использования VRAM. Установлен лимит `gpu_ram_part=0.25`; повторный замер достиг 5872 МиБ при успешном обучении. Основная оптимизация выполнена на CPU.
- Все 11 pytest-тестов проходят. Итоговый `reports/final/` содержит leaderboard, metrics, best_params, optuna.db, OOF, модель, submission, bootstrap и воспроизводимый reloaded CSV. `SUMMARY.md` и `REPORT.md` сформированы из артефактов. FULL не запущен, доступна команда с бюджетом.

## FULL — 18.12.2026

- Запущена целевая FULL-оптимизация продолжения STANDARD с общим бюджетом 10800 секунд, максимум 500 попыток, 4 CPU-потока. Время запуска 21:31 MSK. Сохранены предшествующие результаты, повторного расчета неизменных экспериментов нет.
- Введен целевой критерий для NCA/NMC, aged NCA и Sandia; отдельный штраф за деградацию и проверка допустимости относительно STANDARD перед финальным выбором.
- Используются вложенные групповые OOF для residual learning и warm start параметров STANDARD. Один интеграционный тестовый trial и 11 pytest-тестов успешно выполнены.
- Запуск в фоновом процессе. Фактическое состояние и итоги находятся в `reports/full_targeted/status.json`, логи — `run.log`, `optuna.log`, история — `optuna.db`.
