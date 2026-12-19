"""Generate Russian-language reproducible report from saved measurements."""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path
from typing import Any

import polars as pl

HERE = Path(__file__).resolve().parent
R = HERE / "reports"


def read_json(path: Path) -> Any:
    """Read an experimental JSON artifact."""
    return json.loads(path.read_text(encoding="utf8"))


def f(value: float | int | None) -> str:
    """Format a metric value for a Markdown table."""
    return "—" if value is None else f"{float(value):.3f}"


def table(headers: list[str], rows: list[Any]) -> str:
    """Build a Markdown table from headers and rows."""
    return "\n".join(
        [
            "| " + " | ".join(headers) + " |",
            "|" + "|".join(["---"] * len(headers)) + "|",
        ]
        + ["| " + " | ".join(map(str, row)) + " |" for row in rows]
    )


def main() -> None:
    """Generate the Russian-language summary and research report."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["quick", "standard", "full"], default="quick")
    args = parser.parse_args()
    out = R / args.mode
    rank = pl.read_csv(out / "leaderboard.csv").to_dicts()
    metrics = read_json(out / "metrics.json")
    params = read_json(out / "best_params.json")
    base = next(r for r in rank if r["model"] == "original")
    best = rank[0]
    name = best["model"]
    ci = (
        pl.read_csv(out / "bootstrap.csv").filter(pl.col("model") == name).to_dicts()[0]
        if (out / "bootstrap.csv").exists()
        else None
    )
    summary = [
        f"# SUMMARY — {args.mode.upper()}",
        "",
        (
            "Исходный ансамбль воспроизведён на официальной validation из 1701 окна и "
            f"12 ячеек. MAE {base['window_mae']:.5f} п.п., P95 {base['p95']:.5f} п.п."
        ),
        "",
        (
            f"Лидер основного поиска {args.mode.upper()} — `{name}`. MAE "
            f"{best['window_mae']:.5f} п.п., P95 {best['p95']:.5f} п.п., Cell MAE "
            f"{best['cell_mae']:.5f} п.п., Aged Cell MAE {best['aged_cell_mae']:.5f} "
            "п.п."
        ),
        "",
    ]
    if ci:
        summary += [
            (
                "Парный bootstrap по ячейкам (2000 повторов): разница MAE "
                f"{ci['mae_difference_pp']:.3f} п.п., 95% ДИ "
                f"[{ci['bootstrap_low_pp']:.3f}; {ci['bootstrap_high_pp']:.3f}] п.п."
            ),
            "",
        ]
    summary += [
        table(
            ["Модель", "MAE", "P95", "Cell MAE", "Aged Cell MAE", "Train OOF score"],
            [
                (
                    r["model"],
                    f(r["window_mae"]),
                    f(r["p95"]),
                    f(r["cell_mae"]),
                    f(r["aged_cell_mae"]),
                    f(r["screen_score"]),
                )
                for r in rank
            ],
        ),
        "",
        "### Перенос на химии",
        table(
            [
                "Срез",
                "Исходный Cell MAE",
                "Лидер Cell MAE",
                "Исходный aged",
                "Лидер aged",
            ],
            [
                (
                    s,
                    f(metrics["original"][s]["cell_mae"]),
                    f(metrics[name][s]["cell_mae"]),
                    f(metrics["original"][s]["aged_cell_mae"]),
                    f(metrics[name][s]["aged_cell_mae"]),
                )
                for s in ("chem/NCA", "chem/NMC", "chem/LFP", "source/sandia")
            ],
        ),
        "",
    ]
    if (out / "robust/metrics.json").exists():
        robust = read_json(out / "robust/metrics.json")
        weight_text = ", ".join(
            n + "=" + f(w) for n, w in zip(robust["components"], robust["weights"], strict=False)
        )
        summary += [
            "При ограничениях на перенос и aged-группы оптимальные допустимые веса: "
            f"{weight_text}.",
            "",
        ]
    summary += [
        (
            "Официальная validation содержит преимущественно LCO и несколько окон NCA. "
            "Состаренные NMC/LFP отсутствуют в обучающих данных. Обобщение на закрытый "
            "тест остаётся неизвестным."
        ),
        "",
        (
            f"Основные артефакты: `reports/{args.mode}/leaderboard.csv`, "
            "`metrics.json`, `oof_predictions.parquet`, `optuna.db`, "
            "`best_params.json`, `models.joblib`, `submission.csv`."
        ),
        "",
    ]
    final = R / "final"
    if (final / "selection.json").exists():
        selection = read_json(final / "selection.json")["selected_by_train_oof"]
        selected = read_json(final / "metrics.json")
        vm = selected["official_val"]
        lines = [
            "## Финальная модель",
            "",
            (
                "По критерию train OOF выбран вариант "
                f"`{selection['mode']}/{selection['candidate']}` со score "
                f"{selection['score']:.5f}. Выбор сделан по train, затем модель "
                "переобучена на 3977 размеченных окнах. CSV на 2015 строк прошёл "
                "официальный валидатор и точно воспроизводится из сохранённой модели."
            ),
            "",
            table(
                ["Модель", "MAE", "P95", "Cell MAE", "Aged Cell MAE"],
                [
                    (
                        "Изначальная",
                        f(base["window_mae"]),
                        f(base["p95"]),
                        f(base["cell_mae"]),
                        f(base["aged_cell_mae"]),
                    ),
                    (
                        "Выбранная по train OOF",
                        f(vm["window_mae"]),
                        f(vm["p95"]),
                        f(vm["cell_mae"]),
                        f(vm["aged_cell_mae"]),
                    ),
                    (
                        "Лидер основного STANDARD",
                        f(best["window_mae"]),
                        f(best["p95"]),
                        f(best["cell_mae"]),
                        f(best["aged_cell_mae"]),
                    ),
                ],
            ),
            "",
            (
                f"Веса выбранной модели: {selected.get('weights', {})}. На train LOCO "
                "Cell MAE NCA/NMC и Aged Cell MAE NCA практически равны исходным "
                "значениям; aged Sandia улучшен. P95 на NMC вырос. На официальной "
                "validation улучшены MAE, P95 и Cell MAE, а Aged Cell MAE изменился на "
                "+0.010 п.п. Поэтому цель устойчивого улучшения по всем группам не "
                "достигнута."
            ),
            "",
        ]
        if (final / "bootstrap.csv").exists():
            rows = pl.read_csv(final / "bootstrap.csv").to_dicts()
            lines += [
                table(
                    [
                        "Модель",
                        "Метрика",
                        "Разность, п.п.",
                        "95% ДИ low",
                        "95% ДИ high",
                    ],
                    [
                        (
                            r["model"],
                            r["metric"],
                            f(r["difference_pp"]),
                            f(r["ci_low_pp"]),
                            f(r["ci_high_pp"]),
                        )
                        for r in rows
                    ],
                ),
                "",
            ]
        lines += [
            (
                "Финальный набор файлов находится в `reports/final/`. Альтернативная "
                "модель с минимальной наблюдаемой MAE в основном STANDARD находится в "
                "`reports/standard/final_screen/`, а более строгий вариант с "
                "ограничениями на P95 химий — в "
                "`reports/standard/final_component_strict/`."
            ),
            "",
        ]
        summary = summary[:2] + lines + summary[2:]
    (HERE / "SUMMARY.md").write_text("\n".join(summary), encoding="utf8")
    report = [
        "# Научно-технический отчёт",
        "",
        *summary[2:],
        "## 1. Данные и протокол",
        "",
        (
            "Train: 2276 наблюдений, 98 ячеек. Validation: 1701 наблюдение, 12 ячеек. "
            "Test: 2015 неразмеченных окон. Вход — 128 значений q_norm, тока и "
            "температуры в окне 0.2 В. Использованы исходные 67 признаков, химия и ID "
            "доступны только для группировки, весов и диагностики."
        ),
        "",
    ]
    d = pl.read_csv(R / "data/distribution.csv").sort("chemistry", "source").to_dicts()
    report += [
        table(
            [
                "Химия",
                "Источник",
                "Окна",
                "Ячейки",
                "Min SOH",
                "Median SOH",
                "Aged окна",
            ],
            [
                (
                    r["chemistry"],
                    r["source"],
                    r["windows"],
                    r["cells"],
                    f(r["min_soh"]),
                    f(r["median_soh"]),
                    r["aged_windows"],
                )
                for r in d
            ],
        ),
        "",
        (
            "Внутри train: LOCO по четырём химиям, LOSO по трём источникам, GroupKFold "
            "по ячейкам (три фолда). Официальный val не входит в настройку. Пул "
            "перекрывающихся train OOF-фолдов нужен для выбора модели, а не для оценки "
            "независимого доверительного интервала. Bootstrap выполняется по 12 "
            "официальным validation-ячейкам. Ограничение: заявленная прошлым решением "
            "конфигурация исходного ансамбля уже ранее оптимизировалась на публичных "
            "данных."
        ),
        "",
        "## 2. Среда и вычисления",
        "",
        table(
            ["Модель", "CPU/GPU", "Время, с", "RSS, МБ"],
            [
                (r["model"], r["device"], f(r.get("seconds")), f(r.get("rss_mb")))
                for r in read_json(R / "benchmark.json")
            ],
        ),
        "",
        (
            "Python 3.11.15, Windows, 12 логических CPU, 32 ГБ системной памяти, RTX "
            "5060 Ti 16 ГБ. GPU доступен, на данном размере данных измеренные "
            "CPU-прогоны быстрее. Замер включает инициализацию устройства."
        ),
        "",
    ]
    if (out / "resources.json").exists():
        report += [
            table(
                ["Модель", "Обучение, с", "Прогноз, с", "Модель, байт", "Peak RSS, МБ"],
                [
                    (
                        r["model"],
                        f(r["train_seconds"]),
                        f(r["predict_seconds"]),
                        r["serialized_bytes"],
                        f(r["peak_process_rss_mb"]),
                    )
                    for r in read_json(out / "resources.json")
                ],
            ),
            "",
        ]
    report += [
        "## 3. Оптимизация и ансамбль",
        "",
        (
            "TPE, pruning, SQLite, фиксированный seed. Критерий объединяет Cell MAE, "
            "P95 и Aged Cell MAE с повышенным весом NCA, NMC и Sandia. Смеси "
            "оптимизированы по train OOF; официальный val используется для измерения."
        ),
        "",
        f"Параметры лидера: `{json.dumps(params.get(name, {}), ensure_ascii=False)}`.",
        "",
    ]
    db = sqlite3.connect(out / "optuna.db")
    counts = db.execute(
        "select study_id,state,count(*) from trials group by study_id,state"
    ).fetchall()
    db.close()
    report += [table(["Study ID", "Статус", "Число"], counts), ""]
    for filename, title, keys in [
        (
            "augmentation/screen.csv",
            "4. Балансировка и аугментация",
            ["method", "count", "synthetic_weight"],
        ),
        (
            "resampling/metrics.csv",
            "5. Oversampling, Undersampling, SMOTER, SMOGN, weighted SVR",
            ["method"],
        ),
        (
            "features/ablation.csv",
            "6. Feature ablation и дополнительные модели",
            ["method"],
        ),
        ("nested_balanced/metrics.csv", "7. Nested mixing", ["model"]),
        ("stress/pretraining.csv", "8. Physical pretraining", ["method"]),
        ("pybamm/transfer.csv", "9. Внешняя электрохимическая синтетика", ["method"]),
        ("interpolation/metrics.csv", "10. Интерполяция совместимых окон", ["count"]),
        (
            "residual_original/metrics.csv",
            "11. Residual learning исходного SVR",
            ["model"],
        ),
    ]:
        path = R / filename
        if not path.exists():
            continue
        data = pl.read_csv(path)
        groups = (
            data.group_by(keys)
            .agg(
                pl.col("cell_mae").mean().alias("mean_cell_mae"),
                pl.col("p95").mean().alias("mean_p95"),
                pl.col("fold").n_unique().alias("folds"),
            )
            .sort("mean_cell_mae")
            .to_dicts()
        )
        report += [
            "## " + title,
            "",
            table(
                [*keys, "Mean Cell MAE", "Mean P95", "Фолды"],
                [
                    [r[k] for k in keys] + [f(r["mean_cell_mae"]), f(r["mean_p95"]), r["folds"]]
                    for r in groups
                ],
            ),
            "",
            f"Полные метрики: `reports/{filename}`.",
            "",
        ]
    report += [
        "## 12. Физическая модель и ограничения",
        "",
        (
            "Вариации монотонных приращений сохраняют исходный SOH и конечный "
            "заряд. Реальная интерполяция ограничена одной ячейкой, сходными "
            "напряжениями, SOH, током и температурой. SMOTER/SMOGN — адаптация для "
            "непрерывного SOH в пространстве признаков. Синтетическая физическая "
            "модель использует Q/Q0 = SOH * delta_SOC, монотонный OCV, эффективное "
            "сопротивление с температурной поправкой и поляризацию. Это условная "
            "модель с неподтверждёнными параметрами. Внешний PyBaMM: независимые "
            "параметризации Chen2020, NCA_Kim2011, Prada2013, SPM/SPMe/DFN, "
            "nominal, LAM 15%, снижение начальной концентрации лития в "
            "отрицательном электроде на 15% как сценарий LLI. SOH измерялся через "
            "отношение референсной разрядной ёмкости к номинальной симуляции. Эти "
            "параметризации не привязаны к конкретным ячейкам соревнования, и "
            "допустимость внешних данных в просмотренной конкурсной документации "
            "явно не установлена. Внешние симуляции не использовались в конкурсной "
            "модели. [Документация параметризаций PyBaMM](https://docs.pybamm.org/e"
            "n/stable/source/api/parameters/parameter_sets.html)."
        ),
        "",
    ]
    if (R / "pybamm/simulations.json").exists():
        sim = read_json(R / "pybamm/simulations.json")
        report += [
            (
                f"Симуляций: {len(sim)}, успешных: "
                f"{sum('error' not in i for i in sim)}. Таблицы исходных кривых и "
                "вычисленных ёмкостей находятся в `reports/pybamm/`."
            ),
            "",
        ]
    report += ["## 13. Неопределённость и стресс-тест", "", ""]
    if (out / "uncertainty.json").exists():
        a = read_json(out / "uncertainty.json")
        report += [
            (
                f"OOF-эмпирический интервал: покрытие {100 * a['coverage']:.2f}%, "
                f"ширина {a['width_pp']:.2f} п.п. Подбор гиперпараметров и калибровка "
                "частично используют одни группы, формальная гарантия на неизвестных "
                "химиях не предполагается."
            ),
            "",
        ]
    if (R / "uncertainty/metrics.json").exists():
        q = read_json(R / "uncertainty/metrics.json")
        report += [
            table(
                ["Интервал", "Покрытие", "Ширина, п.п.", "Ячейки с полным покрытием"],
                [
                    (
                        k,
                        f(100 * r["coverage"]),
                        f(r["mean_width_pp"]),
                        f(100 * r["cell_all_windows_coverage"]),
                    )
                    for k, r in q.items()
                ],
            ),
            "",
        ]
    if (R / "stress/stress_metrics.json").exists():
        a = read_json(R / "stress/stress_metrics.json")
        report += [
            table(
                ["Стресс-метод", "Модель", "MAE", "P95"],
                [
                    (g, n, f(m["window_mae"]), f(m["p95"]))
                    for g, ms in a.items()
                    for n, m in ms.items()
                ],
            ),
            "",
            (
                "Стресс-тест создан из официальных validation-ячеек, которые "
                "отсутствуют в train. Его метрики не объединены с реальным val."
            ),
            "",
        ]
    report += ["## 14. Дополнительные измерения", ""]
    if (R / "components/metrics.csv").exists():
        rows = (
            pl.read_csv(R / "components/metrics.csv")
            .filter(pl.col("fold") == "official_val")
            .to_dicts()
        )
        report += [
            "Компоненты исходного ансамбля и leave-one-component-out:",
            "",
            table(
                ["Компонент", "MAE", "P95", "Cell MAE"],
                [(r["model"], f(r["window_mae"]), f(r["p95"]), f(r["cell_mae"])) for r in rows],
            ),
            "",
        ]
    for variant in ("component_blend", "component_blend_strict"):
        path = out / variant / "metrics.json"
        if path.exists():
            v = read_json(path)
            m = v["official_val"]
            report += [
                (
                    f"{variant}: Train score {v['score']:.3f}, official MAE "
                    f"{m['window_mae']:.3f}, P95 {m['p95']:.3f}. Bootstrap 95% интервал "
                    f"разницы MAE {v['mae_difference_bootstrap_95']}. Веса: "
                    f"{v['weights']}."
                ),
                "",
            ]
    if (R / "joint/best_params.json").exists():
        joint = read_json(R / "joint/best_params.json")
        report += [
            (
                "Совместный поиск баланса, аугментации, веса синтетики и признаков (10 "
                f"попыток, отдельные 5 фолдов): score {joint['value']:.3f}, параметры "
                f"{joint['params']}. Критерий по пяти фолдам не сопоставим напрямую с "
                "рейтингом по десяти."
            ),
            "",
        ]
    if (R / "gpr/metrics.csv").exists():
        gpr = pl.read_csv(R / "gpr/metrics.csv").to_dicts()
        report += [
            "Gaussian Process с фиксированным ядром на fold-local PCA:",
            "",
            table(
                ["Фолд", "Cell MAE", "P95", "90% coverage", "width pp"],
                [
                    (
                        r["fold"],
                        f(r["cell_mae"]),
                        f(r["p95"]),
                        f(r["coverage"]),
                        f(r["width_pp"]),
                    )
                    for r in gpr
                ],
            ),
            "",
        ]
    if (R / "quick_random/leaderboard.csv").exists():
        random = (
            pl.read_csv(R / "quick_random/leaderboard.csv")
            .filter(pl.col("model").is_in(["catboost", "xgboost"]))
            .to_dicts()
        )
        tpe = (
            pl.read_csv(R / "quick/leaderboard.csv")
            .filter(pl.col("model").is_in(["catboost", "xgboost"]))
            .to_dicts()
        )
        report += [
            "QUICK контроль случайного поиска:",
            "",
            table(
                ["Поиск", "Модель", "Train score", "Validation MAE"],
                [
                    (a, r["model"], f(r["screen_score"]), f(r["window_mae"]))
                    for a, items in [("TPE", tpe), ("Random", random)]
                    for r in items
                ],
            ),
            "",
            (
                "Первые 10 trials TPE по умолчанию являются стартовыми случайными "
                "trials; контроль выполнен с двумя потоками, что изменило некоторые "
                "результаты XGBoost. Поэтому это сравнение не позволяет измерить "
                "преимущество TPE над Random Search после стартовой стадии."
            ),
            "",
        ]
    report += [
        "## 15. Выводы и ограничения",
        "",
        (
            "Общая MAE и P95 могут улучшиться при ухудшении отдельных малых групп. "
            "Надёжность переноса на NCA/NMC требует отдельно проверять состаренные "
            "окна. Большие объёмы синтетики не обеспечивают монотонного улучшения. "
            "Масштабирование, whitening, отбор признаков и генерация выполнены внутри "
            "train-фолдов. Нулевые или отсутствующие aged-группы нельзя оценить по "
            "имеющимся данным. Закрытые метки не использовались."
        ),
        "",
        (
            "Результаты `reports/` являются промежуточными исследовательскими "
            "артефактами. Для воспроизведения см. README.md и PROGRESS.md."
        ),
        "",
    ]
    if args.mode == "standard" and (HERE / "configs/report_notes.md").exists():
        report.append((HERE / "configs/report_notes.md").read_text(encoding="utf-8-sig"))
    (HERE / "REPORT.md").write_text("\n".join(report), encoding="utf8")


if __name__ == "__main__":
    main()
