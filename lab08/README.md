# lab08 · headless pipeline

Самостоятельный headless-прогон ЛР8, который **переиспользует** математическое
ядро интерактивного приложения:

```text
../seminar_playground/src/lab08_hopfield.py
../seminar_playground/src/lab08_patterns.py
../seminar_playground/src/lab08_research.py
../seminar_playground/src/lab08_visuals.py
```

Здесь нет второй копии формул. Если ядро меняется, `run_all.py` использует
новую версию; расхождений между приложением и отчётом быть не должно.

## Запуск

```bash
cd lab08
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python run_all.py
python -m pytest -q
```

`run_all.py` пересоздаёт `data/`, `results/`, `plots/` и `report/report.md`
фактическими числами. Все настройки — в `config.yaml`: seed, N, K, trials,
уровни шума W.

## Что создаётся

- `data/patterns_wide.csv`, `data/patterns.csv` — эталоны (±1).
- `results/dynamics.csv` — позитив/негатив/случайный/шум для K=1,3,7.
- `results/basins_K*.csv` — доли позитива/негатива/spurious/cycle/limit.
- `results/recall_K*.csv` — восстановление при Hamming-шуме.
- `results/robustness_K*.csv` — четыре варианта W + baseline.
- `results/correlations_K*.csv` — пары корреляций.
- `results/stable_patterns.csv` — проверка каждого эталона.
- `results/compare_k.csv`, `results/summary.json` — сводка.
- `plots/*.png` — energy, recall, robustness, basins, W, корреляции.
- `report/report.md` — отчёт с фактическими числами;
  `report/theory.md` — теория; `report/answers.md` — 14 ответов.

## Ограничения

- Исходные `lab8.doc`, `hopfield.rar` и PDF-журнал отсутствуют. Демонстрационный
  набор — собственный учебный набор Playground; это не вариант преподавателя.
- Для N=49 полный перебор \(2^{49}\) не выполняется: бассейны — Monte Carlo с
  указанными trials и seed.
- `0.138N` — классический ориентир ёмкости, а не гарантия для коррелированных
  образов.
- `run_all.py` не требует Orange. Orange только визуализирует CSV; см.
  `orange_workflow.md`.
