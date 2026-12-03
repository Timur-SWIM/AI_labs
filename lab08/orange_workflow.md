# Orange Data Mining · ЛР8

Orange **не содержит стандартного виджета сети Хопфилда**. Виджет `Neural
Network` — это MLP с backpropagation, другая модель. Все числа ЛР8 уже
рассчитаны в `run_all.py`; Orange только визуализирует CSV.

## Файлы

| Файл | Что внутри | Виджеты |
|---|---|---|
| `data/patterns_wide.csv` | K строк, p1…pN ∈ {−1,+1} | Data Table |
| `results/dynamics.csv` | K, start, status, E, Хемминг | Data Table → Scatter |
| `results/basins_K*.csv` | outcome, count, fraction | Bar Plot |
| `results/recall_K*.csv` | k, trials, successes, rate | Scatter Plot |
| `results/robustness_K*.csv` | condition, weight_noise_level, rate | Scatter Plot |
| `results/correlations_K*.csv` | pattern_i, pattern_j, correlation | Heatmap / Scatter |
| `results/compare_k.csv` | K и сводные метрики | Bar Plot |

## Точная схема

1. `File` → `Data Table` → `data/patterns_wide.csv`.
2. `File` → `Data Table` → `results/recall_K3.csv`; `Scatter Plot`:
   X = `k`, Y = `rate`, Color = `K`. Если `Line Plot` доступен, можно его, но
   X нужно выбрать явно.
3. `File` → `Data Table` → `results/robustness_K3.csv`; `Scatter Plot`:
   X = `weight_noise_level`, Y = `rate`, Color = `condition`.
4. `File` → `Data Table` → `results/basins_K3.csv`; `Bar Plot`:
   X = `outcome`, Y = `fraction` (агрегация Sum).
5. `File` → `Data Table` → `results/dynamics.csv`; `Scatter Plot`:
   X = `K`, Y = `final_energy`, Color = `start`.
6. `File` → `Data Table` → `results/correlations_K7.csv`; `Heatmap` (если есть)
   или `Scatter Plot` X=`pattern_i`, Y=`pattern_j`, Size=`correlation`.

## Чего не делать

- Не утверждать, что Orange «обучил Хопфилда».
- Не импортировать W как модель Orange: экспортируется статистика, а не
  исполняемая сеть.
- `.ows` не включён: он не проверялся в установленном Orange.

## Python Script (опционально)

Если нужен интерактивный пересчёт, в `Python Script` можно вставить
самодостаточный код, который заново строит W по Hebb и восстанавливает образ.
Скрипт не должен зависеть от локального пути проекта; при отсутствии проверки в
вашем Orange считайте это заготовкой, а не валидированным виджетом.
