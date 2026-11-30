# agentic_sched — симулятор планирования rollout'ов в Agentic RL

Дискретно-событийный симулятор: N агентных траекторий (LLM-генерация ↔ tool calls)
на K вычислительных слотах, политики FIFO / SPT / LPT, режимы blocking и non-blocking.
Описание модели и план работ — `docs/model.md`.

## Установка (Windows 11)

```powershell
cd agentic_sched
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Запуск

```powershell
python -m tests.test_engine
python -m experiments.run_experiments
```

Результаты: `results/results.csv`, `results/noise.csv`, `results/figures/`.
GPU не нужен.

## Структура

```
sim/workload.py     траектории, распределения, сценарии
sim/engine.py       симуляция: режимы, политики, шумная оценка длины
sim/metrics.py      makespan, LB, среднее/p95 завершения, загрузка GPU, простои
tests/              тесты
experiments/        прогон экспериментов и графики
tools/trace_stats.py   статистика FreeInference trace
```

## Пример использования

```python
from sim.workload import SCENARIOS
from sim.engine import simulate, make_estimates
from sim.metrics import compute

trajs = SCENARIOS["heavy_tool"].generate(n=256, seed=0)
est = make_estimates(trajs, sigma=0.5, seed=0)       # шумная оценка длины
res = simulate(trajs, n_slots=32, policy="LPT", mode="nonblocking", est_total=est)
print(compute(res, trajs))
```
