# rollout-scheduling

Дискретно-событийный симулятор планирования генерации траекторий (rollouts) в Agentic RL.
НИР, магистратура «ИИ в промышленности», ИТМО.

В синхронном Agentic RL шаг обучения ждёт завершения всех траекторий батча, поэтому
медленные траектории (stragglers) задерживают обучение. Симулятор моделирует выполнение
N траекторий (чередование LLM-генерации и tool calls) на K вычислительных слотах и сравнивает
политики планирования.

- **Политики:** FIFO, SPT (короткие первыми), LPT (длинные первыми)
- **Режимы:** blocking — слот занят всю траекторию; non-blocking — слот освобождается на время tool call
- **Метрики:** makespan, среднее и p95 времени завершения, полезная загрузка GPU, простои слотов
- **Сценарии:** от низкой вариативности до long-tail задержек инструментов; точная и шумная оценка длины

Подробное описание модели и ограничений — [`docs/model.md`](docs/model.md).

![Сравнение политик](results/figures/policies.png)

## Установка

```bash
git clone https://github.com/Kolyrew/rollout-scheduling.git
cd rollout-scheduling
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Linux / macOS
pip install -r requirements.txt
```

## Запуск

```bash
python -m tests.test_engine
python -m experiments.run_experiments
```

Результаты: `results/results.csv`, `results/noise.csv`, графики в `results/figures/`.
GPU не нужен, полный прогон занимает ~10 секунд.

## Структура

```
sim/workload.py        траектории, распределения, сценарии
sim/engine.py          симуляция: режимы, политики, шумная оценка длины
sim/metrics.py         метрики
tests/                 тесты
experiments/           прогон экспериментов и графики
tools/trace_stats.py   статистика FreeInference Agentic Trace
docs/model.md          описание модели
```

## Пример

```python
from sim.workload import SCENARIOS
from sim.engine import simulate, make_estimates
from sim.metrics import compute

trajs = SCENARIOS["heavy_tool"].generate(n=256, seed=0)
est = make_estimates(trajs, sigma=0.5, seed=0)  # шумная оценка длины
res = simulate(trajs, n_slots=32, policy="LPT", mode="nonblocking", est_total=est)
print(compute(res, trajs))
```