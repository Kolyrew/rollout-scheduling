# rollout-scheduling

Дискретно-событийный симулятор планирования генерации траекторий (rollouts) в Agentic RL.
НИР, магистратура «ИИ в промышленности», ИТМО.

В синхронном Agentic RL шаг обучения ждёт завершения всех траекторий батча, поэтому
медленные траектории (stragglers) задерживают обучение. Симулятор моделирует выполнение
N траекторий (чередование LLM-генерации и tool calls) на K вычислительных слотах и сравнивает
политики планирования.

- **Политики:** FIFO, SPT (короткие первыми), LPT (длинные первыми), MAS (по выполненной части)
- **Режимы:** blocking — слот занят всю траекторию; non-blocking — слот освобождается на время tool call
- **Метрики:** makespan, среднее и p95 времени завершения, полезная загрузка GPU, простои слотов
- **Сценарии:** четыре синтетические нагрузки, калибровка по FreeInference и replay эпизодов отложенной недели
- **Прогноз:** фиксированная и обновляемая шумная оценка, эмпирический остаток по возрасту и регрессия по истории шагов

Подробное описание модели и ограничений — [`docs/model.md`](docs/model.md).

![Сравнение политик](results/figures/policy_tradeoff.png)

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
python -m tests.test_stage3
python -m experiments.run_experiments
```

Исходные эксперименты первого этапа сохраняют `results/results.csv`, `results/noise.csv` и исходные графики.

Для калибровки и полной серии экспериментов:

```bash
python -m tools.trace_stats --split week_2026_05_17 --max-sessions 106
python -m tools.trace_stats --split week_2026_05_24 --max-sessions 106
python -m tools.calibrate
python -m experiments.run_stage3
python -m experiments.figures
```

Первый вызов `trace_stats` для каждой недели требует доступа к Hugging Face. В локальном кеше
сохраняются относительные временные метки и типы переходов; повторный запуск использует кеш.
Флаг `--refresh` обновляет кеш. GPU не нужен, полная сетка занимает несколько минут.

Результаты анализа и калибровки находятся в `results/trace/`, 36 000 прогонов и их агрегаты с 95% ДИ —
в `results/stage3/`. Сетка включает N = 100, 250, 500, пять значений K, пять уровней ошибки, два режима,
десять seed и пять синтетических сценариев плюс replay.

- [Сравнение политик](results/figures/policy_tradeoff.pdf)
- [Тепловые карты K × σ](results/figures/forecast_heatmap.pdf)
- [Прогноз остатка и replay на отложенной неделе](results/figures/trace_validation.pdf)

## Структура

```
sim/workload.py        траектории, распределения, сценарии
sim/engine.py          симуляция: режимы, политики, шумная оценка длины
sim/metrics.py         метрики
sim/calibration.py     параметры синтетической нагрузки по трейсу
sim/forecast.py        прогноз остатка по истории траектории
tests/                 тесты
experiments/           прогон экспериментов и графики
tools/trace_stats.py   статистика FreeInference Agentic Trace
tools/calibrate.py     калибровка и проверка качества прогноза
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
