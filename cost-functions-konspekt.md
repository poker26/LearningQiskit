# Cost functions: учебный конспект

*Обновлено: 2026-06-27 12:49:57 UTC*

*Подробный разбор:* [`vad-lesson-cost-functions.md`](vad-lesson-cost-functions.md)

## 1. Что такое cost function в VQA

**Cost function** (целевая функция) — скаляр, который **минимизирует** классический оптимизатор, а квантовая схема даёт **оценку** этого скаляра при каждом вызове.

Требования для NISQ:
- оценивается на реальном устройстве (shots / примитив);
- шум делает оценку **стохастической** → нужны повторы и осторожность с градиентами;
- **то, что минимизируем**, не всегда совпадает с **тем, что видим в одном измерении**.

## 2. Три семейства в нашей лаборатории

| Семейство | Примитив | Где в репо | Что минимизируем |
|-----------|----------|------------|------------------|
| **⟨H⟩** (Pauli) | Estimator | `vqe_h2_pipeline.py`, `vqe_toy_zz.py` | электронная энергия H₂ |
| **⟨f(x)⟩** по bitstring | Sampler + decode | `hp_variational.py`, `hp_qaoa_pipeline.py` | HP total cost |
| **QAOA eigenvalue** | Sampler (через QAOA) | `hp_qaoa_pipeline.py` | ⟨ψ|H|ψ⟩ combinatorial H |

## 3. Демо A — Estimator vs Sampler на одном ⟨H⟩

Скрипт: `cost_functions_demo.py`. Игрушка **H = Z₀Z₁**, анзац RealAmplitudes, фиксированные θ.

| Метод | ⟨H⟩ |
|-------|----:|
| **StatevectorEstimator** (точно) | 0.3408 |
| Sampler, 128 shots | 0.2969 |
| Sampler, 512 shots | 0.3281 |
| Sampler, 4096 shots | 0.3579 |
| Exact ground | -1.0 |

**Урок:** Sampler с finite shots **сходится** к Estimator при росте shots; на IBM каждый вызов cost function = shots × глубина схемы.

## 4. Демо B — одни θ, три метрики (HP HPPHH)

Берём **уже оптимизированные** анзацы из `output/hp_hpphh_ansatz_catalog.json` (ideal-прогон).

| Анзац | ⟨H_cost⟩ | P(ground) exact | ⟨cost⟩ counts | modal HP E | modal bitstring |
|-------|--------:|----------------:|--------------:|-----------:|-----------------|
| QAOA_X_mixer_p3 | 2.636 | 0.302 | 2.644 | 0.0 | `100110` |
| QAOA_warm_010100_p2 | 0.010 | 0.998 | -0.988 | -1.0 | `010100` |
| VQE_RealAmplitudes_r3 | 0.674 | 0.016 | 0.859 | 0.0 | `000010` |

**Главная ловушка (урок IBM + наш HP-трек):**

- **QAOA X-mixer:** ⟨H⟩=2.64, но P(ground)≈30.2% и modal E=0.
- **Warm QAOA:** ⟨H⟩≈0.01, P(ground)≈99.8% — problem-informed ansatz меняет **и cost, и measurement**.

Оптимизатор минимизирует **ожидание**, а экспериментатор часто смотрит на **modal** outcome → см. IBM warm sweep в `hp-hpphh-konspekt.md`.

## 5. Связь с H₂ VQE

- Там cost = **⟨H_el⟩** через Estimator; mitigation (resilience) **постобрабатывает** оценку cost.
- HP-трек: cost тоже ⟨H⟩, но **измерение** идёт через **counts** → decode bitstring → HP energy.
- Оба трека — вариационные, но **разная физика одного shot'а**.

## 6. Чеклист «хорошей» cost function»

1. **Измеримость:** можно оценить на Sampler/Estimator с приемлемым числом shots.
2. **Связь с задачей:** минимум cost ↔ решение (для HP warm-start связь сильнее).
3. **Landscape:** COBYLA не видит градиент — много локальных плато (QAOA p=3).
4. **Reporting:** всегда логировать **и** ⟨cost⟩, **и** modal / P(ground) — как в pipeline JSON.

## 7. Команды

```text
python cost_functions_demo.py
python cost_functions_write_konspekt.py
python vqe_toy_zz.py
python hp_qaoa_pipeline.py --stages ideal
```

## 8. Артеfactы

- `output/cost_functions_demo_summary.json`
- `output/cost_functions_demo_comparison.png`
- `vqe-h2-konspekt.md`, `hp-hpphh-konspekt.md`

*См. также мастер-конспект VAD: [`vad-konspekt.md`](vad-konspekt.md).*
