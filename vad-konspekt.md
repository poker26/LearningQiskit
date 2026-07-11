# IBM VAD: Variational Algorithm Design — конспект лаборатории

*Обновлено: 2026-06-30 10:33:42 UTC*

Официальный курс: [Variational algorithm design](https://quantum.cloud.ibm.com/learning/courses/variational-algorithm-design). Ниже — каждый урок IBM, что мы уже сделали hands-on в **qiskit-ibm-lab**, и команды для повторения.

## Карта курса

| # | Урок IBM | Статус в лаборатории | Конспект / скрипт |
|---|----------|----------------------|-------------------|
| 1 | [Variational algorithms](https://quantum.cloud.ibm.com/learning/courses/variational-algorithm-design/variational-algorithms) | ✓ | **[`vad-lesson-variational-algorithms.md`](vad-lesson-variational-algorithms.md)**, `vqe_toy_zz.py` |
| 2 | [Reference states](https://quantum.cloud.ibm.com/learning/courses/variational-algorithm-design/reference-states) | ✓ | `vad_lab.py --demos reference-states`, **`vad-lesson-reference-states.md`** |
| 3 | Ansaetze and variational forms | ✓ | `vad_lab.py --demos ansatz-forms`, **`vad-lesson-ansatz-forms.md`**, `vqe_h2_ansatz_compare.py` |
| 4 | [Cost functions](https://quantum.cloud.ibm.com/learning/courses/variational-algorithm-design/cost-functions) | ✓ | **[`vad-lesson-cost-functions.md`](vad-lesson-cost-functions.md)**, `cost_functions_demo.py` |
| 5 | [Optimization loops](https://quantum.cloud.ibm.com/learning/courses/variational-algorithm-design/optimization-loops) | ✓ | `vad_lab.py --demos optimization-loops`, **`vad-lesson-optimization-loops.md`** |
| 6 | Instances and extensions | ✓ | **[`vad-lesson-instances-extensions.md`](vad-lesson-instances-extensions.md)** |
| 7 | Examples and applications | ✓ | **[`vad-lesson-examples-applications.md`](vad-lesson-examples-applications.md)** |

---

## 1. Variational algorithms (обзор)

```
|ψ(θ)⟩ = U(θ)|ρ⟩     U(θ) — variational form (ansatz)
       ↓
  оценка cost C(θ)   Estimator ⟨H⟩  или  Sampler + decode
       ↓
  классический optimizer → новые θ
```

- **H₂ VQE:** Estimator, минимизация ⟨H_el⟩ — [`vqe-h2-konspekt.md`](vqe-h2-konspekt.md).
- **HP QAOA:** Sampler через QAOA, combinatorial H — [`hp-hpphh-konspekt.md`](hp-hpphh-konspekt.md).

## 2. Reference states

Reference state |ρ⟩ = U_R|0…0⟩ — **фиксированный** старт до параметризованного U(θ). Warm-start в HP — application-specific reference: известный ground bitstring `010100`.

**Подробный разбор урока:** [`vad-lesson-reference-states.md`](vad-lesson-reference-states.md).

### Прогон `vad_lab.py` (HP QAOA p=2, COBYLA)

| Старт | ⟨cost⟩ | P(ground) | evals |
|-------|-------:|----------:|------:|
| QAOA_default_reference_|0⟩ | 0.417 | 0.005 | None |
| QAOA_warm_reference_010100 | 0.000 | 0.994 | None |

**Урок:** warm reference даёт P(ground) **99.4%** vs **0.5%** при том же p и maxiter.

## 3. Ansaetze and variational forms

- **RealAmplitudes (HEA):** универсальный, слабо «химический» — H₂ pipeline.
- **UCCSD:** problem-informed, точен для H₂ на ideal — `vqe_h2_ansatz_compare.py`.
- **QAOA layers:** p повторов problem + mixer — HP standard vs warm.

**Подробный разбор урока:** [`vad-lesson-ansatz-forms.md`](vad-lesson-ansatz-forms.md).

### Expressivity vs budget (ZZ, COBYLA, фикс. maxiter)

| Анзац | #θ | ⟨H⟩ final | error vs −1 |
|-------|---:|----------:|------------:|
| RealAmplitudes_reps1 | 4 | -1.0000 | 0.0000 |
| RealAmplitudes_reps2 | 6 | -1.0000 | 0.0000 |
| RealAmplitudes_reps3 | 8 | -1.0000 | 0.0000 |

Больше reps → больше θ, не гарантирует лучший минимум при том же maxiter.

## 4. Cost functions

Подробный разбор: **[`vad-lesson-cost-functions.md`](vad-lesson-cost-functions.md)** (краткая сводка: [`cost-functions-konspekt.md`](cost-functions-konspekt.md)).

- Estimator: ⟨H⟩ для VQE/QAOA eigenvalue.
- Sampler + decode: ⟨f(x)⟩ по bitstring (HP total cost).
- **Ловушка:** min ⟨H⟩ ≠ modal measurement (QAOA X-mixer на HP).

## 5. Optimization loops

Optimizer оборачивает цикл: **θ → cost(θ) → update θ**. На NISQ cost шумный → derivative-free методы (COBYLA, SPSA) часто практичнее градиентов.

**Подробный разбор урока:** [`vad-lesson-optimization-loops.md`](vad-lesson-optimization-loops.md).

### Сравнение на H=Z₀Z₁ (2q RealAmplitudes)

| Optimizer | ⟨H⟩ final | error | nfev | success |
|-----------|----------:|------:|-----:|:-------:|
| COBYLA | -1.0000 | 0.0000 | 54 | ✓ |
| SPSA | -1.0000 | 0.0000 | 240 | ✓ |
| NELDER_MEAD | -1.0000 | 0.0000 | 200 | ✓ |

График: `output/vad_optimization_loops.png`.

## 6. Instances and extensions

Подробный разбор: **[`vad-lesson-instances-extensions.md`](vad-lesson-instances-extensions.md)**.

| Instance | Расширение в лаборатории |
|----------|--------------------------|
| **VQE** | H₂ STO-3G, mitigation, 2 анзаца |
| **QAOA** | HP HPPHH, warm-start, IBM sweep |
| **Deployment** | Transpile opt 0–3 — [`transpile-levels-konspekt.md`](transpile-levels-konspekt.md) |
| **Primitives** | Estimator (VQE) vs Sampler (Grover, HP counts) |

## 7. Examples and applications (наши кейсы)

Подробный разбор: **[`vad-lesson-examples-applications.md`](vad-lesson-examples-applications.md)**.

| Кейс | Что демонстрирует |
|------|-------------------|
| H₂ VQE | Химия, UCCSD vs RA, IBM + resilience |
| HP folding | Combinatorial QAOA, exact vs variational |
| Grover | Sampler без cost loop |
| Cost / transpile | Cross-cutting VAD темы |

## 8. Экзамен IBM (badge)

После прохождения уроков — exam на [IBM Training](https://www.ibm.com/training/). Наши конспекты покрывают практику; для badge нужно ещё пройти quiz по формулировкам курса.

## 9. Команды

```text
python vad_lab.py --demos all
python vad_write_konspekt.py
python cost_functions_demo.py
python vqe_h2_ansatz_compare.py
python hp_qaoa_pipeline.py --stages ideal
```

## 10. Подробные уроки VAD (полный набор)

| # | Файл |
|---|------|
| 1 | [`vad-lesson-variational-algorithms.md`](vad-lesson-variational-algorithms.md) |
| 2 | [`vad-lesson-reference-states.md`](vad-lesson-reference-states.md) |
| 3 | [`vad-lesson-ansatz-forms.md`](vad-lesson-ansatz-forms.md) |
| 4 | [`vad-lesson-cost-functions.md`](vad-lesson-cost-functions.md) |
| 5 | [`vad-lesson-optimization-loops.md`](vad-lesson-optimization-loops.md) |
| 6 | [`vad-lesson-instances-extensions.md`](vad-lesson-instances-extensions.md) |
| 7 | [`vad-lesson-examples-applications.md`](vad-lesson-examples-applications.md) |

## 11. Артеfactы VAD-модуля

- `output/vad_lab_summary.json`
- `output/vad_reference_states.png`
- `output/vad_optimization_loops.png`
- `output/vad_ansatz_forms.png`
