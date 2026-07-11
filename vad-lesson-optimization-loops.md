# VAD — урок 5: Optimization loops (подробный разбор)

*IBM Learning:* [Optimization loops](https://quantum.cloud.ibm.com/learning/courses/variational-algorithm-design/optimization-loops)  
*Практика:* `vad_lab.py --demos optimization-loops`, `vqe_toy_zz.py`, `vqe_h2_pipeline.py`  
*Предыдущий урок:* [`vad-lesson-cost-functions.md`](vad-lesson-cost-functions.md)  
*Сводка курса:* [`vad-konspekt.md`](vad-konspekt.md)

---

## 1. Что такое optimization loop

**Optimization loop** — классический цикл VQA:

```
θ₀  →  оценить cost C(θ)  →  optimizer  →  θ₁  →  C(θ₁)  →  …  →  θ*
```

- **Cost function** — скаляр (у нас ⟨H⟩ через Estimator или sample average).
- **Optimizer** — выбирает следующие θ; **не** знает аналитического градиента гамильtoniana на чипе.
- Критерий останова: maxiter, tol, исчерпание budget job'ов.

IBM акcent: на **NISQ** cost **шумный** → часто используют **derivative-free** методы (COBYLA, SPSA, Nelder-Mead), а не чистый gradient descent.

---

## 2. Схема в контексте всего VQA

```
reference |ρ⟩  →  U(θ)  →  |ψ(θ)⟩  →  Estimator/Sampler  →  C(θ)
                              ↑                                    │
                              └──────── optimizer ◄────────────────┘
```

Reference state (**урок 2**) и ansatz (**урок 3**) **фиксируют семейство** состояний; optimization loop **ищет θ** внутри этого семейства.

---

## 3. Наш эксперiment: H = Z₀Z₁, 2 qubits

**Зачем игрушка ZZ:** exact ground = **−1**, 4 параметра RealAmplitudes, быстрый ideal Estimator — изолированно сравниваем **только optimizers**.

**Настройка** (`vad_lab.py`, maxiter=120):

| Компонент | Значение |
|-----------|----------|
| H | `SparsePauliOp("ZZ")` |
| Анzaц | RealAmplitudes, 2 qubits, reps=1, **4 θ** |
| Примитив | StatevectorEstimator (без шума) |
| θ₀ | `[0.2, 0.2, 0.2, 0.2]` |
| Optimizers | COBYLA, SPSA, Nelder-Mead |

### Результаты (ideal, `output/vad_lab_summary.json`)

| Optimizer | ⟨H⟩ final | error vs −1 | **nfev** | Успех |
|-----------|----------:|------------:|---------:|:-----:|
| **COBYLA** | −1.000 | ~0 | **54** | ✓ |
| **SPSA** | −1.000 | ~10⁻⁶ | **240** | ✓ |
| **Nelder-Mead** | −1.000 | ~10⁻¹¹ | **200** | ✓ |

График сходимости: `output/vad_optimization_loops.png`

**Вывод:** все три нашли ground, но **цена разная** — число вызовов cost function (nfev). На **реальном IBM** каждый nfev ≈ отдельный дорогой job → COBYLA выиграл по budget на этой задаче.

---

## 4. Как устроен cost callback в коде

Каждый вызов optimizer'а → одна оценка ⟨H⟩:

```100:105:vad_lab.py
    def objective_expectation_value(parameter_vector: list[float]) -> float:
        bound_circuit = ansatz_circuit.assign_parameters(parameter_vector)
        primitive_result = estimator.run([(bound_circuit, hamiltonian)]).result()
        expectation_value = float(primitive_result[0].data.evs)
        expectation_history.append(expectation_value)
        return expectation_value
```

Тот же паттерн в `vqe_toy_zz.py` и `vqe_h2_pipeline.py` (ideal stage).

---

## 5. Три optimizers — когда что (IBM + наш опыт)

### COBYLA (Constrained Optimization BY Linear Approximations)

- **Тип:** derivative-free, локальный.
- **У нас:** default в `hp_variational.py`, `vqe_h2_sto3g.py`, pipeline H₂.
- **Плюсы:** мало nfev на гладком ideal landscape (ZZ: **54**).
- **Минусы:** на шумном железе «видит» stochastic cost → может застрять; нет гарантии global minimum.

### SPSA (Simultaneous Perturbation Stochastic Approximation)

- **Тип:** gradient-free, но аппроксимирует **градиент** через finite differences с **2** измерениями на шаг (независимо от dim θ).
- **Зачем IBM рекомендует:** cost на **hardware** шумный — SPSA **ожидает** stochasticity.
- **У нас на ideal ZZ:** nfev=**240** — больше COBYLA; траектория **шумная** (график скачет до −0.89, потом догоняет −1).
- **На IBM:** часто разумный выбор для **полного** VQE loop (мы его **не** гоняем на чипе из-за квоты).

### Nelder-Mead (simplex)

- **Тип:** derivative-free simplex method (scipy).
- **У нас:** nfev=200, на ZZ тоже −1; траектория с **длинным плато** (~40 шагов около +0.3…−0.4), потом резкий спуск.
- **Плюсы:** простой, не нужны градиенты.
- **Минусы:** плохо масштабируется на **много** параметров (UCCSD, deep QAOA).

---

## 6. Чтение графика `vad_optimization_loops.png`

| Optimizer | Поведение на ZZ |
|-----------|-----------------|
| COBYLA | Плавное монотонное улучшение running min → −1 за ~50 шагов |
| SPSA | Долго «блуждает» (0.6…1.0), затем быстрый финиш |
| Nelder-Mead | Simplex сжимается; видны откаты, но running min стабильно падает |

**Урок:** при одинаковом **финальном** ⟨H⟩ смотрите на **кривую** и **nfev** — для exam и для production.

---

## 7. Связь с H₂ pipeline и HP QAOA

### H₂ VQE (`vqe_h2_pipeline.py`)

| Этап | Optimizer | Примечание |
|------|-----------|------------|
| ideal | COBYLA, maxiter ~180 | Statevector — cost точный |
| noisy Aer | COBYLA, maxiter ~60 | cost уже **stochastic** (shots) |
| IBM | **нет loop** | одна оценка в θ с noisy — **осознанный budget** |

Полный optimization loop на IBM = сотни Estimator jobs → мы **не планируем** (см. `vqe-h2-konspekt.md` §8).

### HP QAOA (`hp_variational.py`)

- COBYLA внутри `QAOA.compute_minimum_eigenvalue`.
- **Reference state** (урок 2) сильнее влияет на результат, чем смена COBYLA → SPSA при том же maxiter — см. warm vs default.

---

## 8. Ideal vs noisy vs IBM — что меняется в loop

| Режим | Cost C(θ) | Optimizer |
|-------|-------------|-----------|
| Statevector Estimator | **детерминированный** | COBYLA ок |
| Aer + shots | **случайный** (shot noise) | нужен запас maxiter / SPSA |
| IBM + resilience | **шумный + overhead** | loop дорогой; мы фиксируем θ |

**SPSA** в курсе IBM — мост к **hardware VQE**; **COBYLA** — то, что мы реально используем на **симуляторе** для обучения.

---

## 9. Частые ошибки (exam + код)

1. **Путать nfev и maxiter.** maxiter — лимит **итераций** optimizer; nfev — **число вызовов** cost (SPSA: несколько eval на iter).
2. **Сравнивать optimizers на разных θ₀ или анzaцах** — у нас θ₀ одинаковый `[0.2,…]`.
3. **Ожидать, что лучший ideal optimizer = лучший на IBM** — шум меняет landscape.
4. **Крутить maxiter на HP без смены reference** — warm-start важнее, чем 120 vs 200 iter COBYLA.

---

## 10. Вопросы в стиле IBM badge

**Q:** Что делает optimization loop в VQA?  
**A:** Итеративно обновляет θ, минимизируя cost C(θ), оцениваемую квантовым примитивом.

**Q:** Почему SPSA популярен для NISQ?  
**A:** Рассчитан на **stochastic** cost; оценивает направление спуска за O(1) измерений на шаг по dim θ.

**Q:** Почему мы не запускаем полный VQE loop на IBM?  
**A:** Каждый вызов cost = job + квота; pipeline делает **одну** оценку в лучших θ.

**Q:** Какой optimizer в `vqe_toy_zz.py`?  
**A:** COBYLA через `scipy.optimize.minimize`.

---

## 11. Повторить

```text
python vad_lab.py --demos optimization-loops --maxiter 120
python vqe_toy_zz.py
```

Сравните `output/vad_optimization_loops.png` с `output/vqe_toy_zz_convergence.png`.

---

*Следующий урок по порядку IBM:* [Instances and extensions](https://quantum.cloud.ibm.com/learning/courses/variational-algorithm-design/instances-and-extensions) — [`vad-lesson-instances-extensions.md`](vad-lesson-instances-extensions.md).
