# VAD — урок 4: Cost functions (подробный разбор)

*IBM Learning:* [Cost functions](https://quantum.cloud.ibm.com/learning/courses/variational-algorithm-design/cost-functions)  
*Практика:* `cost_functions_demo.py`, `vqe_h2_pipeline.py`, `hp_qaoa_pipeline.py`  
*Предыдущий урок:* [`vad-lesson-ansatz-forms.md`](vad-lesson-ansatz-forms.md)  
*Краткая сводка:* [`cost-functions-konspekt.md`](cost-functions-konspekt.md)  
*Сводка курса:* [`vad-konspekt.md`](vad-konspekt.md)

---

## 1. Определение IBM

**Cost function** \(C(\theta)\) — скаляр, который **минимизирует** классический optimizer. На каждом шаге квантовая схема даёт **оценку** \(C(\theta)\).

Типичные формы:
- **Expectation value:** \(C(\theta) = \langle\psi(\theta)|H|\psi(\theta)\rangle\) — VQE, QAOA.
- **Sample average:** \(C(\theta) \approx \frac{1}{N}\sum_i f(x_i)\), где \(x_i\) — измеренные bitstring'и.
- **Fidelity / overlap** — в других VQA (у нас не основной трек).

IBM для NISQ:
1. Cost должен быть **измерим** (Estimator или Sampler).
2. Оценка **стохастична** (shots, шум) → optimizer видит «шумный» landscape.
3. Минимум cost **должен соответствовать** решению задачи — но это не автоматически.

---

## 2. Место в VQA-петле

```
|ρ⟩ ──► U(θ) ──► |ψ(θ)⟩ ──► примитив ──► C(θ) ──► optimizer
                              ↑
                    Estimator ⟨H⟩  или  Sampler + decode
```

- **Reference + ansatz** (уроки 2–3) задают \(|\psi(\theta)\rangle\).
- **Cost** (этот урок) — **что** считаем.
- **Optimization loop** (урок 5) — **как** обновляем θ.

---

## 3. Два примитива → два «языка» cost

| Примитив | Как считается cost | Наши скрипты |
|----------|-------------------|--------------|
| **Estimator** | ⟨H⟩ = Σ c_j ⟨P_j⟩ (часто без полного sampling) | `vqe_h2_pipeline.py`, `vqe_toy_zz.py` |
| **Sampler** | counts → bitstring → f(x) | `hp_qaoa_pipeline.py`, Grover |

**H₂ VQE:** cost = **электронная энергия** ⟨H_el⟩ (Hartree).  
**HP QAOA:** cost = ⟨H_cost⟩ combinatorial + decode bitstring → HP energy / total cost.

---

## 4. Демо A — один ⟨H⟩, два способа оценки (ZZ)

`cost_functions_demo.py`, H = Z₀Z₁, фиксированные θ:

| Метод | ⟨Z₀Z₁⟩ |
|-------|-------:|
| StatevectorEstimator | 0.3408 |
| Sampler 128 shots | 0.2969 |
| Sampler 512 shots | 0.3281 |
| Sampler 4096 shots | 0.3579 |
| Exact minimum | −1.0 |

График: `output/cost_functions_demo_comparison.png`

**Урок:** Sampler-оценка ⟨H⟩ **сходится** к Estimator при росте shots. На IBM **каждый** вызов cost в optimization loop = job × shots.

Код Estimator:

```42:45:cost_functions_demo.py
def expectation_via_estimator(bound_circuit, hamiltonian: SparsePauliOp) -> float:
    estimator = StatevectorEstimator()
    primitive_result = estimator.run([(bound_circuit, hamiltonian)]).result()
    return float(primitive_result[0].data.evs)
```

---

## 5. Демо B — три метрики при одних θ (HP)

Один Hamiltonian, **фиксированные** θ из `hp_hpphh_ansatz_catalog.json`:

| Анzaц | ⟨H_cost⟩ (Estimator) | P(ground) exact | ⟨cost⟩ по counts | modal HP E |
|-------|---------------------:|----------------:|-----------------:|-----------:|
| QAOA X-mixer | 2.636 | 30.2% | 2.644 | 0 |
| Warm QAOA | **0.010** | **99.8%** | −0.988 | **−1** |
| VQE RA | 0.674 | 1.6% | 0.859 | 0 |

### Три разные «стоимости» — не путать

| Метрика | Что это |
|---------|---------|
| **⟨H_cost⟩** | то, что минимизирует QAOA/VQE в ideal |
| **P(ground)** | Σ \|a_i\|² по ground bitstring'ам в \|ψ⟩ |
| **modal / ⟨cost⟩ counts** | то, что видит **Sampler** на hardware |

**Ловушка IBM + наш HP-трек:** QAOA X-mixer имеет **ненулевую** амплитуду на ground (P≈30%), но **modal** bitstring — развёрнутая цепь (E=0). Optimizer минимизировал ⟨H⟩, экспериментатор смотрит modal → **разочарование**.

Warm QAOA: ⟨H⟩≈0 **и** P(ground)≈99% **и** modal `010100` на noisy/IBM.

---

## 6. H₂ VQE — cost + post-processing

| Этап | Cost C(θ) | Пост-обработка |
|------|-----------|----------------|
| ideal | ⟨H_el⟩ exact Estimator | — |
| noisy Aer | ⟨H_el⟩ noisy Estimator | — |
| IBM pipeline | одна ⟨H_el⟩ | default resilience ~1 |
| mitigation compare | та же θ | resilience 0/1/2 |

**Mitigation не меняет cost function** — меняет **оценку** того же ⟨H⟩ (Runtime post-processing).

Цифры pipeline: ideal −1.847 → IBM −1.735 Ha ([`vqe-h2-konspekt.md`](vqe-h2-konspekt.md)).

---

## 7. Свойства «хорошей» cost function (IBM)

1. **Измеримость** — реализуема на NISQ с приемлемым budget.
2. **Связь с задачей** — argmin C ↔ решение (warm HP: сильная связь).
3. **Landscape** — не слишком flat (barren plateaus) и не слишком шумный для optimizer.
4. **Reporting** — логировать **несколько** метрик (⟨H⟩, P(ground), modal) — как в `comparison_rows` JSON.

---

## 8. Частые ошибки (exam)

1. **⟨H⟩ = modal energy** — ложь для суперposition (QAOA X-mixer).
2. **Один shot = cost** — cost всегда статистика (shots / estimator shots).
3. **Сравнивать VQE ⟨H_el⟩ и HP modal E** — разные задачи и единицы.
4. **Resilience «улучшает COBYLA»** — улучшает **оценку** cost, не optimizer.

---

## 9. Вопросы в стиле IBM badge

**Q:** Что минимизирует VQA?  
**A:** Cost function C(θ), оцениваемую через квантовый примитив.

**Q:** Чем Estimator cost отличается от Sampler cost на HP?  
**A:** Estimator — ⟨H⟩; Sampler — среднее decode(bitstring) по counts; modal может отличаться от ⟨H⟩.

**Q:** Почему QAOA может иметь низкий ⟨H⟩ и плохой modal?  
**A:** Ground state в **суперposition**; modal = самый частый bitstring, не обязательно ground.

---

## 10. Повторить

```text
python cost_functions_demo.py
python cost_functions_write_konspekt.py
python hp_qaoa_pipeline.py --stages ideal noisy
python vqe_h2_pipeline.py --stages ideal
```

---

*Следующий урок по порядку IBM:* [Optimization loops](https://quantum.cloud.ibm.com/learning/courses/variational-algorithm-design/optimization-loops) — [`vad-lesson-optimization-loops.md`](vad-lesson-optimization-loops.md).
