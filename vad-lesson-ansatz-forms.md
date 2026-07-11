# VAD — урок 3: Ansaetze and variational forms (подробный разбор)

*IBM Learning:* [Ansaetze and variational forms](https://quantum.cloud.ibm.com/learning/courses/variational-algorithm-design)  
*Практика:* `vad_lab.py --demos ansatz-forms`, `vqe_h2_ansatz_compare.py`, `hp_qaoa_pipeline.py`  
*Предыдущий урок:* [`vad-lesson-reference-states.md`](vad-lesson-reference-states.md)  
*Сводка курса:* [`vad-konspekt.md`](vad-konspekt.md)

---

## 1. Определение IBM

**Variational form** (анzaц) — параметризованное unitary \(U(\theta)\), которое генерирует семейство состояний:

\[
|\psi(\theta)\rangle = U(\theta)\,|\rho\rangle
\]

- **Ansatz** = выбор **архитектуры** \(U(\theta)\): какие вентили, сколько слоёв, какая связность.
- **Expressivity** — насколько богато семейство (может ли представить ground / близкие состояния).
- **Trainability** — насколько легко optimizer находит хорошие θ (barren plateaus, локальные минимумы).

IBM: анzaц — **главный design choice** VQA наряду с cost function и optimizer.

---

## 2. Полная картина VQA (три урока вместе)

```
|0…0⟩ ──► U_R ──► |ρ⟩ ──► U(θ) ──► |ψ(θ)⟩ ──► cost C(θ)
           ↑              ↑              ↑
      reference      ANSATZ         cost + optimizer
      (урок 2)       (этот урок)    (урок 4–5)
```

**θ не переносятся** между разными анzaцами — у каждого своё число и смысл параметров.

---

## 3. Типология анzaцев в нашей лаборатории

| Класс (IBM) | Пример | #θ (наши прогоны) | Problem-informed? |
|-------------|--------|-------------------|-------------------|
| **Hardware-efficient (HEA)** | RealAmplitudes | 4–16 | слабо |
| **Chemistry-inspired** | UCCSD | 3 (H₂) | **да** (excitations) |
| **QAOA** | problem + X-mixer | 2p | структура из H |
| **Problem-informed QAOA** | warm initial_state | 2p | **да** (exact bitstring) |

---

## 4. Демо A — expressivity vs reps (H=Z₀Z₁)

`vad_lab.py --demos ansatz-forms`, RealAmplitudes 2q, COBYLA maxiter=120:

| reps | #θ | ⟨H⟩ final | nfev |
|-----:|---:|----------:|-----:|
| 1 | 4 | −1.000 | 52 |
| 2 | 6 | −1.000 | 74 |
| 3 | 8 | −1.000 | 78 |

График: `output/vad_ansatz_forms.png` (сравниваем **nfev**, т.к. все достигли ground).

**Урок:** больше reps → больше θ → **не всегда** быстрее сходимость при том же maxiter; на ZZ даже reps=1 хватает. На сложных H (H₂, HP) выбор reps — **trade-off**.

---

## 5. Демо B — химия: RealAmplitudes vs UCCSD (H₂)

`vqe_h2_ansatz_compare.py` — один гамильtonian, **два** \(U(\theta)\):

| Анzaц | θ | Ideal ⟨H_el⟩ | ошибка vs exact | depth (transpile) | 2Q gates |
|-------|--:|-------------:|----------------:|------------------:|---------:|
| HF + **RealAmplitudes** r=3 | 16 | −1.847 Ha | 9.9 mHa | 23 | 9 |
| HF + **UCCSD** | 3 | −1.857 Ha | **~0 mHa** | 91 | 56 |

**RealAmplitudes (HEA):** Ry/Rz + CNOT «лестницей» — универсальный конструктор.

**UCCSD:** \(e^{T-T^\dagger}|HF\rangle\), T = single + double excitations — **физически** близок к ground H₂.

**На IBM** (kingston, resilience=2, одна оценка в лучших θ):

| Анzaц | Ideal | IBM | Δ | transpiled depth |
|-------|------:|----:|--:|-----------------:|
| RealAmplitudes | −1.847 | −1.831 | 16 mHa | 32 |
| **UCCSD** | −1.857 | **−1.847** | **10 mHa** | **227** |

Подробнее: [`vqe-h2-konspekt.md`](vqe-h2-konspekt.md) §4–5.

**Урок VAD:** **точнее на ideal ≠ проще на NISQ** — UCCSD глубже в 7×, но на нашем IBM всё равно ближе к exact.

---

## 6. Демо C — combinatorial: три анzaца HP HPPHH

Один cost Hamiltonian (38 Pauli terms), ideal stage:

| Анzaц | ⟨cost⟩ | P(ground) | modal HP E | Заметка |
|-------|-------:|----------:|-----------:|---------|
| QAOA X-mixer p=3 | 2.36 | 3.3% | 0 | ground в суперposition |
| **QAOA warm** p=2 | **0.00** | **98.6%** | 0* | *modal ≠ best in state |
| VQE RealAmplitudes r=3 | 0.45 | 0.01% | 0 | низкий ⟨cost⟩, не сворачивает |

\* modal bitstring может не совпадать с ground при высокой P(ground) — см. [`cost-functions-konspekt.md`](cost-functions-konspekt.md).

**QAOA** — анzaц **из структуры задачи** (problem Hamiltonian + mixer), не HEA.

**Warm QAOA** — тот же variational form, но **другой** reference |ρ⟩ (урок 2) + меньше p.

**VQE RA** — HEA на 6 кубитах без problem-specific mixer → плохо для **измеряемого** folding.

---

## 7. Как выбирать анzaц (чеклист IBM + наш опыт)

1. **Связь с задачей:** UCCSD (H₂), QAOA (combinatorial), warm (known solution).
2. **Число θ vs budget:** UCCSD 3 vs RA 16 — optimizer loop дешевле в evals на UCCSD для H₂.
3. **Transpile depth:** RA 32 vs UCCSD 227 на IBM — см. [`transpile-levels-konspekt.md`](transpile-levels-konspekt.md).
4. **Примитив:** Estimator (VQE) vs Sampler (QAOA counts) — разные cost functions.
5. **Не копировать θ** между анzaцами при сравнении.

---

## 8. Barren plateaus (курс IBM) — где у нас

**Barren plateau** — градиенты / амплитуды становятся экспоненциально малы при случайных deep HEA.

- **H₂ UCCSD:** мало θ, problem structure → **нет** проблемы на ideal.
- **HP RA r=3:** 6 qubits, linear entanglement — moderate; не главный bottleneck vs **reference state**.
- **QAOA large p:** известный риск; мы используем p=2–3 с restarts.

---

## 9. Частые ошибки (exam)

1. **«Больше параметров = лучше»** — на ZZ reps=1 уже достаточно; на HP warm с **меньшим** p бьёт standard p=3.
2. **Перенос θ** с RA на UCCSD — бессмысленно (разная параметризация).
3. **Сравнивать анzaцы только по ⟨H⟩** — на HP смотреть P(ground) и modal.
4. **Путать ansatz и reference state** — warm-start меняет |ρ⟩, не только U(θ).

---

## 10. Вопросы в стиле IBM badge

**Q:** Что такое variational form?  
**A:** Параметризованное \(U(\theta)\), генерирующее семейство trial states \(|\psi(\theta)\rangle\).

**Q:** Чем HEA отличается от UCCSD?  
**A:** HEA (RealAmplitudes) — универсальные слои под железо; UCCSD — возбуждения из квантовой химии, меньше θ, выше точность для H₂.

**Q:** Чем QAOA-анzaц отличается от VQE-HEA?  
**A:** QAOA = чередование e^{-iγH} и mixer; структура из cost H, не Ry/CNOT ladder.

**Q:** Можно ли использовать θ от RealAmplitudes в UCCSD?  
**A:** Нет — разное число и физический смысл параметров.

---

## 11. Повторить

```text
python vad_lab.py --demos ansatz-forms --maxiter 120
python vqe_h2_ansatz_compare.py
python hp_qaoa_pipeline.py --stages ideal
```

Артеfactы: `output/vad_ansatz_forms.png`, `output/vqe_h2_ansatz_compare.json`, `output/hp_hpphh_ansatz_*.qpy`.

---

*Следующий урок по порядку IBM:* [Cost functions](https://quantum.cloud.ibm.com/learning/courses/variational-algorithm-design/cost-functions) — [`vad-lesson-cost-functions.md`](vad-lesson-cost-functions.md).
