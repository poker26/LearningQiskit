# VAD — урок 6: Instances and extensions (подробный разбор)

*IBM Learning:* [Instances and extensions](https://quantum.cloud.ibm.com/learning/courses/variational-algorithm-design/instances-and-extensions)  
*Практика в лаборатории:* H₂ VQE, HP QAOA, pipeline extensions  
*Предыдущий урок:* [`vad-lesson-optimization-loops.md`](vad-lesson-optimization-loops.md)  
*Сводка курса:* [`vad-konspekt.md`](vad-konspekt.md)

---

## 1. Что такое «instance» в IBM VAD

**Instance** — конкретная постановка VQA: выбранные

- гамильtonian / cost function,
- ansatz + reference state,
- optimizer loop,
- примитив (Estimator / Sampler),

для **класса задач** (химия, combinatorial optimization, ML и т.д.).

**Extensions** — модификации базового шаблona: warm-start, mitigation, noise-aware training, higher reps, multi-backend sweeps.

---

## 2. Две главные instances в qiskit-ibm-lab

```
                    ┌─────────────────────────────────────┐
                    │         VQA template (IBM)          │
                    │  |ρ⟩ → U(θ) → measure → C(θ) → opt │
                    └─────────────────────────────────────┘
                           │                    │
              ┌────────────┘                    └────────────┐
              ▼                                              ▼
     INSTANCE: VQE (H₂)                          INSTANCE: QAOA (HP)
```

| | **VQE — H₂** | **QAOA — HP HPPHH** |
|--|----------------|---------------------|
| **Задача** | ground state energy молекулы | min energy folding на решётке |
| **H** | electronic H₂ STO-3G, JW, 4q | combinatorial cost, 6q |
| **Ansatz** | HF + RealAmplitudes / UCCSD | QAOA layers / warm / VQE RA |
| **Reference** | Hartree–Fock | \|0…0⟩ или `010100` |
| **Cost** | ⟨H_el⟩ (Ha) | ⟨H_cost⟩, decode → HP E |
| **Примитив** | Estimator | Sampler (QAOA), counts |
| **Exact check** | diagonalization | SAW exact E=−1 |
| **Конспект** | [`vqe-h2-konspekt.md`](vqe-h2-konspekt.md) | [`hp-hpphh-konspekt.md`](hp-hpphh-konspekt.md) |

---

## 3. Instance VQE — слои и extensions

### Базовый шаблон

```text
python vqe_h2_sto3g.py          # первый VQE, ideal
python vqe_h2_pipeline.py       # ideal → noisy → IBM (1 eval)
```

### Extensions, которые мы реализовали

| Extension | Скрипт | Зачем |
|-----------|--------|-------|
| **Noise-aware training** | pipeline noisy stage | θ оптимизируются под Aer NoiseModel |
| **Mitigation (resilience)** | `vqe_h2_ibm_mitigation_compare.py` | post-process ⟨H⟩ на IBM |
| **Ansatz comparison** | `vqe_h2_ansatz_compare.py` | RA vs UCCSD — другой U(θ), тот же H |
| **IBM ansatz eval** | `vqe_h2_ibm_ansatz_eval.py` | hardware при фикс. θ |
| **Transpile** | implicit in Runtime | depth 32 vs 227 |

**Не extension (осознанно):** полный VQE optimization loop на IBM — слишком дорог по квоте.

---

## 4. Instance QAOA — слои и extensions

### Базовый шаблон

```text
python hp_lattice_exact.py      # exact reference
python hp_encoding.py           # cost H, 6 qubits
python hp_qaoa_pipeline.py      # ideal → noisy → IBM
```

### Extensions

| Extension | Реализация | Эффект |
|-----------|------------|--------|
| **Warm-start reference** | `initial_state` from `010100` | P(ground) 99% vs 0.5% |
| **Multi-ansatz compare** | QAOA / warm / VQE RA | problem-informed vs HEA |
| **Ansatz catalog (QPY)** | `hp_ansatz_catalog_io.py` | θ reuse без re-ideal |
| **IBM warm sweep** | 3 backends × opt 1,2 | P(ground) до ~39% kingston |
| **Transpile study** | `transpile_levels_compare.py` | opt level vs sampling |

---

## 5. Что НЕ является VQA instance

| Алгоритм | Почему отдельно |
|----------|-----------------|
| **Grover** | Нет cost loop / optimizer; amplitude amplification | [`grover-ibm-konspekt.md`](grover-ibm-konspekt.md) |
| **Bell / GHZ** | Демо Sampler, не variational | `week01_bell_state.py`, `ghz_three_qubits.py` |
| **Teleportation** | Unitary + measure, не min C(θ) | `teleportation_three_qubits.py` |

IBM VAD фокусируется на **variational**; Grover — другой модуль курса по algorithms.

---

## 6. Сводная таблица extensions → файлы

| Extension | H₂ | HP |
|-----------|:--:|:--:|
| ideal VQA | ✓ | ✓ |
| noisy Aer | ✓ | ✓ |
| IBM hardware | ✓ (1 eval) | ✓ (sampler sweep) |
| mitigation | ✓ | — |
| warm-start | HF (ref) | ✓ (010100) |
| ansatz catalog | — | ✓ |
| transpile sweep | partial | ✓ |

---

## 7. Как IBM generalizes (теория)

Курс показывает, что **один skeleton** VQA порождает:

- **VQE** для ground states ( chemistry, materials ),
- **QAOA** для combinatorial ( MaxCut, portfolio, folding ),
- **VQC / QML** с feature map reference ( у нас не реализован ).

Наша лаборатория покрывает **VQE + QAOA** hands-on; QML — только упоминание в IBM reference states lesson.

---

## 8. Вопросы exam

**Q:** Чем instance VQE отличается от instance QAOA?  
**A:** VQE: произвольный ansatz + ⟨H⟩; QAOA: чередование problem/mixer с фиксированной структурой из H.

**Q:** Warm-start — instance или extension?  
**A:** **Extension** — меняет reference state в рамках QAOA instance.

**Q:** Mitigation — часть cost function?  
**A:** Нет — post-processing оценки ⟨H⟩ на IBM Runtime.

---

## 9. Повторить полный pipeline обеих instances

```text
# VQE instance
python vqe_h2_pipeline.py --stages ideal noisy ibm
python vqe_h2_ansatz_compare.py

# QAOA instance
python hp_qaoa_pipeline.py --stages ideal noisy ibm --ibm-warm-sweep
python hp_write_konspekt.py
```

---

*Следующий урок: **Examples and applications** — [`vad-lesson-examples-applications.md`](vad-lesson-examples-applications.md) (сводка всех кейсов лаборатории).*
