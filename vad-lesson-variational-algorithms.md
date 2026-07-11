# VAD — урок 1: Variational algorithms (обзор)

*IBM Learning:* [Variational algorithms](https://quantum.cloud.ibm.com/learning/courses/variational-algorithm-design/variational-algorithms)  
*Сводка курса:* [`vad-konspekt.md`](vad-konspekt.md)

---

## 1. Определение

**Variational algorithm** — **гибрид** квантового и классического вычисления:

1. Квантовая схема готовит \(|\psi(\theta)\rangle\) и оценивает cost \(C(\theta)\).
2. Классический optimizer обновляет θ.
3. Цикл повторяется до сходимости или лимита budget.

Отличие от **Grover / Shor**: нет полного квантового speedup proof для NISQ VQA; это **heuristic** на near-term hardware.

---

## 2. Блок-схема (все последующие уроки)

```
┌─────────────┐    ┌──────────────┐    ┌─────────────┐    ┌──────────────┐
│ Reference   │───►│  Ansatz U(θ) │───►│ Cost C(θ)   │───►│ Optimizer    │
│ state |ρ⟩   │    │  (урок 3)    │    │ (урок 4)    │    │ (урок 5)     │
│ (урок 2)    │    └──────────────┘    └─────────────┘    └──────┬───────┘
└─────────────┘                                                    │
       ▲                                                           │
       └────────────────────── θ_new ◄─────────────────────────────┘
```

---

## 3. Где в лаборатории

| Мини-пример | Полный instance |
|-------------|-----------------|
| `vqe_toy_zz.py` (2q, ⟨ZZ⟩) | H₂ VQE [`vqe-h2-konspekt.md`](vqe-h2-konspekt.md) |
| `vad_lab.py` | HP QAOA [`hp-hpphh-konspekt.md`](hp-hpphh-konspekt.md) |

---

## 4. NISQ-ограничения (IBM)

- Глубина схемы ограничена **T1/T2** и gate error.
- Cost **шумный** → derivative-free optimizers.
- Не каждый VQA доводят до **full loop на hardware** — см. H₂ pipeline (1 IBM eval).

---

## 5. Порядок уроков VAD в лаборатории

1. **Variational algorithms** — этот файл  
2. [Reference states](vad-lesson-reference-states.md)  
3. [Ansaetze](vad-lesson-ansatz-forms.md)  
4. [Cost functions](vad-lesson-cost-functions.md)  
5. [Optimization loops](vad-lesson-optimization-loops.md)  
6. [Instances and extensions](vad-lesson-instances-extensions.md)  
7. [Examples and applications](vad-lesson-examples-applications.md)

---

*Дальше: [`vad-lesson-reference-states.md`](vad-lesson-reference-states.md)*
