# VAD — урок 7: Examples and applications (сводка лаборатории)

*IBM Learning:* [Examples and applications](https://quantum.cloud.ibm.com/learning/courses/variational-algorithm-design/examples-and-applications)  
*Предыдущий урок:* [`vad-lesson-instances-extensions.md`](vad-lesson-instances-extensions.md)  
*Сводка курса:* [`vad-konspekt.md`](vad-konspekt.md)

---

## 1. Зачем этот урок

IBM закрепляет VAD на **конкретных приложениях**. В `qiskit-ibm-lab` все примеры уже **прогнаны** — этот файл сводит их в одну карту «приложение → скрипт → главный урок».

---

## 2. Карта приложений

| Приложение | Алгоритм | Скрипт(ы) | Главный вывод |
|------------|----------|-----------|---------------|
| **Электронная структура H₂** | VQE | `vqe_h2_*` | UCCSD exact на ideal; RA проще на IBM depth |
| **Сворачивание белка (HP)** | QAOA / VQE | `hp_*` | warm-start → modal fold на IBM |
| **Поиск (Markov)** | Grover | `grover_two_qubits.py` | не VQA; Sampler P(|11⟩)≈89% |
| **Обучение VQA-примитивам** | toy | `vqe_toy_zz.py` | COBYLA + ⟨ZZ⟩ = −1 |
| **Cost / optim / transpile** | meta | `cost_functions_demo.py`, `vad_lab.py`, `transpile_levels_compare.py` | building blocks VAD |

---

## 3. Рекомендуемый порядок прохождения (учебный трек)

1. `vqe_toy_zz.py` — VQA loop в miniature  
2. [`vad-lesson-reference-states.md`](vad-lesson-reference-states.md) + `vad_lab.py`  
3. [`vad-lesson-ansatz-forms.md`](vad-lesson-ansatz-forms.md) + `vqe_h2_ansatz_compare.py`  
4. [`vad-lesson-cost-functions.md`](vad-lesson-cost-functions.md) + `cost_functions_demo.py`  
5. [`vad-lesson-optimization-loops.md`](vad-lesson-optimization-loops.md)  
6. [`vqe-h2-konspekt.md`](vqe-h2-konspekt.md) — полный VQE instance  
7. [`vad-lesson-instances-extensions.md`](vad-lesson-instances-extensions.md)  
8. [`hp-hpphh-konspekt.md`](hp-hpphh-konspekt.md) — QAOA instance  
9. [`grover-ibm-konspekt.md`](grover-ibm-konspekt.md), [`transpile-levels-konspekt.md`](transpile-levels-konspekt.md)  
10. Exam IBM VAD badge (quiz по формулировкам курса)

---

## 4. Что сдавать на exam vs что у нас в JSON

| Exam (теория) | Лаборатория (практика) |
|---------------|------------------------|
| Определения reference, ansatz, cost | `vad-lesson-*.md` |
| Optimizer names | `vad_lab_summary.json` |
| VQE vs QAOA | H₂ + HP конспекты |
| NISQ limitations | IBM job_id, квоты, 401 при long poll |

Практика **не заменяет** quiz, но даёт **интуицию** для вопросов про modal vs ⟨H⟩, transpile, SPSA.

---

## 5. Артеfactы «итогового проекта» VAD

- `vad-konspekt.md` — мастер-индекс  
- `vad-lesson-*.md` — 7 подробных уроков  
- `output/vad_lab_summary.json`  
- `output/vqe_h2_*`, `output/hp_hpphh_*` — прогоны с цифрами  

---

*Курс IBM VAD в лаборатории пройден. Дальше — exam badge или новые instances (MaxCut, больше мономеров HP).*
