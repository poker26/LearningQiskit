# Grover (2 qubits): учебный конспект — Aer vs IBM

*Обновлено: 2026-06-27 12:52:38 UTC*

Sampler-трек после [`cost-functions-konspekt.md`](cost-functions-konspekt.md). Скрипт: `grover_two_qubits.py`. Визуализация шагов: `grover_visualize_steps.py`.

## 1. Задача

- **2 кубита**, одна итерация Grover, помечено состояние **|11⟩**.
- Оракул: фазовый сдвиг через **CZ**; диффузия — явная 2-qubit схема.
- **Cost function** здесь не используется — это **amplifier + sampling**, не VQA.

## 2. Результаты

| Источник | backend | shots | P(|11⟩) | job_id |
|----------|---------|------:|--------:|--------|
| Aer (ideal) | simulator | 1024 | 1.000 | — |
| **IBM** | ibm_fez | 1024 | **0.890** | d8vse8g6c68s73ah9mng |

### Распределение IBM (counts)

| bitstring | shots | доля |
|-----------|------:|-----:|
| `00` | 13 | 0.013 |
| `01` | 29 | 0.028 |
| `10` | 71 | 0.069 |
| `11` | 911 | 0.890 |

**«Лишние» исходы:** 11.0% (шум вентилей и readout на ibm_fez). Сравнение с GHZ на том же backend — см. `rukovodstvo-dlya-nachinayushchih.md`.

## 3. Выводы

1. На **Aer** одна итерация даёт |11⟩ с ~100% — sanity check схемы.
2. На **IBM** P(|11⟩)≈89% — типично для 2Q-схемы без mitigation.
3. Grover — **Sampler**, не Estimator: успех = пик в гистограмме, не ⟨H⟩.

## 4. Команды

```text
python grover_two_qubits.py
python grover_two_qubits.py --ibm --shots-ibm 1024
python grover_write_konspekt.py
```

## 5. Артеfactы

- `output/grover_ibm_summary.json`
- `output/grover_histogram_aer_vs_ibmq.png`
- `output/grover_two_qubits_circuit.png`
