# IBM trial lab: конспект — три кейса на реальном железе

*Обновлено: 2026-07-11 07:29:08 UTC*

Единая точка входа: `ibm_hardware_learning_pack.py` (`--all-backends` для 3 чипов).

## 1. Зачем этот пакет

1. **transpile A/B** — Grover, `optimization_level=0` vs `3` на чипе.
2. **readout** — |0⟩ и |1⟩ на 1 кубите.
3. **CHSH** — неравенство Белла (класс. bound 2, квант. max 2√2).

Batch Sampler: **3 job'а на backend**, shots=2048.

## 2. Сравнение бэкендов

| backend | Grover opt3 P(|11⟩) | CHSH S | readout |0⟩ | readout |1⟩ |
|---------|-------------------:|-------:|-------------:|-------------:|
| **ibm_fez** | 0.946 | 2.562 | 0.998 | 0.984 |
| **ibm_kingston** | 0.962 | 2.458 | 0.896 | 0.945 |
| ibm_marrakesh | *в очереди* | — | — | — |

## 3. Детали последнего backend: **ibm_kingston**

| opt | depth | P(|11⟩) |
|----:|------:|--------:|
| 0 | 26 | 0.904 |
| 3 | 10 | 0.962 |

**CHSH:** S_IBM=2.458, Aer≈2.873, bound 2.0 / max 2.828.

## 4. Команды

```text
python ibm_hardware_learning_pack.py --all-backends
python ibm_trial_lab_write_konspekt.py
```
