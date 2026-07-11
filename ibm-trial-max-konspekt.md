# IBM trial max run: сводный конспект

*Сгенерировано: 2026-07-10 18:53:04 UTC*

Оркестратор: `ibm_trial_max_run.py --resume`. Manifest: `output/ibm_trial_max_run.json`.

## 1. Grover + Bell на 3 бэкендах

| backend | P(\|11⟩) Grover | Bell P(00+11) | Grover job | Bell job |
|---------|--------------:|--------------:|------------|----------|
| **ibm_fez** | 0.901 | 0.950 | `d97ju152su3c739i6tag` | `d97juasqp3as739rs47g` |
| **ibm_kingston** | 0.930 | 0.964 | `d98jh2t2su3c739jccfg` | `d98jlht2su3c739jchp0` |
| **ibm_marrakesh** | 0.963 | 0.980 | `d98jlvl2su3c739jci7g` | `d98jptif47jc73a810s0` |

График: `C:\Users\hippo\qiskit-ibm-lab\output\ibm_trial_grover_3backend.png`

## 2. Subprocess-шаги

| шаг | status |
|-----|--------|
| `teleport_ibm_fez` | **ok** |
| `ghz_ibm_fez` | **ok** |
| `hp_ibm_all_ansatze` | **ok** |
| `hp_warm_sweep_3backends` | **ok** |
| `vqe_h2_ibm_single_marrakesh` | **ok** |
| `vqe_h2_mitigation_dd` | **ok** |
| `learning_pack_kingston` | **ok** |
| `learning_pack_marrakesh` | **ok** |
| `write_konspekts` | **ok** |
| `write_hp_konspekt` | **ok** |

## 3. Ключевые результаты (железо)

### Телепортация (ibm_fez, dynamic circuit)
- Bob P(\|1⟩) ≈ **90%** (1842/2048), остальное — шум readout/gates.
- PNG: `output/teleport_bob_marginal_aer_vs_ibmq.png`

### GHZ 3q (ibm_fez)
- Основная масса `000`+`111`, ~7% «битых» исходов из 2048 shots.
- PNG: `output/ghz_histogram_aer_vs_ibmq.png`

### HP HPPHH QAOA 6q (ibm_fez, 4096 shots)
| анзац | modal bitstring | P(ground) | ⟨cost⟩ |
|-------|-----------------|----------:|-------:|
| QAOA standard | `111111` | 0.13 | 8.85 |
| **QAOA warm** | **`010100`** | **0.21** | 4.23 |
| VQE RA | `000010` | 0.04 | 1.95 |

Warm-start на 3 backend'ах (opt=2): P(ground) fez **0.20**, kingston **0.17**, marrakesh **0.32**.
Конспект: `hp-hpphh-konspekt.md`.

### H₂ VQE Estimator
- **ibm_marrakesh** (single eval): ⟨H_el⟩ ≈ **-1.812 Ha** (точное -1.857 Ha).
- Mitigation resilience=2 + **DD** на ibm_fez: -1.783 → **-1.808 Ha** (лучше без DD).

### Learning pack (transpile/readout/CHSH)
| backend | Grover opt3 P(\|11⟩) | CHSH S | readout \|0⟩ | readout \|1⟩ |
|---------|-------------------:|-------:|-------------:|-------------:|
| ibm_fez | 0.952 | 2.57 | 0.998 | 0.973 |
| ibm_kingston | 0.974 | 2.47 | 0.916 | 0.960 |
| ibm_marrakesh | 0.980 | 2.65 | 0.981 | 0.989 |

Подробнее: `ibm-trial-lab-konspekt.md` (последний прогон learning pack — marrakesh).

## 4. Команды для повтора / resume

```text
python ibm_trial_max_run.py --resume
python ibm_trial_max_run.py --resume --only vqe_h2_ibm_single_marrakesh --skip-backend-sweep
python ibm_trial_max_write_konspekt.py
```
