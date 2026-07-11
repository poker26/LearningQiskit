# Transpile levels 0–3: учебный конспект (локально)

*Обновлено: 2026-06-27 13:00:57 UTC*

Следует за [`grover-ibm-konspekt.md`](grover-ibm-konspekt.md). Скрипт: `transpile_levels_compare.py`. На IBM warm sweep уже видели opt=1 vs opt=2 — см. [`hp-hpphh-konspekt.md`](hp-hpphh-konspekt.md).

## 1. Зачем transpile

- Логическая схема (Ry, CZ, …) **не равна** нативным вентилям чипа (ECR, CZ на конкретных qubit lines).
- **`optimization_level`** (0–3) задаёт агрессивность оптимизации pass manager.
- Trade-off: **меньше depth** ↔ **другая декомposition** ↔ **другой шумовой исход** при тех же θ.

## 2. Настройка прогона

- **Уровни:** [0, 1, 2, 3]
- **Модель backend:** GenericBackendV2 + NoiseModel.from_backend
- **Noisy shots:** 4096 (фикс. θ, seed)

## 3. Метрики по схемам

### Grover |11⟩ (2q)

| opt | depth | 2Q | gates | noisy success | modal | modal HP E |
|----:|------:|---:|------:|--------------:|-------|----------:|
| 0 | 26 | 2 | 38 | 0.985 | `11` | — |
| 1 | 12 | 2 | 17 | 0.987 | `11` | — |
| 2 | 8 | 2 | 14 | 0.975 | `11` | — |
| 3 | 8 | 2 | 14 | 0.992 | `11` | — |

### HP warm QAOA (6q)

| opt | depth | 2Q | gates | noisy success | modal | modal HP E |
|----:|------:|---:|------:|--------------:|-------|----------:|
| 0 | 314 | 260 | 410 | 0.392 | `010100` | -1 |
| 1 | 245 | 192 | 336 | 0.514 | `010100` | -1 |
| 2 | 290 | 168 | 453 | 0.575 | `010100` | -1 |
| 3 | 291 | 168 | 458 | 0.549 | `010100` | -1 |

### H₂ RealAmplitudes (4q)

| opt | depth | 2Q | gates |
|----:|------:|---:|------:|
| 0 | 28 | 9 | 91 |
| 1 | 8 | 9 | 11 |
| 2 | 8 | 9 | 11 |
| 3 | 8 | 9 | 11 |

## 4. Сверка с IBM (HP warm, hardware)

| backend | opt | P(ground) | modal HP E | modal bitstring | job_id |
|---------|----:|----------:|-----------:|-----------------|--------|
| ibm_fez | 1 | 0.186 | -1 | `010100` | d8ve1qumvj5c73ehjklg |
| ibm_fez | 2 | 0.128 | 0 | `010000` | d8ve4jgpknjs73a0pg0g |
| ibm_kingston | 1 | 0.372 | -1 | `010100` | d8ve610pknjs73a0pjtg |
| ibm_kingston | 2 | 0.394 | -1 | `010100` | d8ve6b06c68s73agg8qg |
| ibm_marrakesh | 1 | 0.241 | -1 | `010100` | d8vf8ng6c68s73agir6g |
| ibm_marrakesh | 2 | 0.259 | -1 | `010100` | d8vf8s06c68s73agireg |

**Ключевой hardware-факт:** `ibm_fez opt=2` дал modal E=0 при тех же θ, тогда как opt=1 → modal `010100`, E=−1. Локальный noisy Aer **не обязан** повторить знак, но показывает чувствительность sampling success к opt level.

## 5. Выводы

1. **opt=3** обычно минимизирует depth, но не всегда лучший для **sampling fidelity**.
2. Для **Estimator/VQE** (H₂) важны depth и 2Q-count; для **Sampler** — ещё и readout/modal.
3. Выбор opt level — **гиперparameter deployment**, не часть VQA-оптимизации θ.
4. Перед IBM sweep имеет смысл прогнать этот скрипт и выбрать 1–2 уровня.

## 6. Команды

```text
python transpile_levels_compare.py
python transpile_write_konspekt.py
python hp_qaoa_pipeline.py --stages ibm --load-ansatz-catalog --ibm-warm-sweep --ibm-optimization-levels 0 3
```

## 7. Артеfactы

- `output/transpile_levels_summary.json`
- `output/transpile_levels_depth.png`
- `output/transpile_levels_noisy_success.png`
