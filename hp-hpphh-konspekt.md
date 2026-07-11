# HP HPPHH: учебный конспект (сворачивание белка, QAOA/VQE)

*Обновлено: 2026-07-11 09:08:34 UTC*

Следующий трек после **H₂ VQE** — combinatorial optimization через **QAOA** + **Sampler**. Сводка по H₂: [`vqe-h2-konspekt.md`](vqe-h2-konspekt.md).

## 1. Постановка

- **Модель:** HP (hydrophobic-polar) на 2D-решётке, 5 мономеров **HPPHH**.
- **Exact ground energy:** **E = −1** (ровно один H–H контакт).
- **Кодирование:** 6 кубитов (3 поворота × 2 бита), первый шаг фиксирован на Восток.
- **Exact-перебор:** `hp_lattice_exact.py` → `output/hp_hpphh_exact_summary.json`.

- **Уникальных U-форм (exact):** 2.
- **Эталонный bitstring (кодирование):** `010100` → E=−1.
- **Валидных конфигураций в кодировании:** 25; совпадают с exact ground: 4.

## 2. Скрипты

| Скрипт | Назначение |
|--------|------------|
| `hp_lattice_exact.py` | Exact SAW + PNG форм |
| `hp_encoding.py` | 6-qubit кодирование, cost Hamiltonian |
| `hp_variational.py` | QAOA / warm-QAOA / VQE RA |
| `hp_qaoa_pipeline.py` | ideal → noisy → IBM + sweeps |
| `hp_ansatz_catalog_io.py` | QPY-каталог анзацев между прогонами |
| `hp_write_konspekt.py` | этот конспект из JSON |

## 3. Эксперiment A — ideal (3 анзаца)

| Анзац | ⟨cost⟩ | modal HP E | P(ground) | modal bitstring |
|-------|-------:|-----------:|----------:|-----------------|
| QAOA_X_mixer_p3 | 2.361 | 0.0 | 0.033 | `100101` |
| QAOA_warm_010100_p2 | 0.000 | 0.0 | 0.986 | `100101` |
| VQE_RealAmplitudes_r3 | 0.446 | 0.0 | 0.000 | `000101` |

**Урок:** QAOA X-mixer минимизирует ⟨H⟩, но **modal measurement** часто даёт развёрнутую цепь (E=0). Warm-start из `010100` концентрирует ~99% амплитуды на ground.

## 4. Эксперiment B — noisy Aer (GenericBackendV2, 4096 shots)

| Анзац | ⟨cost⟩ | modal HP E | P(ground) | modal bitstring |
|-------|-------:|-----------:|----------:|-----------------|
| QAOA_X_mixer_p3 | 6.247 | 0.0 | 0.191 | `011001` |
| QAOA_warm_010100_p2 | 1.203 | -1.0 | 0.592 | `010100` |
| VQE_RealAmplitudes_r3 | 1.140 | 0.0 | 0.024 | `000010` |

- **Warm QAOA:** modal **`010100`**, P(ground)≈59.2% — первый переход к «измеряемому» сворачиванию.

## 5. Эксперiment C — IBM, все 3 анзаца (`ibm_fez`, opt=1)

| Анзац | ⟨cost⟩ | modal HP E | P(ground) | modal bitstring | job_id |
|-------|-------:|-----------:|----------:|-----------------|--------|
| QAOA_X_mixer_p3 | 8.623 | 0.0 | 0.122 | `110110` | d98vjmt2su3c739jpl20 |
| QAOA_warm_010100_p2 | 3.589 | -1.0 | 0.237 | `010100` | d98vjt0tcv6s73dml1r0 |
| VQE_RealAmplitudes_r3 | 1.600 | 0.0 | 0.031 | `000010` | d98vk2sqp3as739tf7fg |

- **QAOA / VQE:** modal E=0 на железе — контрпример «низкий ⟨cost⟩ ≠ modal fold».
- **Warm QAOA:** modal **`010100`**, E=−1 — единственный анзац с измеряемым сворачиванием.

## 6. Эксперiment D — IBM warm sweep (3 backend × opt 1, 2)

| backend | opt | ⟨cost⟩ | modal HP E | P(ground) | modal bitstring | job_id |
|---------|----:|-------:|-----------:|----------:|-----------------|--------|
| ibm_fez | 1 | 3.589 | -1.0 | 0.237 | `010100` | d98vjt0tcv6s73dml1r0 |

**Лучший hardware-результат:** `ibm_fez` opt=1, P(ground)≈23.7%, job `d98vjt0tcv6s73dml1r0`.

## 7. Полная сводная таблица pipeline

| Анзац | Этап | backend | opt | ⟨cost⟩ | modal HP E | best in sample | P(ground) | modal bitstring | job_id |
|---|---|---|---|---:|---:|---:|---:|---|---|
| exact | reference | — | — | -1.0 | -1.0 | -1.0 | 1.000 | — | — |
| QAOA_X_mixer_p3 | ideal | — | — | 2.361 | 0.0 | -1.0 | 0.033 | `100101` | — |
| QAOA_warm_010100_p2 | ideal | — | — | 0.000 | 0.0 | -1.0 | 0.986 | `100101` | — |
| VQE_RealAmplitudes_r3 | ideal | — | — | 0.446 | 0.0 | -1.0 | 0.000 | `000101` | — |
| QAOA_X_mixer_p3 | noisy_aer | — | — | 6.247 | 0.0 | -1.0 | 0.191 | `011001` | — |
| QAOA_warm_010100_p2 | noisy_aer | — | — | 1.203 | -1.0 | -1.0 | 0.592 | `010100` | — |
| VQE_RealAmplitudes_r3 | noisy_aer | — | — | 1.140 | 0.0 | -1.0 | 0.024 | `000010` | — |
| QAOA_X_mixer_p3 | ibm | ibm_fez | 1 | 8.623 | 0.0 | -1.0 | 0.122 | `110110` | d98vjmt2su3c739jpl20 |
| QAOA_warm_010100_p2 | ibm | ibm_fez | 1 | 3.589 | -1.0 | -1.0 | 0.237 | `010100` | d98vjt0tcv6s73dml1r0 |
| VQE_RealAmplitudes_r3 | ibm | ibm_fez | 1 | 1.600 | 0.0 | -1.0 | 0.031 | `000010` | d98vk2sqp3as739tf7fg |

## 8. Выводы для учёбы

1. **Exact ≠ variational measurement:** QAOA может иметь амплитуду на E=−1, но modal = развёрнутая цепь.
2. **Warm-start** — problem-informed ansatz: старт из `010100` даёт modal E=−1 на noisy и большинстве IBM backend.
3. **Backend и transpile opt** меняют P(ground) при фиксированных θ — см. warm sweep.
4. **H₂ VQE** использует Estimator + mitigation; здесь **Sampler + counts** — другая физика измерения.
5. **Не гонять два IBM-sweep параллельно** — дублирует job'ы; при обрыве polling результаты уже в JSON.

## 9. Команды повторного запуска

```text
python hp_lattice_exact.py
python hp_qaoa_pipeline.py --stages ideal noisy ibm --ibm-all-ansatze --ibm-warm-sweep --ibm-backends ibm_fez ibm_kingston ibm_marrakesh --ibm-optimization-levels 1 2
python hp_qaoa_pipeline.py --stages ibm --load-ansatz-catalog --ibm-warm-sweep --ibm-backends ibm_kingston --ibm-optimization-levels 2
python hp_write_konspekt.py
```

## 10. Артеfactы

- `output/hp_hpphh_exact_summary.json`
- `output/hp_hpphh_pipeline_summary.json`
- `output/hp_hpphh_pipeline_table.md`
- `output/hp_hpphh_pipeline_comparison.png`
- `output/hp_hpphh_ansatz_catalog.json` + `.qpy` (после ideal)
- PNG exact-форм: `output/hp_hpphh_ground_*.png`

*Конспект собран из JSON в `output/`. Цифры привязаны к job_id в таблице.*
