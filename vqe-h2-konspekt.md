# H₂ VQE: полный учебный конспект

Сводка всех прогонов в репозитории **qiskit-ibm-lab**: pipeline, mitigation, сравнение анзацев, IBM.  
Цель — **учёба**, не публикация и не «рекорд на чипе».

**Молекула:** H₂, базис STO-3G, равновесная геометрия ~0.735 Å, Jordan–Wigner, **4 кубита**.  
**Минимизируем:** электронную энергию ⟨H_el⟩ (Hartree).  
**E_nuc** ≈ 0.719969 Ha — константа, прибавляется отдельно для «полной» энергии.

**Точная E_el** (диагонализация гамильtoniana): **−1.857275 Ha**.

---

## 1. Скрипты и артеfactы

| Скрипт | Что делает | Основные выходы |
|--------|------------|-----------------|
| `vqe_h2_sto3g.py` | VQE, HF + RealAmplitudes, ideal | `output/vqe_h2_sto3g_convergence.png`, `vqe_h2_sto3g_ansatz.png` |
| `vqe_h2_pipeline.py` | ideal → noisy Aer → IBM (1 оценка) | `output/vqe_h2_pipeline_summary.json` |
| `vqe_h2_ibm_mitigation_compare.py` | resilience 0/1/2 на одних θ (pipeline) | `output/vqe_h2_ibm_mitigation_compare.json` |
| `vqe_h2_ansatz_compare.py` | RealAmplitudes vs UCCSD, ideal VQE | `output/vqe_h2_ansatz_compare.json` |
| `vqe_h2_ibm_ansatz_eval.py` | IBM для обоих анзацев | `output/vqe_h2_ibm_ansatz_eval.json` |

Подробнее по первому VQE: `vqe-h2-sto3g-poyasneniya.md`.

---

## 2. Эксперiment A — pipeline (RealAmplitudes)

**Команда:** `python vqe_h2_pipeline.py --stages ideal noisy ibm --maxiter-ideal 180 --maxiter-noisy 60`

Каждый этап — **своя** оптимизация COBYLA (кроме IBM: одна оценка в θ с noisy).

| Этап | ⟨H_el⟩ (Ha) | Δ к предыдущему | Комментарий |
|------|-------------|-----------------|-------------|
| **Точная** | −1.857275 | — | диагонализация |
| **Ideal VQE** | −1.846568 | +10.7 mHa | StatevectorEstimator, 180 iter |
| **Noisy VQE** | −1.793216 | +53.4 mHa | Aer + NoiseModel, 4096 shots, 60 iter |
| **IBM** | −1.734633 | +58.6 mHa | `ibm_fez`, 1× Estimator, default ~resilience 1 |

**Учебная лестница:**

```
Точная E_el     −1.857275
    ↓  ~11 mHa   [анзац + COBYLA на идеале]
Ideal VQE       −1.846568
    ↓  ~53 mHa   [шум Aer + shots + оптимизация в шуме]
Noisy VQE       −1.793216
    ↓  ~59 mHa   [реальный чип, transpile; не VQE на IBM]
IBM (1 job)     −1.734633
```

Важно: это **цепочка эксперimentов**, а не независимое разложение одной ошибки.

---

## 3. Эксперiment B — mitigation (RealAmplitudes, pipeline θ)

**Команда:** `python vqe_h2_ibm_mitigation_compare.py --resilience-levels 0 1 2`  
**Бэкенд:** `ibm_fez`, **те же θ**, что после pipeline (noisy).

| resilience | ⟨H_el⟩ (Ha) | std | job_id |
|------------|-------------|-----|--------|
| 0 | −1.716269 | 0.0046 | d8v2i6o6c68s73afrq2g |
| 1 | −1.735025 | 0.0052 | d8v2ke8pknjs73a053h0 |
| 2 | −1.788006 | 0.0134 | d8v2l986c68s73afs190 |

**Вывод:** более высокий **resilience_level** сдвигает оценку **ближе к ideal** (для RA θ). Уровень 2 лучше 0/1, но **std** может вырасти (больше работы примитива).

График: `output/vqe_h2_ibm_mitigation_compare.png`.

---

## 4. Эксперiment C — два анзаца на идеале

**Команда:** `python vqe_h2_ansatz_compare.py`

| Анзац | θ | Ideal ⟨H_el⟩ (Ha) | Ошибка vs exact | COBYLA |
|-------|---|-------------------|-----------------|--------|
| **HF + RealAmplitudes** (reps=3) | 16 | −1.847404 | **9.9 mHa** | 200 iter, success=False |
| **HF + UCCSD** (singles+doubles) | 3 | −1.857275 | **~0 mHa** | 42 iter, success=True |

**Зачем HF в обоих случаях:**  
|ψ(θ)⟩ = U(θ)|HF⟩ — коррекция **корреляции** поверх некоррелированного старта.

**RealAmplitudes (HEA):** Ry/Rz + CNOT «лестницей» — универсальный конструктор, слабо связан с химией возбуждений.

**UCCSD:** |ψ⟩ = e^(T−T†)|HF⟩, T = single + double excitations. Для H₂ в STO-3G остаётся **3** значимых параметра → на идеале **почти exact**.

**Transpile (fake 4q, opt=1, лучшие θ):**

| Анзац | depth | 2Q-ворота |
|-------|-------|-----------|
| RealAmplitudes | 23 | 9 |
| UCCSD | 91 | 56 |

**Урок:** на идеале UCCSD точнее, но **логически/transpile тяжелее** — на железе победитель неочевиден.

Графики: `output/vqe_h2_ansatz_compare_convergence.png`, схемы `vqe_h2_ansatz_*.png`.

---

## 5. Эксперiment D — IBM: RealAmplitudes vs UCCSD

**Команда:** `python vqe_h2_ibm_ansatz_eval.py --resilience-level 2`  
**Бэкенд:** `ibm_kingston`, **resilience_level=2**, одна оценка EstimatorV2 в **лучших θ** после ideal VQE (exp. C).

| Анзац | Ideal (Ha) | IBM (Ha) | Δ ideal→IBM | depth (transpiled) | job_id |
|-------|------------|----------|-------------|-------------------|--------|
| RealAmplitudes | −1.847404 | **−1.831129** | 16.3 mHa | 32 | d8v2s686c68s73afsh2g |
| **UCCSD** | −1.857275 | **−1.846728** | **10.5 mHa** | 227 | d8v2sfmmvj5c73eh09d0 |

**Вывод для учёбы:**

- UCCSD на IBM **ближе к exact** (−1.847 vs −1.831 Ha у RA) при **resilience=2**, несмотря на **глубину 227** против 32.
- Потеря ideal→IBM у UCCSD **меньше** (10.5 vs 16.3 mHa): «химически точный» старт лучше переносится на шумный прибор.
- Сравнение с exp. B (RA на `ibm_fez`, −1.788 при resilience 2) **не строгое**: другой бэкенд, другие θ (из ansatz compare, не pipeline).

График: `output/vqe_h2_ibm_ansatz_ideal_vs_hardware.png`.

---

## 6. Сводная таблица «все ключевые точки»

| Метка | Анзац | Где | ⟨H_el⟩ (Ha) |
|-------|-------|-----|-------------|
| Exact | — | классика | −1.857275 |
| Ideal RA | RealAmplitudes | Statevector | −1.847404 |
| Ideal UCC | UCCSD | Statevector | −1.857275 |
| Noisy RA | RealAmplitudes | Aer | −1.793216 |
| IBM RA (pipeline) | RealAmplitudes | ibm_fez, ~res.1 | −1.734633 |
| IBM RA (res.2, pipeline θ) | RealAmplitudes | ibm_fez | −1.788006 |
| IBM RA (res.2, ansatz θ) | RealAmplitudes | ibm_kingston | −1.831129 |
| IBM UCC (res.2) | UCCSD | ibm_kingston | **−1.846728** |

---

## 7. Главные идеи (что унести с курса)

1. **VQE** — гибрид: квантовая схема даёт ⟨H⟩, классический оптимизатор крутит θ.
2. **Один гамильtonian**, разные **U(θ)** — разные анзацы отвечают на разный вопрос «какое семейство состояний пробуем».
3. **θ не переносятся** между анзацами.
4. **Pipeline** учит слоям: ideal → модель шума → железо.
5. **Mitigation** (resilience) — постобработка Runtime, не «магия COBYLA».
6. **UCCSD** — мост к химии; **RealAmplitudes** — мост к NISQ-практике.
7. На **ideal** UCCSD выигрывает для H₂; на **IBM** в нашем прогоне UCCSD тоже лучше RA, но **дороже** по глубине — для учёбы достаточно помнить trade-off.

---

## 8. Что можно сделать дальше (без спешки)

- [x] **QAOA / HP folding (HPPHH)** — [`hp-hpphh-konspekt.md`](hp-hpphh-konspekt.md): exact → кодирование → QAOA/VQE → IBM warm sweep.
- [x] **Cost functions** — [`cost-functions-konspekt.md`](cost-functions-konspekt.md): Estimator vs Sampler, ловушка ⟨H⟩ vs modal (`cost_functions_demo.py`).
- [x] **Grover на IBM** — [`grover-ibm-konspekt.md`](grover-ibm-konspekt.md): P(|11⟩)≈89% на `ibm_fez` (`grover_two_qubits.py --ibm`).
- [x] **Transpile levels 0–3 локально** — [`transpile-levels-konspekt.md`](transpile-levels-konspekt.md) (`transpile_levels_compare.py`).
- [x] **IBM VAD (углубление)** — [`vad-konspekt.md`](vad-konspekt.md): reference states, optimizers, ansätze (`vad_lab.py`).
- [ ] Не планировать: полный VQE на железе, PEC/ZNE «на максимум».

---

## 9. Повторный запуск

```text
python vqe_h2_pipeline.py --stages ideal noisy ibm
python vqe_h2_ibm_mitigation_compare.py
python vqe_h2_ansatz_compare.py
python vqe_h2_ibm_ansatz_eval.py --resilience-level 2
```

Нужен `QISKIT_IBM_TOKEN` в `.env` (не коммитить).

---

*Конспект собран после прогонов июня 2026. Цифры привязаны к JSON в `output/`.*
