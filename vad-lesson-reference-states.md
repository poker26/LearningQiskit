# VAD — урок 2: Reference states (подробный разбор)

*IBM Learning:* [Reference states](https://quantum.cloud.ibm.com/learning/courses/variational-algorithm-design/reference-states)  
*Практика в лаборатории:* `vad_lab.py --demos reference-states`, `hp_variational.py`  
*Сводка курса:* [`vad-konspekt.md`](vad-konspekt.md)

---

## 1. Определение IBM

**Reference state** (опорное состояние) — **фиксированный** старт задачи:

\[
|\rho\rangle = U_R \, |0\rangle^{\otimes n}
\]

- \(U_R\) — **не** параметризован (нет θ).
- После него идёт **variational form** \(U(\theta)\) — анзац с настраиваемыми параметрами.
- Полное состояние: \(|\psi(\theta)\rangle = U(\theta) \, U_R \, |0\rangle^{\otimes n}\).

IBM подчёркивает: если есть ** educated guess** (подсказка из задачи), алгоритм часто **сходится быстрее** и попадает в нужное подпространство.

---

## 2. Типы reference states (курс IBM)

| Тип | Пример | \(U_R\) | Когда использовать |
|-----|--------|---------|-------------------|
| **Default** | \(\|000\ldots0\rangle\) | \(I\) | Нет prior knowledge |
| **Classical** | \(\|001\rangle\) | \(X_0\) | Известен классический bitstring |
| **Quantum** | суперposition + entanglement | \(H\), CNOT, … | Нужна нетrivial суперposition |
| **Application-specific** | feature map в QML | data-driven \(U_R(x)\) | Классификация, кодирование данных |

В нашей лаборатории **warm-start HP** — это **classical + application-specific** reference: мы знаем из exact-перебора, что bitstring `010100` даёт E=−1.

---

## 3. Схема вариационного workload (IBM)

```
|0…0⟩  ──►  U_R  ──►  |ρ⟩  ──►  U(θ)  ──►  |ψ(θ)⟩  ──►  measure / Estimator
              ↑                    ↑
         reference            variational
         (фикс.)              (оптимизируем θ)
```

**Cost function** минимизируется по **θ**, но **не** по \(U_R\). Reference state задаётся **до** оптимизации.

---

## 4. Как это реализовано у нас (HP HPPHH)

### 4.1 Откуда взялся `010100`

1. `hp_lattice_exact.py` — exact SAW на решётке → E=−1.
2. `hp_encoding.py` — 6 кубитов кодируют повороты цепи; среди 64 строк **4** дают exact ground.
3. Лучший валидный bitstring: **`010100`** (см. `encoding_validation` в pipeline JSON).

Это **domain knowledge** — именно то, о чём говорит IBM: «datapoint from an existing optimal solution».

### 4.2 Код: classical reference state

```129:137:hp_variational.py
def build_ground_state_initial_circuit(
    bitstring_q0_first: str,
    num_qubits: int = NUM_ENCODING_QUBITS,
) -> QuantumCircuit:
    initial_circuit = QuantumCircuit(num_qubits)
    for qubit_index, bit_character in enumerate(bitstring_q0_first):
        if bit_character == "1":
            initial_circuit.x(qubit_index)
    return initial_circuit
```

Для `010100`: X на q0, q2, q4 (q0-first нотация) → классическое состояние без суперposition.

### 4.3 Код: QAOA с reference vs default

**Default** (IBM: \(|0\rangle^{\otimes n}\)):

```python
QAOA(sampler, optimizer, reps=2)  # initial_state не задан
```

**Warm reference**:

```246:262:hp_variational.py
def run_warm_start_qaoa(
    ...
    initial_state = build_ground_state_initial_circuit(warm_bitstring_q0_first)
    qaoa_solver = QAOA(
        sampler,
        optimizer,
        reps=reps,
        initial_state=initial_state,
    )
```

Qiskit Algorithms вставляет `initial_state` **перед** слоями QAOA — это и есть \(U_R\).

---

## 5. Эксперiment `vad_lab.py` (maxiter=120, p=2)

Один и тот же cost Hamiltonian, один COBYLA, **единственная** разница — reference state.

| Старт | ⟨cost⟩ | P(ground) в \|ψ(θ\*)\⟩ |
|-------|-------:|------------------------:|
| Default `\|0…0⟩` | 0.417 | **0.46%** |
| Warm `010100` | **0.000** | **99.42%** |

График: `output/vad_reference_states.png`  
JSON: `output/vad_lab_summary.json` → `demos.reference_states`

### Что это значит физически

- **Default QAOA** нашёл θ, при которых ⟨cost⟩ уже не catastrophic (0.42), но **почти вся амплитуда** не на ground-состояниях folding — P(ground) ≈ 0.5%.
- **Warm QAOA** стартует **уже в basin** ground: оптимизатор лишь слегка подкручивает фазы QAOA-слоёв → ⟨cost⟩≈0, P(ground)≈99%.

Это **не** «магия COBYLA» — это **правильный \(U_R\)**.

---

## 6. Связь с HP pipeline и IBM hardware

После ideal-оптимизации warm θ попали в `hp_hpphh_ansatz_catalog.json` и на IBM:

| Этап | Warm QAOA |
|------|-----------|
| ideal | P(ground) ≈ 99% |
| noisy Aer | modal `010100`, P(ground) ≈ 59% |
| IBM kingston opt=2 | modal `010100`, P(ground) ≈ **39%** |

**Standard QAOA** (default reference) на IBM: modal E=0 — см. [`hp-hpphh-konspekt.md`](hp-hpphh-konspekt.md).

**Урок VAD + урок HP:** reference state определяет, **есть ли** измеряемое сворачивание на hardware, даже при «похожем» ⟨cost⟩ на ideal.

---

## 7. H₂ VQE — другой вид reference state

В `vqe_h2_sto3g.py` reference — **Hartree–Fock**:

\[
|\rho\rangle = |HF\rangle, \quad |\psi(\theta)\rangle = U(\theta)|HF\rangle
\]

RealAmplitudes добавляет **корреляцию** поверх некоррелированного HF-start. UCCSD — ещё более «химический» reference через excitation operators.

| Задача | Reference \(|\rho\rangle\) | Тип по IBM |
|--------|---------------------------|------------|
| H₂ VQE | Hartree–Fock | application-specific (химия) |
| HP QAOA warm | `\|010100⟩` из exact | classical + combinatorial |
| HP QAOA default | `\|0…0⟩` | default |
| QML (курс IBM) | `zz_feature_map(x)` | application-specific (данные) |

---

## 8. Частые ошибки (для exam и для кода)

1. **Путать reference state и ansatz.** \(U_R\) фиксирован; θ крутят только \(U(\theta)\).
2. **Думать, что warm-start = другой optimizer.** Меняется **стартовое подпространство**, не обязательно COBYLA → SPSA.
3. **Смотреть только на ⟨cost⟩.** На HP standard QAOA ⟨cost⟩ может быть «приемлемым», но P(ground) и modal bitstring — провал (см. [`cost-functions-konspekt.md`](cost-functions-konspekt.md)).
4. **Брать bitstring не из exact/encoding validation.** Warm `010100` **валиден** только потому, что прошёл `validate_encoding_against_exact`.

---

## 9. Вопросы в стиле IBM badge (с ответами)

**Q:** Что такое reference state в VQA?  
**A:** Фиксированное начальное состояние \(|\rho\rangle = U_R|0\rangle^{\otimes n}\) до параметризованного анзаца.

**Q:** Зачем warm-start в HP?  
**A:** Exact даёт известный ground bitstring; \(U_R\) = X-вентили на нужных кубитах → QAOA ищет θ **рядом** с решением.

**Q:** Default reference для 6-qubit HP QAOA?  
**A:** \(|0\rangle^{\otimes 6}\), эквивалентно `initial_state` не задан.

**Q:** Reference state параметризован?  
**A:** Нет. Параметры θ — только в variational form после \(U_R\).

---

## 10. Повторить самому

```text
python hp_lattice_exact.py
python vad_lab.py --demos reference-states --maxiter 120
python hp_qaoa_pipeline.py --stages ideal
```

Сравните строки `QAOA_X_mixer` vs `QAOA_warm` в `output/hp_hpphh_pipeline_summary.json`.

---

*Следующий урок по порядку IBM:* [Ansaetze and variational forms](https://quantum.cloud.ibm.com/learning/courses/variational-algorithm-design) — [`vad-lesson-ansatz-forms.md`](vad-lesson-ansatz-forms.md).
