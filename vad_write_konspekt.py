"""
Генерация vad-konspekt.md — карта курса IBM VAD + результаты vad_lab.py.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path


IBM_VAD_BASE = "https://quantum.cloud.ibm.com/learning/courses/variational-algorithm-design"


def build_vad_konspekt(summary_payload: dict | None) -> str:
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    lines: list[str] = []
    lines.append("# IBM VAD: Variational Algorithm Design — конспект лаборатории")
    lines.append("")
    lines.append(f"*Обновлено: {generated_at}*")
    lines.append("")
    lines.append(
        f"Официальный курс: [Variational algorithm design]({IBM_VAD_BASE}). "
        "Ниже — каждый урок IBM, что мы уже сделали hands-on в **qiskit-ibm-lab**, и команды для повторения.",
    )
    lines.append("")
    lines.append("## Карта курса")
    lines.append("")
    lines.append("| # | Урок IBM | Статус в лаборатории | Конспект / скрипт |")
    lines.append("|---|----------|----------------------|-------------------|")
    lines.append(
        f"| 1 | [Variational algorithms]({IBM_VAD_BASE}/variational-algorithms) | ✓ | "
        "**[`vad-lesson-variational-algorithms.md`](vad-lesson-variational-algorithms.md)**, `vqe_toy_zz.py` |",
    )
    lines.append(
        f"| 2 | [Reference states]({IBM_VAD_BASE}/reference-states) | ✓ | "
        "`vad_lab.py --demos reference-states`, **`vad-lesson-reference-states.md`** |",
    )
    lines.append(
        f"| 3 | Ansaetze and variational forms | ✓ | "
        "`vad_lab.py --demos ansatz-forms`, **`vad-lesson-ansatz-forms.md`**, `vqe_h2_ansatz_compare.py` |",
    )
    lines.append(
        f"| 4 | [Cost functions]({IBM_VAD_BASE}/cost-functions) | ✓ | "
        "**[`vad-lesson-cost-functions.md`](vad-lesson-cost-functions.md)**, `cost_functions_demo.py` |",
    )
    lines.append(
        f"| 5 | [Optimization loops]({IBM_VAD_BASE}/optimization-loops) | ✓ | "
        "`vad_lab.py --demos optimization-loops`, **`vad-lesson-optimization-loops.md`** |",
    )
    lines.append(
        "| 6 | Instances and extensions | ✓ | "
        "**[`vad-lesson-instances-extensions.md`](vad-lesson-instances-extensions.md)** |",
    )
    lines.append(
        "| 7 | Examples and applications | ✓ | "
        "**[`vad-lesson-examples-applications.md`](vad-lesson-examples-applications.md)** |",
    )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 1. Variational algorithms (обзор)")
    lines.append("")
    lines.append("```")
    lines.append("|ψ(θ)⟩ = U(θ)|ρ⟩     U(θ) — variational form (ansatz)")
    lines.append("       ↓")
    lines.append("  оценка cost C(θ)   Estimator ⟨H⟩  или  Sampler + decode")
    lines.append("       ↓")
    lines.append("  классический optimizer → новые θ")
    lines.append("```")
    lines.append("")
    lines.append("- **H₂ VQE:** Estimator, минимизация ⟨H_el⟩ — [`vqe-h2-konspekt.md`](vqe-h2-konspekt.md).")
    lines.append("- **HP QAOA:** Sampler через QAOA, combinatorial H — [`hp-hpphh-konspekt.md`](hp-hpphh-konspekt.md).")
    lines.append("")
    lines.append("## 2. Reference states")
    lines.append("")
    lines.append(
        "Reference state |ρ⟩ = U_R|0…0⟩ — **фиксированный** старт до параметризованного U(θ). "
        "Warm-start в HP — application-specific reference: известный ground bitstring `010100`.",
    )
    lines.append("")

    reference_demo = (summary_payload or {}).get("demos", {}).get("reference_states")
    if reference_demo:
        lines.append("**Подробный разбор урока:** [`vad-lesson-reference-states.md`](vad-lesson-reference-states.md).")
        lines.append("")
        lines.append("### Прогон `vad_lab.py` (HP QAOA p=2, COBYLA)")
        lines.append("")
        lines.append("| Старт | ⟨cost⟩ | P(ground) | evals |")
        lines.append("|-------|-------:|----------:|------:|")
        for run in reference_demo["runs"]:
            lines.append(
                f"| {run['label']} | {run['expectation_cost']:.3f} | "
                f"{run['ground_state_probability']:.3f} | {run['optimizer_evaluations']} |",
            )
        lines.append("")
        default_run = reference_demo["runs"][0]
        warm_run = reference_demo["runs"][1]
        lines.append(
            f"**Урок:** warm reference даёт P(ground) **{warm_run['ground_state_probability']:.1%}** "
            f"vs **{default_run['ground_state_probability']:.1%}** при том же p и maxiter.",
        )
    else:
        lines.append("*Запустите:* `python vad_lab.py --demos reference-states`")
    lines.append("")
    lines.append("## 3. Ansaetze and variational forms")
    lines.append("")
    lines.append("- **RealAmplitudes (HEA):** универсальный, слабо «химический» — H₂ pipeline.")
    lines.append("- **UCCSD:** problem-informed, точен для H₂ на ideal — `vqe_h2_ansatz_compare.py`.")
    lines.append("- **QAOA layers:** p повторов problem + mixer — HP standard vs warm.")
    lines.append("")

    ansatz_demo = (summary_payload or {}).get("demos", {}).get("ansatz_forms")
    if ansatz_demo:
        lines.append("**Подробный разбор урока:** [`vad-lesson-ansatz-forms.md`](vad-lesson-ansatz-forms.md).")
        lines.append("")
        lines.append("### Expressivity vs budget (ZZ, COBYLA, фикс. maxiter)")
        lines.append("")
        lines.append("| Анзац | #θ | ⟨H⟩ final | error vs −1 |")
        lines.append("|-------|---:|----------:|------------:|")
        for run in ansatz_demo["runs"]:
            lines.append(
                f"| {run['ansatz_label']} | {run['parameter_count']} | "
                f"{run['final_expectation']:.4f} | {run['error_vs_ground']:.4f} |",
            )
        lines.append("")
        lines.append("Больше reps → больше θ, не гарантирует лучший минимум при том же maxiter.")
    else:
        lines.append("*Запустите:* `python vad_lab.py --demos ansatz-forms`")

    lines.append("")
    lines.append("## 4. Cost functions")
    lines.append("")
    lines.append(
        "Подробный разбор: **[`vad-lesson-cost-functions.md`](vad-lesson-cost-functions.md)** "
        "(краткая сводка: [`cost-functions-konspekt.md`](cost-functions-konspekt.md)).",
    )
    lines.append("")
    lines.append("- Estimator: ⟨H⟩ для VQE/QAOA eigenvalue.")
    lines.append("- Sampler + decode: ⟨f(x)⟩ по bitstring (HP total cost).")
    lines.append("- **Ловушка:** min ⟨H⟩ ≠ modal measurement (QAOA X-mixer на HP).")
    lines.append("")
    lines.append("## 5. Optimization loops")
    lines.append("")
    lines.append(
        "Optimizer оборачивает цикл: **θ → cost(θ) → update θ**. "
        "На NISQ cost шумный → derivative-free методы (COBYLA, SPSA) часто практичнее градиентов.",
    )
    lines.append("")

    optimization_demo = (summary_payload or {}).get("demos", {}).get("optimization_loops")
    if optimization_demo:
        lines.append("**Подробный разбор урока:** [`vad-lesson-optimization-loops.md`](vad-lesson-optimization-loops.md).")
        lines.append("")
        lines.append("### Сравнение на H=Z₀Z₁ (2q RealAmplitudes)")
        lines.append("")
        lines.append("| Optimizer | ⟨H⟩ final | error | nfev | success |")
        lines.append("|-----------|----------:|------:|-----:|:-------:|")
        for run in optimization_demo["runs"]:
            success_mark = "✓" if run["optimizer_success"] else "—"
            lines.append(
                f"| {run['optimizer']} | {run['final_expectation']:.4f} | "
                f"{run['error_vs_ground']:.4f} | {run['function_evaluations']} | {success_mark} |",
            )
        lines.append("")
        lines.append("График: `output/vad_optimization_loops.png`.")
    else:
        lines.append("*Запустите:* `python vad_lab.py --demos optimization-loops`")

    lines.append("")
    lines.append("## 6. Instances and extensions")
    lines.append("")
    lines.append("Подробный разбор: **[`vad-lesson-instances-extensions.md`](vad-lesson-instances-extensions.md)**.")
    lines.append("")
    lines.append("| Instance | Расширение в лаборатории |")
    lines.append("|----------|--------------------------|")
    lines.append("| **VQE** | H₂ STO-3G, mitigation, 2 анзаца |")
    lines.append("| **QAOA** | HP HPPHH, warm-start, IBM sweep |")
    lines.append("| **Deployment** | Transpile opt 0–3 — [`transpile-levels-konspekt.md`](transpile-levels-konspekt.md) |")
    lines.append("| **Primitives** | Estimator (VQE) vs Sampler (Grover, HP counts) |")
    lines.append("")
    lines.append("## 7. Examples and applications (наши кейсы)")
    lines.append("")
    lines.append("Подробный разбор: **[`vad-lesson-examples-applications.md`](vad-lesson-examples-applications.md)**.")
    lines.append("")
    lines.append("| Кейс | Что демонстрирует |")
    lines.append("|------|-------------------|")
    lines.append("| H₂ VQE | Химия, UCCSD vs RA, IBM + resilience |")
    lines.append("| HP folding | Combinatorial QAOA, exact vs variational |")
    lines.append("| Grover | Sampler без cost loop |")
    lines.append("| Cost / transpile | Cross-cutting VAD темы |")
    lines.append("")
    lines.append("## 8. Экзамен IBM (badge)")
    lines.append("")
    lines.append(
        "После прохождения уроков — exam на [IBM Training](https://www.ibm.com/training/). "
        "Наши конспекты покрывают практику; для badge нужно ещё пройти quiz по формулировкам курса.",
    )
    lines.append("")
    lines.append("## 9. Команды")
    lines.append("")
    lines.append("```text")
    lines.append("python vad_lab.py --demos all")
    lines.append("python vad_write_konspekt.py")
    lines.append("python cost_functions_demo.py")
    lines.append("python vqe_h2_ansatz_compare.py")
    lines.append("python hp_qaoa_pipeline.py --stages ideal")
    lines.append("```")
    lines.append("")
    lines.append("## 10. Подробные уроки VAD (полный набор)")
    lines.append("")
    lines.append("| # | Файл |")
    lines.append("|---|------|")
    lines.append("| 1 | [`vad-lesson-variational-algorithms.md`](vad-lesson-variational-algorithms.md) |")
    lines.append("| 2 | [`vad-lesson-reference-states.md`](vad-lesson-reference-states.md) |")
    lines.append("| 3 | [`vad-lesson-ansatz-forms.md`](vad-lesson-ansatz-forms.md) |")
    lines.append("| 4 | [`vad-lesson-cost-functions.md`](vad-lesson-cost-functions.md) |")
    lines.append("| 5 | [`vad-lesson-optimization-loops.md`](vad-lesson-optimization-loops.md) |")
    lines.append("| 6 | [`vad-lesson-instances-extensions.md`](vad-lesson-instances-extensions.md) |")
    lines.append("| 7 | [`vad-lesson-examples-applications.md`](vad-lesson-examples-applications.md) |")
    lines.append("")
    lines.append("## 11. Артеfactы VAD-модуля")
    lines.append("")
    lines.append("- `output/vad_lab_summary.json`")
    lines.append("- `output/vad_reference_states.png`")
    lines.append("- `output/vad_optimization_loops.png`")
    lines.append("- `output/vad_ansatz_forms.png`")
    lines.append("")
    return "\n".join(lines)


def write_vad_konspekt(project_root: Path) -> Path:
    summary_path = project_root / "output" / "vad_lab_summary.json"
    summary_payload = None
    if summary_path.is_file():
        summary_payload = json.loads(summary_path.read_text(encoding="utf-8"))
    konspekt_path = project_root / "vad-konspekt.md"
    konspekt_path.write_text(build_vad_konspekt(summary_payload), encoding="utf-8")
    return konspekt_path


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent
    konspekt_path = write_vad_konspekt(project_root)
    print(f"Конспект: {konspekt_path}")
