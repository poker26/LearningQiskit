"""
Генерация cost-functions-konspekt.md из output/cost_functions_demo_summary.json
и ссылок на H₂ / HP прогоны.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path


def build_cost_functions_konspekt(summary_payload: dict) -> str:
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    zz_demo = summary_payload["zz_estimator_vs_sampler"]
    hp_metrics = summary_payload["hp_three_metrics"]

    lines: list[str] = []
    lines.append("# Cost functions: учебный конспект")
    lines.append("")
    lines.append(f"*Обновлено: {generated_at}*")
    lines.append("")
    lines.append(
        "Урок IBM Learning: [Cost functions](https://quantum.cloud.ibm.com/learning/courses/variational-algorithm-design/cost-functions). "
        "Подробный разбор: [`vad-lesson-cost-functions.md`](vad-lesson-cost-functions.md). "
        "Привязка к трекам [`vqe-h2-konspekt.md`](vqe-h2-konspekt.md) и [`hp-hpphh-konspekt.md`](hp-hpphh-konspekt.md).",
    )
    lines.append("")
    lines.append("## 1. Что такое cost function в VQA")
    lines.append("")
    lines.append("**Cost function** (целевая функция) — скаляр, который **минимизирует** классический оптимизатор, "
                 "а квантовая схема даёт **оценку** этого скаляра при каждом вызове.")
    lines.append("")
    lines.append("Требования для NISQ:")
    lines.append("- оценивается на реальном устройстве (shots / примитив);")
    lines.append("- шум делает оценку **стохастической** → нужны повторы и осторожность с градиентами;")
    lines.append("- **то, что минимизируем**, не всегда совпадает с **тем, что видим в одном измерении**.")
    lines.append("")
    lines.append("## 2. Три семейства в нашей лаборатории")
    lines.append("")
    lines.append("| Семейство | Примитив | Где в репо | Что минимизируем |")
    lines.append("|-----------|----------|------------|------------------|")
    lines.append("| **⟨H⟩** (Pauli) | Estimator | `vqe_h2_pipeline.py`, `vqe_toy_zz.py` | электронная энергия H₂ |")
    lines.append("| **⟨f(x)⟩** по bitstring | Sampler + decode | `hp_variational.py`, `hp_qaoa_pipeline.py` | HP total cost |")
    lines.append("| **QAOA eigenvalue** | Sampler (через QAOA) | `hp_qaoa_pipeline.py` | ⟨ψ|H|ψ⟩ combinatorial H |")
    lines.append("")
    lines.append("## 3. Демо A — Estimator vs Sampler на одном ⟨H⟩")
    lines.append("")
    lines.append("Скрипт: `cost_functions_demo.py`. Игрушка **H = Z₀Z₁**, анзац RealAmplitudes, фиксированные θ.")
    lines.append("")
    lines.append("| Метод | ⟨H⟩ |")
    lines.append("|-------|----:|")
    lines.append(f"| **StatevectorEstimator** (точно) | {zz_demo['estimator_expectation']:.4f} |")
    for shots, estimate in zz_demo["sampler_estimates_by_shots"].items():
        lines.append(f"| Sampler, {shots} shots | {estimate:.4f} |")
    lines.append(f"| Exact ground | {zz_demo['exact_ground_energy']:.1f} |")
    lines.append("")
    lines.append(
        "**Урок:** Sampler с finite shots **сходится** к Estimator при росте shots; "
        "на IBM каждый вызов cost function = shots × глубина схемы.",
    )
    lines.append("")
    lines.append("## 4. Демо B — одни θ, три метрики (HP HPPHH)")
    lines.append("")
    lines.append("Берём **уже оптимизированные** анзацы из `output/hp_hpphh_ansatz_catalog.json` (ideal-прогон).")
    lines.append("")
    lines.append("| Анзац | ⟨H_cost⟩ | P(ground) exact | ⟨cost⟩ counts | modal HP E | modal bitstring |")
    lines.append("|-------|--------:|----------------:|--------------:|-----------:|-----------------|")
    for entry in hp_metrics:
        lines.append(
            f"| {entry['ansatz_label']} | {entry['cost_hamiltonian_expectation']:.3f} | "
            f"{entry['ground_probability_exact']:.3f} | {entry['sample_expectation_total_cost']:.3f} | "
            f"{entry['sample_modal_hp_energy']:.1f} | `{entry['sample_modal_bitstring']}` |",
        )
    lines.append("")
    warm_entry = next(entry for entry in hp_metrics if entry["catalog_key"] == "warm_qaoa")
    qaoa_entry = next(entry for entry in hp_metrics if entry["catalog_key"] == "qaoa")
    lines.append("**Главная ловушка (урок IBM + наш HP-трек):**")
    lines.append("")
    lines.append(
        f"- **QAOA X-mixer:** ⟨H⟩={qaoa_entry['cost_hamiltonian_expectation']:.2f}, "
        f"но P(ground)≈{qaoa_entry['ground_probability_exact']:.1%} и modal E={qaoa_entry['sample_modal_hp_energy']:.0f}.",
    )
    lines.append(
        f"- **Warm QAOA:** ⟨H⟩≈{warm_entry['cost_hamiltonian_expectation']:.2f}, "
        f"P(ground)≈{warm_entry['ground_probability_exact']:.1%} — problem-informed ansatz меняет **и cost, и measurement**.",
    )
    lines.append("")
    lines.append("Оптимизатор минимизирует **ожидание**, а экспериментатор часто смотрит на **modal** outcome → см. IBM warm sweep в `hp-hpphh-konspekt.md`.")
    lines.append("")
    lines.append("## 5. Связь с H₂ VQE")
    lines.append("")
    lines.append("- Там cost = **⟨H_el⟩** через Estimator; mitigation (resilience) **постобрабатывает** оценку cost.")
    lines.append("- HP-трек: cost тоже ⟨H⟩, но **измерение** идёт через **counts** → decode bitstring → HP energy.")
    lines.append("- Оба трека — вариационные, но **разная физика одного shot'а**.")
    lines.append("")
    lines.append("## 6. Чеклист «хорошей» cost function»")
    lines.append("")
    lines.append("1. **Измеримость:** можно оценить на Sampler/Estimator с приемлемым числом shots.")
    lines.append("2. **Связь с задачей:** минимум cost ↔ решение (для HP warm-start связь сильнее).")
    lines.append("3. **Landscape:** COBYLA не видит градиент — много локальных плато (QAOA p=3).")
    lines.append("4. **Reporting:** всегда логировать **и** ⟨cost⟩, **и** modal / P(ground) — как в pipeline JSON.")
    lines.append("")
    lines.append("## 7. Команды")
    lines.append("")
    lines.append("```text")
    lines.append("python cost_functions_demo.py")
    lines.append("python cost_functions_write_konspekt.py")
    lines.append("python vqe_toy_zz.py")
    lines.append("python hp_qaoa_pipeline.py --stages ideal")
    lines.append("```")
    lines.append("")
    lines.append("## 8. Артеfactы")
    lines.append("")
    lines.append("- `output/cost_functions_demo_summary.json`")
    lines.append("- `output/cost_functions_demo_comparison.png`")
    lines.append("- `vqe-h2-konspekt.md`, `hp-hpphh-konspekt.md`")
    lines.append("")
    lines.append("*Следующий пункт плана: Grover на IBM (`grover_two_qubits.py --ibm`).*")
    lines.append("")
    return "\n".join(lines)


def write_cost_functions_konspekt(project_root: Path) -> Path:
    summary_path = project_root / "output" / "cost_functions_demo_summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Сначала: python cost_functions_demo.py  (нет {summary_path})")
    summary_payload = json.loads(summary_path.read_text(encoding="utf-8"))
    konspekt_text = build_cost_functions_konspekt(summary_payload)
    konspekt_path = project_root / "cost-functions-konspekt.md"
    konspekt_path.write_text(konspekt_text, encoding="utf-8")
    return konspekt_path


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent
    konspekt_path = write_cost_functions_konspekt(project_root)
    print(f"Конспект: {konspekt_path}")
