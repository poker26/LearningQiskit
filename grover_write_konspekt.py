"""
Генерация grover-ibm-konspekt.md из output/grover_ibm_summary.json.
"""

from __future__ import annotations

import json
from pathlib import Path


def build_grover_konspekt(summary_payload: dict) -> str:
    generated_at = summary_payload.get("generated_at_utc", "—")
    backend_name = summary_payload["backend_name"]
    job_id = summary_payload.get("job_id") or "—"
    shots = summary_payload["shots"]
    target_fraction = summary_payload["ibm_target_fraction"]
    wrong_fraction = summary_payload["ibm_wrong_fraction"]
    aer_counts = summary_payload["aer_counts"]
    ibm_counts = summary_payload["ibm_counts"]

    lines: list[str] = []
    lines.append("# Grover (2 qubits): учебный конспект — Aer vs IBM")
    lines.append("")
    lines.append(f"*Обновлено: {generated_at}*")
    lines.append("")
    lines.append(
        "Sampler-трек после [`cost-functions-konspekt.md`](cost-functions-konspekt.md). "
        "Скрипт: `grover_two_qubits.py`. Визуализация шагов: `grover_visualize_steps.py`.",
    )
    lines.append("")
    lines.append("## 1. Задача")
    lines.append("")
    lines.append("- **2 кубита**, одна итерация Grover, помечено состояние **|11⟩**.")
    lines.append("- Оракул: фазовый сдвиг через **CZ**; диффузия — явная 2-qubit схема.")
    lines.append("- **Cost function** здесь не используется — это **amplifier + sampling**, не VQA.")
    lines.append("")
    lines.append("## 2. Результаты")
    lines.append("")
    lines.append(f"| Источник | backend | shots | P(|11⟩) | job_id |")
    lines.append("|----------|---------|------:|--------:|--------|")
    aer_target = aer_counts.get("11", 0)
    aer_fraction = aer_target / shots if shots else 0.0
    lines.append(f"| Aer (ideal) | simulator | {shots} | {aer_fraction:.3f} | — |")
    lines.append(
        f"| **IBM** | {backend_name} | {shots} | **{target_fraction:.3f}** | {job_id} |",
    )
    lines.append("")
    lines.append("### Распределение IBM (counts)")
    lines.append("")
    lines.append("| bitstring | shots | доля |")
    lines.append("|-----------|------:|-----:|")
    for bitstring in sorted(ibm_counts.keys()):
        count = ibm_counts[bitstring]
        lines.append(f"| `{bitstring}` | {count} | {count / shots:.3f} |")
    lines.append("")
    lines.append(
        f"**«Лишние» исходы:** {wrong_fraction:.1%} (шум вентилей и readout на {backend_name}). "
        f"Сравнение с GHZ на том же backend — см. `rukovodstvo-dlya-nachinayushchih.md`.",
    )
    lines.append("")
    lines.append("## 3. Выводы")
    lines.append("")
    lines.append("1. На **Aer** одна итерация даёт |11⟩ с ~100% — sanity check схемы.")
    lines.append(f"2. На **IBM** P(|11⟩)≈{target_fraction:.0%} — типично для 2Q-схемы без mitigation.")
    lines.append("3. Grover — **Sampler**, не Estimator: успех = пик в гистограмме, не ⟨H⟩.")
    lines.append("")
    lines.append("## 4. Команды")
    lines.append("")
    lines.append("```text")
    lines.append("python grover_two_qubits.py")
    lines.append("python grover_two_qubits.py --ibm --shots-ibm 1024")
    lines.append("python grover_write_konspekt.py")
    lines.append("```")
    lines.append("")
    lines.append("## 5. Артеfactы")
    lines.append("")
    lines.append("- `output/grover_ibm_summary.json`")
    lines.append("- `output/grover_histogram_aer_vs_ibmq.png`")
    lines.append("- `output/grover_two_qubits_circuit.png`")
    lines.append("")
    return "\n".join(lines)


def write_grover_konspekt(project_root: Path) -> Path:
    summary_path = project_root / "output" / "grover_ibm_summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Сначала: python grover_two_qubits.py --ibm  (нет {summary_path})")
    summary_payload = json.loads(summary_path.read_text(encoding="utf-8"))
    konspekt_path = project_root / "grover-ibm-konspekt.md"
    konspekt_path.write_text(build_grover_konspekt(summary_payload), encoding="utf-8")
    return konspekt_path


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent
    print(f"Конспект: {write_grover_konspekt(project_root)}")
