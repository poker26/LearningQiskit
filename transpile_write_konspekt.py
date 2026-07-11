"""
Генерация transpile-levels-konspekt.md из output/transpile_levels_summary.json.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path


def format_level_metrics_row(circuit_key: str, level: dict) -> str:
    cells = [
        str(level["optimization_level"]),
        str(level["transpiled_depth"]),
        str(level["transpiled_two_qubit_gates"]),
        str(level["transpiled_total_gates"]),
    ]
    noisy_payload = level.get("noisy_sampler")
    if noisy_payload is None:
        cells.extend(["—", "—", "—"])
    elif circuit_key == "grover_2q":
        cells.extend(
            [
                f"{noisy_payload['target_shot_fraction']:.3f}",
                f"`{noisy_payload['modal_bitstring']}`",
                "—",
            ],
        )
    else:
        cells.extend(
            [
                f"{noisy_payload['ground_shot_fraction']:.3f}",
                f"`{noisy_payload['modal_bitstring']}`",
                f"{noisy_payload['modal_hp_energy']:.0f}",
            ],
        )
    return "| " + " | ".join(cells) + " |"


def build_transpile_konspekt(summary_payload: dict) -> str:
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    lines: list[str] = []
    lines.append("# Transpile levels 0–3: учебный конспект (локально)")
    lines.append("")
    lines.append(f"*Обновлено: {generated_at}*")
    lines.append("")
    lines.append(
        "Следует за [`grover-ibm-konspekt.md`](grover-ibm-konspekt.md). "
        "Скрипт: `transpile_levels_compare.py`. На IBM warm sweep уже видели opt=1 vs opt=2 — "
        "см. [`hp-hpphh-konspekt.md`](hp-hpphh-konspekt.md).",
    )
    lines.append("")
    lines.append("## 1. Зачем transpile")
    lines.append("")
    lines.append("- Логическая схема (Ry, CZ, …) **не равна** нативным вентилям чипа (ECR, CZ на конкретных qubit lines).")
    lines.append("- **`optimization_level`** (0–3) задаёт агрессивность оптимизации pass manager.")
    lines.append("- Trade-off: **меньше depth** ↔ **другая декомposition** ↔ **другой шумовой исход** при тех же θ.")
    lines.append("")
    lines.append("## 2. Настройка прогона")
    lines.append("")
    lines.append(f"- **Уровни:** {summary_payload['transpile_levels']}")
    lines.append(f"- **Модель backend:** {summary_payload['backend_model']}")
    lines.append(f"- **Noisy shots:** {summary_payload['shots_noisy_aer']} (фикс. θ, seed)")
    lines.append("")
    lines.append("## 3. Метрики по схемам")
    lines.append("")

    for circuit_entry in summary_payload["circuits"]:
        lines.append(f"### {circuit_entry['label']}")
        lines.append("")
        if circuit_entry["sampler_success_label"]:
            lines.append(
                "| opt | depth | 2Q | gates | noisy success | modal | modal HP E |",
            )
            lines.append("|----:|------:|---:|------:|--------------:|-------|----------:|")
        else:
            lines.append("| opt | depth | 2Q | gates |")
            lines.append("|----:|------:|---:|------:|")
        for level in circuit_entry["levels"]:
            if circuit_entry["sampler_success_label"]:
                lines.append(format_level_metrics_row(circuit_entry["key"], level))
            else:
                lines.append(
                    f"| {level['optimization_level']} | {level['transpiled_depth']} | "
                    f"{level['transpiled_two_qubit_gates']} | {level['transpiled_total_gates']} |",
                )
        lines.append("")

    lines.append("## 4. Сверка с IBM (HP warm, hardware)")
    lines.append("")
    ibm_rows = summary_payload.get("ibm_hardware_warm_reference", [])
    if ibm_rows:
        lines.append("| backend | opt | P(ground) | modal HP E | modal bitstring | job_id |")
        lines.append("|---------|----:|----------:|-----------:|-----------------|--------|")
        for row in sorted(
            ibm_rows,
            key=lambda item: (item.get("backend_name", ""), item.get("ibm_optimization_level", 0)),
        ):
            lines.append(
                f"| {row.get('backend_name')} | {row.get('ibm_optimization_level')} | "
                f"{row.get('ground_shot_fraction', 0):.3f} | {row.get('modal_hp_energy', 0):.0f} | "
                f"`{row.get('modal_bitstring')}` | {row.get('job_id', '—')} |",
            )
        lines.append("")
        lines.append(
            "**Ключевой hardware-факт:** `ibm_fez opt=2` дал modal E=0 при тех же θ, "
            "тогда как opt=1 → modal `010100`, E=−1. Локальный noisy Aer **не обязан** повторить знак, "
            "но показывает чувствительность sampling success к opt level.",
        )
    else:
        lines.append("*Нет `hp_hpphh_pipeline_summary.json` — hardware-таблица пропущена.*")
    lines.append("")
    lines.append("## 5. Выводы")
    lines.append("")
    lines.append("1. **opt=3** обычно минимизирует depth, но не всегда лучший для **sampling fidelity**.")
    lines.append("2. Для **Estimator/VQE** (H₂) важны depth и 2Q-count; для **Sampler** — ещё и readout/modal.")
    lines.append("3. Выбор opt level — **гиперparameter deployment**, не часть VQA-оптимизации θ.")
    lines.append("4. Перед IBM sweep имеет смысл прогнать этот скрипт и выбрать 1–2 уровня.")
    lines.append("")
    lines.append("## 6. Команды")
    lines.append("")
    lines.append("```text")
    lines.append("python transpile_levels_compare.py")
    lines.append("python transpile_write_konspekt.py")
    lines.append("python hp_qaoa_pipeline.py --stages ibm --load-ansatz-catalog --ibm-warm-sweep --ibm-optimization-levels 0 3")
    lines.append("```")
    lines.append("")
    lines.append("## 7. Артеfactы")
    lines.append("")
    lines.append("- `output/transpile_levels_summary.json`")
    lines.append("- `output/transpile_levels_depth.png`")
    lines.append("- `output/transpile_levels_noisy_success.png`")
    lines.append("")
    return "\n".join(lines)


def write_transpile_konspekt(project_root: Path) -> Path:
    summary_path = project_root / "output" / "transpile_levels_summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Сначала: python transpile_levels_compare.py  (нет {summary_path})")
    summary_payload = json.loads(summary_path.read_text(encoding="utf-8"))
    konspekt_path = project_root / "transpile-levels-konspekt.md"
    konspekt_path.write_text(build_transpile_konspekt(summary_payload), encoding="utf-8")
    return konspekt_path


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent
    print(f"Конспект: {write_transpile_konspekt(project_root)}")
