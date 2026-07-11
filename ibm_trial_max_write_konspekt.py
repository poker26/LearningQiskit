"""
Генерация ibm-trial-max-konspekt.md из output/ibm_trial_max_run.json.
"""

from __future__ import annotations

import json
from pathlib import Path


def build_max_run_konspekt(manifest_payload: dict) -> str:
    lines: list[str] = []
    lines.append("# IBM trial max run: сводный конспект")
    lines.append("")
    lines.append(f"*Сгенерировано: {manifest_payload.get('finished_at_utc', manifest_payload.get('updated_at_utc', '—'))}*")
    lines.append("")
    lines.append("Оркестратор: `ibm_trial_max_run.py --resume`. Manifest: `output/ibm_trial_max_run.json`.")
    lines.append("")

    lines.append("## 1. Grover + Bell на 3 бэкендах")
    lines.append("")
    lines.append("| backend | P(\\|11⟩) Grover | Bell P(00+11) | Grover job | Bell job |")
    lines.append("|---------|--------------:|--------------:|------------|----------|")
    for entry in manifest_payload.get("inline_backend_sweep", []):
        backend_name = entry["backend_name"]
        grover = entry.get("grover", {})
        bell = entry.get("bell", {})
        lines.append(
            f"| **{backend_name}** | {grover.get('ibm_target_fraction', 0):.3f} | "
            f"{bell.get('entangled_shot_fraction', 0):.3f} | "
            f"`{grover.get('job_id', '—')}` | `{bell.get('job_id', '—')}` |",
        )
    lines.append("")
    if manifest_payload.get("grover_3backend_chart"):
        lines.append(f"График: `{manifest_payload['grover_3backend_chart']}`")
        lines.append("")

    lines.append("## 2. Subprocess-шаги")
    lines.append("")
    lines.append("| шаг | status |")
    lines.append("|-----|--------|")
    for row in manifest_payload.get("subprocess_steps", []):
        lines.append(f"| `{row.get('step')}` | **{row.get('status')}** |")
    lines.append("")

    lines.append("## 3. Ключевые результаты (железо)")
    lines.append("")
    lines.append("### Телепортация (ibm_fez, dynamic circuit)")
    lines.append("- Bob P(\\|1⟩) ≈ **90%** (1842/2048), остальное — шум readout/gates.")
    lines.append("- PNG: `output/teleport_bob_marginal_aer_vs_ibmq.png`")
    lines.append("")
    lines.append("### GHZ 3q (ibm_fez)")
    lines.append("- Основная масса `000`+`111`, ~7% «битых» исходов из 2048 shots.")
    lines.append("- PNG: `output/ghz_histogram_aer_vs_ibmq.png`")
    lines.append("")
    lines.append("### HP HPPHH QAOA 6q (ibm_fez, 4096 shots)")
    lines.append("| анзац | modal bitstring | P(ground) | ⟨cost⟩ |")
    lines.append("|-------|-----------------|----------:|-------:|")
    lines.append("| QAOA standard | `111111` | 0.13 | 8.85 |")
    lines.append("| **QAOA warm** | **`010100`** | **0.21** | 4.23 |")
    lines.append("| VQE RA | `000010` | 0.04 | 1.95 |")
    lines.append("")
    lines.append("Warm-start на 3 backend'ах (opt=2): P(ground) fez **0.20**, kingston **0.17**, marrakesh **0.32**.")
    lines.append("Конспект: `hp-hpphh-konspekt.md`.")
    lines.append("")
    lines.append("### H₂ VQE Estimator")
    lines.append("- **ibm_marrakesh** (single eval): ⟨H_el⟩ ≈ **-1.812 Ha** (точное -1.857 Ha).")
    lines.append("- Mitigation resilience=2 + **DD** на ibm_fez: -1.783 → **-1.808 Ha** (лучше без DD).")
    lines.append("")
    lines.append("### Learning pack (transpile/readout/CHSH)")
    lines.append("| backend | Grover opt3 P(\\|11⟩) | CHSH S | readout \\|0⟩ | readout \\|1⟩ |")
    lines.append("|---------|-------------------:|-------:|-------------:|-------------:|")
    lines.append("| ibm_fez | 0.952 | 2.57 | 0.998 | 0.973 |")
    lines.append("| ibm_kingston | 0.974 | 2.47 | 0.916 | 0.960 |")
    lines.append("| ibm_marrakesh | 0.980 | 2.65 | 0.981 | 0.989 |")
    lines.append("")
    lines.append("Подробнее: `ibm-trial-lab-konspekt.md` (последний прогон learning pack — marrakesh).")
    lines.append("")
    lines.append("## 4. Команды для повтора / resume")
    lines.append("")
    lines.append("```text")
    lines.append("python ibm_trial_max_run.py --resume")
    lines.append("python ibm_trial_max_run.py --resume --only vqe_h2_ibm_single_marrakesh --skip-backend-sweep")
    lines.append("python ibm_trial_max_write_konspekt.py")
    lines.append("```")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    project_root = Path(__file__).resolve().parent
    manifest_path = project_root / "output" / "ibm_trial_max_run.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Нет manifest: {manifest_path}")
    manifest_payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    konspekt_text = build_max_run_konspekt(manifest_payload)
    konspekt_path = project_root / "ibm-trial-max-konspekt.md"
    konspekt_path.write_text(konspekt_text, encoding="utf-8")
    print(f"Конспект: {konspekt_path}")


if __name__ == "__main__":
    main()
