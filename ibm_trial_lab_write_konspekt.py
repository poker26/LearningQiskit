"""
Генерация ibm-trial-lab-konspekt.md из output/ibm_trial_learning_pack*.json.
"""

from __future__ import annotations

import json
from pathlib import Path


IBM_BACKENDS = ("ibm_fez", "ibm_kingston", "ibm_marrakesh")


def load_per_backend_summaries(project_root: Path) -> dict[str, dict]:
    summaries: dict[str, dict] = {}
    for backend_name in IBM_BACKENDS:
        summary_path = project_root / "output" / f"ibm_trial_learning_pack_{backend_name}.json"
        if summary_path.is_file():
            summaries[backend_name] = json.loads(summary_path.read_text(encoding="utf-8"))
    return summaries


def load_primary_summary(project_root: Path) -> dict:
    aggregate_path = project_root / "output" / "ibm_trial_learning_pack_all_backends.json"
    if aggregate_path.is_file():
        return json.loads(aggregate_path.read_text(encoding="utf-8"))
    per_backend = load_per_backend_summaries(project_root)
    if per_backend:
        latest_backend = list(per_backend.keys())[-1]
        return per_backend[latest_backend]
    summary_path = project_root / "output" / "ibm_trial_learning_pack.json"
    if not summary_path.is_file():
        raise FileNotFoundError(
            f"Сначала: python ibm_hardware_learning_pack.py --all-backends\n"
            f"Не найден: {summary_path}",
        )
    return json.loads(summary_path.read_text(encoding="utf-8"))


def build_multi_backend_table(per_backend: dict[str, dict]) -> list[str]:
    lines: list[str] = []
    lines.append("| backend | Grover opt3 P(|11⟩) | CHSH S | readout |0⟩ | readout |1⟩ |")
    lines.append("|---------|-------------------:|-------:|-------------:|-------------:|")
    for backend_name in IBM_BACKENDS:
        payload = per_backend.get(backend_name)
        if payload is None:
            lines.append(f"| {backend_name} | *в очереди* | — | — | — |")
            continue
        ibm_payload = payload.get("ibm", {})
        transpile = ibm_payload.get("transpile_ab", {})
        opt3 = next(
            (row for row in transpile.get("levels", []) if row.get("optimization_level") == 3),
            {},
        )
        chsh_payload = ibm_payload.get("chsh", {})
        chsh_value = chsh_payload.get("chsh_value")
        readout_rows = {
            row["prepared_bit"]: row["correct_shot_fraction"]
            for row in ibm_payload.get("readout", {}).get("probes", [])
        }
        chsh_text = f"{chsh_value:.3f}" if chsh_value is not None else "—"
        lines.append(
            f"| **{backend_name}** | {opt3.get('target_shot_fraction', 0):.3f} | "
            f"{chsh_text} | {readout_rows.get('0', 0):.3f} | {readout_rows.get('1', 0):.3f} |",
        )
    return lines


def build_ibm_trial_konspekt(summary_payload: dict, project_root: Path) -> str:
    generated_at = summary_payload.get("generated_at_utc", "—")
    shots = summary_payload.get("shots", 2048)
    classical_bound = summary_payload.get("classical_chsh_bound", 2.0)
    quantum_max = summary_payload.get("quantum_chsh_max", 2.0 * (2**0.5))

    lines: list[str] = []
    lines.append("# IBM trial lab: конспект — три кейса на реальном железе")
    lines.append("")
    lines.append(f"*Обновлено: {generated_at}*")
    lines.append("")
    lines.append(
        "Единая точка входа: `ibm_hardware_learning_pack.py` (`--all-backends` для 3 чипов).",
    )
    lines.append("")
    lines.append("## 1. Зачем этот пакет")
    lines.append("")
    lines.append("1. **transpile A/B** — Grover, `optimization_level=0` vs `3` на чипе.")
    lines.append("2. **readout** — |0⟩ и |1⟩ на 1 кубите.")
    lines.append("3. **CHSH** — неравенство Белла (класс. bound 2, квант. max 2√2).")
    lines.append("")
    lines.append(f"Batch Sampler: **3 job'а на backend**, shots={shots}.")
    lines.append("")

    per_backend = load_per_backend_summaries(project_root)
    if per_backend:
        lines.append("## 2. Сравнение бэкендов")
        lines.append("")
        lines.extend(build_multi_backend_table(per_backend))
        lines.append("")

    ibm_payload = summary_payload.get("ibm") or {}
    if ibm_payload:
        backend_name = ibm_payload.get("transpile_ab", {}).get("backend_name", "—")
        lines.append(f"## 3. Детали последнего backend: **{backend_name}**")
        lines.append("")

        transpile_payload = ibm_payload["transpile_ab"]
        lines.append("| opt | depth | P(|11⟩) |")
        lines.append("|----:|------:|--------:|")
        for row in transpile_payload["levels"]:
            lines.append(
                f"| {row['optimization_level']} | {row['transpiled_depth']} | "
                f"{row['target_shot_fraction']:.3f} |",
            )
        lines.append("")

        chsh_payload = ibm_payload.get("chsh", {})
        if chsh_payload:
            aer_chsh = summary_payload.get("aer", {}).get("chsh", {}).get("chsh_value", 0)
            ibm_chsh = chsh_payload["chsh_value"]
            lines.append(
                f"**CHSH:** S_IBM={ibm_chsh:.3f}, Aer≈{aer_chsh:.3f}, "
                f"bound {classical_bound} / max {quantum_max:.3f}.",
            )
            lines.append("")

    lines.append("## 4. Команды")
    lines.append("")
    lines.append("```text")
    lines.append("python ibm_hardware_learning_pack.py --all-backends")
    lines.append("python ibm_trial_lab_write_konspekt.py")
    lines.append("```")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    project_root = Path(__file__).resolve().parent
    summary_payload = load_primary_summary(project_root)
    konspekt_text = build_ibm_trial_konspekt(summary_payload, project_root)
    konspekt_path = project_root / "ibm-trial-lab-konspekt.md"
    konspekt_path.write_text(konspekt_text, encoding="utf-8")
    print(f"Конспект: {konspekt_path}")


if __name__ == "__main__":
    main()
