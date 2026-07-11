"""
Максимальный прогон IBM Quantum (trial): все учебные кейсы, где важно железо.

Запускает существующие скрипты + multi-backend sweep. Результаты — в
output/ibm_trial_max_run.json (не перезаписывает одиночные summary там, где
скрипт пишет только последний backend).

Примеры:
  python ibm_trial_max_run.py
  python ibm_trial_max_run.py --resume
  python ibm_trial_max_run.py --skip hp_ibm_all hp_warm_sweep
  python ibm_trial_max_run.py --dry-run
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

from qiskit_aer import AerSimulator

from grover_two_qubits import build_grover_circuit
from ibmq_experiment import (
    configure_utf8_stdout,
    ensure_output_directory,
    load_dotenv_from_project,
    run_on_ibm_quantum_hardware,
    run_shot_statistics_on_aer,
    select_ibm_quantum_backend,
)
from week01_bell_state import build_bell_state_circuit


IBM_BACKENDS = ("ibm_fez", "ibm_kingston", "ibm_marrakesh")
DEFAULT_SHOTS_SAMPLER = 2048


def utc_now_label() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def manifest_path_for(project_root: Path) -> Path:
    return project_root / "output" / "ibm_trial_max_run.json"


def load_manifest_if_exists(manifest_path: Path) -> dict | None:
    if not manifest_path.is_file():
        return None
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def save_manifest(manifest_path: Path, manifest_payload: dict) -> None:
    manifest_payload["updated_at_utc"] = utc_now_label()
    manifest_path.write_text(
        json.dumps(manifest_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def completed_backend_names(manifest_payload: dict) -> set[str]:
    return {
        entry["backend_name"]
        for entry in manifest_payload.get("inline_backend_sweep", [])
        if entry.get("grover") and entry.get("bell")
    }


def completed_subprocess_steps(manifest_payload: dict) -> set[str]:
    return {
        row["step"]
        for row in manifest_payload.get("subprocess_steps", [])
        if row.get("status") == "ok"
    }


def find_backend_sweep_entry(manifest_payload: dict, backend_name: str) -> dict | None:
    for entry in manifest_payload.get("inline_backend_sweep", []):
        if entry.get("backend_name") == backend_name:
            return entry
    return None


def upsert_backend_sweep_entry(manifest_payload: dict, backend_entry: dict) -> None:
    inline_rows = manifest_payload.setdefault("inline_backend_sweep", [])
    for index, entry in enumerate(inline_rows):
        if entry.get("backend_name") == backend_entry.get("backend_name"):
            inline_rows[index] = backend_entry
            return
    inline_rows.append(backend_entry)


def append_subprocess_result(manifest_payload: dict, step_result: dict) -> None:
    subprocess_rows = manifest_payload.setdefault("subprocess_steps", [])
    for index, row in enumerate(subprocess_rows):
        if row.get("step") == step_result.get("step"):
            subprocess_rows[index] = step_result
            return
    subprocess_rows.append(step_result)


def evaluate_bell_entangled_fraction(counts: dict[str, int], shot_count: int) -> dict:
    entangled_shots = int(counts.get("00", 0)) + int(counts.get("11", 0))
    wrong_shots = int(counts.get("01", 0)) + int(counts.get("10", 0))
    return {
        "entangled_shot_fraction": entangled_shots / shot_count,
        "wrong_shot_fraction": wrong_shots / shot_count,
        "counts": counts,
    }


def run_grover_on_backend(
    backend_name: str,
    shot_count: int,
    optimization_level: int = 1,
) -> dict:
    grover_circuit = build_grover_circuit()
    aer_backend = AerSimulator()
    aer_counts = run_shot_statistics_on_aer(grover_circuit, aer_backend, shot_count)
    hardware_counts, _, job_id = run_on_ibm_quantum_hardware(
        grover_circuit,
        shot_count,
        backend_name,
        min_num_qubits=2,
        optimization_level=optimization_level,
        return_job_metadata=True,
    )
    target_shots = int(hardware_counts.get("11", 0))
    return {
        "case": "grover_2q",
        "backend_name": backend_name,
        "job_id": job_id,
        "shots": shot_count,
        "optimization_level": optimization_level,
        "aer_counts": aer_counts,
        "ibm_counts": hardware_counts,
        "ibm_target_fraction": target_shots / shot_count,
        "ibm_wrong_fraction": 1.0 - target_shots / shot_count,
    }


def run_bell_on_backend(
    backend_name: str,
    shot_count: int,
    optimization_level: int = 1,
) -> dict:
    bell_circuit = build_bell_state_circuit()
    aer_backend = AerSimulator()
    aer_counts = run_shot_statistics_on_aer(bell_circuit, aer_backend, shot_count)
    hardware_counts, _, job_id = run_on_ibm_quantum_hardware(
        bell_circuit,
        shot_count,
        backend_name,
        min_num_qubits=2,
        optimization_level=optimization_level,
        return_job_metadata=True,
    )
    metrics = evaluate_bell_entangled_fraction(hardware_counts, shot_count)
    return {
        "case": "bell_2q",
        "backend_name": backend_name,
        "job_id": job_id,
        "shots": shot_count,
        "optimization_level": optimization_level,
        "aer_counts": aer_counts,
        "ibm_counts": hardware_counts,
        **metrics,
    }


def save_grover_backend_comparison_chart(rows: list[dict], output_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = "DejaVu Sans"
    backend_labels = [row["backend_name"] for row in rows]
    target_fractions = [row["ibm_target_fraction"] for row in rows]
    figure, axis = plt.subplots(figsize=(8.0, 4.2))
    bar_x = range(len(backend_labels))
    axis.bar(bar_x, target_fractions, color="#4C72B0", alpha=0.85)
    axis.set_xticks(list(bar_x))
    axis.set_xticklabels(backend_labels, rotation=15, ha="right")
    axis.set_ylabel("P(|11⟩)")
    axis.set_title("Grover 2q: сравнение бэкендов IBM")
    axis.set_ylim(0.0, 1.05)
    axis.grid(True, axis="y", alpha=0.3)
    figure.tight_layout()
    figure.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def run_subprocess_step(
    step_key: str,
    command: list[str],
    *,
    project_root: Path,
    dry_run: bool,
) -> dict:
    print("\n" + "=" * 72)
    print(f"[{step_key}] {' '.join(command)}")
    print("=" * 72)
    if dry_run:
        return {"step": step_key, "status": "dry_run", "command": command}

    started_at = utc_now_label()
    completed = subprocess.run(
        command,
        cwd=str(project_root),
        check=False,
    )
    return {
        "step": step_key,
        "status": "ok" if completed.returncode == 0 else "failed",
        "returncode": completed.returncode,
        "command": command,
        "started_at_utc": started_at,
        "finished_at_utc": utc_now_label(),
    }


def build_default_steps(project_root: Path, shot_count: int) -> list[tuple[str, list[str]]]:
    python_executable = sys.executable
    return [
        (
            "teleport_ibm_fez",
            [
                python_executable,
                "-u",
                str(project_root / "teleportation_three_qubits.py"),
                "--ibm",
                "--backend",
                "ibm_fez",
                "--shots-ibm",
                str(shot_count),
            ],
        ),
        (
            "ghz_ibm_fez",
            [
                python_executable,
                "-u",
                str(project_root / "ghz_three_qubits.py"),
                "--ibm",
                "--backend",
                "ibm_fez",
                "--shots-ibm",
                str(shot_count),
            ],
        ),
        (
            "hp_ibm_all_ansatze",
            [
                python_executable,
                "-u",
                str(project_root / "hp_qaoa_pipeline.py"),
                "--stages",
                "ibm",
                "--load-ansatz-catalog",
                "--ibm-all-ansatze",
                "--ibm-backend",
                "ibm_fez",
                "--ibm-shots",
                "4096",
                "--merge-ibm-results",
            ],
        ),
        (
            "hp_warm_sweep_3backends",
            [
                python_executable,
                "-u",
                str(project_root / "hp_qaoa_pipeline.py"),
                "--stages",
                "ibm",
                "--load-ansatz-catalog",
                "--ibm-warm-sweep",
                "--ibm-backends",
                *IBM_BACKENDS,
                "--ibm-optimization-levels",
                "2",
                "--ibm-shots",
                "4096",
                "--merge-ibm-results",
            ],
        ),
        (
            "vqe_h2_ibm_single_marrakesh",
            [
                python_executable,
                "-u",
                str(project_root / "vqe_h2_pipeline.py"),
                "--stages",
                "ibm",
                "--ibm-backend",
                "ibm_marrakesh",
                "--ibm-maxiter",
                "0",
                "--params-json",
                str(project_root / "output" / "vqe_h2_pipeline_best_params.json"),
            ],
        ),
        (
            "vqe_h2_mitigation_dd",
            [
                python_executable,
                "-u",
                str(project_root / "vqe_h2_ibm_mitigation_compare.py"),
                "--resilience-levels",
                "2",
                "--enable-dynamical-decoupling",
                "--ibm-backend",
                "ibm_fez",
            ],
        ),
        (
            "learning_pack_kingston",
            [
                python_executable,
                "-u",
                str(project_root / "ibm_hardware_learning_pack.py"),
                "--ibm-backend",
                "ibm_kingston",
                "--shots",
                str(shot_count),
            ],
        ),
        (
            "learning_pack_marrakesh",
            [
                python_executable,
                "-u",
                str(project_root / "ibm_hardware_learning_pack.py"),
                "--ibm-backend",
                "ibm_marrakesh",
                "--shots",
                str(shot_count),
            ],
        ),
        (
            "write_konspekts",
            [
                python_executable,
                "-u",
                str(project_root / "ibm_trial_lab_write_konspekt.py"),
            ],
        ),
        (
            "write_hp_konspekt",
            [
                python_executable,
                "-u",
                str(project_root / "hp_write_konspekt.py"),
            ],
        ),
    ]


def parse_command_line() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Максимальный IBM trial прогон.")
    parser.add_argument(
        "--skip",
        nargs="+",
        default=[],
        help="Пропустить шаги (ключи из ibm_trial_max_run.py).",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        default=None,
        help="Выполнить только указанные шаги (+ inline backend_sweep всегда, если не skip).",
    )
    parser.add_argument("--shots", type=int, default=DEFAULT_SHOTS_SAMPLER)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--skip-backend-sweep",
        action="store_true",
        help="Не гонять Grover/Bell на всех 3 backend'ах inline.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Продолжить из output/ibm_trial_max_run.json (пропуск ok-шагов).",
    )
    parser.add_argument(
        "--force-rerun",
        action="store_true",
        help="Перезапустить шаги даже если в manifest status=ok.",
    )
    return parser.parse_args()


def main() -> None:
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    configure_utf8_stdout()
    command_line_arguments = parse_command_line()
    project_root = Path(__file__).resolve().parent
    output_directory = ensure_output_directory(project_root)
    load_dotenv_from_project(project_root)

    if not command_line_arguments.dry_run:
        if not os.environ.get("QISKIT_IBM_TOKEN", "").strip():
            print("Нужен QISKIT_IBM_TOKEN в .env")
            raise SystemExit(1)

    skip_steps = set(command_line_arguments.skip)
    manifest_file = manifest_path_for(project_root)

    if command_line_arguments.resume and manifest_file.is_file():
        manifest_payload = load_manifest_if_exists(manifest_file) or {}
        print(f"Resume: загружен {manifest_file}")
    else:
        manifest_payload = {
            "generated_at_utc": utc_now_label(),
            "shots_sampler_default": command_line_arguments.shots,
            "backends_targeted": list(IBM_BACKENDS),
            "subprocess_steps": [],
            "inline_backend_sweep": [],
        }

    manifest_payload["shots_sampler_default"] = command_line_arguments.shots
    manifest_payload.setdefault("subprocess_steps", [])
    manifest_payload.setdefault("inline_backend_sweep", [])
    already_done_backends = (
        set() if command_line_arguments.force_rerun else completed_backend_names(manifest_payload)
    )
    already_done_steps = (
        set() if command_line_arguments.force_rerun else completed_subprocess_steps(manifest_payload)
    )

    if not command_line_arguments.skip_backend_sweep:
        if not command_line_arguments.dry_run:
            from qiskit_ibm_runtime import QiskitRuntimeService

            runtime_service = QiskitRuntimeService(channel="ibm_quantum_platform")
            for backend_name in IBM_BACKENDS:
                if backend_name in already_done_backends:
                    print(f"\n[resume skip] inline sweep уже есть: {backend_name}")
                    continue
                select_ibm_quantum_backend(runtime_service, backend_name, min_num_qubits=2)
                print(f"\n--- inline sweep: Grover + Bell на {backend_name} ---")
                backend_entry = find_backend_sweep_entry(manifest_payload, backend_name) or {
                    "backend_name": backend_name,
                }
                if command_line_arguments.force_rerun or not backend_entry.get("grover"):
                    grover_row = run_grover_on_backend(
                        backend_name,
                        command_line_arguments.shots,
                    )
                    print(
                        f"  Grover P(|11⟩)={grover_row['ibm_target_fraction']:.4f}, "
                        f"job_id={grover_row['job_id']}",
                    )
                    backend_entry["grover"] = grover_row
                    upsert_backend_sweep_entry(manifest_payload, backend_entry)
                    save_manifest(manifest_file, manifest_payload)

                if command_line_arguments.force_rerun or not backend_entry.get("bell"):
                    bell_row = run_bell_on_backend(
                        backend_name,
                        command_line_arguments.shots,
                    )
                    print(
                        f"  Bell entangled={bell_row['entangled_shot_fraction']:.4f}, "
                        f"job_id={bell_row['job_id']}",
                    )
                    backend_entry["bell"] = bell_row
                    upsert_backend_sweep_entry(manifest_payload, backend_entry)
                    save_manifest(manifest_file, manifest_payload)
        else:
            print("\n[dry-run] inline backend_sweep: 3×(Grover+Bell) = 6 jobs")

    if manifest_payload["inline_backend_sweep"]:
        grover_rows = [
            entry["grover"]
            for entry in manifest_payload["inline_backend_sweep"]
            if entry.get("grover")
        ]
        if grover_rows:
            chart_path = output_directory / "ibm_trial_grover_3backend.png"
            save_grover_backend_comparison_chart(grover_rows, chart_path)
            manifest_payload["grover_3backend_chart"] = str(chart_path)
            save_manifest(manifest_file, manifest_payload)

    default_steps = build_default_steps(project_root, command_line_arguments.shots)
    if command_line_arguments.only:
        only_set = set(command_line_arguments.only)
        default_steps = [step for step in default_steps if step[0] in only_set]

    for step_key, command in default_steps:
        if step_key in skip_steps:
            print(f"\n[skip] {step_key}")
            continue
        if command_line_arguments.resume and step_key in already_done_steps:
            print(f"\n[resume skip] subprocess ok: {step_key}")
            continue
        step_result = run_subprocess_step(
            step_key,
            command,
            project_root=project_root,
            dry_run=command_line_arguments.dry_run,
        )
        append_subprocess_result(manifest_payload, step_result)
        save_manifest(manifest_file, manifest_payload)
        if step_result.get("status") == "failed":
            print(f"WARNING: шаг {step_key} завершился с кодом {step_result.get('returncode')}")

    manifest_payload["finished_at_utc"] = utc_now_label()
    save_manifest(manifest_file, manifest_payload)

    ok_count = sum(
        1 for row in manifest_payload["subprocess_steps"] if row.get("status") == "ok"
    )
    fail_count = sum(
        1 for row in manifest_payload["subprocess_steps"] if row.get("status") == "failed"
    )
    print("\n" + "=" * 72)
    print(f"Manifest: {manifest_file}")
    print(
        f"Subprocess: ok={ok_count}, failed={fail_count}, "
        f"inline backends={len(manifest_payload['inline_backend_sweep'])}",
    )
    print("=" * 72)


if __name__ == "__main__":
    main()
