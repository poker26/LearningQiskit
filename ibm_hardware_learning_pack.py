"""
Учебный пакет для IBM Quantum (trial): кейсы, где важно реальное железо.

Кейсы (экономия квоты — batch SamplerV2):
  transpile_ab  — Grover 2q: optimization_level 0 vs 3 на одном чипе
  readout       — подготовка |0⟩ и |1⟩ на 1 кубите (ошибки измерения)
  chsh          — неравенство CHSH на синглете (4 базиса, 1 job)

Сначала Aer sanity-check, затем IBM (если не --aer-only).

Примеры:
  python ibm_hardware_learning_pack.py
  python ibm_hardware_learning_pack.py --cases transpile_ab readout
  python ibm_hardware_learning_pack.py --aer-only
  python ibm_hardware_learning_pack.py --ibm-backend ibm_fez --shots 2048
"""

from __future__ import annotations

import argparse
import json
import math
import os
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator

from grover_two_qubits import build_grover_circuit
from ibmq_experiment import (
    configure_utf8_stdout,
    ensure_output_directory,
    load_dotenv_from_project,
    run_shot_statistics_on_aer,
    run_transpiled_circuits_on_ibm_quantum_hardware,
    select_ibm_quantum_backend,
    transpile_circuit_for_backend,
)

IBM_BACKENDS = ("ibm_fez", "ibm_kingston", "ibm_marrakesh")


ALL_CASE_KEYS = ("transpile_ab", "readout", "chsh")
CLASSICAL_CHSH_BOUND = 2.0
QUANTUM_CHSH_MAX = 2.0 * math.sqrt(2.0)


@dataclass(frozen=True)
class ChshSetting:
    label: str
    alice_angle: float
    bob_angle: float


CHSH_SETTINGS = (
    ChshSetting("A0B0", 0.0, math.pi / 8.0),
    ChshSetting("A0B1", 0.0, 3.0 * math.pi / 8.0),
    ChshSetting("A1B0", math.pi / 4.0, math.pi / 8.0),
    ChshSetting("A1B1", math.pi / 4.0, 3.0 * math.pi / 8.0),
)


def configure_matplotlib_cyrillic() -> None:
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False


def count_two_qubit_gates(circuit: QuantumCircuit) -> int:
    two_qubit_gate_names = {"cx", "cz", "ecr", "rxx", "ryy", "rzz", "swap"}
    return sum(
        1 for instruction in circuit.data if instruction.operation.name in two_qubit_gate_names
    )


def evaluate_grover_success(counts: dict[str, int], shot_count: int) -> dict:
    target_shots = int(counts.get("11", 0))
    return {
        "target_bitstring": "11",
        "target_shot_fraction": target_shots / shot_count,
        "wrong_shot_fraction": 1.0 - target_shots / shot_count,
        "counts": counts,
    }


def build_readout_probe_circuit(prepared_bit: str) -> QuantumCircuit:
    if prepared_bit not in {"0", "1"}:
        raise ValueError("prepared_bit должен быть '0' или '1'.")
    circuit = QuantumCircuit(1, 1, name=f"readout_prep_{prepared_bit}")
    if prepared_bit == "1":
        circuit.x(0)
    circuit.measure(0, 0)
    return circuit


def evaluate_readout_probe(counts: dict[str, int], prepared_bit: str, shot_count: int) -> dict:
    correct_shots = int(counts.get(prepared_bit, 0))
    wrong_bit = "1" if prepared_bit == "0" else "0"
    wrong_shots = int(counts.get(wrong_bit, 0))
    return {
        "prepared_bit": prepared_bit,
        "correct_shot_fraction": correct_shots / shot_count,
        "wrong_shot_fraction": wrong_shots / shot_count,
        "counts": counts,
    }


def build_bell_chsh_circuit(setting: ChshSetting) -> QuantumCircuit:
    """
    |Φ+⟩ = (|00⟩+|11⟩)/√2, измерения в базисах под углами Alice/Bob.
    Ry(-2θ) перед measure Z — стандартная конвенция Qiskit для CHSH.
    """
    circuit = QuantumCircuit(2, 2, name=f"chsh_{setting.label}")
    circuit.h(0)
    circuit.cx(0, 1)
    if setting.alice_angle != 0.0:
        circuit.ry(-2.0 * setting.alice_angle, 0)
    if setting.bob_angle != 0.0:
        circuit.ry(-2.0 * setting.bob_angle, 1)
    circuit.measure([0, 1], [0, 1])
    return circuit


def compute_chsh_correlation(counts: dict[str, int], shot_count: int) -> float:
    same_parity_shots = int(counts.get("00", 0)) + int(counts.get("11", 0))
    opposite_parity_shots = int(counts.get("01", 0)) + int(counts.get("10", 0))
    return (same_parity_shots - opposite_parity_shots) / shot_count


def compute_chsh_parameter(correlations: dict[str, float]) -> float:
    return (
        correlations["A0B0"]
        - correlations["A0B1"]
        + correlations["A1B0"]
        + correlations["A1B1"]
    )


def run_aer_case_transpile_ab(shot_count: int) -> dict:
    grover_circuit = build_grover_circuit()
    aer_backend = AerSimulator()
    aer_results: list[dict] = []
    for optimization_level in (0, 3):
        aer_counts = run_shot_statistics_on_aer(grover_circuit, aer_backend, shot_count)
        aer_results.append(
            {
                "optimization_level": optimization_level,
                "source": "aer_ideal",
                **evaluate_grover_success(aer_counts, shot_count),
            },
        )
    return {"levels": aer_results}


def run_aer_case_readout(shot_count: int) -> dict:
    aer_backend = AerSimulator()
    probes: list[dict] = []
    for prepared_bit in ("0", "1"):
        circuit = build_readout_probe_circuit(prepared_bit)
        counts = run_shot_statistics_on_aer(circuit, aer_backend, shot_count)
        probes.append(
            {
                "source": "aer_ideal",
                **evaluate_readout_probe(counts, prepared_bit, shot_count),
            },
        )
    return {"probes": probes}


def run_aer_case_chsh(shot_count: int) -> dict:
    aer_backend = AerSimulator()
    setting_rows: list[dict] = []
    correlations: dict[str, float] = {}
    for setting in CHSH_SETTINGS:
        circuit = build_bell_chsh_circuit(setting)
        counts = run_shot_statistics_on_aer(circuit, aer_backend, shot_count)
        correlation = compute_chsh_correlation(counts, shot_count)
        correlations[setting.label] = correlation
        setting_rows.append(
            {
                "label": setting.label,
                "source": "aer_ideal",
                "correlation": correlation,
                "counts": counts,
            },
        )
    chsh_value = compute_chsh_parameter(correlations)
    return {
        "settings": setting_rows,
        "chsh_value": chsh_value,
        "violates_classical_bound": abs(chsh_value) > CLASSICAL_CHSH_BOUND,
    }


def run_ibm_case_transpile_ab(
    selected_backend,
    shot_count: int,
    *,
    optimization_levels: tuple[int, ...] = (0, 3),
) -> dict:
    grover_circuit = build_grover_circuit()
    transpiled_circuits: list[QuantumCircuit] = []
    level_rows: list[dict] = []
    for optimization_level in optimization_levels:
        transpiled_circuit = transpile_circuit_for_backend(
            grover_circuit,
            selected_backend,
            optimization_level=optimization_level,
        )
        transpiled_circuits.append(transpiled_circuit)
        level_rows.append(
            {
                "optimization_level": optimization_level,
                "transpiled_depth": transpiled_circuit.depth(),
                "transpiled_two_qubit_gates": count_two_qubit_gates(transpiled_circuit),
                "transpiled_total_gates": len(transpiled_circuit.data),
            },
        )

    counts_list, backend_name, job_id = run_transpiled_circuits_on_ibm_quantum_hardware(
        transpiled_circuits,
        shot_count,
        selected_backend,
        return_job_metadata=True,
    )
    for index, level_row in enumerate(level_rows):
        level_row.update(
            {
                "source": "ibm_hardware",
                **evaluate_grover_success(counts_list[index], shot_count),
            },
        )
    return {
        "backend_name": backend_name,
        "job_id": job_id,
        "levels": level_rows,
    }


def run_ibm_case_readout(selected_backend, shot_count: int) -> dict:
    probe_circuits = [
        build_readout_probe_circuit("0"),
        build_readout_probe_circuit("1"),
    ]
    transpiled_circuits = [
        transpile_circuit_for_backend(circuit, selected_backend, optimization_level=1)
        for circuit in probe_circuits
    ]
    counts_list, backend_name, job_id = run_transpiled_circuits_on_ibm_quantum_hardware(
        transpiled_circuits,
        shot_count,
        selected_backend,
        return_job_metadata=True,
    )
    probes: list[dict] = []
    for prepared_bit, counts in zip(("0", "1"), counts_list, strict=True):
        probes.append(
            {
                "source": "ibm_hardware",
                **evaluate_readout_probe(counts, prepared_bit, shot_count),
            },
        )
    return {
        "backend_name": backend_name,
        "job_id": job_id,
        "probes": probes,
    }


def run_ibm_case_chsh(selected_backend, shot_count: int) -> dict:
    chsh_circuits = [build_bell_chsh_circuit(setting) for setting in CHSH_SETTINGS]
    transpiled_circuits = [
        transpile_circuit_for_backend(circuit, selected_backend, optimization_level=1)
        for circuit in chsh_circuits
    ]
    counts_list, backend_name, job_id = run_transpiled_circuits_on_ibm_quantum_hardware(
        transpiled_circuits,
        shot_count,
        selected_backend,
        return_job_metadata=True,
    )
    setting_rows: list[dict] = []
    correlations: dict[str, float] = {}
    for setting, counts in zip(CHSH_SETTINGS, counts_list, strict=True):
        correlation = compute_chsh_correlation(counts, shot_count)
        correlations[setting.label] = correlation
        setting_rows.append(
            {
                "label": setting.label,
                "source": "ibm_hardware",
                "correlation": correlation,
                "counts": counts,
            },
        )
    chsh_value = compute_chsh_parameter(correlations)
    return {
        "backend_name": backend_name,
        "job_id": job_id,
        "settings": setting_rows,
        "chsh_value": chsh_value,
        "violates_classical_bound": abs(chsh_value) > CLASSICAL_CHSH_BOUND,
    }


def save_transpile_ab_chart(aer_payload: dict, ibm_payload: dict | None, output_path: Path) -> None:
    configure_matplotlib_cyrillic()
    optimization_levels = [row["optimization_level"] for row in aer_payload["levels"]]
    aer_success = [row["target_shot_fraction"] for row in aer_payload["levels"]]
    bar_x = np.arange(len(optimization_levels))
    bar_width = 0.35

    figure, axis = plt.subplots(figsize=(8.0, 4.5))
    axis.bar(bar_x - bar_width / 2, aer_success, bar_width, label="Aer (идеал)", color="#55A868")
    if ibm_payload is not None:
        ibm_success = [row["target_shot_fraction"] for row in ibm_payload["levels"]]
        axis.bar(bar_x + bar_width / 2, ibm_success, bar_width, label="IBM hardware", color="#4C72B0")
    axis.set_xticks(bar_x)
    axis.set_xticklabels([f"opt={level}" for level in optimization_levels])
    axis.set_ylabel("P(|11⟩)")
    axis.set_title("Grover 2q: transpile level 0 vs 3 (Aer vs IBM)")
    axis.set_ylim(0.0, 1.05)
    axis.legend(fontsize=8)
    axis.grid(True, axis="y", alpha=0.3)
    figure.tight_layout()
    figure.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def save_readout_chart(aer_payload: dict, ibm_payload: dict | None, output_path: Path) -> None:
    configure_matplotlib_cyrillic()
    labels = ["prep |0⟩", "prep |1⟩"]
    aer_correct = [probe["correct_shot_fraction"] for probe in aer_payload["probes"]]
    bar_x = np.arange(len(labels))
    bar_width = 0.35

    figure, axis = plt.subplots(figsize=(7.5, 4.2))
    axis.bar(bar_x - bar_width / 2, aer_correct, bar_width, label="Aer (идеал)", color="#55A868")
    if ibm_payload is not None:
        ibm_correct = [probe["correct_shot_fraction"] for probe in ibm_payload["probes"]]
        axis.bar(bar_x + bar_width / 2, ibm_correct, bar_width, label="IBM hardware", color="#4C72B0")
    axis.set_xticks(bar_x)
    axis.set_xticklabels(labels)
    axis.set_ylabel("доля правильного исхода")
    axis.set_title("Readout: P(ожидаемый бит | подготовка)")
    axis.set_ylim(0.0, 1.05)
    axis.legend(fontsize=8)
    axis.grid(True, axis="y", alpha=0.3)
    figure.tight_layout()
    figure.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def save_chsh_chart(aer_payload: dict, ibm_payload: dict | None, output_path: Path) -> None:
    configure_matplotlib_cyrillic()
    labels = [setting.label for setting in CHSH_SETTINGS]
    aer_correlations = [row["correlation"] for row in aer_payload["settings"]]
    bar_x = np.arange(len(labels))
    bar_width = 0.35

    figure, axis = plt.subplots(figsize=(8.5, 4.5))
    axis.bar(bar_x - bar_width / 2, aer_correlations, bar_width, label="Aer (идеал)", color="#55A868")
    if ibm_payload is not None:
        ibm_correlations = [row["correlation"] for row in ibm_payload["settings"]]
        axis.bar(bar_x + bar_width / 2, ibm_correlations, bar_width, label="IBM hardware", color="#4C72B0")
    axis.axhline(0.0, color="black", linewidth=0.8)
    axis.set_xticks(bar_x)
    axis.set_xticklabels(labels)
    axis.set_ylabel("корреляция E")
    axis.set_title(
        f"CHSH: S_Aer={aer_payload['chsh_value']:.3f}, "
        f"класс. bound={CLASSICAL_CHSH_BOUND:.1f}, квант. max≈{QUANTUM_CHSH_MAX:.3f}",
        fontsize=10,
    )
    if ibm_payload is not None:
        axis.text(
            0.02,
            0.02,
            f"S_IBM={ibm_payload['chsh_value']:.3f}",
            transform=axis.transAxes,
            fontsize=9,
        )
    axis.legend(fontsize=8)
    axis.grid(True, axis="y", alpha=0.3)
    figure.tight_layout()
    figure.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def parse_command_line() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="IBM trial learning pack: transpile A/B, readout, CHSH.",
    )
    parser.add_argument(
        "--cases",
        nargs="+",
        default=list(ALL_CASE_KEYS),
        choices=list(ALL_CASE_KEYS),
        help="Какие кейсы выполнить.",
    )
    parser.add_argument("--shots", type=int, default=2048, help="Shots на IBM и Aer.")
    parser.add_argument("--ibm-backend", type=str, default=None, help="Имя бэкенда IBM.")
    parser.add_argument(
        "--aer-only",
        action="store_true",
        help="Только Aer sanity-check, без отправки на железо.",
    )
    parser.add_argument(
        "--all-backends",
        action="store_true",
        help="Прогнать IBM-часть на ibm_fez, ibm_kingston, ibm_marrakesh.",
    )
    return parser.parse_args()


def run_hardware_cases_on_backend(
    selected_backend,
    selected_cases: list[str],
    shot_count: int,
) -> dict:
    ibm_results: dict = {}
    if "transpile_ab" in selected_cases:
        print("\n[transpile_ab] IBM hardware…")
        ibm_results["transpile_ab"] = run_ibm_case_transpile_ab(selected_backend, shot_count)
        for row in ibm_results["transpile_ab"]["levels"]:
            print(
                f"  IBM opt={row['optimization_level']}: "
                f"P(|11⟩)={row['target_shot_fraction']:.4f}, "
                f"depth={row['transpiled_depth']}, 2Q={row['transpiled_two_qubit_gates']}",
            )
        print(f"  job_id={ibm_results['transpile_ab']['job_id']}")

    if "readout" in selected_cases:
        print("\n[readout] IBM hardware…")
        ibm_results["readout"] = run_ibm_case_readout(selected_backend, shot_count)
        for probe in ibm_results["readout"]["probes"]:
            print(
                f"  IBM prep |{probe['prepared_bit']}⟩: "
                f"correct={probe['correct_shot_fraction']:.4f}, "
                f"wrong={probe['wrong_shot_fraction']:.4f}",
            )
        print(f"  job_id={ibm_results['readout']['job_id']}")

    if "chsh" in selected_cases:
        print("\n[chsh] IBM hardware…")
        ibm_results["chsh"] = run_ibm_case_chsh(selected_backend, shot_count)
        print(
            f"  IBM S={ibm_results['chsh']['chsh_value']:.4f}, "
            f"violates_classical={ibm_results['chsh']['violates_classical_bound']}",
        )
        print(f"  job_id={ibm_results['chsh']['job_id']}")
    return ibm_results


def save_learning_pack_summary(
    *,
    output_directory: Path,
    selected_cases: list[str],
    shot_count: int,
    aer_only: bool,
    aer_results: dict,
    ibm_results: dict,
    backend_name: str | None,
    chart_suffix: str = "",
) -> Path:
    chart_paths: dict[str, str] = {}
    if "transpile_ab" in selected_cases:
        chart_path = output_directory / f"ibm_trial_transpile_ab{chart_suffix}.png"
        save_transpile_ab_chart(
            aer_results["transpile_ab"],
            ibm_results.get("transpile_ab"),
            chart_path,
        )
        chart_paths["transpile_ab"] = str(chart_path)

    if "readout" in selected_cases:
        chart_path = output_directory / f"ibm_trial_readout{chart_suffix}.png"
        save_readout_chart(
            aer_results["readout"],
            ibm_results.get("readout"),
            chart_path,
        )
        chart_paths["readout"] = str(chart_path)

    if "chsh" in selected_cases:
        chart_path = output_directory / f"ibm_trial_chsh{chart_suffix}.png"
        save_chsh_chart(
            aer_results["chsh"],
            ibm_results.get("chsh"),
            chart_path,
        )
        chart_paths["chsh"] = str(chart_path)

    summary_payload = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "cases": selected_cases,
        "shots": shot_count,
        "aer_only": aer_only,
        "backend_name": backend_name,
        "classical_chsh_bound": CLASSICAL_CHSH_BOUND,
        "quantum_chsh_max": QUANTUM_CHSH_MAX,
        "aer": aer_results,
        "ibm": ibm_results,
        "charts": chart_paths,
    }
    summary_name = (
        "ibm_trial_learning_pack.json"
        if not chart_suffix
        else f"ibm_trial_learning_pack{chart_suffix}.json"
    )
    summary_path = output_directory / summary_name
    summary_path.write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return summary_path


def main() -> None:
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    configure_utf8_stdout()
    command_line_arguments = parse_command_line()
    project_root = Path(__file__).resolve().parent
    output_directory = ensure_output_directory(project_root)
    load_dotenv_from_project(project_root)

    selected_cases = list(dict.fromkeys(command_line_arguments.cases))
    shot_count = command_line_arguments.shots

    print("=" * 72)
    print("IBM hardware learning pack")
    print(f"Кейсы: {', '.join(selected_cases)}  shots={shot_count}")
    print("=" * 72)

    aer_results: dict = {}

    if "transpile_ab" in selected_cases:
        print("\n[transpile_ab] Aer sanity-check…")
        aer_results["transpile_ab"] = run_aer_case_transpile_ab(shot_count)
        for row in aer_results["transpile_ab"]["levels"]:
            print(
                f"  Aer opt={row['optimization_level']}: "
                f"P(|11⟩)={row['target_shot_fraction']:.4f}",
            )

    if "readout" in selected_cases:
        print("\n[readout] Aer sanity-check…")
        aer_results["readout"] = run_aer_case_readout(shot_count)
        for probe in aer_results["readout"]["probes"]:
            print(
                f"  Aer prep |{probe['prepared_bit']}⟩: "
                f"correct={probe['correct_shot_fraction']:.4f}",
            )

    if "chsh" in selected_cases:
        print("\n[chsh] Aer sanity-check…")
        aer_results["chsh"] = run_aer_case_chsh(shot_count)
        print(
            f"  Aer S={aer_results['chsh']['chsh_value']:.4f} "
            f"(класс. bound {CLASSICAL_CHSH_BOUND}, квант. max {QUANTUM_CHSH_MAX:.4f})",
        )

    run_ibm = not command_line_arguments.aer_only
    if run_ibm:
        if not os.environ.get("QISKIT_IBM_TOKEN", "").strip():
            print("\nQISKIT_IBM_TOKEN не найден — пропуск IBM, только Aer.")
            run_ibm = False

    backend_names: list[str | None]
    if command_line_arguments.all_backends:
        backend_names = list(IBM_BACKENDS)
    elif command_line_arguments.ibm_backend:
        backend_names = [command_line_arguments.ibm_backend]
    else:
        backend_names = [None]

    all_backend_payloads: dict[str, dict] = {}
    last_summary_path: Path | None = None

    if run_ibm:
        from qiskit_ibm_runtime import QiskitRuntimeService

        runtime_service = QiskitRuntimeService(channel="ibm_quantum_platform")
        for backend_name in backend_names:
            selected_backend = select_ibm_quantum_backend(
                runtime_service,
                backend_name,
                min_num_qubits=2,
            )
            print(f"\nIBM backend: {selected_backend.name}")
            ibm_results = run_hardware_cases_on_backend(
                selected_backend,
                selected_cases,
                shot_count,
            )
            chart_suffix = f"_{selected_backend.name}" if command_line_arguments.all_backends else ""
            last_summary_path = save_learning_pack_summary(
                output_directory=output_directory,
                selected_cases=selected_cases,
                shot_count=shot_count,
                aer_only=False,
                aer_results=aer_results,
                ibm_results=ibm_results,
                backend_name=selected_backend.name,
                chart_suffix=chart_suffix,
            )
            all_backend_payloads[selected_backend.name] = ibm_results
            print(f"JSON [{selected_backend.name}]: {last_summary_path}")
    else:
        last_summary_path = save_learning_pack_summary(
            output_directory=output_directory,
            selected_cases=selected_cases,
            shot_count=shot_count,
            aer_only=True,
            aer_results=aer_results,
            ibm_results={},
            backend_name=None,
        )

    if command_line_arguments.all_backends and all_backend_payloads:
        aggregate_path = output_directory / "ibm_trial_learning_pack_all_backends.json"
        aggregate_payload = {
            "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "cases": selected_cases,
            "shots": shot_count,
            "backends": list(all_backend_payloads.keys()),
            "aer": aer_results,
            "ibm_by_backend": all_backend_payloads,
        }
        aggregate_path.write_text(
            json.dumps(aggregate_payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"\nAggregate JSON: {aggregate_path}")

    print("\n" + "=" * 72)
    if last_summary_path is not None:
        print(f"Последний JSON: {last_summary_path}")
    print("=" * 72)


if __name__ == "__main__":
    main()
