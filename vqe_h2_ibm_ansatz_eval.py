"""
Оценка ⟨H_el⟩ на IBM Quantum для анзацев из vqe_h2_ansatz_compare.json.

По умолчанию: оба анзаца (RealAmplitudes и UCCSD), resilience_level=2,
одна оценка EstimatorV2 в лучших θ после ideal VQE (без COBYLA на железе).

Пример:
  python vqe_h2_ibm_ansatz_eval.py
  python vqe_h2_ibm_ansatz_eval.py --variants uccsd --resilience-level 1
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from qiskit.circuit import QuantumCircuit
from qiskit.transpiler import generate_preset_pass_manager

from h2_sto3g_jordan_wigner_hamiltonian import build_h2_sto3g_jordan_wigner_hamiltonian_builtin
from ibmq_experiment import configure_utf8_stdout, ensure_output_directory, load_dotenv_from_project
from vqe_h2_ansatz_compare import build_ansatz_variants
from vqe_h2_pipeline import read_primitive_expectation_value, select_ibm_quantum_backend
from vqe_h2_sto3g import exact_min_electronic_energy_hartree


def read_primitive_standard_error(primitive_result, pub_index: int = 0) -> float | None:
    standard_errors = primitive_result[pub_index].data.stds
    if standard_errors is None:
        return None
    return float(np.asarray(standard_errors).reshape(-1)[0])


def load_ansatz_compare_summary(summary_path: Path) -> dict:
    if not summary_path.is_file():
        raise FileNotFoundError(
            f"Сначала запустите: python vqe_h2_ansatz_compare.py\n"
            f"Не найден файл: {summary_path}",
        )
    return json.loads(summary_path.read_text(encoding="utf-8"))


def build_circuit_for_variant_key(variant_key: str, uccsd_reps: int) -> QuantumCircuit:
    for variant in build_ansatz_variants(uccsd_reps=uccsd_reps):
        if variant.key == variant_key:
            return variant.circuit
    raise ValueError(f"Неизвестный анзац: {variant_key}")


def evaluate_ansatz_on_ibm(
    ansatz_circuit: QuantumCircuit,
    qubit_hamiltonian,
    parameter_vector: list[float],
    selected_backend,
    pass_manager,
    resilience_level: int,
) -> dict:
    from qiskit_ibm_runtime import EstimatorV2 as IbmEstimatorV2

    hardware_estimator = IbmEstimatorV2(mode=selected_backend)
    hardware_estimator.options.resilience_level = resilience_level

    bound_circuit = ansatz_circuit.assign_parameters(parameter_vector)
    transpiled_circuit = pass_manager.run(bound_circuit)
    mapped_hamiltonian = qubit_hamiltonian.apply_layout(
        transpiled_circuit.layout,
        num_qubits=transpiled_circuit.num_qubits,
    )
    runtime_job = hardware_estimator.run([(transpiled_circuit, mapped_hamiltonian)])
    print(
        f"IBM Estimator: job_id={runtime_job.job_id()}, "
        f"backend={selected_backend.name}, resilience={resilience_level}",
    )
    primitive_result = runtime_job.result()
    return {
        "job_id": runtime_job.job_id(),
        "electronic_energy_hartree": read_primitive_expectation_value(primitive_result, 0),
        "standard_error": read_primitive_standard_error(primitive_result, 0),
        "transpiled_depth": transpiled_circuit.depth(),
        "transpiled_num_qubits": transpiled_circuit.num_qubits,
    }


def save_ibm_ansatz_bar_chart(
    result_rows: list[dict],
    exact_electronic_energy: float,
    output_path: Path,
) -> None:
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False
    labels = [row["display_name_short"] for row in result_rows]
    ibm_energies = [row["ibm_electronic_energy_hartree"] for row in result_rows]
    ideal_energies = [row["ideal_electronic_energy_hartree"] for row in result_rows]

    figure, axis = plt.subplots(figsize=(8.5, 4.8))
    bar_x = np.arange(len(labels))
    bar_width = 0.35
    axis.bar(bar_x - bar_width / 2, ideal_energies, bar_width, label="ideal VQE", color="#55A868")
    axis.bar(bar_x + bar_width / 2, ibm_energies, bar_width, label="IBM (1 оценка)", color="#4C72B0")
    axis.axhline(
        exact_electronic_energy,
        color="#C44E52",
        linestyle="--",
        linewidth=1.6,
        label=rf"точн. $E_\mathrm{{el}}$: {exact_electronic_energy:.4f} Ha",
    )
    axis.set_xticks(bar_x)
    axis.set_xticklabels(labels, rotation=12, ha="right")
    axis.set_ylabel(r"$\langle H_\mathrm{el}\rangle$ (Hartree)")
    axis.set_title(
        r"H$_2$: ideal vs IBM для двух анзацев ($\mathrm{resilience}$="
        f"{result_rows[0]['resilience_level']})",
        fontsize=11,
        fontweight="bold",
    )
    axis.legend(fontsize=8)
    axis.grid(True, axis="y", alpha=0.3)
    figure.subplots_adjust(left=0.1, right=0.98, top=0.88, bottom=0.22)
    figure.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def parse_command_line() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="IBM Estimator: RealAmplitudes vs UCCSD на лучших θ.")
    parser.add_argument(
        "--ansatz-json",
        type=Path,
        default=Path("output/vqe_h2_ansatz_compare.json"),
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["real_amplitudes", "uccsd"],
        choices=["real_amplitudes", "uccsd"],
    )
    parser.add_argument("--resilience-level", type=int, default=2, choices=[0, 1, 2])
    parser.add_argument("--ibm-backend", type=str, default=None)
    parser.add_argument("--ibm-optimization-level", type=int, default=1, choices=[0, 1, 2, 3])
    parser.add_argument("--uccsd-reps", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    configure_utf8_stdout()
    command_line_arguments = parse_command_line()
    project_root = Path(__file__).resolve().parent
    output_directory = ensure_output_directory(project_root)
    load_dotenv_from_project(project_root)

    ansatz_summary = load_ansatz_compare_summary(
        project_root / command_line_arguments.ansatz_json
    )
    variant_by_key = {variant["key"]: variant for variant in ansatz_summary["variants"]}

    qubit_hamiltonian = build_h2_sto3g_jordan_wigner_hamiltonian_builtin()
    exact_electronic_energy = exact_min_electronic_energy_hartree(qubit_hamiltonian)

    from qiskit_ibm_runtime import QiskitRuntimeService

    runtime_service = QiskitRuntimeService(channel="ibm_quantum_platform")
    selected_backend = select_ibm_quantum_backend(
        runtime_service,
        command_line_arguments.ibm_backend,
        min_num_qubits=4,
    )
    pass_manager = generate_preset_pass_manager(
        optimization_level=command_line_arguments.ibm_optimization_level,
        target=selected_backend.target,
    )

    print(f"Точная E_el: {exact_electronic_energy:.8f} Ha")
    print(f"Бэкенд: {selected_backend.name}, resilience_level={command_line_arguments.resilience_level}")

    display_short_names = {
        "real_amplitudes": "RealAmplitudes",
        "uccsd": "UCCSD",
    }

    ibm_results: list[dict] = []
    for variant_key in command_line_arguments.variants:
        variant_payload = variant_by_key[variant_key]
        ansatz_circuit = build_circuit_for_variant_key(
            variant_key,
            uccsd_reps=command_line_arguments.uccsd_reps,
        )
        ibm_payload = evaluate_ansatz_on_ibm(
            ansatz_circuit,
            qubit_hamiltonian,
            variant_payload["best_parameters"],
            selected_backend,
            pass_manager,
            command_line_arguments.resilience_level,
        )
        ideal_energy = variant_payload["best_electronic_energy_hartree"]
        ibm_energy = ibm_payload["electronic_energy_hartree"]
        gap_ideal_to_ibm_milli_hartree = (ibm_energy - ideal_energy) * 1000.0
        gap_exact_to_ibm_milli_hartree = (ibm_energy - exact_electronic_energy) * 1000.0
        row = {
            "variant_key": variant_key,
            "display_name": variant_payload["display_name"],
            "display_name_short": display_short_names[variant_key],
            "num_parameters": variant_payload["num_parameters"],
            "ideal_electronic_energy_hartree": ideal_energy,
            "ibm_electronic_energy_hartree": ibm_energy,
            "standard_error": ibm_payload["standard_error"],
            "gap_ideal_to_ibm_milli_hartree": gap_ideal_to_ibm_milli_hartree,
            "gap_exact_to_ibm_milli_hartree": gap_exact_to_ibm_milli_hartree,
            "resilience_level": command_line_arguments.resilience_level,
            "backend_name": selected_backend.name,
            "job_id": ibm_payload["job_id"],
            "transpiled_depth": ibm_payload["transpiled_depth"],
            "transpiled_num_qubits": ibm_payload["transpiled_num_qubits"],
        }
        ibm_results.append(row)
        print(
            f"[{variant_key}] ideal={ideal_energy:.8f} Ha → IBM={ibm_energy:.8f} Ha "
            f"(Δ ideal→IBM {gap_ideal_to_ibm_milli_hartree:.1f} mHa), "
            f"depth={ibm_payload['transpiled_depth']}",
        )

    chart_path = output_directory / "vqe_h2_ibm_ansatz_ideal_vs_hardware.png"
    save_ibm_ansatz_bar_chart(ibm_results, exact_electronic_energy, chart_path)

    summary_payload = {
        "exact_electronic_energy_hartree": exact_electronic_energy,
        "ansatz_compare_json": str(command_line_arguments.ansatz_json),
        "results": ibm_results,
        "chart_png": str(chart_path),
    }
    summary_path = output_directory / "vqe_h2_ibm_ansatz_eval.json"
    summary_path.write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"График: {chart_path}")
    print(f"Сводка: {summary_path}")


if __name__ == "__main__":
    main()
