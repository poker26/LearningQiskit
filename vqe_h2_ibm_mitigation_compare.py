"""
Сравнение оценки ⟨H_el⟩ на IBM Quantum при разных настройках error mitigation.

На одних и тех же параметрах анзаца (из pipeline) прогоняет EstimatorV2 с
resilience_level 0 / 1 / 2 и сохраняет таблицу + PNG.

Пример:
  python vqe_h2_ibm_mitigation_compare.py
  python vqe_h2_ibm_mitigation_compare.py --resilience-levels 0 1 --ibm-backend ibm_fez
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
from qiskit.transpiler import generate_preset_pass_manager

from ibmq_experiment import configure_utf8_stdout, ensure_output_directory, load_dotenv_from_project
from vqe_h2_pipeline import (
    load_qubit_hamiltonian,
    read_primitive_expectation_value,
    select_ibm_quantum_backend,
)
from vqe_h2_sto3g import build_variational_ansatz_h2, exact_min_electronic_energy_hartree


def read_primitive_standard_error(primitive_result, pub_index: int = 0) -> float | None:
    standard_errors = primitive_result[pub_index].data.stds
    if standard_errors is None:
        return None
    return float(np.asarray(standard_errors).reshape(-1)[0])


def save_mitigation_comparison_figure(
    profile_labels: list[str],
    electronic_energies: list[float],
    exact_electronic_energy: float,
    previous_ibm_energy: float | None,
    output_path: Path,
) -> None:
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False

    figure, axis = plt.subplots(figsize=(8.5, 4.8))
    bar_positions = np.arange(len(profile_labels))
    axis.bar(bar_positions, electronic_energies, color="#4C72B0", alpha=0.85)
    axis.axhline(
        exact_electronic_energy,
        color="#C44E52",
        linestyle="--",
        linewidth=1.6,
        label=rf"точн. $E_\mathrm{{el}}$: {exact_electronic_energy:.4f} Ha",
    )
    if previous_ibm_energy is not None:
        axis.axhline(
            previous_ibm_energy,
            color="#7F7F7F",
            linestyle=":",
            linewidth=1.4,
            label=rf"прошлый IBM (pipeline): {previous_ibm_energy:.4f} Ha",
        )
    axis.set_xticks(bar_positions)
    axis.set_xticklabels(profile_labels, rotation=15, ha="right")
    axis.set_ylabel(r"$\langle H_\mathrm{el}\rangle$ (Hartree)")
    axis.set_title(
        r"H$_2$ VQE: сравнение resilience_level на одних $\theta$",
        fontsize=11,
        fontweight="bold",
    )
    axis.legend(loc="upper right", fontsize=8)
    axis.grid(True, axis="y", alpha=0.3)
    figure.subplots_adjust(left=0.1, right=0.98, top=0.88, bottom=0.22)
    figure.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def load_previous_ibm_energy_from_summary(summary_path: Path) -> float | None:
    if not summary_path.is_file():
        return None
    summary_payload = json.loads(summary_path.read_text(encoding="utf-8"))
    ibm_stage = summary_payload.get("ibm")
    if not ibm_stage:
        return None
    return ibm_stage.get("electronic_energy_hartree")


def parse_command_line() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Сравнение IBM EstimatorV2: resilience_level на фиксированных θ.",
    )
    parser.add_argument(
        "--params-json",
        type=Path,
        default=Path("output/vqe_h2_pipeline_best_params.json"),
        help="JSON с best_parameters.",
    )
    parser.add_argument(
        "--resilience-levels",
        type=int,
        nargs="+",
        default=[0, 1, 2],
        choices=[0, 1, 2],
        help="Уровни resilience для сравнения (по умолчанию 0 1 2).",
    )
    parser.add_argument(
        "--ibm-backend",
        type=str,
        default=None,
        help="Имя бэкенда; иначе least_busy (один на все прогоны).",
    )
    parser.add_argument(
        "--ibm-optimization-level",
        type=int,
        default=1,
        choices=[0, 1, 2, 3],
        help="Уровень transpile.",
    )
    parser.add_argument(
        "--enable-dynamical-decoupling",
        action="store_true",
        help="Дополнительно: прогон с DD поверх последнего resilience_level.",
    )
    return parser.parse_args()


def evaluate_on_ibm_with_resilience(
    *,
    ansatz_circuit,
    qubit_hamiltonian,
    parameter_vector: list[float],
    selected_backend,
    pass_manager,
    resilience_level: int,
    enable_dynamical_decoupling: bool,
) -> dict:
    from qiskit_ibm_runtime import EstimatorV2 as IbmEstimatorV2

    hardware_estimator = IbmEstimatorV2(mode=selected_backend)
    hardware_estimator.options.resilience_level = resilience_level
    if enable_dynamical_decoupling:
        hardware_estimator.options.dynamical_decoupling.enable = True
        hardware_estimator.options.dynamical_decoupling.sequence_type = "XpXm"

    bound_circuit = ansatz_circuit.assign_parameters(parameter_vector)
    transpiled_circuit = pass_manager.run(bound_circuit)
    mapped_hamiltonian = qubit_hamiltonian.apply_layout(
        transpiled_circuit.layout,
        num_qubits=transpiled_circuit.num_qubits,
    )
    runtime_job = hardware_estimator.run([(transpiled_circuit, mapped_hamiltonian)])
    profile_label = f"resilience_{resilience_level}"
    if enable_dynamical_decoupling:
        profile_label = f"{profile_label}_dd"
    print(
        f"[{profile_label}] job_id={runtime_job.job_id()}, backend={selected_backend.name}",
    )
    primitive_result = runtime_job.result()
    electronic_energy = read_primitive_expectation_value(primitive_result, 0)
    standard_error = read_primitive_standard_error(primitive_result, 0)
    return {
        "profile": profile_label,
        "resilience_level": resilience_level,
        "dynamical_decoupling": enable_dynamical_decoupling,
        "job_id": runtime_job.job_id(),
        "electronic_energy_hartree": electronic_energy,
        "standard_error": standard_error,
        "backend_name": selected_backend.name,
    }


def main() -> None:
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    configure_utf8_stdout()
    command_line_arguments = parse_command_line()
    project_root = Path(__file__).resolve().parent
    output_directory = ensure_output_directory(project_root)
    load_dotenv_from_project(project_root)

    params_payload = json.loads(
        command_line_arguments.params_json.read_text(encoding="utf-8"),
    )
    parameter_vector = list(params_payload["best_parameters"])

    qubit_hamiltonian, nuclear_repulsion_energy, hamiltonian_label = load_qubit_hamiltonian(
        use_pyscf=False,
    )
    exact_electronic_energy = exact_min_electronic_energy_hartree(qubit_hamiltonian)
    ansatz_circuit = build_variational_ansatz_h2()

    from qiskit_ibm_runtime import QiskitRuntimeService

    runtime_service = QiskitRuntimeService(channel="ibm_quantum_platform")
    selected_backend = select_ibm_quantum_backend(
        runtime_service,
        command_line_arguments.ibm_backend,
        min_num_qubits=max(4, ansatz_circuit.num_qubits),
    )
    pass_manager = generate_preset_pass_manager(
        optimization_level=command_line_arguments.ibm_optimization_level,
        target=selected_backend.target,
    )

    print(f"Источник гамильтониана: {hamiltonian_label}")
    print(f"Точная E_el: {exact_electronic_energy:.8f} Ha")
    print(f"Бэкенд: {selected_backend.name}")
    print(f"Число параметров анзаца: {len(parameter_vector)}")

    comparison_results: list[dict] = []
    for resilience_level in command_line_arguments.resilience_levels:
        comparison_results.append(
            evaluate_on_ibm_with_resilience(
                ansatz_circuit=ansatz_circuit,
                qubit_hamiltonian=qubit_hamiltonian,
                parameter_vector=parameter_vector,
                selected_backend=selected_backend,
                pass_manager=pass_manager,
                resilience_level=resilience_level,
                enable_dynamical_decoupling=False,
            )
        )
        result_row = comparison_results[-1]
        std_text = (
            f", std={result_row['standard_error']:.4f}"
            if result_row["standard_error"] is not None
            else ""
        )
        print(
            f"  → ⟨H_el⟩ = {result_row['electronic_energy_hartree']:.8f} Ha{std_text}",
        )

    if command_line_arguments.enable_dynamical_decoupling:
        last_resilience_level = command_line_arguments.resilience_levels[-1]
        comparison_results.append(
            evaluate_on_ibm_with_resilience(
                ansatz_circuit=ansatz_circuit,
                qubit_hamiltonian=qubit_hamiltonian,
                parameter_vector=parameter_vector,
                selected_backend=selected_backend,
                pass_manager=pass_manager,
                resilience_level=last_resilience_level,
                enable_dynamical_decoupling=True,
            )
        )
        result_row = comparison_results[-1]
        print(
            f"  → [DD] ⟨H_el⟩ = {result_row['electronic_energy_hartree']:.8f} Ha",
        )

    previous_ibm_energy = load_previous_ibm_energy_from_summary(
        output_directory / "vqe_h2_pipeline_summary.json",
    )

    profile_labels = [row["profile"] for row in comparison_results]
    electronic_energies = [row["electronic_energy_hartree"] for row in comparison_results]
    figure_path = output_directory / "vqe_h2_ibm_mitigation_compare.png"
    save_mitigation_comparison_figure(
        profile_labels,
        electronic_energies,
        exact_electronic_energy,
        previous_ibm_energy,
        figure_path,
    )

    summary_payload = {
        "hamiltonian_source": hamiltonian_label,
        "exact_electronic_energy_hartree": exact_electronic_energy,
        "nuclear_repulsion_energy_hartree": nuclear_repulsion_energy,
        "params_json": str(command_line_arguments.params_json),
        "previous_pipeline_ibm_energy_hartree": previous_ibm_energy,
        "results": comparison_results,
        "comparison_png": str(figure_path),
    }
    summary_path = output_directory / "vqe_h2_ibm_mitigation_compare.json"
    summary_path.write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"График: {figure_path}")
    print(f"Сводка: {summary_path}")


if __name__ == "__main__":
    main()
