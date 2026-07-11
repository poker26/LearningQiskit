"""
Cost functions в вариационных алгоритмах — демо на материале лаборатории.

Три семейства, уже встречавшиеся в репозитории:
  A) ⟨H⟩ через Estimator (H₂ VQE, vqe_toy_zz)
  B) ⟨f(x)⟩ по samples / counts (HP QAOA pipeline)
  C) «Ловушка»: минимизируем ⟨H⟩, но измеряем modal bitstring

Запуск:
  python cost_functions_demo.py
  python cost_functions_write_konspekt.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from qiskit.circuit.library import real_amplitudes
from qiskit.primitives import StatevectorEstimator, StatevectorSampler
from qiskit.quantum_info import Statevector
from qiskit.quantum_info import SparsePauliOp

from hp_ansatz_catalog_io import load_ansatz_catalog
from hp_encoding import DEFAULT_HP_SEQUENCE, build_qaoa_cost_hamiltonian
from hp_variational import (
    analyze_measurement_counts,
    build_measurement_circuit,
    extract_best_from_eigenstate,
    ground_state_probability_from_eigenstate,
)
from ibmq_experiment import configure_utf8_stdout, ensure_output_directory, extract_counts_from_sampler_result


def configure_matplotlib_cyrillic() -> None:
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False


def expectation_via_estimator(bound_circuit, hamiltonian: SparsePauliOp) -> float:
    estimator = StatevectorEstimator()
    primitive_result = estimator.run([(bound_circuit, hamiltonian)]).result()
    return float(primitive_result[0].data.evs)


def expectation_via_sampler_shots(
    bound_circuit,
    hamiltonian: SparsePauliOp,
    shots: int,
    seed: int,
) -> float:
    """Оценка ⟨H⟩ как среднее по измерениям в Z-бasis (для диагонального H)."""
    measured_circuit = bound_circuit.copy()
    measured_circuit.measure_all()
    sampler = StatevectorSampler(seed=seed)
    sampler_result = sampler.run([(measured_circuit,)], shots=shots).result()
    counts = extract_counts_from_sampler_result(sampler_result[0])
    pauli_list = hamiltonian.paulis.to_labels()
    coefficient_list = hamiltonian.coeffs
    expectation_value = 0.0
    total_shots = sum(counts.values())
    for bitstring_key, shot_count in counts.items():
        bitstring = str(bitstring_key).replace(" ", "")[-bound_circuit.num_qubits :]
        parity = 1.0
        for pauli_label in pauli_list:
            pauli_expectation = 1.0
            for qubit_index, pauli_character in enumerate(reversed(pauli_label)):
                if pauli_character == "I":
                    continue
                bit_value = int(bitstring[-(qubit_index + 1)])
                if pauli_character == "Z":
                    pauli_expectation *= 1.0 if bit_value == 0 else -1.0
                else:
                    raise ValueError("Демо поддерживает только диагональные Pauli (Z/I).")
            parity *= pauli_expectation
        term_sum = 0.0
        for pauli_label, coefficient in zip(pauli_list, coefficient_list, strict=True):
            term_parity = 1.0
            for qubit_index, pauli_character in enumerate(reversed(pauli_label)):
                if pauli_character == "I":
                    continue
                bit_value = int(bitstring[-(qubit_index + 1)])
                term_parity *= 1.0 if bit_value == 0 else -1.0
            term_sum += float(np.real(coefficient)) * term_parity
        expectation_value += term_sum * shot_count / total_shots
    return expectation_value


def run_zz_estimator_vs_sampler_demo() -> dict:
    hamiltonian = SparsePauliOp.from_list([("ZZ", 1.0)])
    ansatz_circuit = real_amplitudes(num_qubits=2, entanglement="linear", reps=1, insert_barriers=False)
    parameter_vector = [0.35, 0.7, -0.2, 0.5, 0.1, 0.9, -0.4, 0.25][: ansatz_circuit.num_parameters]
    bound_circuit = ansatz_circuit.assign_parameters(parameter_vector)

    exact_expectation = expectation_via_estimator(bound_circuit, hamiltonian)
    shot_grid = [128, 512, 4096]
    sampler_estimates = {
        str(shots): expectation_via_sampler_shots(bound_circuit, hamiltonian, shots, seed=42)
        for shots in shot_grid
    }
    return {
        "label": "ZZ_toy_RealAmplitudes",
        "exact_ground_energy": -1.0,
        "estimator_expectation": exact_expectation,
        "sampler_estimates_by_shots": sampler_estimates,
        "parameters": parameter_vector,
    }


def run_hp_cost_metrics_from_catalog(
    *,
    catalog_key: str,
    ansatz_catalog: dict[str, dict],
    exact_ground_energy: float,
    shots: int,
) -> dict:
    catalog_entry = ansatz_catalog[catalog_key]
    parameterized_circuit = catalog_entry["circuit"]
    bound_circuit = parameterized_circuit.assign_parameters(catalog_entry["parameters"])
    bound_circuit = bound_circuit.remove_final_measurements(inplace=False)
    statevector = Statevector.from_instruction(bound_circuit)
    eigenstate = statevector.probabilities_dict()
    eigenstate_amplitudes = {bitstring: np.sqrt(probability) for bitstring, probability in eigenstate.items()}

    best_in_state = extract_best_from_eigenstate(
        {key: np.sqrt(value) for key, value in statevector.probabilities_dict().items()},
    )
    ground_probability_exact = ground_state_probability_from_eigenstate(
        eigenstate_amplitudes,
        exact_ground_energy=exact_ground_energy,
    )

    cost_hamiltonian = build_qaoa_cost_hamiltonian(DEFAULT_HP_SEQUENCE)
    hamiltonian_expectation = expectation_via_estimator(bound_circuit, cost_hamiltonian)

    measured_circuit = build_measurement_circuit(parameterized_circuit, catalog_entry["parameters"])
    sampler = StatevectorSampler(seed=42)
    sampler_result = sampler.run([(measured_circuit,)], shots=shots).result()
    counts = extract_counts_from_sampler_result(sampler_result[0])
    counts_normalized = {str(key): int(value) for key, value in counts.items()}
    sample_analysis = analyze_measurement_counts(
        counts_normalized,
        exact_ground_energy=exact_ground_energy,
    )

    modal_decoded_energy = sample_analysis["modal_hp_energy"]
    return {
        "catalog_key": catalog_key,
        "ansatz_label": catalog_entry["label"],
        "cost_hamiltonian_expectation": hamiltonian_expectation,
        "ground_probability_exact": ground_probability_exact,
        "sample_expectation_total_cost": sample_analysis["expectation_total_cost"],
        "sample_modal_hp_energy": modal_decoded_energy,
        "sample_modal_bitstring": sample_analysis["modal_bitstring_q0_first"],
        "sample_ground_shot_fraction": sample_analysis["ground_state_shot_fraction"],
        "best_in_state_hp_energy": best_in_state["decoded_hp_energy"] if best_in_state else None,
        "best_in_state_probability": best_in_state["probability"] if best_in_state else None,
        "shots": shots,
    }


def save_comparison_figure(
    *,
    zz_demo: dict,
    hp_metrics: list[dict],
    output_path: Path,
) -> None:
    configure_matplotlib_cyrillic()
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    shot_labels = list(zz_demo["sampler_estimates_by_shots"].keys())
    shot_values = list(zz_demo["sampler_estimates_by_shots"].values())
    axes[0].axhline(zz_demo["estimator_expectation"], color="#2166AC", linewidth=2, label="Estimator (exact)")
    axes[0].axhline(zz_demo["exact_ground_energy"], color="#444444", linestyle="--", label="Ground −1")
    axes[0].plot(shot_labels, shot_values, "o-", color="#F4A582", label="Sampler avg")
    axes[0].set_title("A) ⟨Z₀Z₁⟩: Estimator vs Sampler")
    axes[0].set_xlabel("shots")
    axes[0].set_ylabel("⟨H⟩")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", linestyle=":", alpha=0.5)

    ansatz_labels = [entry["ansatz_label"].replace("_", "\n") for entry in hp_metrics]
    x_positions = np.arange(len(hp_metrics))
    bar_width = 0.25
    axes[1].bar(
        x_positions - bar_width,
        [entry["cost_hamiltonian_expectation"] for entry in hp_metrics],
        width=bar_width,
        label="⟨H_cost⟩ (Estimator)",
        color="#2166AC",
    )
    axes[1].bar(
        x_positions,
        [entry["sample_expectation_total_cost"] for entry in hp_metrics],
        width=bar_width,
        label="⟨cost⟩ (counts)",
        color="#92C5DE",
    )
    axes[1].bar(
        x_positions + bar_width,
        [entry["sample_modal_hp_energy"] for entry in hp_metrics],
        width=bar_width,
        label="modal HP E",
        color="#F4A582",
    )
    axes[1].set_xticks(x_positions)
    axes[1].set_xticklabels(ansatz_labels, fontsize=7)
    axes[1].set_title("B) HP HPPHH: три метрики при фикс. θ")
    axes[1].set_ylabel("energy / cost")
    axes[1].legend(fontsize=7)
    axes[1].grid(axis="y", linestyle=":", alpha=0.5)

    figure.tight_layout()
    figure.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    configure_utf8_stdout()
    project_root = Path(__file__).resolve().parent
    output_directory = ensure_output_directory(project_root)
    sequence_slug = DEFAULT_HP_SEQUENCE.lower()

    print("=" * 72)
    print("Cost functions — демо")
    print("=" * 72)

    zz_demo = run_zz_estimator_vs_sampler_demo()
    print(f"A) ZZ Estimator ⟨H⟩ = {zz_demo['estimator_expectation']:.4f}")
    for shots, estimate in zz_demo["sampler_estimates_by_shots"].items():
        print(f"   Sampler {shots} shots: {estimate:.4f}")

    ansatz_catalog = load_ansatz_catalog(output_directory, sequence_slug)
    hp_metrics = [
        run_hp_cost_metrics_from_catalog(
            catalog_key=catalog_key,
            ansatz_catalog=ansatz_catalog,
            exact_ground_energy=-1.0,
            shots=4096,
        )
        for catalog_key in ("qaoa", "warm_qaoa", "vqe_ra")
    ]
    print()
    for entry in hp_metrics:
        print(
            f"B) {entry['ansatz_label']}: ⟨H⟩={entry['cost_hamiltonian_expectation']:.3f}  "
            f"P(ground) exact={entry['ground_probability_exact']:.3f}  "
            f"modal E={entry['sample_modal_hp_energy']:.1f}  "
            f"bitstring={entry['sample_modal_bitstring']}",
        )

    summary_payload = {
        "zz_estimator_vs_sampler": zz_demo,
        "hp_three_metrics": hp_metrics,
        "lesson_reference": "https://quantum.cloud.ibm.com/learning/courses/variational-algorithm-design/cost-functions",
    }
    json_path = output_directory / "cost_functions_demo_summary.json"
    json_path.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    chart_path = output_directory / "cost_functions_demo_comparison.png"
    save_comparison_figure(zz_demo=zz_demo, hp_metrics=hp_metrics, output_path=chart_path)

    print()
    print(f"JSON: {json_path}")
    print(f"PNG:  {chart_path}")


if __name__ == "__main__":
    main()
