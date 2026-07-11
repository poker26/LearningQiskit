"""
Локальное сравнение transpile optimization_level 0–3.

Схемы из лаборатории:
  - Grover 2q (Sampler)
  - HP warm QAOA 6q (Sampler, фикс. θ из catalog)
  - H₂ RealAmplitudes 4q (метрики глубины; Estimator-схема без measure)

Noisy Aer: GenericBackendV2 + NoiseModel — как в hp_qaoa_pipeline.

Запуск:
  python transpile_levels_compare.py
  python transpile_write_konspekt.py
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from qiskit import QuantumCircuit
from qiskit.providers.fake_provider import GenericBackendV2
from qiskit.transpiler import generate_preset_pass_manager
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel

from grover_two_qubits import build_grover_circuit
from hp_ansatz_catalog_io import load_ansatz_catalog
from hp_encoding import DEFAULT_HP_SEQUENCE
from hp_variational import analyze_measurement_counts, build_measurement_circuit
from ibmq_experiment import configure_utf8_stdout, ensure_output_directory, run_shot_statistics_on_aer
from vqe_h2_sto3g import build_variational_ansatz_h2


TRANSPILE_LEVELS = (0, 1, 2, 3)
DEFAULT_SHOTS = 4096
DEFAULT_SEED = 42
HP_EXACT_GROUND_ENERGY = -1.0


@dataclass(frozen=True)
class CircuitSpec:
    key: str
    label: str
    num_qubits: int
    circuit: QuantumCircuit
    supports_noisy_sampler: bool
    sampler_success_label: str | None = None


def configure_matplotlib_cyrillic() -> None:
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False


def count_two_qubit_gates(circuit: QuantumCircuit) -> int:
    two_qubit_gate_names = {"cx", "cz", "ecr", "rxx", "ryy", "rzz", "swap"}
    return sum(1 for instruction in circuit.data if instruction.operation.name in two_qubit_gate_names)


def transpile_circuit(
    circuit: QuantumCircuit,
    *,
    num_qubits: int,
    optimization_level: int,
) -> QuantumCircuit:
    fake_backend = GenericBackendV2(num_qubits=num_qubits)
    pass_manager = generate_preset_pass_manager(
        optimization_level=optimization_level,
        target=fake_backend.target,
    )
    return pass_manager.run(circuit)


def analyze_transpiled_metrics(
    circuit: QuantumCircuit,
    *,
    num_qubits: int,
    optimization_level: int,
) -> dict:
    logical_circuit = circuit.remove_final_measurements(inplace=False)
    decomposed_circuit = logical_circuit.decompose(reps=-1)
    transpiled_circuit = transpile_circuit(circuit, num_qubits=num_qubits, optimization_level=optimization_level)
    return {
        "optimization_level": optimization_level,
        "logical_depth_decomposed": decomposed_circuit.depth(),
        "logical_two_qubit_gates": count_two_qubit_gates(decomposed_circuit),
        "transpiled_depth": transpiled_circuit.depth(),
        "transpiled_two_qubit_gates": count_two_qubit_gates(transpiled_circuit),
        "transpiled_total_gates": len(transpiled_circuit.data),
    }


def simulate_noisy_sampler(
    transpiled_circuit: QuantumCircuit,
    *,
    num_qubits: int,
    shots: int,
    random_seed: int,
) -> dict[str, int]:
    fake_backend = GenericBackendV2(num_qubits=num_qubits)
    noise_model = NoiseModel.from_backend(fake_backend)
    aer_backend = AerSimulator(noise_model=noise_model)
    aer_backend.set_options(seed_simulator=random_seed)
    return run_shot_statistics_on_aer(transpiled_circuit, aer_backend, shots)


def evaluate_grover_noisy_success(counts: dict[str, int], shots: int) -> dict:
    target_shots = int(counts.get("11", 0))
    return {
        "target_bitstring": "11",
        "target_shot_fraction": target_shots / shots,
        "wrong_shot_fraction": 1.0 - target_shots / shots,
        "modal_bitstring": max(counts, key=counts.get),
    }


def evaluate_hp_warm_noisy_success(counts: dict[str, int]) -> dict:
    analysis = analyze_measurement_counts(
        counts,
        exact_ground_energy=HP_EXACT_GROUND_ENERGY,
    )
    return {
        "modal_bitstring": analysis["modal_bitstring_q0_first"],
        "modal_hp_energy": analysis["modal_hp_energy"],
        "ground_shot_fraction": analysis["ground_state_shot_fraction"],
        "expectation_total_cost": analysis["expectation_total_cost"],
    }


def build_circuit_specs(project_root: Path) -> list[CircuitSpec]:
    output_directory = project_root / "output"
    sequence_slug = DEFAULT_HP_SEQUENCE.lower()
    ansatz_catalog = load_ansatz_catalog(output_directory, sequence_slug)
    warm_entry = ansatz_catalog["warm_qaoa"]
    hp_measured_circuit = build_measurement_circuit(warm_entry["circuit"], warm_entry["parameters"])

    h2_ansatz_circuit = build_variational_ansatz_h2()
    zero_parameters = [0.0] * h2_ansatz_circuit.num_parameters
    h2_bound_circuit = h2_ansatz_circuit.assign_parameters(zero_parameters)

    return [
        CircuitSpec(
            key="grover_2q",
            label="Grover |11⟩ (2q)",
            num_qubits=2,
            circuit=build_grover_circuit(),
            supports_noisy_sampler=True,
            sampler_success_label="P(|11⟩)",
        ),
        CircuitSpec(
            key="hp_warm_qaoa_6q",
            label="HP warm QAOA (6q)",
            num_qubits=6,
            circuit=hp_measured_circuit,
            supports_noisy_sampler=True,
            sampler_success_label="P(ground)",
        ),
        CircuitSpec(
            key="h2_real_amplitudes_4q",
            label="H₂ RealAmplitudes (4q)",
            num_qubits=4,
            circuit=h2_bound_circuit,
            supports_noisy_sampler=False,
            sampler_success_label=None,
        ),
    ]


def load_ibm_warm_reference_rows(project_root: Path) -> list[dict]:
    summary_path = project_root / "output" / "hp_hpphh_pipeline_summary.json"
    if not summary_path.is_file():
        return []
    summary_payload = json.loads(summary_path.read_text(encoding="utf-8"))
    reference_rows: list[dict] = []
    for row in summary_payload.get("comparison_rows", []):
        if row.get("stage") != "ibm":
            continue
        if not str(row.get("ansatz_label", "")).startswith("QAOA_warm"):
            continue
        reference_rows.append(
            {
                "backend_name": row.get("backend_name"),
                "ibm_optimization_level": row.get("ibm_optimization_level"),
                "modal_hp_energy": row.get("modal_hp_energy"),
                "ground_shot_fraction": row.get("ground_state_shot_fraction"),
                "modal_bitstring": row.get("modal_bitstring_q0_first"),
                "job_id": row.get("job_id"),
            },
        )
    return reference_rows


def run_transpile_comparison(
    *,
    circuit_specs: list[CircuitSpec],
    shots: int,
    random_seed: int,
) -> list[dict]:
    comparison_results: list[dict] = []
    for circuit_spec in circuit_specs:
        level_results: list[dict] = []
        for optimization_level in TRANSPILE_LEVELS:
            metrics = analyze_transpiled_metrics(
                circuit_spec.circuit,
                num_qubits=circuit_spec.num_qubits,
                optimization_level=optimization_level,
            )
            if circuit_spec.supports_noisy_sampler:
                transpiled_circuit = transpile_circuit(
                    circuit_spec.circuit,
                    num_qubits=circuit_spec.num_qubits,
                    optimization_level=optimization_level,
                )
                counts = simulate_noisy_sampler(
                    transpiled_circuit,
                    num_qubits=circuit_spec.num_qubits,
                    shots=shots,
                    random_seed=random_seed + optimization_level,
                )
                if circuit_spec.key == "grover_2q":
                    metrics["noisy_sampler"] = evaluate_grover_noisy_success(counts, shots)
                else:
                    metrics["noisy_sampler"] = evaluate_hp_warm_noisy_success(counts)
                metrics["noisy_counts_top3"] = dict(
                    sorted(counts.items(), key=lambda item: item[1], reverse=True)[:3],
                )
            level_results.append(metrics)
        comparison_results.append(
            {
                "key": circuit_spec.key,
                "label": circuit_spec.label,
                "num_qubits": circuit_spec.num_qubits,
                "sampler_success_label": circuit_spec.sampler_success_label,
                "levels": level_results,
            },
        )
    return comparison_results


def save_depth_chart(circuit_results: list[dict], output_path: Path) -> None:
    configure_matplotlib_cyrillic()
    figure, axis = plt.subplots(figsize=(10, 5))
    bar_width = 0.22
    x_positions = np.arange(len(TRANSPILE_LEVELS))

    color_cycle = ["#2166AC", "#92C5DE", "#F4A582"]
    for index, circuit_entry in enumerate(circuit_results):
        depth_values = [level["transpiled_depth"] for level in circuit_entry["levels"]]
        offset = (index - 1) * bar_width
        axis.bar(
            x_positions + offset,
            depth_values,
            width=bar_width,
            label=circuit_entry["label"],
            color=color_cycle[index % len(color_cycle)],
        )

    axis.set_xticks(x_positions)
    axis.set_xticklabels([f"opt={level}" for level in TRANSPILE_LEVELS])
    axis.set_ylabel("transpiled depth")
    axis.set_title("Transpile levels: глубина схем (GenericBackendV2)")
    axis.legend(fontsize=8)
    axis.grid(axis="y", linestyle=":", alpha=0.5)
    figure.tight_layout()
    figure.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def save_noisy_success_chart(circuit_results: list[dict], output_path: Path) -> None:
    configure_matplotlib_cyrillic()
    sampler_circuits = [entry for entry in circuit_results if entry["sampler_success_label"]]
    figure, axis = plt.subplots(figsize=(9, 4.5))
    bar_width = 0.35
    x_positions = np.arange(len(TRANSPILE_LEVELS))

    for index, circuit_entry in enumerate(sampler_circuits):
        success_values = []
        for level in circuit_entry["levels"]:
            noisy_payload = level.get("noisy_sampler", {})
            if circuit_entry["key"] == "grover_2q":
                success_values.append(noisy_payload.get("target_shot_fraction", 0.0))
            else:
                success_values.append(noisy_payload.get("ground_shot_fraction", 0.0))
        offset = (index - 0.5) * bar_width
        axis.bar(
            x_positions + offset,
            success_values,
            width=bar_width,
            label=circuit_entry["label"],
        )

    axis.set_xticks(x_positions)
    axis.set_xticklabels([f"opt={level}" for level in TRANSPILE_LEVELS])
    axis.set_ylabel("доля успешных shots (noisy Aer)")
    axis.set_title("Transpile level vs sampling success (фикс. θ, GenericBackendV2 noise)")
    axis.legend(fontsize=8)
    axis.grid(axis="y", linestyle=":", alpha=0.5)
    figure.tight_layout()
    figure.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    configure_utf8_stdout()
    project_root = Path(__file__).resolve().parent
    output_directory = ensure_output_directory(project_root)

    print("=" * 72)
    print("Transpile levels 0–3 — локальное сравнение")
    print("=" * 72)

    circuit_specs = build_circuit_specs(project_root)
    circuit_results = run_transpile_comparison(
        circuit_specs=circuit_specs,
        shots=DEFAULT_SHOTS,
        random_seed=DEFAULT_SEED,
    )

    for circuit_entry in circuit_results:
        print(f"\n{circuit_entry['label']}:")
        for level in circuit_entry["levels"]:
            line = (
                f"  opt={level['optimization_level']}  depth={level['transpiled_depth']}  "
                f"2Q={level['transpiled_two_qubit_gates']}  gates={level['transpiled_total_gates']}"
            )
            if "noisy_sampler" in level:
                noisy_payload = level["noisy_sampler"]
                if circuit_entry["key"] == "grover_2q":
                    line += f"  P(|11⟩)={noisy_payload['target_shot_fraction']:.3f}"
                else:
                    line += (
                        f"  P(ground)={noisy_payload['ground_shot_fraction']:.3f}  "
                        f"modal E={noisy_payload['modal_hp_energy']:.0f}"
                    )
            print(line)

    ibm_reference = load_ibm_warm_reference_rows(project_root)
    summary_payload = {
        "transpile_levels": list(TRANSPILE_LEVELS),
        "shots_noisy_aer": DEFAULT_SHOTS,
        "backend_model": "GenericBackendV2 + NoiseModel.from_backend",
        "circuits": circuit_results,
        "ibm_hardware_warm_reference": ibm_reference,
    }

    json_path = output_directory / "transpile_levels_summary.json"
    json_path.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    depth_chart_path = output_directory / "transpile_levels_depth.png"
    noisy_chart_path = output_directory / "transpile_levels_noisy_success.png"
    save_depth_chart(circuit_results, depth_chart_path)
    save_noisy_success_chart(circuit_results, noisy_chart_path)

    print()
    print(f"JSON: {json_path}")
    print(f"PNG depth: {depth_chart_path}")
    print(f"PNG noisy: {noisy_chart_path}")


if __name__ == "__main__":
    main()
