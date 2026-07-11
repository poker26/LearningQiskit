"""
IBM VAD (Variational Algorithm Design) — практические демо по урокам курса.

Уроки курса → прогоны:
  reference-states   — HP QAOA: |0…0⟩ vs warm-start |010100⟩
  optimization-loops — H=Z₀Z₁: COBYLA vs SPSA vs Nelder-Mead
  ansatz-forms       — RealAmplitudes reps=1,2,3 на том же H

Запуск:
  python vad_lab.py --demos all
  python vad_write_konspekt.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from qiskit.circuit.library import real_amplitudes
from qiskit.primitives import StatevectorEstimator, StatevectorSampler
from qiskit.quantum_info import SparsePauliOp
from qiskit_algorithms import QAOA
from qiskit_algorithms.optimizers import COBYLA, NELDER_MEAD, SPSA
from scipy.optimize import minimize

from hp_encoding import DEFAULT_HP_SEQUENCE, build_qaoa_cost_hamiltonian
from hp_variational import (
    build_ground_state_initial_circuit,
    ground_state_probability_from_eigenstate,
)
from ibmq_experiment import configure_utf8_stdout, ensure_output_directory


def configure_matplotlib_cyrillic() -> None:
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False


def build_zz_hamiltonian() -> SparsePauliOp:
    return SparsePauliOp.from_list([("ZZ", 1.0)])


def run_reference_states_demo(*, max_iterations: int, warm_bitstring: str) -> dict:
    cost_hamiltonian = build_qaoa_cost_hamiltonian(DEFAULT_HP_SEQUENCE)
    sampler = StatevectorSampler()
    optimizer = COBYLA(maxiter=max_iterations)
    exact_ground_energy = -1.0

    default_qaoa = QAOA(sampler, optimizer, reps=2)
    default_result = default_qaoa.compute_minimum_eigenvalue(cost_hamiltonian)

    warm_optimizer = COBYLA(maxiter=max_iterations)
    warm_initial_state = build_ground_state_initial_circuit(warm_bitstring)
    warm_qaoa = QAOA(sampler, warm_optimizer, reps=2, initial_state=warm_initial_state)
    warm_result = warm_qaoa.compute_minimum_eigenvalue(cost_hamiltonian)

    def summarize_qaoa_run(label: str, qaoa_result) -> dict:
        ground_probability = ground_state_probability_from_eigenstate(
            qaoa_result.eigenstate,
            exact_ground_energy=exact_ground_energy,
        )
        return {
            "label": label,
            "expectation_cost": float(qaoa_result.eigenvalue.real),
            "ground_state_probability": ground_probability,
            "optimizer_evaluations": qaoa_result.optimizer_evals,
            "optimal_parameters_count": len(qaoa_result.optimal_point),
        }

    return {
        "lesson": "reference-states",
        "sequence": DEFAULT_HP_SEQUENCE,
        "warm_bitstring": warm_bitstring,
        "max_iterations": max_iterations,
        "exact_ground_energy": exact_ground_energy,
        "runs": [
            summarize_qaoa_run("QAOA_default_reference_|0⟩", default_result),
            summarize_qaoa_run(f"QAOA_warm_reference_{warm_bitstring}", warm_result),
        ],
    }


def run_single_optimizer_vqe_zz(
    *,
    optimizer_name: str,
    max_iterations: int,
) -> dict:
    hamiltonian = build_zz_hamiltonian()
    ansatz_circuit = real_amplitudes(num_qubits=2, entanglement="linear", reps=1, insert_barriers=False)
    estimator = StatevectorEstimator()
    expectation_history: list[float] = []

    def objective_expectation_value(parameter_vector: list[float]) -> float:
        bound_circuit = ansatz_circuit.assign_parameters(parameter_vector)
        primitive_result = estimator.run([(bound_circuit, hamiltonian)]).result()
        expectation_value = float(primitive_result[0].data.evs)
        expectation_history.append(expectation_value)
        return expectation_value

    initial_parameters = [0.2] * ansatz_circuit.num_parameters

    if optimizer_name == "COBYLA":
        scipy_result = minimize(
            objective_expectation_value,
            initial_parameters,
            method="COBYLA",
            options={"maxiter": max_iterations},
        )
    elif optimizer_name == "SPSA":
        spsa_optimizer = SPSA(maxiter=max_iterations)
        spsa_result = spsa_optimizer.minimize(
            fun=objective_expectation_value,
            x0=initial_parameters,
        )
        scipy_result = type(
            "Result",
            (),
            {
                "fun": spsa_result.fun,
                "nfev": spsa_result.nfev,
                "success": abs(float(spsa_result.fun) - (-1.0)) < 0.05,
                "x": spsa_result.x,
            },
        )()
    elif optimizer_name == "NELDER_MEAD":
        scipy_result = minimize(
            objective_expectation_value,
            initial_parameters,
            method="Nelder-Mead",
            options={"maxiter": max_iterations},
        )
    else:
        raise ValueError(f"Неизвестный оптимизатор: {optimizer_name}")

    return {
        "optimizer": optimizer_name,
        "final_expectation": float(scipy_result.fun),
        "exact_ground_energy": -1.0,
        "error_vs_ground": float(scipy_result.fun - (-1.0)),
        "function_evaluations": int(scipy_result.nfev),
        "optimizer_success": bool(scipy_result.success),
        "expectation_history": expectation_history,
    }


def run_optimization_loops_demo(*, max_iterations: int) -> dict:
    optimizer_names = ("COBYLA", "SPSA", "NELDER_MEAD")
    runs = [
        run_single_optimizer_vqe_zz(optimizer_name=optimizer_name, max_iterations=max_iterations)
        for optimizer_name in optimizer_names
    ]
    return {
        "lesson": "optimization-loops",
        "hamiltonian": "Z0Z1",
        "ansatz": "RealAmplitudes_2q_reps1",
        "max_iterations": max_iterations,
        "runs": [{key: value for key, value in run.items() if key != "expectation_history"} for run in runs],
        "convergence_histories": {
            run["optimizer"]: run["expectation_history"] for run in runs
        },
    }


def run_ansatz_forms_demo(*, max_iterations: int) -> dict:
    hamiltonian = build_zz_hamiltonian()
    estimator = StatevectorEstimator()
    exact_ground = -1.0
    ansatz_runs: list[dict] = []

    for ansatz_reps in (1, 2, 3):
        ansatz_circuit = real_amplitudes(
            num_qubits=2,
            entanglement="linear",
            reps=ansatz_reps,
            insert_barriers=False,
        )
        expectation_history: list[float] = []

        def objective_expectation_value(parameter_vector: list[float]) -> float:
            bound_circuit = ansatz_circuit.assign_parameters(parameter_vector)
            primitive_result = estimator.run([(bound_circuit, hamiltonian)]).result()
            expectation_value = float(primitive_result[0].data.evs)
            expectation_history.append(expectation_value)
            return expectation_value

        initial_parameters = [0.15] * ansatz_circuit.num_parameters
        optimization_result = minimize(
            objective_expectation_value,
            initial_parameters,
            method="COBYLA",
            options={"maxiter": max_iterations},
        )
        ansatz_runs.append(
            {
                "ansatz_label": f"RealAmplitudes_reps{ansatz_reps}",
                "parameter_count": ansatz_circuit.num_parameters,
                "final_expectation": float(optimization_result.fun),
                "error_vs_ground": float(optimization_result.fun - exact_ground),
                "function_evaluations": int(optimization_result.nfev),
                "optimizer_success": bool(optimization_result.success),
            },
        )

    return {
        "lesson": "ansatz-forms",
        "hamiltonian": "Z0Z1",
        "max_iterations": max_iterations,
        "runs": ansatz_runs,
    }


def save_optimization_convergence_chart(
    convergence_histories: dict[str, list[float]],
    output_path: Path,
) -> None:
    configure_matplotlib_cyrillic()
    figure, axis = plt.subplots(figsize=(9, 4.5))
    color_map = {"COBYLA": "#2166AC", "SPSA": "#F4A582", "NELDER_MEAD": "#4DAF4A"}
    for optimizer_name, history in convergence_histories.items():
        axis.plot(
            range(1, len(history) + 1),
            history,
            "o-",
            markersize=3,
            linewidth=1.2,
            label=optimizer_name,
            color=color_map.get(optimizer_name, "#333333"),
        )
    axis.axhline(-1.0, color="#444444", linestyle="--", linewidth=1.2, label="exact ground")
    axis.set_xlabel("Вызов cost function")
    axis.set_ylabel("⟨Z₀Z₁⟩")
    axis.set_title("VAD: optimization loops (H=ZZ, RealAmplitudes)")
    axis.legend(fontsize=8)
    axis.grid(axis="y", linestyle=":", alpha=0.5)
    figure.tight_layout()
    figure.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def save_reference_states_chart(reference_demo: dict, output_path: Path) -> None:
    configure_matplotlib_cyrillic()
    figure, axis = plt.subplots(figsize=(7, 4))
    labels = [run["label"].replace("_", "\n") for run in reference_demo["runs"]]
    ground_probabilities = [run["ground_state_probability"] for run in reference_demo["runs"]]
    costs = [run["expectation_cost"] for run in reference_demo["runs"]]
    x_positions = np.arange(len(labels))
    bar_width = 0.35
    axis.bar(x_positions - bar_width / 2, costs, bar_width, label="⟨cost⟩", color="#92C5DE")
    axis.bar(
        x_positions + bar_width / 2,
        ground_probabilities,
        bar_width,
        label="P(ground)",
        color="#2166AC",
    )
    axis.set_xticks(x_positions)
    axis.set_xticklabels(labels, fontsize=7)
    axis.set_title("VAD: reference states (HP QAOA p=2)")
    axis.legend(fontsize=8)
    axis.grid(axis="y", linestyle=":", alpha=0.5)
    figure.tight_layout()
    figure.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def save_ansatz_expressivity_chart(ansatz_demo: dict, output_path: Path) -> None:
    configure_matplotlib_cyrillic()
    figure, axis = plt.subplots(figsize=(7, 4))
    labels = [run["ansatz_label"].replace("_", "\n") for run in ansatz_demo["runs"]]
    evaluation_counts = [run["function_evaluations"] for run in ansatz_demo["runs"]]
    parameter_counts = [run["parameter_count"] for run in ansatz_demo["runs"]]
    x_positions = np.arange(len(labels))
    axis.bar(x_positions, evaluation_counts, color="#F4A582", label="COBYLA nfev")
    for x_index, parameter_count in enumerate(parameter_counts):
        axis.text(
            x_index,
            evaluation_counts[x_index] + max(evaluation_counts) * 0.02,
            f"{parameter_count} θ",
            ha="center",
            fontsize=8,
        )
    axis.set_xticks(x_positions)
    axis.set_xticklabels(labels, fontsize=8)
    axis.set_ylabel("число вызовов cost")
    axis.set_title("VAD: ansatz forms (все достигли ground; сравниваем nfev)")
    axis.grid(axis="y", linestyle=":", alpha=0.5)
    figure.subplots_adjust(bottom=0.22)
    figure.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def parse_command_line() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="IBM VAD — практические демо.")
    parser.add_argument(
        "--demos",
        nargs="+",
        default=["all"],
        choices=["all", "reference-states", "optimization-loops", "ansatz-forms"],
    )
    parser.add_argument("--maxiter", type=int, default=120)
    parser.add_argument("--warm-bitstring", type=str, default="010100")
    return parser.parse_args()


def normalize_demo_list(demo_tokens: list[str]) -> list[str]:
    if "all" in demo_tokens:
        return ["reference-states", "optimization-loops", "ansatz-forms"]
    return demo_tokens


def main() -> None:
    configure_utf8_stdout()
    args = parse_command_line()
    demo_list = normalize_demo_list(args.demos)
    project_root = Path(__file__).resolve().parent
    output_directory = ensure_output_directory(project_root)

    print("=" * 72)
    print("IBM VAD — практические демо")
    print("=" * 72)

    summary_payload: dict = {"demos": {}}

    if "reference-states" in demo_list:
        print("\n--- reference states (HP QAOA) ---")
        reference_demo = run_reference_states_demo(
            max_iterations=args.maxiter,
            warm_bitstring=args.warm_bitstring.strip(),
        )
        for run in reference_demo["runs"]:
            print(
                f"  {run['label']}: ⟨cost⟩={run['expectation_cost']:.3f}  "
                f"P(ground)={run['ground_state_probability']:.3f}  "
                f"evals={run['optimizer_evaluations']}",
            )
        reference_chart_path = output_directory / "vad_reference_states.png"
        save_reference_states_chart(reference_demo, reference_chart_path)
        summary_payload["demos"]["reference_states"] = reference_demo
        print(f"  PNG: {reference_chart_path}")

    if "optimization-loops" in demo_list:
        print("\n--- optimization loops (ZZ VQE) ---")
        optimization_demo = run_optimization_loops_demo(max_iterations=args.maxiter)
        for run in optimization_demo["runs"]:
            print(
                f"  {run['optimizer']}: ⟨H⟩={run['final_expectation']:.4f}  "
                f"error={run['error_vs_ground']:.4f}  nfev={run['function_evaluations']}",
            )
        optimization_chart_path = output_directory / "vad_optimization_loops.png"
        save_optimization_convergence_chart(
            optimization_demo["convergence_histories"],
            optimization_chart_path,
        )
        summary_payload["demos"]["optimization_loops"] = {
            key: value for key, value in optimization_demo.items() if key != "convergence_histories"
        }
        summary_payload["demos"]["optimization_loops"]["convergence_histories"] = optimization_demo[
            "convergence_histories"
        ]
        print(f"  PNG: {optimization_chart_path}")

    if "ansatz-forms" in demo_list:
        print("\n--- ansatz forms (RealAmplitudes reps) ---")
        ansatz_demo = run_ansatz_forms_demo(max_iterations=args.maxiter)
        for run in ansatz_demo["runs"]:
            print(
                f"  {run['ansatz_label']}: θ={run['parameter_count']}  "
                f"⟨H⟩={run['final_expectation']:.4f}  error={run['error_vs_ground']:.4f}",
            )
        ansatz_chart_path = output_directory / "vad_ansatz_forms.png"
        save_ansatz_expressivity_chart(ansatz_demo, ansatz_chart_path)
        summary_payload["demos"]["ansatz_forms"] = ansatz_demo
        print(f"  PNG: {ansatz_chart_path}")

    json_path = output_directory / "vad_lab_summary.json"
    json_path.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print()
    print(f"JSON: {json_path}")


if __name__ == "__main__":
    main()
