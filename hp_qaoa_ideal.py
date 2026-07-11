"""
QAOA для HP-модели (HPPHH, 5 мономеров): ideal StatevectorSampler.

Шаги:
  1) сверка кодирования (6 кубитов) с exact-перебором;
  2) QAOA при reps=1 и reps=2;
  3) сравнение с exact ground energy.

Пример:
  python hp_qaoa_ideal.py
  python hp_qaoa_ideal.py --reps 1 2 3
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from qiskit.primitives import StatevectorSampler
from qiskit_algorithms import QAOA
from qiskit_algorithms.optimizers import COBYLA

from hp_encoding import (
    DEFAULT_HP_SEQUENCE,
    NUM_ENCODING_QUBITS,
    build_qaoa_cost_hamiltonian,
    decode_bitstring_to_conformation,
    load_exact_summary_json,
    qiskit_bitstring_to_q0_first,
    validate_encoding_against_exact,
)
from ibmq_experiment import configure_utf8_stdout, ensure_output_directory


def configure_matplotlib_cyrillic() -> None:
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False


def extract_best_from_eigenstate(eigenstate: dict) -> dict | None:
    """Минимальная HP-энергия среди bitstring'ов в финальной суперposition QAOA."""
    best_payload: dict | None = None
    for bitstring_key, amplitude in eigenstate.items():
        probability = float(abs(amplitude) ** 2)
        if probability < 1e-12:
            continue
        bitstring_q0_first = qiskit_bitstring_to_q0_first(str(bitstring_key), NUM_ENCODING_QUBITS)
        decoded = decode_bitstring_to_conformation(bitstring_q0_first)
        if best_payload is None or decoded.hp_energy < best_payload["decoded_hp_energy"]:
            best_payload = {
                "bitstring_q0_first": bitstring_q0_first,
                "probability": probability,
                "decoded_hp_energy": decoded.hp_energy,
                "decoded_total_cost": decoded.total_cost,
                "decoded_positions": [list(position) for position in decoded.positions],
                "decoded_is_valid": decoded.is_valid,
            }
    return best_payload


def run_qaoa_for_reps(
    cost_hamiltonian,
    *,
    reps: int,
    max_iterations: int,
    num_restarts: int,
) -> dict:
    sampler = StatevectorSampler()
    optimizer = COBYLA(maxiter=max_iterations)

    best_run_payload: dict | None = None
    for restart_index in range(num_restarts):
        initial_point = None
        if restart_index > 0:
            import numpy as np

            random_generator = np.random.default_rng(restart_index)
            initial_point = random_generator.random(2 * reps) * 2 * np.pi

        qaoa_solver = QAOA(sampler, optimizer, reps=reps, initial_point=initial_point)
        qaoa_result = qaoa_solver.compute_minimum_eigenvalue(cost_hamiltonian)

        measured_bitstring_qiskit = str(qaoa_result.best_measurement["bitstring"])
        bitstring_q0_first = qiskit_bitstring_to_q0_first(
            measured_bitstring_qiskit,
            NUM_ENCODING_QUBITS,
        )
        decoded = decode_bitstring_to_conformation(bitstring_q0_first)
        best_in_state = extract_best_from_eigenstate(qaoa_result.eigenstate)

        run_payload = {
            "reps": reps,
            "restart_index": restart_index,
            "qaoa_eigenvalue_estimate": float(qaoa_result.eigenvalue.real),
            "best_measurement_bitstring_qiskit": measured_bitstring_qiskit,
            "best_bitstring_q0_first": bitstring_q0_first,
            "decoded_hp_energy": decoded.hp_energy,
            "decoded_penalty": decoded.penalty_energy,
            "decoded_total_cost": decoded.total_cost,
            "decoded_hh_contacts": decoded.hh_contact_count,
            "decoded_positions": [list(position) for position in decoded.positions],
            "decoded_is_valid": decoded.is_valid,
            "best_in_final_state": best_in_state,
            "optimizer_evaluations": qaoa_result.optimizer_evals,
        }

        selection_key = (
            best_in_state["decoded_hp_energy"] if best_in_state else decoded.hp_energy,
            -run_payload["qaoa_eigenvalue_estimate"],
        )
        if best_run_payload is None:
            best_run_payload = run_payload
            best_selection_key = selection_key
            continue
        if selection_key < best_selection_key:
            best_run_payload = run_payload
            best_selection_key = selection_key

    assert best_run_payload is not None
    return best_run_payload


def save_qaoa_comparison_chart(
    exact_ground_energy: float,
    qaoa_runs: list[dict],
    output_path: Path,
) -> None:
    configure_matplotlib_cyrillic()
    figure, axis = plt.subplots(figsize=(8, 4.5))

    labels = ["exact\n(перебор)"] + [f"QAOA\np={row['reps']}" for row in qaoa_runs]
    hp_energies = [exact_ground_energy] + [
        row["best_in_final_state"]["decoded_hp_energy"]
        if row.get("best_in_final_state")
        else row["decoded_hp_energy"]
        for row in qaoa_runs
    ]
    total_costs = [exact_ground_energy] + [row["decoded_total_cost"] for row in qaoa_runs]

    x_positions = range(len(labels))
    bar_width = 0.35
    axis.bar(
        [x - bar_width / 2 for x in x_positions],
        hp_energies,
        width=bar_width,
        label="HP energy (контакты)",
        color="#2166AC",
    )
    axis.bar(
        [x + bar_width / 2 for x in x_positions],
        total_costs,
        width=bar_width,
        label="total cost (+ штрафы)",
        color="#F4A582",
    )
    axis.axhline(exact_ground_energy, color="#444444", linestyle="--", linewidth=1, alpha=0.8)
    axis.set_xticks(list(x_positions))
    axis.set_xticklabels(labels)
    axis.set_ylabel("Энергия (HP units)")
    axis.set_title(f"HP {DEFAULT_HP_SEQUENCE}: exact vs QAOA (ideal sampler)")
    axis.legend()
    axis.grid(axis="y", linestyle=":", alpha=0.5)
    figure.tight_layout()
    figure.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def parse_command_line() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ideal QAOA для HP HPPHH (5 мономеров).")
    parser.add_argument(
        "--sequence",
        type=str,
        default=DEFAULT_HP_SEQUENCE,
    )
    parser.add_argument(
        "--reps",
        type=int,
        nargs="+",
        default=[1, 2],
        help="Число слоёв QAOA (p).",
    )
    parser.add_argument(
        "--maxiter",
        type=int,
        default=250,
        help="Лимит итераций COBYLA на каждый p.",
    )
    parser.add_argument(
        "--restarts",
        type=int,
        default=5,
        help="Число случайных перезапусков COBYLA (выбираем лучший).",
    )
    return parser.parse_args()


def main() -> None:
    configure_utf8_stdout()
    args = parse_command_line()
    sequence = args.sequence.strip().upper()
    output_directory = ensure_output_directory()

    print("=" * 72)
    print("HP lattice — QAOA (ideal)")
    print("=" * 72)
    print(f"  последовательность: {sequence}")
    print(f"  кубитов кодирования: {NUM_ENCODING_QUBITS}  (3 поворота × 2 бита)")
    print()

    exact_summary = load_exact_summary_json(sequence, output_directory)
    encoding_validation = validate_encoding_against_exact(sequence, exact_summary)

    print("--- Шаг A: кодирование vs exact ---")
    print(f"  exact ground energy: {encoding_validation['exact_ground_energy']}")
    print(f"  лучший valid bitstring: {encoding_validation['encoding_best_valid_bitstring']}")
    print(f"  HP energy decoded: {encoding_validation['encoding_best_valid_cost']}")
    print(f"  H-H контактов: {encoding_validation['encoding_best_valid_hh_contacts']}")
    print(f"  bitstring'ов с exact HP energy: {encoding_validation['num_matching_exact']}")
    print(f"  примеры: {encoding_validation['matching_ground_bitstrings'][:6]}")
    if not encoding_validation["encoding_matches_exact"]:
        raise SystemExit("Кодирование не воспроизводит exact ground state — проверьте hp_encoding.py")
    print("  OK: кодирование согласовано с exact.")
    print()

    cost_hamiltonian = build_qaoa_cost_hamiltonian(sequence)
    print(f"--- Шаг B: QAOA cost Hamiltonian ---")
    print(f"  Pauli terms: {len(cost_hamiltonian.paulis)}")
    print()

    qaoa_runs: list[dict] = []
    for reps in args.reps:
        print(f"--- QAOA p={reps} ---")
        run_payload = run_qaoa_for_reps(
            cost_hamiltonian,
            reps=reps,
            max_iterations=args.maxiter,
            num_restarts=args.restarts,
        )
        qaoa_runs.append(run_payload)
        print(f"  eigenvalue estimate (⟨H⟩): {run_payload['qaoa_eigenvalue_estimate']:.6f}")
        print(f"  modal bitstring (Sampler): {run_payload['best_bitstring_q0_first']} → HP E={run_payload['decoded_hp_energy']}")
        if run_payload.get("best_in_final_state"):
            state_best = run_payload["best_in_final_state"]
            print(
                f"  best in final state: {state_best['bitstring_q0_first']} → "
                f"HP E={state_best['decoded_hp_energy']}  P={state_best['probability']:.4f}",
            )
        print(f"  positions (modal): {run_payload['decoded_positions']}")
        print()

    chart_path = output_directory / f"hp_{sequence.lower()}_qaoa_ideal.png"
    save_qaoa_comparison_chart(
        float(exact_summary["exact_ground_energy"]),
        qaoa_runs,
        chart_path,
    )

    summary_payload = {
        "sequence": sequence,
        "num_encoding_qubits": NUM_ENCODING_QUBITS,
        "exact_summary_path": f"hp_{sequence.lower()}_exact_summary.json",
        "encoding_validation": encoding_validation,
        "qaoa_runs": qaoa_runs,
    }
    json_path = output_directory / f"hp_{sequence.lower()}_qaoa_ideal.json"
    json_path.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"PNG: {chart_path}")
    print(f"JSON: {json_path}")


if __name__ == "__main__":
    main()
