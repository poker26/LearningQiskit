"""
Вариационные алгоритмы для HP HPPHH: QAOA, warm-start QAOA, VQE RealAmplitudes.

Общие метрики для ideal (statevector) и sampling (noisy / IBM).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import RealAmplitudes
from qiskit.primitives import StatevectorSampler
from qiskit.quantum_info import SparsePauliOp
from qiskit_algorithms import QAOA, SamplingVQE
from qiskit_algorithms.optimizers import COBYLA

from hp_encoding import (
    DEFAULT_HP_SEQUENCE,
    NUM_ENCODING_QUBITS,
    decode_bitstring_to_conformation,
    qiskit_bitstring_to_q0_first,
)


@dataclass(frozen=True)
class HpVariationalRunResult:
    ansatz_label: str
    stage: str
    expectation_total_cost: float | None
    modal_hp_energy: float
    modal_bitstring_q0_first: str
    best_in_sample_hp_energy: float
    best_in_sample_bitstring_q0_first: str
    best_in_sample_probability: float | None
    ground_state_shot_fraction: float | None
    optimal_parameters: list[float] | None
    reps: int | None
    extra: dict[str, Any]


def extract_best_from_eigenstate(eigenstate: dict) -> dict | None:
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


def normalize_qiskit_count_bitstring(raw_key: str, num_qubits: int) -> str:
    """Aer/IBM counts могут содержать пробелы или лишние классические биты."""
    token = str(raw_key).split()[0]
    if len(token) > num_qubits:
        token = token[-num_qubits:]
    return token.zfill(num_qubits)


def analyze_measurement_counts(
    counts: dict[str, int],
    *,
    sequence: str = DEFAULT_HP_SEQUENCE,
    exact_ground_energy: float = -1.0,
) -> dict[str, Any]:
    total_shots = sum(int(value) for value in counts.values())
    if total_shots <= 0:
        raise ValueError("Пустые counts.")

    expectation_total_cost = 0.0
    ground_state_shots = 0
    best_hp_energy: float | None = None
    best_bitstring_q0_first = ""
    raw_modal_key = max(counts, key=counts.get)
    modal_bitstring_qiskit = normalize_qiskit_count_bitstring(raw_modal_key, NUM_ENCODING_QUBITS)
    modal_bitstring_q0_first = qiskit_bitstring_to_q0_first(
        modal_bitstring_qiskit,
        NUM_ENCODING_QUBITS,
    )
    modal_decoded = decode_bitstring_to_conformation(modal_bitstring_q0_first, sequence)

    for raw_bitstring_key, shot_count in counts.items():
        bitstring_qiskit = normalize_qiskit_count_bitstring(raw_bitstring_key, NUM_ENCODING_QUBITS)
        bitstring_q0_first = qiskit_bitstring_to_q0_first(bitstring_qiskit, NUM_ENCODING_QUBITS)
        decoded = decode_bitstring_to_conformation(bitstring_q0_first, sequence)
        shot_fraction = int(shot_count) / total_shots
        expectation_total_cost += decoded.total_cost * shot_fraction
        if abs(decoded.hp_energy - exact_ground_energy) < 1e-9:
            ground_state_shots += int(shot_count)
        if best_hp_energy is None or decoded.hp_energy < best_hp_energy:
            best_hp_energy = decoded.hp_energy
            best_bitstring_q0_first = bitstring_q0_first

    best_probability = 0.0
    for raw_bitstring_key, shot_count in counts.items():
        bitstring_qiskit = normalize_qiskit_count_bitstring(raw_bitstring_key, NUM_ENCODING_QUBITS)
        if qiskit_bitstring_to_q0_first(bitstring_qiskit, NUM_ENCODING_QUBITS) == best_bitstring_q0_first:
            best_probability += int(shot_count) / total_shots

    return {
        "total_shots": total_shots,
        "expectation_total_cost": expectation_total_cost,
        "modal_bitstring_q0_first": modal_bitstring_q0_first,
        "modal_hp_energy": modal_decoded.hp_energy,
        "modal_total_cost": modal_decoded.total_cost,
        "best_in_sample_bitstring_q0_first": best_bitstring_q0_first,
        "best_in_sample_hp_energy": float(best_hp_energy if best_hp_energy is not None else 0.0),
        "best_in_sample_probability": best_probability,
        "ground_state_shot_fraction": ground_state_shots / total_shots,
    }


def bitstring_q0_first_to_qiskit(bitstring_q0_first: str) -> str:
    return bitstring_q0_first[::-1]


def build_ground_state_initial_circuit(
    bitstring_q0_first: str,
    num_qubits: int = NUM_ENCODING_QUBITS,
) -> QuantumCircuit:
    initial_circuit = QuantumCircuit(num_qubits)
    for qubit_index, bit_character in enumerate(bitstring_q0_first):
        if bit_character == "1":
            initial_circuit.x(qubit_index)
    return initial_circuit


def build_measurement_circuit(parameterized_circuit: QuantumCircuit, parameter_vector: list[float]) -> QuantumCircuit:
    bound_circuit = parameterized_circuit.assign_parameters(parameter_vector)
    measured_circuit = bound_circuit.copy()
    measured_circuit.measure_all()
    return measured_circuit


def ground_state_probability_from_eigenstate(
    eigenstate: dict,
    *,
    exact_ground_energy: float = -1.0,
) -> float:
    ground_probability = 0.0
    for bitstring_key, amplitude in eigenstate.items():
        probability = float(abs(amplitude) ** 2)
        if probability < 1e-12:
            continue
        bitstring_q0_first = qiskit_bitstring_to_q0_first(str(bitstring_key), NUM_ENCODING_QUBITS)
        decoded = decode_bitstring_to_conformation(bitstring_q0_first)
        if abs(decoded.hp_energy - exact_ground_energy) < 1e-9:
            ground_probability += probability
    return ground_probability


def _result_from_qaoa_like(
    *,
    ansatz_label: str,
    stage: str,
    qaoa_result,
    sequence: str,
    reps: int | None,
) -> HpVariationalRunResult:
    measured_bitstring_qiskit = str(qaoa_result.best_measurement["bitstring"])
    modal_bitstring_q0_first = qiskit_bitstring_to_q0_first(
        measured_bitstring_qiskit,
        NUM_ENCODING_QUBITS,
    )
    modal_decoded = decode_bitstring_to_conformation(modal_bitstring_q0_first, sequence)
    best_in_state = extract_best_from_eigenstate(qaoa_result.eigenstate)
    ground_probability = ground_state_probability_from_eigenstate(qaoa_result.eigenstate)

    return HpVariationalRunResult(
        ansatz_label=ansatz_label,
        stage=stage,
        expectation_total_cost=float(qaoa_result.eigenvalue.real),
        modal_hp_energy=modal_decoded.hp_energy,
        modal_bitstring_q0_first=modal_bitstring_q0_first,
        best_in_sample_hp_energy=(
            best_in_state["decoded_hp_energy"] if best_in_state else modal_decoded.hp_energy
        ),
        best_in_sample_bitstring_q0_first=(
            best_in_state["bitstring_q0_first"] if best_in_state else modal_bitstring_q0_first
        ),
        best_in_sample_probability=(
            best_in_state["probability"] if best_in_state else float(qaoa_result.best_measurement.get("probability", 0))
        ),
        ground_state_shot_fraction=ground_probability,
        optimal_parameters=list(np.asarray(qaoa_result.optimal_point, dtype=float)),
        reps=reps,
        extra={
            "modal_total_cost": modal_decoded.total_cost,
            "best_in_state": best_in_state,
            "optimizer_evaluations": qaoa_result.optimizer_evals,
        },
    )


def run_standard_qaoa(
    cost_hamiltonian: SparsePauliOp,
    *,
    sequence: str = DEFAULT_HP_SEQUENCE,
    reps: int = 3,
    max_iterations: int = 250,
    num_restarts: int = 5,
) -> tuple[HpVariationalRunResult, QuantumCircuit]:
    sampler = StatevectorSampler()
    optimizer = COBYLA(maxiter=max_iterations)
    best_result = None
    best_qaoa_result = None
    best_selection_key: tuple | None = None

    for restart_index in range(num_restarts):
        initial_point = None
        if restart_index > 0:
            random_generator = np.random.default_rng(restart_index)
            initial_point = random_generator.random(2 * reps) * 2 * np.pi

        qaoa_solver = QAOA(sampler, optimizer, reps=reps, initial_point=initial_point)
        qaoa_result = qaoa_solver.compute_minimum_eigenvalue(cost_hamiltonian)
        run_result = _result_from_qaoa_like(
            ansatz_label=f"QAOA_X_mixer_p{reps}",
            stage="ideal",
            qaoa_result=qaoa_result,
            sequence=sequence,
            reps=reps,
        )
        selection_key = (run_result.best_in_sample_hp_energy, -run_result.expectation_total_cost)
        if best_result is None or selection_key < best_selection_key:
            best_result = run_result
            best_qaoa_result = qaoa_result
            best_selection_key = selection_key

    assert best_result is not None and best_qaoa_result is not None
    return best_result, best_qaoa_result.optimal_circuit


def run_warm_start_qaoa(
    cost_hamiltonian: SparsePauliOp,
    *,
    warm_bitstring_q0_first: str,
    sequence: str = DEFAULT_HP_SEQUENCE,
    reps: int = 2,
    max_iterations: int = 200,
) -> tuple[HpVariationalRunResult, QuantumCircuit]:
    sampler = StatevectorSampler()
    optimizer = COBYLA(maxiter=max_iterations)
    initial_state = build_ground_state_initial_circuit(warm_bitstring_q0_first)
    qaoa_solver = QAOA(
        sampler,
        optimizer,
        reps=reps,
        initial_state=initial_state,
    )
    qaoa_result = qaoa_solver.compute_minimum_eigenvalue(cost_hamiltonian)
    run_result = _result_from_qaoa_like(
        ansatz_label=f"QAOA_warm_{warm_bitstring_q0_first}_p{reps}",
        stage="ideal",
        qaoa_result=qaoa_result,
        sequence=sequence,
        reps=reps,
    )
    return run_result, qaoa_result.optimal_circuit


def run_vqe_real_amplitudes(
    cost_hamiltonian: SparsePauliOp,
    *,
    sequence: str = DEFAULT_HP_SEQUENCE,
    ansatz_reps: int = 3,
    max_iterations: int = 300,
) -> tuple[HpVariationalRunResult, QuantumCircuit]:
    sampler = StatevectorSampler()
    optimizer = COBYLA(maxiter=max_iterations)
    ansatz_circuit = RealAmplitudes(NUM_ENCODING_QUBITS, reps=ansatz_reps, entanglement="linear")
    vqe_solver = SamplingVQE(sampler, ansatz_circuit, optimizer)
    vqe_result = vqe_solver.compute_minimum_eigenvalue(cost_hamiltonian)
    run_result = _result_from_qaoa_like(
        ansatz_label=f"VQE_RealAmplitudes_r{ansatz_reps}",
        stage="ideal",
        qaoa_result=vqe_result,
        sequence=sequence,
        reps=ansatz_reps,
    )
    return run_result, vqe_result.optimal_circuit


def result_from_sampling_counts(
    *,
    ansatz_label: str,
    stage: str,
    counts: dict[str, int],
    sequence: str,
    exact_ground_energy: float,
    optimal_parameters: list[float] | None = None,
) -> HpVariationalRunResult:
    analysis = analyze_measurement_counts(
        counts,
        sequence=sequence,
        exact_ground_energy=exact_ground_energy,
    )
    return HpVariationalRunResult(
        ansatz_label=ansatz_label,
        stage=stage,
        expectation_total_cost=analysis["expectation_total_cost"],
        modal_hp_energy=analysis["modal_hp_energy"],
        modal_bitstring_q0_first=analysis["modal_bitstring_q0_first"],
        best_in_sample_hp_energy=analysis["best_in_sample_hp_energy"],
        best_in_sample_bitstring_q0_first=analysis["best_in_sample_bitstring_q0_first"],
        best_in_sample_probability=analysis["best_in_sample_probability"],
        ground_state_shot_fraction=analysis["ground_state_shot_fraction"],
        optimal_parameters=optimal_parameters,
        reps=None,
        extra=analysis,
    )


def variational_result_to_dict(result: HpVariationalRunResult) -> dict[str, Any]:
    return {
        "ansatz_label": result.ansatz_label,
        "stage": result.stage,
        "expectation_total_cost": result.expectation_total_cost,
        "modal_hp_energy": result.modal_hp_energy,
        "modal_bitstring_q0_first": result.modal_bitstring_q0_first,
        "best_in_sample_hp_energy": result.best_in_sample_hp_energy,
        "best_in_sample_bitstring_q0_first": result.best_in_sample_bitstring_q0_first,
        "best_in_sample_probability": result.best_in_sample_probability,
        "ground_state_shot_fraction": result.ground_state_shot_fraction,
        "reps": result.reps,
        "extra": result.extra,
    }
