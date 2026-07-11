"""
Кодирование HP-цепи на решётке в биты для QAOA (n=5 мономеров).

Симметрия вращения снимается фиксацией первого шага на Восток.
Три оставшихся шага (поворота) кодируются 2 битами каждый → 6 кубитов.

Биты поворота (q2k, q2k+1):
  00 — прямо (Forward)
  01 — направо (Right, по часовой)
  10 — налево (Left, против часовой)
  11 — недопустимо (штраф)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from qiskit.quantum_info import Operator, SparsePauliOp

from hp_lattice_exact import count_hh_contacts, hp_energy_from_contacts, validate_hp_sequence

# Индексы направлений: 0=E, 1=N, 2=W, 3=S; поворот CCW увеличивает индекс.
DIRECTION_VECTORS: tuple[tuple[int, int], ...] = (
    (1, 0),
    (0, 1),
    (-1, 0),
    (0, -1),
)

DEFAULT_HP_SEQUENCE = "HPPHH"
NUM_MONOMERS_FIVE = 5
NUM_TURN_STEPS = NUM_MONOMERS_FIVE - 2
NUM_ENCODING_QUBITS = NUM_TURN_STEPS * 2
INVALID_TURN_PENALTY = 10.0
SELF_INTERSECTION_PENALTY = 10.0


@dataclass(frozen=True)
class EncodedConformationResult:
    sequence: str
    bitstring_q0_first: str
    positions: tuple[tuple[int, int], ...]
    hh_contact_count: int
    hp_energy: float
    penalty_energy: float
    total_cost: float
    is_valid: bool


def apply_turn(direction_index: int, turn_code: tuple[int, int]) -> tuple[int, int]:
    if turn_code == (0, 0):
        return direction_index
    if turn_code == (0, 1):
        return (direction_index - 1) % 4
    if turn_code == (1, 0):
        return (direction_index + 1) % 4
    return direction_index


def decode_turn_pair(bit_a: int, bit_b: int) -> tuple[tuple[int, int], bool]:
    turn_code = (bit_a, bit_b)
    is_valid = turn_code != (1, 1)
    return turn_code, is_valid


def qiskit_bitstring_to_q0_first(measured_bitstring: str, num_qubits: int) -> str:
    """Qiskit: q0 — младший бит; в нашем декодере q0 — первый символ слева."""
    padded = measured_bitstring.zfill(num_qubits)
    return padded[::-1]


def decode_bitstring_to_conformation(
    bitstring_q0_first: str,
    sequence: str = DEFAULT_HP_SEQUENCE,
) -> EncodedConformationResult:
    if len(bitstring_q0_first) != NUM_ENCODING_QUBITS:
        raise ValueError(
            f"Ожидается {NUM_ENCODING_QUBITS} бит, получено {len(bitstring_q0_first)}",
        )
    sequence = validate_hp_sequence(sequence)

    penalty_energy = 0.0
    direction_index = 0
    positions: list[tuple[int, int]] = [(0, 0), (1, 0)]
    occupied_sites: set[tuple[int, int]] = {(0, 0), (1, 0)}

    for turn_index in range(NUM_TURN_STEPS):
        bit_a = int(bitstring_q0_first[2 * turn_index])
        bit_b = int(bitstring_q0_first[2 * turn_index + 1])
        turn_code, is_valid_turn = decode_turn_pair(bit_a, bit_b)
        if not is_valid_turn:
            penalty_energy += INVALID_TURN_PENALTY

        direction_index = apply_turn(direction_index, turn_code)
        direction_vector = DIRECTION_VECTORS[direction_index]
        candidate_position = (
            positions[-1][0] + direction_vector[0],
            positions[-1][1] + direction_vector[1],
        )
        if candidate_position in occupied_sites:
            penalty_energy += SELF_INTERSECTION_PENALTY
        occupied_sites.add(candidate_position)
        positions.append(candidate_position)

    positions_tuple = tuple(positions)
    hh_contact_count = count_hh_contacts(sequence, positions_tuple)
    hp_energy = float(hp_energy_from_contacts(hh_contact_count))
    total_cost = hp_energy + penalty_energy
    is_valid = penalty_energy == 0.0

    return EncodedConformationResult(
        sequence=sequence,
        bitstring_q0_first=bitstring_q0_first,
        positions=positions_tuple,
        hh_contact_count=hh_contact_count,
        hp_energy=hp_energy,
        penalty_energy=penalty_energy,
        total_cost=total_cost,
        is_valid=is_valid,
    )


def enumerate_all_encoded_costs(sequence: str = DEFAULT_HP_SEQUENCE) -> list[EncodedConformationResult]:
    all_results: list[EncodedConformationResult] = []
    for state_index in range(2**NUM_ENCODING_QUBITS):
        bitstring = format(state_index, f"0{NUM_ENCODING_QUBITS}b")
        all_results.append(decode_bitstring_to_conformation(bitstring, sequence))
    return all_results


def build_qaoa_cost_hamiltonian(sequence: str = DEFAULT_HP_SEQUENCE) -> SparsePauliOp:
    """
    Диагональный cost H в базисе Z: каждая bitstring → своё значение энергии.
    Для 6 кубитов — 64 состояния, разложение в Pauli Z через from_operator.
    """
    energy_by_state_index = np.zeros(2**NUM_ENCODING_QUBITS, dtype=np.float64)
    for state_index in range(2**NUM_ENCODING_QUBITS):
        bitstring = format(state_index, f"0{NUM_ENCODING_QUBITS}b")
        encoded = decode_bitstring_to_conformation(bitstring, sequence)
        energy_by_state_index[state_index] = encoded.total_cost

    diagonal_operator = Operator(np.diag(energy_by_state_index))
    return SparsePauliOp.from_operator(diagonal_operator)


def load_exact_summary_json(sequence: str, output_directory: Path) -> dict:
    summary_path = output_directory / f"hp_{sequence.lower()}_exact_summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(
            f"Нет {summary_path}. Сначала: python hp_lattice_exact.py --sequence {sequence}",
        )
    return json.loads(summary_path.read_text(encoding="utf-8"))


def validate_encoding_against_exact(
    sequence: str,
    exact_summary: dict,
) -> dict:
    """
    Сверка: минимум по 64 bitstring должен совпасть с exact ground energy.
    """
    all_encoded = enumerate_all_encoded_costs(sequence)
    valid_encoded = [row for row in all_encoded if row.is_valid]
    best_valid = min(valid_encoded, key=lambda row: row.total_cost)
    best_overall = min(all_encoded, key=lambda row: row.total_cost)

    exact_ground_energy = float(exact_summary["exact_ground_energy"])
    matching_ground_bitstrings = [
        row.bitstring_q0_first
        for row in valid_encoded
        if abs(row.hp_energy - exact_ground_energy) < 1e-9
    ]

    return {
        "exact_ground_energy": exact_ground_energy,
        "encoding_best_valid_cost": best_valid.total_cost,
        "encoding_best_valid_bitstring": best_valid.bitstring_q0_first,
        "encoding_best_valid_positions": [list(position) for position in best_valid.positions],
        "encoding_best_valid_hh_contacts": best_valid.hh_contact_count,
        "matching_ground_bitstrings": matching_ground_bitstrings,
        "num_valid_bitstrings": len(valid_encoded),
        "num_matching_exact": len(matching_ground_bitstrings),
        "encoding_matches_exact": len(matching_ground_bitstrings) > 0
        and abs(best_valid.hp_energy - exact_ground_energy) < 1e-9,
    }
