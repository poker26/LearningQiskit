"""
Эталон для QUBO: энергия, перебор ground state, генерация spin-glass.
"""

from __future__ import annotations

import itertools

import numpy as np


def compute_qubo_energy(qubo_matrix: np.ndarray, binary_vector: list[int] | np.ndarray) -> float:
    """Энергия x^T Q x для бинарного x ∈ {0,1}^n (как в OPKV: spins_qubo)."""
    vector = np.asarray(binary_vector, dtype=np.float64)
    return float(vector @ qubo_matrix @ vector)


def brute_force_qubo_ground_state(qubo_matrix: np.ndarray) -> tuple[float, list[int], list[list[int]]]:
    """
    Точный минимум полным перебором (2^n). Возвращает:
    (min_energy, one_best_binary_vector, all_best_vectors).
    """
    num_variables = qubo_matrix.shape[0]
    if num_variables > 20:
        raise ValueError(f"Перебор для n={num_variables} слишком велик (лимит 20).")

    best_energy = float("inf")
    best_vectors: list[list[int]] = []

    for bits in itertools.product((0, 1), repeat=num_variables):
        binary_vector = list(bits)
        energy_value = compute_qubo_energy(qubo_matrix, binary_vector)
        if energy_value < best_energy - 1e-12:
            best_energy = energy_value
            best_vectors = [binary_vector]
        elif abs(energy_value - best_energy) <= 1e-12:
            best_vectors.append(binary_vector)

    if not best_vectors:
        raise RuntimeError("Не найден ground state.")
    return best_energy, best_vectors[0], best_vectors


def generate_spin_glass_qubo(num_variables: int, random_seed: int) -> np.ndarray:
    """
    Случайный симметричный spin-glass Q (нулевая диагональ).
    Нетривиальнее 2×2 MaxCut — несколько локальных минимумов для эвристик.
    """
    if num_variables < 2:
        raise ValueError("num_variables должно быть ≥ 2.")

    random_generator = np.random.default_rng(random_seed)
    off_diagonal = random_generator.uniform(-1.0, 1.0, size=(num_variables, num_variables))
    qubo_matrix = (off_diagonal + off_diagonal.T) / 2.0
    np.fill_diagonal(qubo_matrix, 0.0)
    return qubo_matrix.astype(np.float64)


def spins_match_modulo_degeneracy(
    candidate_spins: list[int],
    ground_energy: float,
    all_ground_vectors: list[list[int]],
    qubo_matrix: np.ndarray,
) -> bool:
    candidate_energy = compute_qubo_energy(qubo_matrix, candidate_spins)
    if abs(candidate_energy - ground_energy) > 1e-5:
        return False
    for ground_vector in all_ground_vectors:
        if list(candidate_spins) == list(ground_vector):
            return True
    return False
