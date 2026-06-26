"""
Учебное сравнение двух анзацев VQE для H₂ (STO-3G, Jordan–Wigner, 4 кубита):

  A) Hartree–Fock + RealAmplitudes  — «аппаратно-ориентированный» (HEA)
  B) Hartree–Fock + UCCSD           — «химически мотивированный» (unitary CC)

Оба минимизируют один и тот же электронный гамильtonian ⟨H_el⟩ на StatevectorEstimator.
IBM здесь не вызываем: цель — понять *зачем* разные анзацы и как это видно в цифрах.

Пример:
  python vqe_h2_ansatz_compare.py
  python vqe_h2_ansatz_compare.py --maxiter 120
"""

from __future__ import annotations

import argparse
import json
import warnings
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from qiskit.circuit import QuantumCircuit
from qiskit.primitives import StatevectorEstimator
from qiskit.transpiler import generate_preset_pass_manager
from qiskit_nature.second_q.circuit.library import HartreeFock, UCCSD
from qiskit_nature.second_q.mappers import JordanWignerMapper
from scipy.optimize import minimize

from h2_sto3g_jordan_wigner_hamiltonian import (
    H2_STO3G_EQUILIBRIUM_NUCLEAR_REPULSION_HARTREE,
    build_h2_sto3g_jordan_wigner_hamiltonian_builtin,
)
from ibmq_experiment import configure_utf8_stdout, ensure_output_directory, save_circuit_figure
from vqe_h2_sto3g import (
    build_variational_ansatz_h2,
    exact_min_electronic_energy_hartree,
    save_convergence_figure,
)


@dataclass(frozen=True)
class AnsatzVariant:
    key: str
    display_name: str
    pedagogical_role: str
    circuit: QuantumCircuit


@dataclass
class VqeIdealResult:
    best_electronic_energy_hartree: float
    best_parameters: list[float]
    expectation_history: list[float]
    optimizer_nfev: int
    optimizer_success: bool


def print_learning_step(step_number: int, title: str, body: str) -> None:
    print()
    print("=" * 72)
    print(f"ШАГ {step_number}. {title}")
    print("=" * 72)
    print(body.strip())
    print()


def build_uccsd_ansatz_h2(reps: int = 1) -> QuantumCircuit:
    """HF + UCCSD: кластерный оператор с одиночными и двойными возбуждениями."""
    jordan_wigner_mapper = JordanWignerMapper()
    hartree_fock_reference = HartreeFock(2, (1, 1), jordan_wigner_mapper)
    uccsd_ansatz = UCCSD(
        num_spatial_orbitals=2,
        num_particles=(1, 1),
        qubit_mapper=jordan_wigner_mapper,
        initial_state=hartree_fock_reference,
        reps=reps,
    )
    uccsd_ansatz.name = f"H2_STO3G_JW_HF_UCCSD_reps{reps}"
    return uccsd_ansatz


def build_ansatz_variants(uccsd_reps: int) -> list[AnsatzVariant]:
    real_amplitudes_circuit = build_variational_ansatz_h2()
    real_amplitudes_circuit.name = "H2_STO3G_JW_HF_RealAmplitudes"
    uccsd_circuit = build_uccsd_ansatz_h2(reps=uccsd_reps)
    return [
        AnsatzVariant(
            key="real_amplitudes",
            display_name="HF + RealAmplitudes (linear, reps=3)",
            pedagogical_role=(
                "Hardware-efficient ansatz (HEA): слои Ry/Rz и CNOT по линии. "
                "Много свободных углов, слабо привязан к «химии» возбуждений, "
                "зато привычен для NISQ и transpile."
            ),
            circuit=real_amplitudes_circuit,
        ),
        AnsatzVariant(
            key="uccsd",
            display_name=f"HF + UCCSD (singles+doubles, reps={uccsd_reps})",
            pedagogical_role=(
                "Unitary Coupled Cluster: состояние e^(T−T†)|HF⟩, где T — сумма "
                "операторов возбуждения (single + double). Для H₂ в минимальном базисе "
                "остаётся мало значимых возбуждений → мало параметров, но сильная связь "
                "с электронной структурой."
            ),
            circuit=uccsd_circuit,
        ),
    ]


def count_two_qubit_gates(circuit: QuantumCircuit) -> int:
    two_qubit_gate_names = {"cx", "cz", "ecr", "rxx", "ryy", "rzz", "swap"}
    return sum(1 for instruction in circuit.data if instruction.operation.name in two_qubit_gate_names)


def analyze_transpiled_circuit_metrics(
    logical_circuit: QuantumCircuit,
    bound_parameters: list[float],
) -> dict:
    from qiskit.providers.fake_provider import GenericBackendV2

    fake_four_qubit_backend = GenericBackendV2(num_qubits=4)
    pass_manager = generate_preset_pass_manager(
        optimization_level=1,
        target=fake_four_qubit_backend.target,
    )
    bound_circuit = logical_circuit.assign_parameters(bound_parameters)
    decomposed_circuit = bound_circuit.decompose(reps=-1)
    transpiled_circuit = pass_manager.run(bound_circuit)
    return {
        "logical_depth_decomposed": decomposed_circuit.depth(),
        "logical_two_qubit_gates_decomposed": count_two_qubit_gates(decomposed_circuit),
        "transpiled_depth": transpiled_circuit.depth(),
        "transpiled_two_qubit_gates": count_two_qubit_gates(transpiled_circuit),
        "transpiled_total_gates": len(transpiled_circuit.data),
    }


def run_ideal_vqe_for_ansatz(
    ansatz_circuit: QuantumCircuit,
    qubit_hamiltonian,
    maxiter: int,
) -> VqeIdealResult:
    statevector_estimator = StatevectorEstimator()
    expectation_history: list[float] = []

    def objective_expectation_value(parameter_vector: list[float]) -> float:
        bound_circuit = ansatz_circuit.assign_parameters(parameter_vector)
        job_result = statevector_estimator.run([(bound_circuit, qubit_hamiltonian)]).result()
        energy_hartree = float(np.asarray(job_result[0].data.evs).reshape(-1)[0])
        expectation_history.append(energy_hartree)
        return energy_hartree

    initial_parameters = [0.0] * ansatz_circuit.num_parameters
    optimization_result = minimize(
        objective_expectation_value,
        initial_parameters,
        method="COBYLA",
        options={"maxiter": maxiter},
    )
    return VqeIdealResult(
        best_electronic_energy_hartree=float(optimization_result.fun),
        best_parameters=list(np.asarray(optimization_result.x, dtype=float)),
        expectation_history=expectation_history,
        optimizer_nfev=int(optimization_result.nfev),
        optimizer_success=bool(optimization_result.success),
    )


def save_side_by_side_convergence_figure(
    real_amplitudes_history: list[float],
    uccsd_history: list[float],
    exact_electronic_energy: float,
    output_path: Path,
) -> None:
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False
    figure, axis = plt.subplots(figsize=(9, 4.8))
    real_amplitudes_running_minimum = np.minimum.accumulate(np.array(real_amplitudes_history))
    uccsd_running_minimum = np.minimum.accumulate(np.array(uccsd_history))
    axis.plot(
        np.arange(1, len(real_amplitudes_history) + 1),
        real_amplitudes_running_minimum,
        label="HF + RealAmplitudes (лучший минимум)",
        linewidth=2,
    )
    axis.plot(
        np.arange(1, len(uccsd_history) + 1),
        uccsd_running_minimum,
        label="HF + UCCSD (лучший минимум)",
        linewidth=2,
    )
    axis.axhline(
        exact_electronic_energy,
        color="#C44E52",
        linestyle="--",
        label=rf"точн. $E_\mathrm{{el}}$: {exact_electronic_energy:.6f} Ha",
    )
    axis.set_xlabel("Номер вызова целевой функции")
    axis.set_ylabel(r"$\langle H_\mathrm{el}\rangle$ (Hartree)")
    axis.set_title("H₂ VQE: сходимость двух анзацев (ideal Statevector)", fontweight="bold")
    axis.legend(fontsize=8)
    axis.grid(True, alpha=0.3)
    figure.subplots_adjust(left=0.1, right=0.98, top=0.9, bottom=0.12)
    figure.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def parse_command_line() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Учебное сравнение RealAmplitudes vs UCCSD для H₂ VQE.")
    parser.add_argument("--maxiter", type=int, default=200, help="COBYLA maxiter для каждого анзаца.")
    parser.add_argument("--uccsd-reps", type=int, default=1, help="Повторы UCCSD (обычно 1 для H₂).")
    return parser.parse_args()


def main() -> None:
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    configure_utf8_stdout()
    command_line_arguments = parse_command_line()
    project_root = Path(__file__).resolve().parent
    output_directory = ensure_output_directory(project_root)

    print_learning_step(
        1,
        "Один и тот же гамильtonian для честного сравнения",
        """
Молекula H₂, базис STO-3G, отображение Jordan–Wigner → 4 кубита.
Минимизируем электронную энергию ⟨H_el⟩ (без ядерного отталкивания E_nuc).
Оба анзаца решают *одну и ту же* задачу; меняется только форма пробного состояния |ψ(θ)⟩.
        """,
    )
    qubit_hamiltonian = build_h2_sto3g_jordan_wigner_hamiltonian_builtin()
    exact_electronic_energy = exact_min_electronic_energy_hartree(qubit_hamiltonian)
    print(f"Число слагаемых Паули в H_el: {len(qubit_hamiltonian)}")
    print(f"Точная E_el (диагонализация 2^4 матрицы): {exact_electronic_energy:.10f} Ha")

    print_learning_step(
        2,
        "Зачем Hartree–Fock в начале обоих анзацев",
        """
|HF⟩ — простое приближение: электроны по одному на спин-орбital без корреляции.
Оба анзаца строят состояние как U(θ)|HF⟩: сначала HF, затем *унитарная* коррекция U(θ).
Разница только в том, *как* parametrizован U: «слои Ry/CNOT» vs «экспоненты кластерного T».
        """,
    )

    ansatz_variants = build_ansatz_variants(uccsd_reps=command_line_arguments.uccsd_reps)

    print_learning_step(
        3,
        "Два типа анзаца — интуиция",
        """
RealAmplitudes: универсальная «лестница» вращений и запутываний — как гибкий конструктор.
UCCSD: каждый параметр привязан к конкретному fermionic excitation (single/double);
для H₂ в малом базисе их мало (ожидаем ~3 параметра против 16 у RealAmplitudes).
        """,
    )

    comparison_rows: list[dict] = []
    vqe_results_by_key: dict[str, VqeIdealResult] = {}

    for variant in ansatz_variants:
        print(f"--- {variant.display_name} ---")
        print(variant.pedagogical_role)
        print(f"Число параметров θ: {variant.circuit.num_parameters}")
        circuit_png = output_directory / f"vqe_h2_ansatz_{variant.key}.png"
        save_circuit_figure(variant.circuit, circuit_png, fold=44)
        print(f"Схема (логическая): {circuit_png}")

        vqe_result = run_ideal_vqe_for_ansatz(
            variant.circuit,
            qubit_hamiltonian,
            command_line_arguments.maxiter,
        )
        vqe_results_by_key[variant.key] = vqe_result
        error_milli_hartree = (vqe_result.best_electronic_energy_hartree - exact_electronic_energy) * 1000.0
        per_variant_convergence_png = output_directory / f"vqe_h2_ansatz_{variant.key}_convergence.png"
        save_convergence_figure(
            vqe_result.expectation_history,
            exact_electronic_energy,
            H2_STO3G_EQUILIBRIUM_NUCLEAR_REPULSION_HARTREE,
            per_variant_convergence_png,
        )
        print(
            f"VQE (ideal): ⟨H_el⟩ = {vqe_result.best_electronic_energy_hartree:.10f} Ha, "
            f"ошибка = {error_milli_hartree:.4f} mHa, nfev={vqe_result.optimizer_nfev}, "
            f"success={vqe_result.optimizer_success}",
        )
        print(f"График сходимости: {per_variant_convergence_png}")

        comparison_rows.append(
            {
                "key": variant.key,
                "display_name": variant.display_name,
                "num_parameters": variant.circuit.num_parameters,
                "best_electronic_energy_hartree": vqe_result.best_electronic_energy_hartree,
                "error_vs_exact_milli_hartree": error_milli_hartree,
                "optimizer_nfev": vqe_result.optimizer_nfev,
                "optimizer_success": vqe_result.optimizer_success,
                "best_parameters": vqe_result.best_parameters,
                "circuit_png": str(circuit_png),
                "convergence_png": str(per_variant_convergence_png),
            }
        )

    print_learning_step(
        4,
        "VQE на идеальном симуляторе (StatevectorEstimator)",
        f"""
Для *каждого* анзаца отдельно: COBYLA, maxiter={command_line_arguments.maxiter}.
Важно: параметры θ одного анзаца *нельзя* переносить в другой — разная геометрия U(θ).
Цель шага: увидеть, насколько каждый класс состояний может приблизить exact E_el *без шума*.
        """,
    )

    combined_convergence_png = output_directory / "vqe_h2_ansatz_compare_convergence.png"
    save_side_by_side_convergence_figure(
        vqe_results_by_key["real_amplitudes"].expectation_history,
        vqe_results_by_key["uccsd"].expectation_history,
        exact_electronic_energy,
        combined_convergence_png,
    )
    print(f"Общий график сходимости: {combined_convergence_png}")

    print_learning_step(
        5,
        "Transpile на учебном 4-кубитном fake backend",
        """
Локально: generate_preset_pass_manager (opt=1), как в noisy pipeline.
Смотрим глубину и число 2Q-ворот *в лучшей точке θ* после VQE.
Учебный вывод: «химически точный» UCC может быть короче логически, но на железе
важен итог после transpile — его мы здесь только прикидываем.
        """,
    )

    for variant in ansatz_variants:
        transpile_metrics = analyze_transpiled_circuit_metrics(
            variant.circuit,
            vqe_results_by_key[variant.key].best_parameters,
        )
        for row in comparison_rows:
            if row["key"] == variant.key:
                row["transpile_metrics_fake_4q"] = transpile_metrics
        print(f"[{variant.key}] после transpile (fake 4q): {transpile_metrics}")

    real_row = next(row for row in comparison_rows if row["key"] == "real_amplitudes")
    ucc_row = next(row for row in comparison_rows if row["key"] == "uccsd")

    print_learning_step(
        6,
        "Как читать итог (учебно, без гонки за рекордом)",
        f"""
Точная E_el:     {exact_electronic_energy:.6f} Ha
RealAmplitudes:  {real_row['best_electronic_energy_hartree']:.6f} Ha
                 (ошибка {real_row['error_vs_exact_milli_hartree']:.2f} mHa, {real_row['num_parameters']} параметров)
UCCSD:           {ucc_row['best_electronic_energy_hartree']:.6f} Ha
                 (ошибка {ucc_row['error_vs_exact_milli_hartree']:.4f} mHa, {ucc_row['num_parameters']} параметров)

RealAmplitudes — универсальный конструктор: много параметров, на ideal может не дойти до exact.
UCCSD — химия в параметрах: для H₂ мало возбуждений, на ideal часто почти exact.
На реальном чипе победитель неочевиден; здесь мы учимся на идеале.
        """,
    )

    summary_payload = {
        "exact_electronic_energy_hartree": exact_electronic_energy,
        "maxiter": command_line_arguments.maxiter,
        "variants": comparison_rows,
        "combined_convergence_png": str(combined_convergence_png),
    }
    summary_path = output_directory / "vqe_h2_ansatz_compare.json"
    summary_path.write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Сводка JSON: {summary_path}")


if __name__ == "__main__":
    main()
