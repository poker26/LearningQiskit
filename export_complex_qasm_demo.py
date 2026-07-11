"""
Экспорт «тяжёлой» OpenQASM 2 для вставки в IDE / ОПКВ.

Сейчас: HP HPPHH warm-start QAOA (6 qubits, p=3) + measure_all.

Пример:
  python export_complex_qasm_demo.py
  python export_complex_qasm_demo.py --reps 2 --maxiter 120
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import qiskit.qasm2 as qasm2
from qiskit import QuantumCircuit

from hp_encoding import DEFAULT_HP_SEQUENCE, build_qaoa_cost_hamiltonian
from hp_variational import build_measurement_circuit, run_warm_start_qaoa
from ibmq_experiment import configure_utf8_stdout


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_WARM_BITSTRING = "010100"
DEFAULT_OUTPUT_DIRECTORY = PROJECT_ROOT / "samples" / "qasm"


def flatten_circuit_for_qasm_export(measured_circuit: QuantumCircuit) -> QuantumCircuit:
    """Развернуть составные gate — удобнее для ОПКВ и простых парсеров."""
    return measured_circuit.decompose(reps=8)


def export_hp_warm_qaoa_qasm(
    *,
    warm_bitstring_q0_first: str,
    reps: int,
    max_iterations: int,
    output_directory: Path,
    flatten: bool,
) -> dict:
    output_directory.mkdir(parents=True, exist_ok=True)
    cost_hamiltonian = build_qaoa_cost_hamiltonian(DEFAULT_HP_SEQUENCE)
    variational_result, parameterized_circuit = run_warm_start_qaoa(
        cost_hamiltonian,
        warm_bitstring_q0_first=warm_bitstring_q0_first,
        reps=reps,
        max_iterations=max_iterations,
    )
    assert variational_result.optimal_parameters is not None
    measured_circuit = build_measurement_circuit(
        parameterized_circuit,
        variational_result.optimal_parameters,
    )
    measured_circuit.name = f"HP_warm_QAOA_{warm_bitstring_q0_first}_p{reps}_measure"

    export_circuit = flatten_circuit_for_qasm_export(measured_circuit) if flatten else measured_circuit
    suffix = "_flat" if flatten else ""
    qasm_text = qasm2.dumps(export_circuit)
    qasm_path = output_directory / f"hp_warm_qaoa_p{reps}_measure{suffix}.qasm"
    qasm_path.write_text(qasm_text, encoding="utf-8")

    manifest_payload = {
        "description": "HP HPPHH warm-start QAOA, bound optimal params, measure_all",
        "sequence": DEFAULT_HP_SEQUENCE,
        "warm_bitstring_q0_first": warm_bitstring_q0_first,
        "qaoa_reps": reps,
        "flattened_to_basis_gates": flatten,
        "num_qubits": export_circuit.num_qubits,
        "depth": export_circuit.depth(),
        "size": export_circuit.size(),
        "num_2q_gates": export_circuit.count_ops().get("cx", 0),
        "optimal_parameters": variational_result.optimal_parameters,
        "expectation_total_cost_ideal": variational_result.expectation_total_cost,
        "modal_bitstring_q0_first": variational_result.modal_bitstring_q0_first,
        "qasm_file": qasm_path.name,
        "opkv_hint": "Ideal Emulator / Qiskit Aer — ожидайте counts на 6-битных строках.",
    }
    manifest_path = output_directory / f"hp_warm_qaoa_p{reps}_measure_manifest.json"
    manifest_path.write_text(json.dumps(manifest_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest_payload


def parse_command_line() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Экспорт сложной OpenQASM 2 для dev-среды.")
    parser.add_argument("--warm-bitstring", default=DEFAULT_WARM_BITSTRING)
    parser.add_argument("--reps", type=int, default=3, help="Число слоёв QAOA p (глубина растёт с p).")
    parser.add_argument("--maxiter", type=int, default=150, help="COBYLA maxiter для подбора углов.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIRECTORY)
    parser.add_argument(
        "--flatten",
        action="store_true",
        help="Развернуть в cx/rz/rx/x (рекомендуется для ОПКВ).",
    )
    parser.add_argument(
        "--both-formats",
        action="store_true",
        help="Сохранить и compact (custom gates), и flat.",
    )
    return parser.parse_args()


def main() -> None:
    configure_utf8_stdout()
    args = parse_command_line()
    output_directory = args.output_dir.resolve()

    print("=" * 72)
    print("Экспорт complex QASM — HP warm QAOA")
    print("=" * 72)
    print(f"  sequence={DEFAULT_HP_SEQUENCE}  warm={args.warm_bitstring}  p={args.reps}")
    if not args.both_formats:
        print("  Оптимизация COBYLA (ideal) — займёт ~30–90 с...")
    print()

    if args.both_formats:
        print("  Оптимизация COBYLA (ideal) — займёт ~30–90 с...")
        print()
        cost_hamiltonian = build_qaoa_cost_hamiltonian(DEFAULT_HP_SEQUENCE)
        variational_result, parameterized_circuit = run_warm_start_qaoa(
            cost_hamiltonian,
            warm_bitstring_q0_first=args.warm_bitstring,
            reps=args.reps,
            max_iterations=args.maxiter,
        )
        assert variational_result.optimal_parameters is not None
        measured_circuit = build_measurement_circuit(
            parameterized_circuit,
            variational_result.optimal_parameters,
        )
        for flatten_flag in (False, True):
            label = "flat" if flatten_flag else "compact"
            export_circuit = (
                flatten_circuit_for_qasm_export(measured_circuit) if flatten_flag else measured_circuit
            )
            suffix = "_flat" if flatten_flag else ""
            qasm_path = output_directory / f"hp_warm_qaoa_p{args.reps}_measure{suffix}.qasm"
            qasm_path.write_text(qasm2.dumps(export_circuit), encoding="utf-8")
            print(
                f"--- {label} ---  {qasm_path.name}  depth={export_circuit.depth()}  "
                f"gates={export_circuit.size()}  cx={export_circuit.count_ops().get('cx', 0)}",
            )
        manifest_path = output_directory / f"hp_warm_qaoa_p{args.reps}_measure_manifest.json"
        manifest_path.write_text(
            json.dumps(
                {
                    "warm_bitstring_q0_first": args.warm_bitstring,
                    "qaoa_reps": args.reps,
                    "optimal_parameters": variational_result.optimal_parameters,
                    "files": [
                        f"hp_warm_qaoa_p{args.reps}_measure.qasm",
                        f"hp_warm_qaoa_p{args.reps}_measure_flat.qasm",
                    ],
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        return

    manifest_payload = export_hp_warm_qaoa_qasm(
        warm_bitstring_q0_first=args.warm_bitstring,
        reps=args.reps,
        max_iterations=args.maxiter,
        output_directory=output_directory,
        flatten=args.flatten,
    )

    print(f"  QASM: {output_directory / manifest_payload['qasm_file']}")
    print(f"  Manifest: {output_directory / f'hp_warm_qaoa_p{args.reps}_measure_manifest.json'}")
    print()
    print(
        f"  qubits={manifest_payload['num_qubits']}  depth={manifest_payload['depth']}  "
        f"gates={manifest_payload['size']}  2q={manifest_payload['num_2q_gates']}",
    )
    print(f"  ideal ⟨cost⟩={manifest_payload['expectation_total_cost_ideal']:.4f}")


if __name__ == "__main__":
    main()
