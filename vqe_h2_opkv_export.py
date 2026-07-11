"""
Экспорт OpenQASM 2 для ручного запуска на платформе ОПКВ (только веб, без API).

ОПКВ принимает QASM → вы запускаете в UI → сохраняете counts →
считаете энергию: python vqe_h2_opkv_energy.py --manifest ...

Режимы:
  --mode smoke     Hartree–Fock H₂ + measure (4 qubits)
  --mode minimal   1 кубит, X + measure — минимальный smoke
  --mode energy    5 QASM-файлов (группы commuting Паули) для оценки ⟨H_el⟩

Пример:
  python vqe_h2_opkv_export.py --mode smoke
  python vqe_h2_opkv_export.py --mode energy --variant uccsd
  python vqe_h2_opkv_export.py --mode energy --variant real_amplitudes
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import qiskit.qasm2 as qasm2
from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp

from h2_sto3g_jordan_wigner_hamiltonian import build_h2_sto3g_jordan_wigner_hamiltonian_builtin
from ibmq_experiment import configure_utf8_stdout
from vqe_h2_ansatz_compare import build_ansatz_variants, build_uccsd_ansatz_h2
from vqe_h2_sto3g import build_variational_ansatz_h2, exact_min_electronic_energy_hartree


def load_best_parameters(params_json: Path, variant_key: str) -> list[float]:
    payload = json.loads(params_json.read_text(encoding="utf-8"))
    if "variants" in payload:
        for variant in payload["variants"]:
            if variant["key"] == variant_key:
                return list(variant["best_parameters"])
        raise KeyError(f"Нет variant={variant_key} в {params_json}")
    if "best_parameters" in payload:
        return list(payload["best_parameters"])
    raise ValueError(f"В {params_json} нет best_parameters или variants")


def build_hartree_fock_smoke_circuit() -> QuantumCircuit:
    from qiskit_nature.second_q.circuit.library import HartreeFock
    from qiskit_nature.second_q.mappers import JordanWignerMapper

    mapper = JordanWignerMapper()
    hartree_fock = HartreeFock(2, (1, 1), mapper)
    circuit = QuantumCircuit(hartree_fock.num_qubits)
    circuit.compose(hartree_fock, inplace=True)
    circuit.measure_all()
    circuit.name = "H2_HF_smoke"
    return circuit


def pauli_string_to_measurement_rotations(circuit: QuantumCircuit, pauli_label: str) -> None:
    """Вращения в Z-бasis перед measure_all (qubit i ↔ символ i в label слева направо)."""
    num_qubits = len(pauli_label)
    for qubit_index in range(num_qubits):
        pauli_char = pauli_label[qubit_index]
        if pauli_char == "X":
            circuit.h(qubit_index)
        elif pauli_char == "Y":
            circuit.sdg(qubit_index)
            circuit.h(qubit_index)


def merged_pauli_basis_label(pauli_labels: list[str]) -> str:
    """Для qubit-wise commuting группы: на каждом кубите берём X/Y/Z, если есть, иначе I."""
    num_qubits = len(pauli_labels[0])
    merged_chars: list[str] = []
    for qubit_index in range(num_qubits):
        chosen_char = "I"
        for label in pauli_labels:
            char = label[qubit_index]
            if char != "I":
                chosen_char = char
                break
        merged_chars.append(chosen_char)
    return "".join(merged_chars)


def build_bound_ansatz_circuit(variant_key: str, parameter_vector: list[float]) -> QuantumCircuit:
    if variant_key == "real_amplitudes":
        ansatz = build_variational_ansatz_h2()
    elif variant_key == "uccsd":
        ansatz = build_uccsd_ansatz_h2(reps=1)
    else:
        raise ValueError(f"Неизвестный variant: {variant_key}")
    return ansatz.assign_parameters(parameter_vector)


def prepare_circuit_for_qasm_export(circuit: QuantumCircuit) -> QuantumCircuit:
    export_circuit = circuit.copy()
    export_circuit = export_circuit.decompose(reps=-1)
    try:
        export_circuit = export_circuit.decompose(reps=-1)
    except Exception:
        pass
    return export_circuit


def export_circuit_to_qasm2(circuit: QuantumCircuit, output_path: Path) -> None:
    export_ready = prepare_circuit_for_qasm_export(circuit)
    qasm_text = qasm2.dumps(export_ready)
    output_path.write_text(qasm_text, encoding="utf-8")


def export_smoke_bundle(output_directory: Path) -> Path:
    smoke_circuit = build_hartree_fock_smoke_circuit()
    qasm_path = output_directory / "smoke_hf_measure.qasm"
    export_circuit_to_qasm2(smoke_circuit, qasm_path)
    manifest = {
        "mode": "smoke",
        "description": (
            "Одна схема: Hartree–Fock для H₂ + measure_all. "
            "Проверка, что ОПКВ принимает QASM и возвращает counts."
        ),
        "qasm_file": qasm_path.name,
        "expected_note": "Для HF ожидайте доминирование одного битовая паттерна (зависит от endian UI).",
    }
    manifest_path = output_directory / "smoke_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest_path


def export_smoke_minimal_bundle(output_directory: Path) -> Path:
    qasm_path = output_directory / "smoke_minimal_x.qasm"
    qasm_path.write_text(
        'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[1];\ncreg c[1];\nx q[0];\nmeasure q[0] -> c[0];\n',
        encoding="utf-8",
    )
    manifest = {
        "mode": "smoke_minimal",
        "description": "1 кубит: X → measure. Самый простой детерминированный тест платформы.",
        "qasm_file": qasm_path.name,
        "expected_counts_ideal": {"1": "100% shots"},
        "expected_note": "Ideal Emulator: counts {'1': N}. Endian UI может показать иначе.",
    }
    manifest_path = output_directory / "smoke_minimal_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest_path


def export_energy_bundle(
    output_directory: Path,
    variant_key: str,
    parameter_vector: list[float],
    shots_recommendation: int,
) -> Path:
    qubit_hamiltonian = build_h2_sto3g_jordan_wigner_hamiltonian_builtin()
    exact_energy = exact_min_electronic_energy_hartree(qubit_hamiltonian)
    bound_ansatz = build_bound_ansatz_circuit(variant_key, parameter_vector)
    commuting_groups = qubit_hamiltonian.group_commuting(qubit_wise=True)

    group_entries: list[dict] = []
    for group_index, pauli_group in enumerate(commuting_groups):
        pauli_labels = [str(pauli) for pauli in pauli_group.paulis]
        coefficients = [float(value) for value in pauli_group.coeffs]
        basis_label = merged_pauli_basis_label(pauli_labels)

        measurement_circuit = QuantumCircuit(bound_ansatz.num_qubits)
        measurement_circuit.compose(bound_ansatz, inplace=True)
        pauli_string_to_measurement_rotations(measurement_circuit, basis_label)
        measurement_circuit.measure_all()
        measurement_circuit.name = f"H2_{variant_key}_group_{group_index:02d}"

        qasm_filename = f"group_{group_index:02d}.qasm"
        counts_template_filename = f"group_{group_index:02d}_counts.json"
        export_circuit_to_qasm2(measurement_circuit, output_directory / qasm_filename)

        counts_template = {
            "group_id": f"group_{group_index:02d}",
            "opkv_backend": "ЗАПОЛНИТЕ: Ideal Emulator / Aer IBM / ...",
            "shots": shots_recommendation,
            "counts": {"0000": 0, "0001": 0},
            "notes": "Замените counts на ответ из веб-UI ОПКВ. Формат ключей — как в UI.",
        }
        (output_directory / counts_template_filename).write_text(
            json.dumps(counts_template, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        group_entries.append(
            {
                "group_id": f"group_{group_index:02d}",
                "qasm_file": qasm_filename,
                "counts_template_file": counts_template_filename,
                "measurement_basis_pauli": basis_label,
                "pauli_terms": [
                    {"label": label, "coefficient": coeff}
                    for label, coeff in zip(pauli_labels, coefficients, strict=True)
                ],
            }
        )

    manifest = {
        "mode": "energy",
        "variant_key": variant_key,
        "num_parameters": len(parameter_vector),
        "best_parameters": parameter_vector,
        "exact_electronic_energy_hartree": exact_energy,
        "recommended_shots_per_group": shots_recommendation,
        "num_commuting_groups": len(group_entries),
        "instructions_ru": [
            "1. Для каждого group_XX.qasm: вставьте текст в ОПКВ, выберите эмулятор, запустите.",
            "2. Скопируйте counts в group_XX_counts.json (поле counts).",
            "3. python vqe_h2_opkv_energy.py --manifest <этот файл>",
        ],
        "groups": group_entries,
    }
    manifest_path = output_directory / "energy_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest_path


def parse_command_line() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Экспорт QASM 2 для ручного ОПКВ.")
    parser.add_argument(
        "--mode",
        choices=["smoke", "minimal", "energy"],
        default="smoke",
        help="smoke = HF H₂; minimal = 1 qubit X; energy = 5 групп Паули.",
    )
    parser.add_argument(
        "--variant",
        choices=["real_amplitudes", "uccsd"],
        default="uccsd",
        help="Анзац (только для mode=energy).",
    )
    parser.add_argument(
        "--params-json",
        type=Path,
        default=Path("output/vqe_h2_ansatz_compare.json"),
        help="JSON с best_parameters / variants.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output/opkv_qasm"),
        help="Каталог для .qasm и manifest.",
    )
    parser.add_argument(
        "--shots",
        type=int,
        default=4096,
        help="Рекомендуемое число shots (подсказка в manifest).",
    )
    return parser.parse_args()


def main() -> None:
    configure_utf8_stdout()
    args = parse_command_line()
    output_directory = args.output_dir.resolve()
    output_directory.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("ОПКВ: экспорт OpenQASM 2")
    print("=" * 72)
    print(
        "Автозапуск: python vqe_h2_opkv_run.py --manifest ... "
        "(нужны OPKV_USERNAME/OPKV_PASSWORD в .env).",
    )
    print()

    if args.mode == "smoke":
        manifest_path = export_smoke_bundle(output_directory)
        print("[smoke] Hartree–Fock H₂ (4 qubits):")
        print(f"  QASM: {output_directory / 'smoke_hf_measure.qasm'}")
        print(f"  Manifest: {manifest_path}")
        print()
        print("  python vqe_h2_opkv_run.py --mode smoke --backend \"Ideal Emulator\"")
        return

    if args.mode == "minimal":
        manifest_path = export_smoke_minimal_bundle(output_directory)
        print("[minimal] 1 кубит, X + measure:")
        print(f"  QASM: {output_directory / 'smoke_minimal_x.qasm'}")
        print(f"  Manifest: {manifest_path}")
        print()
        print("  python vqe_h2_opkv_run.py --mode minimal --backend \"Ideal Emulator\" --shots 1024")
        print("  Ожидание на Ideal: {\"1\": 1024}")
        return

    parameter_vector = load_best_parameters(args.params_json, args.variant)
    variant_label = args.variant
    bundle_directory = output_directory / f"energy_{variant_label}"
    bundle_directory.mkdir(parents=True, exist_ok=True)

    manifest_path = export_energy_bundle(
        bundle_directory,
        variant_key=variant_label,
        parameter_vector=parameter_vector,
        shots_recommendation=args.shots,
    )

    print(f"[energy] Анзац: {variant_label}, параметров: {len(parameter_vector)}")
    print(f"  Каталог: {bundle_directory}")
    print(f"  Групп Паули (отдельных QASM): 5")
    print(f"  Manifest: {manifest_path}")
    print()
    print("Автозапуск всех групп:")
    print(f"  python vqe_h2_opkv_run.py --manifest {manifest_path} --compute-energy")
    print()
    print("Ручной fallback (UI):")
    print("  1. Открыть group_XX.qasm в блокноте, скопировать всё.")
    print("  2. Вставить в поле QASM на ОПКВ.")
    print("  3. Выбрать эмулятор (начните с Ideal Emulator).")
    print("  4. Запустить, скопировать counts в group_XX_counts.json.")
    print("  5. Когда все 5 групп заполнены:")
    print(f"     python vqe_h2_opkv_energy.py --manifest {manifest_path}")


if __name__ == "__main__":
    main()
