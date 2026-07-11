"""
Сборка ⟨H_el⟩ из counts, полученных вручную с платформы ОПКВ.

Пример:
  python vqe_h2_opkv_energy.py --manifest output/opkv_qasm/energy_uccsd/energy_manifest.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ibmq_experiment import configure_utf8_stdout


def pauli_expectation_from_measurement_counts(pauli_label: str, counts: dict[str, int]) -> float:
    total_shots = sum(counts.values())
    if total_shots <= 0:
        raise ValueError("Сумма counts должна быть > 0.")
    expectation_value = 0.0
    for bitstring, shot_count in counts.items():
        cleaned_bits = bitstring.replace(" ", "")
        if len(cleaned_bits) != len(pauli_label):
            raise ValueError(
                f"Длина bitstring '{bitstring}' ({len(cleaned_bits)}) "
                f"≠ число кубитов ({len(pauli_label)}).",
            )
        pauli_eigenvalue = 1.0
        for qubit_index, pauli_char in enumerate(pauli_label):
            measured_bit = int(cleaned_bits[qubit_index])
            if pauli_char == "I":
                continue
            if pauli_char in {"X", "Y", "Z"}:
                pauli_eigenvalue *= 1.0 if measured_bit == 0 else -1.0
            else:
                raise ValueError(f"Неизвестный символ Паули: {pauli_char}")
        expectation_value += pauli_eigenvalue * shot_count
    return expectation_value / total_shots


def load_counts_payload(counts_path: Path) -> dict[str, int]:
    payload = json.loads(counts_path.read_text(encoding="utf-8"))
    raw_counts = payload.get("counts", payload)
    if not isinstance(raw_counts, dict):
        raise ValueError(f"Ожидался dict counts в {counts_path}")
    return {str(key): int(value) for key, value in raw_counts.items()}


def compute_energy_from_manifest(
    manifest_path: Path,
    *,
    counts_subdirectory: Path | None = None,
) -> dict:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("mode") != "energy":
        raise ValueError("Manifest должен быть mode=energy (сначала vqe_h2_opkv_export --mode energy).")

    manifest_directory = manifest_path.parent
    counts_root_directory = manifest_directory
    if counts_subdirectory is not None:
        counts_root_directory = manifest_directory / counts_subdirectory
    group_results: list[dict] = []
    total_electronic_energy = 0.0

    for group_entry in manifest["groups"]:
        counts_filename = group_entry["counts_template_file"]
        counts_path = counts_root_directory / counts_filename
        counts_payload = json.loads(counts_path.read_text(encoding="utf-8"))
        counts = load_counts_payload(counts_path)
        opkv_backend = counts_payload.get("opkv_backend", "unknown")
        shots = sum(counts.values())

        group_expectation = 0.0
        term_details: list[dict] = []
        for term in group_entry["pauli_terms"]:
            label = term["label"]
            coefficient = float(term["coefficient"])
            term_expectation = pauli_expectation_from_measurement_counts(label, counts)
            weighted = coefficient * term_expectation
            group_expectation += weighted
            term_details.append(
                {
                    "pauli_label": label,
                    "coefficient": coefficient,
                    "expectation": term_expectation,
                    "weighted": weighted,
                }
            )

        total_electronic_energy += group_expectation
        group_results.append(
            {
                "group_id": group_entry["group_id"],
                "opkv_backend": opkv_backend,
                "shots": shots,
                "measurement_basis_pauli": group_entry["measurement_basis_pauli"],
                "group_contribution_hartree": group_expectation,
                "terms": term_details,
            }
        )

    exact_energy = manifest.get("exact_electronic_energy_hartree")
    error_milli_hartree = None
    if exact_energy is not None:
        error_milli_hartree = (total_electronic_energy - float(exact_energy)) * 1000.0

    return {
        "variant_key": manifest["variant_key"],
        "electronic_energy_hartree": total_electronic_energy,
        "exact_electronic_energy_hartree": exact_energy,
        "error_vs_exact_milli_hartree": error_milli_hartree,
        "groups": group_results,
    }


def parse_command_line() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="⟨H_el⟩ из counts ОПКВ.")
    parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="energy_manifest.json из vqe_h2_opkv_export.py",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Куда сохранить результат (по умолчанию рядом с manifest).",
    )
    return parser.parse_args()


def main() -> None:
    configure_utf8_stdout()
    args = parse_command_line()
    manifest_path = args.manifest.resolve()
    result_payload = compute_energy_from_manifest(manifest_path)

    print("=" * 72)
    print(f"ОПКВ → ⟨H_el⟩ для анзаца: {result_payload['variant_key']}")
    print("=" * 72)
    for group_row in result_payload["groups"]:
        print(
            f"  {group_row['group_id']}  backend={group_row['opkv_backend']}  "
            f"shots={group_row['shots']}  вклад={group_row['group_contribution_hartree']:+.8f} Ha",
        )
    print()
    print(f"⟨H_el⟩ = {result_payload['electronic_energy_hartree']:.10f} Ha")
    if result_payload["error_vs_exact_milli_hartree"] is not None:
        print(
            f"Точная E_el = {result_payload['exact_electronic_energy_hartree']:.10f} Ha, "
            f"ошибка = {result_payload['error_vs_exact_milli_hartree']:.4f} mHa",
        )

    output_json = args.output_json
    if output_json is None:
        output_json = manifest_path.parent / "opkv_energy_result.json"
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(result_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"JSON: {output_json}")


if __name__ == "__main__":
    main()
