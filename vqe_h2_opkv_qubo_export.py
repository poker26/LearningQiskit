"""
Экспорт minimal QUBO для smoke-теста ОПКВ (optimization / QUBO solvers).

Задача: 2-узловый QUBO с матрицей Q = [[0, -1], [-1, 0]] (MaxCut-подобная).
Минимум: energy_qubo = -2.0, spins_qubo = [1, 1] (битовая строка «11»).

Формат входа для solver'ов ОПКВ: файл **data.npy** (numpy.save матрицы Q).

Пример:
  python vqe_h2_opkv_qubo_export.py
  python vqe_h2_opkv_qubo_report.py
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import numpy as np

from ibmq_experiment import configure_utf8_stdout, ensure_output_directory


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIRECTORY = PROJECT_ROOT / "output" / "opkv_qasm"


def build_smoke_qubo_matrix() -> np.ndarray:
    return np.array([[0.0, -1.0], [-1.0, 0.0]], dtype=np.float64)


def serialize_qubo_matrix_to_npy_bytes(qubo_matrix: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, qubo_matrix)
    return buffer.getvalue()


def export_smoke_qubo_bundle(output_directory: Path) -> dict:
    output_directory.mkdir(parents=True, exist_ok=True)
    qubo_matrix = build_smoke_qubo_matrix()
    numpy_bytes = serialize_qubo_matrix_to_npy_bytes(qubo_matrix)

    npy_path = output_directory / "smoke_qubo_2node.npy"
    npy_path.write_bytes(numpy_bytes)

    manifest_payload = {
        "problem_id": "smoke_qubo_2node",
        "description": "2-node QUBO smoke for OPKV optimization backends",
        "matrix_shape": list(qubo_matrix.shape),
        "matrix_Q": qubo_matrix.tolist(),
        "expected_energy_qubo": -2.0,
        "expected_spins_qubo": [1, 1],
        "input_format": "numpy .npy via POST/PATCH /api/v1/files/ type=optimization, filename data.npy",
        "npy_file": npy_path.name,
        "notes_ru": (
            "JSON вместо .npy даёт ValueError «pickled object data» на scipy/QI solvers. "
            "SimBif явно требует путь *.npy."
        ),
    }
    manifest_path = output_directory / "smoke_qubo_manifest.json"
    manifest_path.write_text(json.dumps(manifest_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest_payload


def parse_command_line() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Экспорт minimal QUBO (.npy) для ОПКВ.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIRECTORY,
        help="Каталог для smoke_qubo_2node.npy и manifest.",
    )
    return parser.parse_args()


def main() -> None:
    configure_utf8_stdout()
    args = parse_command_line()
    output_directory = args.output_dir.resolve()
    ensure_output_directory()

    print("=" * 72)
    print("ОПКВ: экспорт minimal QUBO (2 nodes)")
    print("=" * 72)

    manifest_payload = export_smoke_qubo_bundle(output_directory)
    print(f"  NPY:  {output_directory / manifest_payload['npy_file']}")
    print(f"  JSON: {output_directory / 'smoke_qubo_manifest.json'}")
    print()
    print("  Ожидание на working backend: energy_qubo=-2.0, spins_qubo=[1, 1]")
    print("  python vqe_h2_opkv_qubo_report.py")


if __name__ == "__main__":
    main()
