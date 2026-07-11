"""
Сравнение QUBO Solver (scipy) vs SimBif на ОПКВ — spin-glass + эталон перебором.

Пример:
  python vqe_h2_opkv_qubo_compare.py --num-variables 5 --seed 42
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ibmq_experiment import configure_utf8_stdout, load_dotenv_from_project
from opkv.http_client import build_http_client_from_environment
from opkv.parser_prototype import resolve_opkv_base_url
from opkv.qubo_reference import (
    brute_force_qubo_ground_state,
    compute_qubo_energy,
    generate_spin_glass_qubo,
    spins_match_modulo_degeneracy,
)

COMPARE_BACKENDS: tuple[str, ...] = (
    "QUBO Solver (scipy)",
    "SimBif",
)

ENERGY_TOLERANCE = 1e-4


def serialize_qubo_matrix_to_npy_bytes(qubo_matrix: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, qubo_matrix)
    return buffer.getvalue()


def local_scipy_qubo_reference(qubo_matrix: np.ndarray) -> dict:
    ground_energy, ground_spins, _all_ground_vectors = brute_force_qubo_ground_state(qubo_matrix)
    return {
        "source": "local_brute_force",
        "energy_qubo": ground_energy,
        "spins_qubo": ground_spins,
    }


def compare_solver_rows(
    *,
    qubo_matrix: np.ndarray,
    ground_energy: float,
    all_ground_vectors: list[list[int]],
    opkv_rows: list[dict],
    local_reference: dict,
) -> list[dict]:
    comparison_rows: list[dict] = []

    for row in opkv_rows:
        optimization_results = row.get("optimization_results") or {}
        candidate_spins = optimization_results.get("spins_qubo")
        candidate_energy = optimization_results.get("energy_qubo")
        energy_gap = None
        is_global_optimum = False

        if candidate_energy is not None and candidate_spins is not None:
            energy_gap = float(candidate_energy) - ground_energy
            is_global_optimum = abs(energy_gap) <= ENERGY_TOLERANCE

        comparison_rows.append(
            {
                "backend_alias": row["backend_alias"],
                "success": row.get("success"),
                "duration_seconds": row.get("duration_seconds"),
                "energy_qubo": candidate_energy,
                "spins_qubo": candidate_spins,
                "energy_gap_vs_ground": energy_gap,
                "is_global_optimum": is_global_optimum,
                "spins_in_ground_degeneracy": (
                    spins_match_modulo_degeneracy(
                        list(candidate_spins),
                        ground_energy,
                        all_ground_vectors,
                        qubo_matrix,
                    )
                    if candidate_spins is not None
                    else False
                ),
                "error": row.get("error"),
            },
        )

    local_energy = local_reference["energy_qubo"]
    comparison_rows.append(
        {
            "backend_alias": local_reference["source"],
            "success": True,
            "duration_seconds": None,
            "energy_qubo": local_energy,
            "spins_qubo": local_reference["spins_qubo"],
            "energy_gap_vs_ground": local_energy - ground_energy,
            "is_global_optimum": abs(local_energy - ground_energy) <= ENERGY_TOLERANCE,
            "spins_in_ground_degeneracy": spins_match_modulo_degeneracy(
                local_reference["spins_qubo"],
                ground_energy,
                all_ground_vectors,
                qubo_matrix,
            ),
            "error": None,
        },
    )
    return comparison_rows


def solvers_agree(opkv_rows: list[dict]) -> dict:
    successful = [
        row for row in opkv_rows if row.get("success") and row.get("optimization_results")
    ]
    if len(successful) < 2:
        return {"agree_on_energy": None, "agree_on_spins": None, "note": "Меньше двух успешных OPKV solver'ов."}

    energies = [float(row["optimization_results"]["energy_qubo"]) for row in successful]
    spins = [list(row["optimization_results"]["spins_qubo"]) for row in successful]
    energy_spread = max(energies) - min(energies)
    return {
        "agree_on_energy": energy_spread <= ENERGY_TOLERANCE,
        "energy_spread": energy_spread,
        "agree_on_spins": all(spin == spins[0] for spin in spins),
        "energies_by_backend": {
            row["backend_alias"]: float(row["optimization_results"]["energy_qubo"]) for row in successful
        },
        "spins_by_backend": {
            row["backend_alias"]: list(row["optimization_results"]["spins_qubo"]) for row in successful
        },
    }


def build_summary_ru(*, ground_energy: float, solver_agreement: dict, comparison_rows: list[dict]) -> str:
    opkv_rows = [row for row in comparison_rows if row["backend_alias"] in COMPARE_BACKENDS]
    scipy_row = next((row for row in opkv_rows if row["backend_alias"] == "QUBO Solver (scipy)"), None)
    simbif_row = next((row for row in opkv_rows if row["backend_alias"] == "SimBif"), None)

    parts: list[str] = [f"Точный минимум (перебор 2^n): **{ground_energy:.6f}**."]

    if solver_agreement.get("agree_on_energy") is True:
        parts.append("На OPKV **scipy и SimBif совпали по energy**.")
    elif solver_agreement.get("agree_on_energy") is False:
        parts.append(
            f"**Energy различается** (spread={solver_agreement.get('energy_spread'):.6f})."
        )

    if solver_agreement.get("agree_on_spins") is True:
        parts.append("Bitstring **одинаковый**.")
    elif solver_agreement.get("agree_on_spins") is False:
        parts.append("Bitstring **разный** (вырожденный ground или разные минимумы).")

    if scipy_row and not scipy_row.get("is_global_optimum"):
        parts.append("OPKV scipy **не достиг** переборного минимума.")
    if simbif_row and not simbif_row.get("is_global_optimum"):
        parts.append("SimBif **не достиг** переборного минимума.")

    return " ".join(parts)


def write_compare_report(output_directory: Path, report_payload: dict) -> None:
    output_directory.mkdir(parents=True, exist_ok=True)
    seed_suffix = f"_seed{report_payload['random_seed']}"
    json_path = output_directory / f"qubo_compare_report{seed_suffix}.json"
    markdown_path = output_directory / f"qubo_compare_report{seed_suffix}.md"
    json_path.write_text(json.dumps(report_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        "# Сравнение scipy vs SimBif на нетривиальном QUBO (ОПКВ)",
        "",
        f"**Дата (UTC):** {report_payload['generated_at_utc']}",
        f"**Размер:** {report_payload['num_variables']}×{report_payload['num_variables']}, seed={report_payload['random_seed']}",
        f"**Ground (перебор):** energy={report_payload['ground_energy']}, degeneracy={report_payload['ground_degeneracy']}",
        "",
        "## Вывод",
        "",
        report_payload["summary_ru"],
        "",
        "## Результаты",
        "",
        "| Solver | energy | gap vs ground | global opt? | spins | время, с |",
        "|---|---:|---:|:---:|---|---:|",
    ]
    for row in report_payload["comparison_rows"]:
        spins_text = json.dumps(row.get("spins_qubo"), ensure_ascii=False)
        duration_text = "—" if row.get("duration_seconds") is None else f"{row['duration_seconds']:.1f}"
        global_mark = "✓" if row.get("is_global_optimum") else "—"
        lines.append(
            f"| {row['backend_alias']} | {row.get('energy_qubo', '—')} | "
            f"{row.get('energy_gap_vs_ground', '—')} | {global_mark} | {spins_text} | {duration_text} |",
        )
    lines.extend(
        [
            "",
            "## Согласованность OPKV scipy vs SimBif",
            "",
            "```json",
            json.dumps(report_payload["solver_agreement"], indent=2, ensure_ascii=False),
            "```",
            "",
        ],
    )
    markdown_path.write_text("\n".join(lines), encoding="utf-8")


def parse_command_line() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Сравнить scipy vs SimBif на spin-glass QUBO.")
    parser.add_argument("--num-variables", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--output-dir", type=Path, default=Path("output/opkv_qasm"))
    return parser.parse_args()


def main() -> None:
    configure_utf8_stdout()
    args = parse_command_line()
    output_directory = args.output_dir.resolve()

    qubo_matrix = generate_spin_glass_qubo(args.num_variables, args.seed)
    ground_energy, ground_spins, all_ground_vectors = brute_force_qubo_ground_state(qubo_matrix)
    numpy_bytes = serialize_qubo_matrix_to_npy_bytes(qubo_matrix)
    local_reference = local_scipy_qubo_reference(qubo_matrix)

    output_directory.mkdir(parents=True, exist_ok=True)
    npy_path = output_directory / f"bench_qubo_{args.num_variables}node_seed{args.seed}.npy"
    npy_path.write_bytes(numpy_bytes)

    load_dotenv_from_project(PROJECT_ROOT)
    client = build_http_client_from_environment(resolve_opkv_base_url(None))
    client.poll_timeout_seconds = float(args.timeout)

    print("=" * 72)
    print(f"QUBO compare — spin-glass {args.num_variables}x{args.num_variables}, seed={args.seed}")
    print("=" * 72)
    print(f"  Ground (brute): energy={ground_energy:.6f}, spins={ground_spins}")
    print(f"  Degeneracy: {len(all_ground_vectors)} optimal assignment(s)")
    print(f"  NPY: {npy_path}")
    print()

    opkv_rows: list[dict] = []
    for backend_alias in COMPARE_BACKENDS:
        print(f"--- {backend_alias} ---")
        trial_result = client.submit_qubo_trial(numpy_bytes, backend_alias)
        opkv_rows.append(trial_result)
        if trial_result["success"]:
            print(f"  OK  {trial_result['optimization_results']}  ({trial_result['duration_seconds']}s)")
        else:
            print(f"  FAIL  {(trial_result.get('error') or '')[:160]}")

    comparison_rows = compare_solver_rows(
        qubo_matrix=qubo_matrix,
        ground_energy=ground_energy,
        all_ground_vectors=all_ground_vectors,
        opkv_rows=opkv_rows,
        local_reference=local_reference,
    )
    solver_agreement = solvers_agree(opkv_rows)
    summary_ru = build_summary_ru(
        ground_energy=ground_energy,
        solver_agreement=solver_agreement,
        comparison_rows=comparison_rows,
    )

    report_payload = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "num_variables": args.num_variables,
        "random_seed": args.seed,
        "matrix_Q": qubo_matrix.tolist(),
        "npy_file": npy_path.name,
        "ground_energy": ground_energy,
        "ground_spins": ground_spins,
        "ground_degeneracy": len(all_ground_vectors),
        "all_ground_spins": all_ground_vectors,
        "comparison_rows": comparison_rows,
        "solver_agreement": solver_agreement,
        "summary_ru": summary_ru,
    }
    write_compare_report(output_directory, report_payload)

    print()
    print("--- Сводка ---")
    print(summary_ru)
    print()
    print(f"JSON: {output_directory / f'qubo_compare_report_seed{args.seed}.json'}")
    print(f"Markdown: {output_directory / f'qubo_compare_report_seed{args.seed}.md'}")


if __name__ == "__main__":
    main()
