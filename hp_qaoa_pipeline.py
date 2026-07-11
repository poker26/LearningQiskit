"""
HP HPPHH: pipeline exact → ideal (3 анзаца) → noisy Aer → IBM Sampler.

Примеры:
  python hp_qaoa_pipeline.py --stages ideal noisy ibm --ibm-all-ansatze
  python hp_qaoa_pipeline.py --stages ibm --load-ansatz-catalog --ibm-warm-sweep \\
    --ibm-backends ibm_fez ibm_kingston ibm_marrakesh --ibm-optimization-levels 1 2
  python hp_write_konspekt.py
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
from qiskit.providers.fake_provider import GenericBackendV2
from qiskit.transpiler import generate_preset_pass_manager
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel

from hp_ansatz_catalog_io import load_ansatz_catalog, save_ansatz_catalog
from hp_encoding import (
    DEFAULT_HP_SEQUENCE,
    build_qaoa_cost_hamiltonian,
    load_exact_summary_json,
    validate_encoding_against_exact,
)
from hp_variational import (
    build_measurement_circuit,
    result_from_sampling_counts,
    run_standard_qaoa,
    run_vqe_real_amplitudes,
    run_warm_start_qaoa,
    variational_result_to_dict,
)
from hp_write_konspekt import write_hp_konspekt
from ibmq_experiment import (
    configure_utf8_stdout,
    ensure_output_directory,
    load_dotenv_from_project,
    run_on_ibm_quantum_hardware,
    run_shot_statistics_on_aer,
)


def configure_matplotlib_cyrillic() -> None:
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False


def normalize_stage_list(stage_tokens: list[str]) -> list[str]:
    if "all" in [token.lower() for token in stage_tokens]:
        return ["ideal", "noisy", "ibm"]
    normalized: list[str] = []
    for token in stage_tokens:
        lowered = token.lower()
        if lowered not in {"ideal", "noisy", "ibm"}:
            raise ValueError(f"Неизвестный этап: {token}")
        normalized.append(lowered)
    return normalized


def run_noisy_sampler_stage(
    parameterized_circuit,
    parameter_vector: list[float],
    *,
    ansatz_label: str,
    sequence: str,
    exact_ground_energy: float,
    shots: int,
    random_seed: int | None,
) -> dict:
    fake_backend = GenericBackendV2(num_qubits=6)
    noise_model = NoiseModel.from_backend(fake_backend)
    aer_backend = AerSimulator(noise_model=noise_model)
    if random_seed is not None:
        aer_backend.set_options(seed_simulator=random_seed)

    pass_manager = generate_preset_pass_manager(
        optimization_level=1,
        target=fake_backend.target,
    )
    measured_circuit = build_measurement_circuit(parameterized_circuit, parameter_vector)
    transpiled_circuit = pass_manager.run(measured_circuit)
    counts = run_shot_statistics_on_aer(transpiled_circuit, aer_backend, shots)
    run_result = result_from_sampling_counts(
        ansatz_label=ansatz_label,
        stage="noisy_aer",
        counts=counts,
        sequence=sequence,
        exact_ground_energy=exact_ground_energy,
        optimal_parameters=parameter_vector,
    )
    return variational_result_to_dict(run_result)


def run_ibm_sampler_stage(
    parameterized_circuit,
    parameter_vector: list[float],
    *,
    ansatz_label: str,
    sequence: str,
    exact_ground_energy: float,
    shots: int,
    backend_name: str,
    optimization_level: int,
) -> dict:
    measured_circuit = build_measurement_circuit(parameterized_circuit, parameter_vector)
    counts, resolved_backend_name, job_id = run_on_ibm_quantum_hardware(
        measured_circuit,
        shots,
        backend_name,
        min_num_qubits=6,
        optimization_level=optimization_level,
        return_job_metadata=True,
    )
    run_result = result_from_sampling_counts(
        ansatz_label=ansatz_label,
        stage="ibm",
        counts=counts,
        sequence=sequence,
        exact_ground_energy=exact_ground_energy,
        optimal_parameters=parameter_vector,
    )
    payload = variational_result_to_dict(run_result)
    payload["backend_name"] = resolved_backend_name
    payload["ibm_optimization_level"] = optimization_level
    payload["job_id"] = job_id
    return payload


def ibm_row_key(row: dict) -> tuple:
    return (
        row.get("ansatz_label"),
        row.get("backend_name"),
        row.get("ibm_optimization_level"),
    )


def merge_ibm_rows(existing_rows: list[dict], new_ibm_rows: list[dict]) -> list[dict]:
    preserved_rows = [row for row in existing_rows if row.get("stage") != "ibm"]
    merged_rows = list(preserved_rows)
    merged_rows.extend(new_ibm_rows)
    return merged_rows


def load_existing_comparison_rows(summary_json_path: Path) -> list[dict]:
    if not summary_json_path.is_file():
        return []
    summary_payload = json.loads(summary_json_path.read_text(encoding="utf-8"))
    return list(summary_payload.get("comparison_rows", []))


def build_comparison_markdown(
    *,
    sequence: str,
    exact_ground_energy: float,
    rows: list[dict],
) -> str:
    lines: list[str] = []
    lines.append(f"# HP {sequence}: сводная таблица pipeline")
    lines.append("")
    lines.append(f"**Exact ground energy:** {exact_ground_energy}")
    lines.append("")
    lines.append(
        "| Анзац | Этап | backend | opt | ⟨cost⟩ | modal HP E | best in sample | P(ground) | modal bitstring | job_id |",
    )
    lines.append("|---|---|---|---|---:|---:|---:|---:|---|---|")
    lines.append(
        f"| exact | reference | — | — | {exact_ground_energy:.1f} | {exact_ground_energy:.1f} | "
        f"{exact_ground_energy:.1f} | 1.000 | — | — |",
    )
    for row in rows:
        expectation_text = (
            f"{row['expectation_total_cost']:.3f}"
            if row.get("expectation_total_cost") is not None
            else "—"
        )
        ground_probability = row.get("ground_state_shot_fraction")
        if ground_probability is None:
            ground_probability = row.get("best_in_sample_probability")
        ground_text = f"{ground_probability:.3f}" if ground_probability is not None else "—"
        backend_name = row.get("backend_name") or "—"
        optimization_level = row.get("ibm_optimization_level")
        optimization_text = str(optimization_level) if optimization_level is not None else "—"
        job_identifier = row.get("job_id") or "—"
        lines.append(
            f"| {row['ansatz_label']} | {row['stage']} | {backend_name} | {optimization_text} | "
            f"{expectation_text} | {row['modal_hp_energy']:.1f} | {row['best_in_sample_hp_energy']:.1f} | "
            f"{ground_text} | `{row['modal_bitstring_q0_first']}` | {job_identifier} |",
        )
    lines.append("")
    return "\n".join(lines)


def save_comparison_chart(
    *,
    exact_ground_energy: float,
    rows: list[dict],
    output_path: Path,
) -> None:
    configure_matplotlib_cyrillic()
    ibm_and_noisy_rows = [row for row in rows if row.get("stage") in {"ibm", "noisy_aer"}]
    plot_rows = ibm_and_noisy_rows if ibm_and_noisy_rows else rows
    figure, axis = plt.subplots(figsize=(12, 5))

    labels = []
    for row in plot_rows:
        backend_suffix = f"\n{row.get('backend_name')}" if row.get("backend_name") else ""
        opt_suffix = (
            f" o{row['ibm_optimization_level']}"
            if row.get("ibm_optimization_level") is not None
            else ""
        )
        labels.append(f"{row['ansatz_label'][:18]}\n{row['stage']}{backend_suffix}{opt_suffix}")

    modal_energies = [row["modal_hp_energy"] for row in plot_rows]
    best_energies = [row["best_in_sample_hp_energy"] for row in plot_rows]
    x_positions = range(len(labels))
    bar_width = 0.35
    axis.bar(
        [x - bar_width / 2 for x in x_positions],
        modal_energies,
        width=bar_width,
        label="modal HP E",
        color="#F4A582",
    )
    axis.bar(
        [x + bar_width / 2 for x in x_positions],
        best_energies,
        width=bar_width,
        label="best in sample HP E",
        color="#2166AC",
    )
    axis.axhline(exact_ground_energy, color="#444444", linestyle="--", linewidth=1.2, label="exact")
    axis.set_xticks(list(x_positions))
    axis.set_xticklabels(labels, fontsize=7)
    axis.set_ylabel("HP energy")
    axis.set_title(f"HP {DEFAULT_HP_SEQUENCE}: pipeline comparison")
    axis.legend()
    axis.grid(axis="y", linestyle=":", alpha=0.5)
    figure.tight_layout()
    figure.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def resolve_ibm_backend_list(args: argparse.Namespace) -> list[str]:
    if args.ibm_backends:
        return list(args.ibm_backends)
    if args.ibm_backend:
        return [args.ibm_backend]
    return ["ibm_kingston"]


def resolve_ibm_optimization_levels(args: argparse.Namespace) -> list[int]:
    if args.ibm_optimization_levels:
        return list(args.ibm_optimization_levels)
    return [args.ibm_optimization_level]


def deduplicate_ibm_run_plan(run_plan: list[dict]) -> list[dict]:
    seen_keys: set[tuple] = set()
    unique_plan: list[dict] = []
    for plan_entry in run_plan:
        catalog_entry = plan_entry["catalog_entry"]
        dedupe_key = (
            catalog_entry["label"],
            plan_entry["backend_name"],
            plan_entry["optimization_level"],
        )
        if dedupe_key in seen_keys:
            continue
        seen_keys.add(dedupe_key)
        unique_plan.append(plan_entry)
    return unique_plan


def build_ibm_run_plan(
    args: argparse.Namespace,
    ansatz_catalog: dict[str, dict],
    selected_entry: dict | None,
) -> list[dict]:
    backends = resolve_ibm_backend_list(args)
    optimization_levels = resolve_ibm_optimization_levels(args)
    run_plan: list[dict] = []

    if args.ibm_all_ansatze:
        target_backends = backends[:1]
        target_levels = optimization_levels[:1]
        for catalog_entry in ansatz_catalog.values():
            for backend_name in target_backends:
                for optimization_level in target_levels:
                    run_plan.append(
                        {
                            "catalog_entry": catalog_entry,
                            "backend_name": backend_name,
                            "optimization_level": optimization_level,
                        },
                    )

    if args.ibm_warm_sweep:
        warm_entry = ansatz_catalog["warm_qaoa"]
        for backend_name in backends:
            for optimization_level in optimization_levels:
                run_plan.append(
                    {
                        "catalog_entry": warm_entry,
                        "backend_name": backend_name,
                        "optimization_level": optimization_level,
                    },
                )

    if run_plan:
        return deduplicate_ibm_run_plan(run_plan)

    if selected_entry is None:
        raise SystemExit("Для IBM нужен ideal-прогон или --load-ansatz-catalog.")
    return [
        {
            "catalog_entry": selected_entry,
            "backend_name": backends[0],
            "optimization_level": optimization_levels[0],
        },
    ]


def parse_command_line() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="HP pipeline: ideal ansätze → noisy → IBM.")
    parser.add_argument("--sequence", type=str, default=DEFAULT_HP_SEQUENCE)
    parser.add_argument(
        "--stages",
        nargs="+",
        default=["all"],
        help="all | ideal | noisy | ibm",
    )
    parser.add_argument("--qaoa-reps", type=int, default=3)
    parser.add_argument("--warm-reps", type=int, default=2)
    parser.add_argument("--vqe-reps", type=int, default=3)
    parser.add_argument("--maxiter", type=int, default=250)
    parser.add_argument("--restarts", type=int, default=5)
    parser.add_argument("--noisy-shots", type=int, default=4096)
    parser.add_argument("--ibm-shots", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ibm-backend", type=str, default=None)
    parser.add_argument("--ibm-backends", nargs="+", default=None)
    parser.add_argument("--ibm-optimization-level", type=int, default=1, choices=[0, 1, 2, 3])
    parser.add_argument("--ibm-optimization-levels", type=int, nargs="+", default=None)
    parser.add_argument(
        "--ibm-all-ansatze",
        action="store_true",
        help="Все 3 анзаца на IBM (1 backend, 1 opt level).",
    )
    parser.add_argument(
        "--ibm-warm-sweep",
        action="store_true",
        help="Warm-start на всех --ibm-backends × --ibm-optimization-levels.",
    )
    parser.add_argument(
        "--load-ansatz-catalog",
        action="store_true",
        help="Загрузить анзацы из output/hp_*_ansatz_catalog.json (без ideal).",
    )
    parser.add_argument(
        "--merge-ibm-results",
        action="store_true",
        help="При ibm-only: сохранить ideal/noisy строки из прошлого summary.",
    )
    parser.add_argument("--write-konspekt", action="store_true", default=True)
    parser.add_argument("--no-write-konspekt", action="store_false", dest="write_konspekt")
    return parser.parse_args()


def main() -> None:
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    configure_utf8_stdout()
    args = parse_command_line()
    sequence = args.sequence.strip().upper()
    sequence_slug = sequence.lower()
    stage_list = normalize_stage_list(args.stages)
    project_root = Path(__file__).resolve().parent
    output_directory = ensure_output_directory(project_root)
    summary_json_path = output_directory / f"hp_{sequence_slug}_pipeline_summary.json"

    exact_summary = load_exact_summary_json(sequence, output_directory)
    exact_ground_energy = float(exact_summary["exact_ground_energy"])
    encoding_validation = validate_encoding_against_exact(sequence, exact_summary)
    warm_bitstring = encoding_validation["encoding_best_valid_bitstring"]

    print("=" * 72)
    print("HP pipeline — HPPHH")
    print("=" * 72)
    print(f"  exact E = {exact_ground_energy}")
    print(f"  warm bitstring = {warm_bitstring}")
    print(f"  stages = {stage_list}")
    print()

    if (
        args.merge_ibm_results
        or (
            args.load_ansatz_catalog
            and "ideal" not in stage_list
            and ("ibm" in stage_list or "noisy" in stage_list)
        )
    ):
        comparison_rows = load_existing_comparison_rows(summary_json_path)
    else:
        comparison_rows = []

    ansatz_catalog: dict[str, dict] = {}
    selected_key: str | None = None
    selected: dict | None = None
    cost_hamiltonian = build_qaoa_cost_hamiltonian(sequence)

    if args.load_ansatz_catalog and "ideal" not in stage_list:
        ansatz_catalog = load_ansatz_catalog(output_directory, sequence_slug)
        print(f"Загружен ansatz catalog: {len(ansatz_catalog)} entries")
        selected_key = "warm_qaoa"
        selected = ansatz_catalog[selected_key]

    if "ideal" in stage_list:
        print("--- ideal: QAOA (X-mixer) ---")
        qaoa_result, qaoa_circuit = run_standard_qaoa(
            cost_hamiltonian,
            sequence=sequence,
            reps=args.qaoa_reps,
            max_iterations=args.maxiter,
            num_restarts=args.restarts,
        )
        comparison_rows.append(variational_result_to_dict(qaoa_result))
        ansatz_catalog["qaoa"] = {
            "label": qaoa_result.ansatz_label,
            "circuit": qaoa_circuit,
            "parameters": qaoa_result.optimal_parameters,
        }
        print(f"  ⟨cost⟩={comparison_rows[-1]['expectation_total_cost']:.3f}")

        print("--- ideal: QAOA warm-start ---")
        warm_result, warm_circuit = run_warm_start_qaoa(
            cost_hamiltonian,
            warm_bitstring_q0_first=warm_bitstring,
            sequence=sequence,
            reps=args.warm_reps,
            max_iterations=args.maxiter,
        )
        comparison_rows.append(variational_result_to_dict(warm_result))
        ansatz_catalog["warm_qaoa"] = {
            "label": warm_result.ansatz_label,
            "circuit": warm_circuit,
            "parameters": warm_result.optimal_parameters,
        }
        print(
            f"  ⟨cost⟩={comparison_rows[-1]['expectation_total_cost']:.3f}  "
            f"P(ground)≈{comparison_rows[-1]['best_in_sample_probability']}",
        )

        print("--- ideal: VQE RealAmplitudes ---")
        vqe_result, vqe_circuit = run_vqe_real_amplitudes(
            cost_hamiltonian,
            sequence=sequence,
            ansatz_reps=args.vqe_reps,
            max_iterations=max(args.maxiter, 300),
        )
        comparison_rows.append(variational_result_to_dict(vqe_result))
        ansatz_catalog["vqe_ra"] = {
            "label": vqe_result.ansatz_label,
            "circuit": vqe_circuit,
            "parameters": vqe_result.optimal_parameters,
        }
        print(f"  ⟨cost⟩={comparison_rows[-1]['expectation_total_cost']:.3f}")
        print()

        catalog_path = save_ansatz_catalog(output_directory, sequence_slug, ansatz_catalog)
        print(f"Ansatz catalog: {catalog_path}")

        selected_key = "warm_qaoa"
        selected = ansatz_catalog[selected_key]

    if "noisy" in stage_list:
        if not ansatz_catalog:
            ansatz_catalog = load_ansatz_catalog(output_directory, sequence_slug)
        if args.load_ansatz_catalog:
            comparison_rows = [row for row in comparison_rows if row.get("stage") != "noisy_aer"]
        for catalog_key, catalog_entry in ansatz_catalog.items():
            print(f"--- noisy Aer: {catalog_entry['label']} ---")
            noisy_payload = run_noisy_sampler_stage(
                catalog_entry["circuit"],
                catalog_entry["parameters"],
                ansatz_label=catalog_entry["label"],
                sequence=sequence,
                exact_ground_energy=exact_ground_energy,
                shots=args.noisy_shots,
                random_seed=args.seed,
            )
            comparison_rows.append(noisy_payload)
            print(
                f"  modal E={noisy_payload['modal_hp_energy']:.1f}  "
                f"P(ground)={noisy_payload['ground_state_shot_fraction']:.4f}",
            )
        print()

    if "ibm" in stage_list:
        if not ansatz_catalog:
            ansatz_catalog = load_ansatz_catalog(output_directory, sequence_slug)
        load_dotenv_from_project(project_root)
        ibm_run_plan = build_ibm_run_plan(args, ansatz_catalog, selected)
        new_ibm_rows: list[dict] = []
        for plan_index, plan_entry in enumerate(ibm_run_plan, start=1):
            catalog_entry = plan_entry["catalog_entry"]
            backend_name = plan_entry["backend_name"]
            optimization_level = plan_entry["optimization_level"]
            print(
                f"--- IBM [{plan_index}/{len(ibm_run_plan)}]: {catalog_entry['label']} "
                f"backend={backend_name} opt={optimization_level} ---",
            )
            ibm_payload = run_ibm_sampler_stage(
                catalog_entry["circuit"],
                catalog_entry["parameters"],
                ansatz_label=catalog_entry["label"],
                sequence=sequence,
                exact_ground_energy=exact_ground_energy,
                shots=args.ibm_shots,
                backend_name=backend_name,
                optimization_level=optimization_level,
            )
            new_ibm_rows.append(ibm_payload)
            print(
                f"  job_id={ibm_payload.get('job_id')}  modal E={ibm_payload['modal_hp_energy']:.1f}  "
                f"P(ground)={ibm_payload['ground_state_shot_fraction']:.4f}  "
                f"bitstring={ibm_payload['modal_bitstring_q0_first']}",
            )
        print()
        if args.merge_ibm_results or args.load_ansatz_catalog:
            comparison_rows = merge_ibm_rows(comparison_rows, new_ibm_rows)
        else:
            comparison_rows.extend(new_ibm_rows)

    markdown_text = build_comparison_markdown(
        sequence=sequence,
        exact_ground_energy=exact_ground_energy,
        rows=comparison_rows,
    )
    markdown_path = output_directory / f"hp_{sequence_slug}_pipeline_table.md"
    json_path = output_directory / f"hp_{sequence_slug}_pipeline_summary.json"
    chart_path = output_directory / f"hp_{sequence_slug}_pipeline_comparison.png"

    markdown_path.write_text(markdown_text, encoding="utf-8")
    save_comparison_chart(
        exact_ground_energy=exact_ground_energy,
        rows=comparison_rows,
        output_path=chart_path,
    )

    summary_payload = {
        "sequence": sequence,
        "exact_ground_energy": exact_ground_energy,
        "encoding_validation": encoding_validation,
        "stages": stage_list,
        "comparison_rows": comparison_rows,
        "selected_ansatz_key": selected_key,
        "selected_ansatz_label": selected["label"] if selected else None,
        "ibm_run_plan_size": len(build_ibm_run_plan(args, ansatz_catalog, selected))
        if ansatz_catalog and "ibm" in stage_list
        else 0,
    }
    json_path.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.write_konspekt:
        konspekt_path = write_hp_konspekt(project_root)
        print(f"Конспект: {konspekt_path}")

    print(markdown_text)
    print()
    print(f"Markdown: {markdown_path}")
    print(f"PNG: {chart_path}")
    print(f"JSON: {json_path}")


if __name__ == "__main__":
    main()
