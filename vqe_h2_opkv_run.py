"""
Пакетный запуск QASM на ОПКВ через HTTP API (без веб-UI).

Примеры:
  python vqe_h2_opkv_run.py --mode smoke --backend "Ideal Emulator" --shots 1024
  python vqe_h2_opkv_run.py --manifest output/opkv_qasm/energy_uccsd/energy_manifest.json --compute-energy
  python vqe_h2_opkv_run.py --manifest ... --all-universal-emulators --compute-energy
  python vqe_h2_opkv_run.py --manifest ... --backends "Ideal Emulator" "Qiskit Aer Simulator IBM" --compute-energy
"""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ibmq_experiment import configure_utf8_stdout, load_dotenv_from_project
from opkv.backends_catalog import (
    OPKV_DEFERRED_BACKENDS,
    OPKV_GENERIC_EMULATORS,
    OPKV_UNIQUE_EMULATORS,
    default_unique_h2_backend_aliases,
)
from opkv.http_client import build_http_client_from_environment, slugify_backend_alias
from opkv.models import OpkvClientError
from opkv.parser_prototype import load_qasm_from_path, resolve_opkv_base_url
from vqe_h2_opkv_energy import compute_energy_from_manifest


def resolve_backend_names(args: argparse.Namespace, client) -> list[str]:
    if args.unique_backends:
        return default_unique_h2_backend_aliases(include_hardware=args.include_hardware)
    if args.all_universal_emulators:
        backend_names = client.list_universal_emulator_aliases()
        if not backend_names:
            raise OpkvClientError("Не найдено universal-эмуляторов в GET /services/.")
        return backend_names
    if args.backends:
        return list(args.backends)
    return [args.backend]


def counts_file_is_complete(counts_path: Path, expected_shots: int | None) -> bool:
    if not counts_path.is_file():
        return False
    try:
        payload = json.loads(counts_path.read_text(encoding="utf-8"))
        counts = payload.get("counts", payload)
        if not isinstance(counts, dict) or not counts:
            return False
        total_shots = sum(int(value) for value in counts.values())
        if expected_shots is not None and total_shots != expected_shots:
            return False
        return total_shots > 0
    except (json.JSONDecodeError, TypeError, ValueError):
        return False


def run_smoke(
    client,
    *,
    backend: str,
    shots: int,
    output_json: Path | None,
    qasm_filename: str = "smoke_hf_measure.qasm",
    counts_prefix: str = "smoke_hf_counts",
) -> dict:
    smoke_qasm_path = PROJECT_ROOT / "output" / "opkv_qasm" / qasm_filename
    if not smoke_qasm_path.is_file():
        raise FileNotFoundError(
            f"Нет {smoke_qasm_path}. Сначала: python vqe_h2_opkv_export.py --mode smoke или minimal",
        )
    qasm_text = load_qasm_from_path(smoke_qasm_path)
    print(f"[smoke] QASM: {smoke_qasm_path.name}, backend={backend!r}, shots={shots}")
    job_result = client.submit_qasm(qasm_text, backend, shots=shots)
    print_counts(job_result.counts)
    if output_json is None:
        backend_slug = slugify_backend_alias(backend)
        output_json = smoke_qasm_path.parent / f"{counts_prefix}__{backend_slug}.json"
    write_counts_json(output_json, job_result.to_counts_json_payload())
    print(f"JSON: {output_json}")
    return job_result.to_counts_json_payload()


def run_energy_manifest(
    client,
    manifest_path: Path,
    *,
    backend: str,
    shots: int | None,
    compute_energy: bool,
    output_energy_json: Path | None,
    counts_subdirectory: Path | None = None,
    skip_existing: bool = False,
) -> dict | None:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("mode") != "energy":
        raise ValueError("Manifest должен быть mode=energy.")

    manifest_directory = manifest_path.parent
    recommended_shots = int(manifest.get("recommended_shots_per_group", 4096))
    shots_per_group = shots or recommended_shots
    counts_directory = manifest_directory
    if counts_subdirectory is not None:
        counts_directory = manifest_directory / counts_subdirectory
        counts_directory.mkdir(parents=True, exist_ok=True)

    print(
        f"[energy] variant={manifest.get('variant_key')} "
        f"groups={len(manifest['groups'])} backend={backend!r} shots={shots_per_group}",
    )
    if counts_subdirectory is not None:
        print(f"  counts_dir={counts_subdirectory.as_posix()}/")

    groups_to_run = list(manifest["groups"])
    if skip_existing:
        groups_to_run = [
            group_entry
            for group_entry in manifest["groups"]
            if not counts_file_is_complete(
                counts_directory / group_entry["counts_template_file"],
                shots_per_group,
            )
        ]
        skipped_count = len(manifest["groups"]) - len(groups_to_run)
        if skipped_count:
            print(f"  skip existing: {skipped_count} групп уже с counts")

    if groups_to_run:
        client.reuse_file_uid = None
        shared_file_uid = client.create_universal_file(
            alias=(
                f"h2_{manifest.get('variant_key', 'energy')}_"
                f"{slugify_backend_alias(backend)}_{uuid.uuid4().hex[:8]}"
            ),
        )
        client.reuse_file_uid = shared_file_uid
        print(f"  reuse file_uid={shared_file_uid}")

    for group_index, group_entry in enumerate(groups_to_run, start=1):
        group_id = group_entry["group_id"]
        qasm_path = manifest_directory / group_entry["qasm_file"]
        counts_path = counts_directory / group_entry["counts_template_file"]
        qasm_text = load_qasm_from_path(qasm_path)
        print(f"  [{group_index}/{len(groups_to_run)}] {group_id} ← {qasm_path.name}")
        job_result = client.submit_qasm(qasm_text, backend, shots=shots_per_group)
        counts_payload = job_result.to_counts_json_payload()
        counts_payload["group_id"] = group_id
        write_counts_json(counts_path, counts_payload)
        print(f"       counts → {counts_path.relative_to(manifest_directory)}  total={sum(job_result.counts.values())}")

    energy_result = None
    if compute_energy:
        energy_result = compute_energy_from_manifest(
            manifest_path,
            counts_subdirectory=counts_subdirectory,
        )
        if output_energy_json is None:
            if counts_subdirectory is not None:
                output_energy_json = counts_directory / "opkv_energy_result.json"
            else:
                output_energy_json = manifest_directory / "opkv_energy_result.json"
        output_energy_json.write_text(
            json.dumps(energy_result, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print()
        print(f"⟨H_el⟩ = {energy_result['electronic_energy_hartree']:.10f} Ha")
        if energy_result.get("error_vs_exact_milli_hartree") is not None:
            print(
                f"ошибка vs exact = {energy_result['error_vs_exact_milli_hartree']:.4f} mHa",
            )
        print(f"Energy JSON: {output_energy_json}")
    return energy_result


def print_counts(counts: dict[str, int]) -> None:
    print("Counts:")
    for bitstring, shot_count in sorted(counts.items()):
        print(f"  {bitstring}: {shot_count}")
    print(f"  total shots: {sum(counts.values())}")


def write_counts_json(output_path: Path, payload: dict) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def print_services_table(services: list[dict]) -> None:
    print(f"{'alias':42} | {'name':22} | {'service_id':36} | type")
    print("-" * 120)
    for service_record in services:
        alias = service_record.get("alias", "?")
        name = service_record.get("name", "?")
        service_id = service_record.get("service_id", "?")
        service_type = service_record.get("type", "?")
        task_classes = ",".join(service_record.get("task_class_names_list") or [])
        print(f"{alias:42} | {name:22} | {service_id} | {service_type} [{task_classes}]")


def write_backend_compare_json(
    manifest_path: Path,
    compare_rows: list[dict],
) -> Path:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    compare_payload = {
        "variant_key": manifest.get("variant_key"),
        "exact_electronic_energy_hartree": manifest.get("exact_electronic_energy_hartree"),
        "backends": compare_rows,
    }
    compare_path = manifest_path.parent / "backend_energy_compare.json"
    compare_path.write_text(json.dumps(compare_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return compare_path


def parse_command_line() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ОПКВ: автоматический запуск QASM через HTTP API.")
    parser.add_argument(
        "--mode",
        choices=["smoke", "minimal", "energy"],
        default=None,
        help="smoke/minimal — один QASM; energy — manifest.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="energy_manifest.json (для mode=energy или авто-режима).",
    )
    parser.add_argument(
        "--backend",
        default="Ideal Emulator",
        help="Один backend (UI-имя, поле alias из /services/).",
    )
    parser.add_argument(
        "--backends",
        nargs="+",
        default=None,
        help="Несколько backend'ов подряд (сравнение эмуляторов).",
    )
    parser.add_argument(
        "--all-universal-emulators",
        action="store_true",
        help="Все Emulator с universal (включая Qiskit Aer / Ideal).",
    )
    parser.add_argument(
        "--unique-backends",
        action="store_true",
        help=f"Уникальные эмуляторы ОПКВ: {', '.join(OPKV_UNIQUE_EMULATORS)}.",
    )
    parser.add_argument(
        "--include-hardware",
        action="store_true",
        help="С --unique-backends: добавить IQC Yb+ RQC (железо, 8 qubits).",
    )
    parser.add_argument(
        "--shots",
        type=int,
        default=None,
        help="Shots (по умолчанию из manifest или 4096).",
    )
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--username", default=None)
    parser.add_argument("--password", default=None)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--compute-energy", action="store_true")
    parser.add_argument("--output-energy-json", type=Path, default=None)
    parser.add_argument("--list-services", action="store_true")
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Не перезапускать группы, для которых counts уже сохранены.",
    )
    return parser.parse_args()


def main() -> None:
    configure_utf8_stdout()
    load_dotenv_from_project(PROJECT_ROOT)
    args = parse_command_line()
    base_url = resolve_opkv_base_url(args.base_url)

    client = build_http_client_from_environment(
        base_url,
        username=args.username,
        password=args.password,
    )

    if args.list_services:
        print_services_table(client.list_services())
        print()
        print("Universal emulators (все, включая Qiskit):")
        for backend_alias in client.list_universal_emulator_aliases():
            marker = " [generic]" if backend_alias in OPKV_GENERIC_EMULATORS else ""
            print(f"  - {backend_alias}{marker}")
        print()
        print("Уникальные для H₂ (рекомендуемый фокус):")
        for backend_alias in default_unique_h2_backend_aliases(include_hardware=True):
            print(f"  - {backend_alias}")
        if OPKV_DEFERRED_BACKENDS:
            print()
            print("Отложены (нет доступа):")
            for backend_alias, reason in OPKV_DEFERRED_BACKENDS.items():
                print(f"  - {backend_alias}: {reason}")
        return

    backend_names = resolve_backend_names(args, client)
    run_mode = args.mode
    if run_mode is None:
        run_mode = "energy" if args.manifest else "smoke"

    print("=" * 72)
    print("ОПКВ HTTP automation — QASM → counts")
    print("=" * 72)
    print(f"  mode={run_mode}  backends={len(backend_names)}  base_url={base_url}")
    for backend_alias in backend_names:
        print(f"    - {backend_alias}")
    print()

    if run_mode in {"smoke", "minimal"}:
        qasm_filename = "smoke_hf_measure.qasm" if run_mode == "smoke" else "smoke_minimal_x.qasm"
        counts_prefix = "smoke_hf_counts" if run_mode == "smoke" else "smoke_minimal_counts"
        smoke_results: list[dict] = []
        for backend_alias in backend_names:
            print("-" * 72)
            smoke_results.append(
                run_smoke(
                    client,
                    backend=backend_alias,
                    shots=args.shots or 1024,
                    output_json=args.output_json,
                    qasm_filename=qasm_filename,
                    counts_prefix=counts_prefix,
                ),
            )
        if len(smoke_results) > 1:
            print()
            print("Smoke summary:")
            for backend_alias, payload in zip(backend_names, smoke_results, strict=True):
                dominant = max(payload["counts"], key=payload["counts"].get)
                print(f"  {backend_alias}: dominant={dominant} shots={payload['shots']}")
        return

    if args.manifest is None:
        raise SystemExit("Для mode=energy укажите --manifest path/to/energy_manifest.json")

    manifest_path = args.manifest.resolve()
    compare_rows: list[dict] = []
    for backend_alias in backend_names:
        print("-" * 72)
        counts_subdirectory = None
        if len(backend_names) > 1:
            counts_subdirectory = Path("backends") / slugify_backend_alias(backend_alias)
        energy_result = run_energy_manifest(
            client,
            manifest_path,
            backend=backend_alias,
            shots=args.shots,
            compute_energy=args.compute_energy,
            output_energy_json=args.output_energy_json,
            counts_subdirectory=counts_subdirectory,
            skip_existing=args.skip_existing,
        )
        if energy_result is not None:
            compare_rows.append(
                {
                    "backend": backend_alias,
                    "electronic_energy_hartree": energy_result["electronic_energy_hartree"],
                    "error_vs_exact_milli_hartree": energy_result.get("error_vs_exact_milli_hartree"),
                    "counts_subdirectory": counts_subdirectory.as_posix() if counts_subdirectory else None,
                },
            )

    if len(compare_rows) > 1:
        print()
        print("=" * 72)
        print("Сравнение backend'ов")
        print("=" * 72)
        exact_energy = compare_rows[0].get("exact_electronic_energy_hartree")
        for row in compare_rows:
            energy_value = row["electronic_energy_hartree"]
            error_milli = row.get("error_vs_exact_milli_hartree")
            error_text = f"{error_milli:.4f} mHa" if error_milli is not None else "n/a"
            print(f"  {row['backend']:42}  E_el={energy_value:.10f} Ha  err={error_text}")
        compare_path = write_backend_compare_json(manifest_path, compare_rows)
        print(f"Compare JSON: {compare_path}")


if __name__ == "__main__":
    try:
        main()
    except OpkvClientError as client_error:
        raise SystemExit(str(client_error)) from client_error
