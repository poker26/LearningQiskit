"""
Отчёт для техподдержки ОПКВ: smoke QUBO (2-node matrix .npy) на всех optimization-backend'ах.

Сравнивает декларируемые сервисы GET /api/v1/services/ (task_class optimization / QUBO)
с фактическим результатом API-прогона.

Пример:
  python vqe_h2_opkv_qubo_export.py
  python vqe_h2_opkv_qubo_report.py --timeout 60
  python vqe_h2_opkv_qubo_report.py --rebuild-from-json
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ibmq_experiment import configure_utf8_stdout, load_dotenv_from_project
from opkv.http_client import (
    build_http_client_from_environment,
    filter_optimization_services,
    service_display_alias,
)
from opkv.parser_prototype import resolve_opkv_base_url


EXPECTED_ENERGY_QUBO = -2.0
EXPECTED_SPINS_QUBO = [1, 1]

NAMED_QUBO_SOLVER_ALIASES: frozenset[str] = frozenset(
    {
        "QUBO Solver (scipy)",
        "Quantum-Inspired QUBO Solver",
    },
)


def is_named_qubo_solver(service_record: dict) -> bool:
    backend_alias = str(service_record.get("alias") or service_record.get("name"))
    return backend_alias in NAMED_QUBO_SOLVER_ALIASES or "qubo" in backend_alias.lower()


def classify_optimization_backend(service_record: dict) -> str:
    if is_named_qubo_solver(service_record):
        return "qubo_solver"
    service_type = str(service_record.get("type", "")).lower()
    if "hardware" in service_type or "nmr" in service_type:
        return "optimization_hardware"
    if "emulator" in service_type or "simulator" in service_type or "sumulator" in service_type:
        return "optimization_emulator"
    return "optimization_other"


def results_match_expected(optimization_results: dict | None) -> bool:
    if not optimization_results:
        return False
    energy_value = optimization_results.get("energy_qubo")
    spins_value = optimization_results.get("spins_qubo")
    if energy_value is None or spins_value is None:
        return False
    energy_matches = abs(float(energy_value) - EXPECTED_ENERGY_QUBO) < 1e-6
    spins_matches = list(spins_value) == EXPECTED_SPINS_QUBO
    return energy_matches and spins_matches


def api_status_label(row: dict) -> str:
    if row.get("skipped"):
        return "SKIP"
    if row.get("success") and row.get("results_match_expected"):
        return "OK"
    if row.get("success"):
        return "OK*"
    if row.get("timed_out"):
        return "TIMEOUT"
    return "FAIL"


def build_service_catalog_entries(
    all_services: list[dict],
    *,
    smoke_run_aliases: set[str],
) -> list[dict]:
    catalog_entries: list[dict] = []
    for service_record in all_services:
        backend_alias = service_display_alias(service_record)
        task_classes = service_record.get("task_class_names_list") or []
        if "optimization" in task_classes:
            smoke_scope = "прогон QUBO smoke (таблица выше)"
        elif "qubo" in backend_alias.lower():
            smoke_scope = "QUBO в имени, но task_class без optimization — не прогонялся"
        else:
            continue
        catalog_entries.append(
            {
                "backend_alias": backend_alias,
                "service_name": service_record.get("name"),
                "service_type": str(service_record.get("type", "")),
                "vendor": service_record.get("vendor"),
                "qubits": service_record.get("qubits"),
                "task_classes": task_classes,
                "service_uid": service_record.get("service_id"),
                "category": classify_optimization_backend(service_record),
                "in_smoke_run": backend_alias in smoke_run_aliases,
                "smoke_scope": smoke_scope,
            },
        )
    return catalog_entries


def build_non_optimization_note(all_services: list[dict]) -> list[dict]:
    notes: list[dict] = []
    for service_record in all_services:
        backend_alias = service_display_alias(service_record)
        task_classes = service_record.get("task_class_names_list") or []
        if "optimization" in task_classes:
            continue
        if "qubo" in backend_alias.lower() or "optimization" in backend_alias.lower():
            notes.append(
                {
                    "backend_alias": backend_alias,
                    "task_classes": task_classes,
                    "note": "имя похоже на QUBO, но task_class ≠ optimization",
                },
            )
    return notes


def build_report_summary(results: list[dict]) -> str:
    runnable_rows = [row for row in results if not row.get("skipped")]
    ok_rows = [row for row in runnable_rows if row.get("success") and row.get("results_match_expected")]
    ok_mismatch_rows = [
        row for row in runnable_rows if row.get("success") and not row.get("results_match_expected")
    ]
    fail_rows = [row for row in runnable_rows if not row.get("success")]

    ok_names = ", ".join(f"**{row['backend_alias']}**" for row in ok_rows) or "—"
    mismatch_names = ", ".join(f"**{row['backend_alias']}**" for row in ok_mismatch_rows) or "—"
    fail_names = ", ".join(f"**{row['backend_alias']}**" for row in fail_rows) or "—"

    lines = [
        "Minimal QUBO smoke: матрица **Q = [[0, −1], [−1, 0]]** (2 узла), вход **`data.npy`** "
        f"(не JSON). Ожидание: `energy_qubo={EXPECTED_ENERGY_QUBO}`, `spins_qubo={EXPECTED_SPINS_QUBO}`.",
        "",
        f"**OK ({len(ok_rows)}):** {ok_names}.",
        f"**OK, но результат ≠ эталону ({len(ok_mismatch_rows)}):** {mismatch_names}.",
        f"**FAIL ({len(fail_rows)}):** {fail_names}.",
        "",
        "JSON вместо `.npy` на scipy/QI даёт `ValueError: pickled object data` — см. manifest.",
    ]
    return "\n".join(lines)


def build_markdown_report(report_payload: dict) -> str:
    timeout_seconds = float(report_payload["timeout_seconds"])
    lines: list[str] = []
    lines.append("# Отчёт: smoke-тест QUBO / optimization на платформе ОПКВ")
    lines.append("")
    lines.append(f"**Дата (UTC):** {report_payload['generated_at_utc']}")
    lines.append(f"**Платформа:** {report_payload['platform_url']}")
    lines.append(
        f"**Задача:** 2-node QUBO, файл `{report_payload['npy_file']}` "
        f"(numpy matrix Q, shape {report_payload['matrix_shape']})",
    )
    lines.append(f"**Таймаут на backend:** {timeout_seconds:.0f} с")
    lines.append("")
    lines.append("## Краткий вывод")
    lines.append("")
    lines.append(build_report_summary(report_payload["results"]))
    lines.append("")
    lines.append("## Декларируется в API (task_class содержит optimization)")
    lines.append("")
    lines.append("| Backend (UI) | type | vendor | qubits | tasks | категория |")
    lines.append("|---|---|---|---|---|---|")
    for catalog_row in report_payload.get("service_catalog", []):
        task_text = ",".join(catalog_row.get("task_classes") or [])
        lines.append(
            f"| {catalog_row['backend_alias']} | {catalog_row.get('service_type', '—')} | "
            f"{catalog_row.get('vendor', '—')} | {catalog_row.get('qubits', '—')} | "
            f"{task_text} | {catalog_row.get('category', '—')} |",
        )
    lines.append("")
    lines.append("## Результаты smoke (.npy)")
    lines.append("")
    lines.append(
        "| Backend | type | service | статус | время, с | energy_qubo | spins_qubo | ошибка / лог |",
    )
    lines.append("|---|---|---|---|---:|---|---|---|")
    for row in report_payload["results"]:
        optimization_results = row.get("optimization_results") or {}
        energy_text = optimization_results.get("energy_qubo", "—")
        spins_text = json.dumps(optimization_results.get("spins_qubo"), ensure_ascii=False)
        if not optimization_results:
            energy_text = "—"
            spins_text = "—"
        status_label = api_status_label(row)
        duration_text = f"{row.get('duration_seconds', 0):.1f}" if not row.get("skipped") else "—"
        error_text = (row.get("error") or "—").replace("|", "\\|").replace("\n", " ")
        if row.get("logs") and error_text == "—":
            error_text = row["logs"][-1].replace("|", "\\|")
        lines.append(
            f"| {row['backend_alias']} | {row.get('service_type', '—')} | "
            f"{row.get('service_name') or '—'} | {status_label} | {duration_text} | "
            f"{energy_text} | {spins_text} | {error_text[:140]} |",
        )
    lines.append("")
    lines.append("## Формат входа (reverse-engineering API)")
    lines.append("")
    lines.append("- `POST /api/v1/files/` с `type=optimization`")
    lines.append("- `PATCH /api/v1/files/{uid}/` — multipart `data_file` = **`data.npy`** (numpy.save матрицы Q)")
    lines.append("- `POST /api/v1/files/{uid}/start/` — `{service_uid, params: {}}`")
    lines.append("- `GET /api/v1/tasks/{uid}/results/` → `{results: {energy_qubo, spins_qubo, ...}}`")
    lines.append("")
    lines.append("## Матрица Q (эталон smoke)")
    lines.append("")
    lines.append("```")
    for matrix_row in report_payload.get("matrix_Q", []):
        lines.append(str(matrix_row))
    lines.append("```")
    lines.append("")
    misleading = report_payload.get("misleading_qubo_names") or []
    if misleading:
        lines.append("## Имена с «QUBO», но без task_class optimization")
        lines.append("")
        for note_row in misleading:
            lines.append(
                f"- **{note_row['backend_alias']}** ({','.join(note_row['task_classes'])}): "
                f"{note_row['note']}",
            )
        lines.append("")
    lines.append("## Контакт поддержки")
    lines.append("")
    lines.append("- Email: opkv-support@quant-digital.ru")
    lines.append(
        "- Просьба: документировать формат `.npy` для QUBO; починить Quantum-Inspired QUBO Solver "
        "(RecursionError); ICIM RQC (qc-connector --url); уточнить отличие SimBif от scipy.",
    )
    lines.append("")
    return "\n".join(lines)


def write_report_files(output_directory: Path, report_payload: dict) -> None:
    json_path = output_directory / "qubo_smoke_report.json"
    markdown_path = output_directory / "qubo_smoke_report.md"
    docx_path = output_directory / "qubo_smoke_report.docx"
    json_path.write_text(json.dumps(report_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    markdown_path.write_text(build_markdown_report(report_payload), encoding="utf-8")
    from opkv.md_to_docx import markdown_to_docx

    try:
        markdown_to_docx(markdown_path, docx_path)
    except PermissionError:
        fallback_docx_path = output_directory / "qubo_smoke_report_latest.docx"
        markdown_to_docx(markdown_path, fallback_docx_path)
        print(f"  docx занят — сохранено: {fallback_docx_path}")


def rebuild_report_from_json(json_path: Path) -> None:
    report_payload = json.loads(json_path.read_text(encoding="utf-8"))
    load_dotenv_from_project(PROJECT_ROOT)
    client = build_http_client_from_environment(resolve_opkv_base_url(None))
    smoke_run_aliases = {row["backend_alias"] for row in report_payload["results"] if not row.get("skipped")}
    report_payload["service_catalog"] = build_service_catalog_entries(
        client.list_services(),
        smoke_run_aliases=smoke_run_aliases,
    )
    report_payload["misleading_qubo_names"] = build_non_optimization_note(client.list_services())
    write_report_files(json_path.parent, report_payload)


def run_qubo_smoke_on_optimization_backends(
    client,
    numpy_bytes: bytes,
    all_services: list[dict],
) -> list[dict]:
    target_services = filter_optimization_services(all_services)
    target_services.sort(
        key=lambda service_record: (
            0 if is_named_qubo_solver(service_record) else 1,
            str(service_record.get("type", "")),
            service_display_alias(service_record),
        ),
    )

    results: list[dict] = []
    print(f"  optimization backends={len(target_services)}")
    print()

    for run_index, service_record in enumerate(target_services, start=1):
        backend_alias = service_display_alias(service_record)
        service_name = str(service_record.get("name", ""))
        service_type = str(service_record.get("type", ""))
        print(f"[{run_index}/{len(target_services)}] {backend_alias} ({service_type}, {service_name})")

        trial_result = client.submit_qubo_trial(numpy_bytes, backend_alias)
        trial_result["service_name"] = service_name
        trial_result["service_type"] = service_type
        trial_result["service_uid"] = service_record.get("service_id")
        trial_result["category"] = classify_optimization_backend(service_record)
        trial_result["skipped"] = False
        trial_result["results_match_expected"] = results_match_expected(
            trial_result.get("optimization_results"),
        )
        results.append(trial_result)

        status_label = api_status_label(trial_result)
        if trial_result["success"]:
            print(
                f"  {status_label}  results={trial_result['optimization_results']}  "
                f"({trial_result['duration_seconds']}s)",
            )
        else:
            error_preview = (trial_result.get("error") or "")[:120]
            print(f"  {status_label}  {error_preview}  ({trial_result['duration_seconds']}s)")

    return results


def parse_command_line() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Smoke QUBO по optimization-backend'ам ОПКВ.")
    parser.add_argument("--timeout", type=int, default=60, help="Таймаут ожидания одной задачи, сек.")
    parser.add_argument("--output-dir", type=Path, default=Path("output/opkv_qasm"))
    parser.add_argument(
        "--rebuild-from-json",
        action="store_true",
        help="Пересобрать md/docx из qubo_smoke_report.json без новых прогонов.",
    )
    return parser.parse_args()


def main() -> None:
    configure_utf8_stdout()
    args = parse_command_line()
    output_directory = args.output_dir.resolve()
    json_path = output_directory / "qubo_smoke_report.json"

    if args.rebuild_from_json:
        if not json_path.is_file():
            raise SystemExit(f"Нет {json_path}")
        rebuild_report_from_json(json_path)
        print(f"Обновлено: {output_directory / 'qubo_smoke_report.md'}")
        print(f"Обновлено: {output_directory / 'qubo_smoke_report.docx'}")
        return

    manifest_path = output_directory / "smoke_qubo_manifest.json"
    npy_path = output_directory / "smoke_qubo_2node.npy"
    if not npy_path.is_file():
        raise SystemExit(f"Нет {npy_path}. Запустите: python vqe_h2_opkv_qubo_export.py")

    manifest_payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    numpy_bytes = npy_path.read_bytes()

    load_dotenv_from_project(PROJECT_ROOT)
    base_url = resolve_opkv_base_url(None)
    client = build_http_client_from_environment(base_url)
    client.poll_timeout_seconds = float(args.timeout)

    all_services = client.list_services()

    print("=" * 72)
    print("ОПКВ QUBO smoke — 2-node matrix (.npy)")
    print("=" * 72)
    print(f"  timeout={args.timeout}s")
    print()

    results = run_qubo_smoke_on_optimization_backends(client, numpy_bytes, all_services)
    smoke_run_aliases = {row["backend_alias"] for row in results if not row.get("skipped")}
    service_catalog = build_service_catalog_entries(all_services, smoke_run_aliases=smoke_run_aliases)

    report_payload = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "platform_url": base_url,
        "timeout_seconds": args.timeout,
        "npy_file": npy_path.name,
        "matrix_shape": manifest_payload.get("matrix_shape"),
        "matrix_Q": manifest_payload.get("matrix_Q"),
        "expected_energy_qubo": EXPECTED_ENERGY_QUBO,
        "expected_spins_qubo": EXPECTED_SPINS_QUBO,
        "input_format_notes": manifest_payload.get("notes_ru"),
        "results": results,
        "service_catalog": service_catalog,
        "misleading_qubo_names": build_non_optimization_note(all_services),
    }
    write_report_files(output_directory, report_payload)
    print()
    print(f"JSON: {output_directory / 'qubo_smoke_report.json'}")
    print(f"Markdown: {output_directory / 'qubo_smoke_report.md'}")
    print(f"DOCX: {output_directory / 'qubo_smoke_report.docx'}")


if __name__ == "__main__":
    main()
