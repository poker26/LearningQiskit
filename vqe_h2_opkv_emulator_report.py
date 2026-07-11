"""
Отчёт для техподдержки ОПКВ: minimal smoke (1 qubit, X, measure) на всех backend'ах,
кроме QUBO/optimization-only.

Пример:
  python vqe_h2_opkv_emulator_report.py --shots 1024 --timeout 90
  python vqe_h2_opkv_emulator_report.py --rebuild-from-json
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
from opkv.backends_catalog import OPKV_DEFERRED_BACKENDS, OPKV_GENERIC_EMULATORS
from opkv.http_client import build_http_client_from_environment
from opkv.parser_prototype import load_qasm_from_path, resolve_opkv_base_url


MANUAL_OBSERVATIONS_RU: dict[str, str] = {
    "Ideal Emulator": "Работает (API и UI). Ожидаемо counts {'1': N}.",
    "Qiskit Aer Simulator IBM": "Работает (API и UI). Стандартный Qiskit Aer.",
    "IQC Yb+ Simulator RQC": "UI: «Формат данных отличается от формата JSON».",
    "Qiskit over opkv-java": "UI: зависание на этапе выполнения.",
    "Atom MSU": "UI: нет аккаунта ЦКТ МГУ (email/пароль аккаунта доступа).",
}

QUBO_BACKEND_ALIASES: frozenset[str] = frozenset(
    {
        "QUBO Solver (scipy)",
        "Quantum-Inspired QUBO Solver",
    },
)

SKIP_NON_UNIVERSAL_MESSAGE = (
    "task_class universal отсутствует — minimal OpenQASM 2.0 не применим (пропуск)"
)


def is_qubo_service(service_record: dict) -> bool:
    backend_alias = str(service_record.get("alias", ""))
    if backend_alias in QUBO_BACKEND_ALIASES:
        return True
    service_name = str(service_record.get("name", "")).lower()
    return "qubo" in backend_alias.lower() or "qubo" in service_name


def service_supports_universal_qasm(service_record: dict) -> bool:
    task_classes = service_record.get("task_class_names_list") or []
    return "universal" in task_classes


def select_non_qubo_services(all_services: list[dict]) -> list[dict]:
    return [service_record for service_record in all_services if not is_qubo_service(service_record)]


def classify_backend(alias: str, service_type: str) -> str:
    if alias in OPKV_GENERIC_EMULATORS:
        return "generic_emulator"
    if alias in OPKV_DEFERRED_BACKENDS:
        return "deferred"
    service_type_lower = service_type.lower()
    if "hardware" in service_type_lower or "nmr" in service_type_lower:
        return "hardware"
    if "emulator" in service_type_lower or "simulator" in service_type_lower:
        return "platform_emulator"
    return "other"


def is_timeout_failure(trial_result: dict, timeout_seconds: float) -> bool:
    error_text = str(trial_result.get("error") or "").lower()
    if "timeout" in error_text:
        return True
    duration_seconds = trial_result.get("duration_seconds")
    if duration_seconds is not None and float(duration_seconds) >= timeout_seconds - 0.5:
        return True
    return False


def annotate_trial_result(trial_result: dict, *, timeout_seconds: float) -> dict:
    timed_out = is_timeout_failure(trial_result, timeout_seconds)
    trial_result["timed_out"] = timed_out
    if timed_out and trial_result.get("success") is not True:
        trial_result["slow_for_1qubit"] = True
        existing_error = trial_result.get("error") or ""
        if "1 qubit" not in existing_error.lower():
            trial_result["error"] = (
                f"{existing_error} "
                f"[1 кубит не уложился в {timeout_seconds:.0f} с — аномально медленно для smoke]"
            ).strip()
    else:
        trial_result["slow_for_1qubit"] = False
    return trial_result


def api_status_label(row: dict) -> str:
    if row.get("skipped"):
        return "SKIP"
    if row.get("success"):
        return "OK"
    if row.get("timed_out"):
        return "TIMEOUT"
    return "FAIL"


def build_service_catalog_entries(
    all_services: list[dict],
    *,
    smoke_run_aliases: set[str],
    smoke_skip_aliases: set[str],
) -> list[dict]:
    catalog_entries: list[dict] = []
    for service_record in all_services:
        if is_qubo_service(service_record):
            continue
        backend_alias = str(service_record.get("alias") or service_record.get("name"))
        if backend_alias in smoke_run_aliases:
            smoke_scope = "прогон smoke (таблица выше)"
        elif backend_alias in smoke_skip_aliases:
            smoke_scope = "пропуск — не universal QASM"
        elif service_supports_universal_qasm(service_record):
            smoke_scope = "universal, но не прогонялся"
        else:
            smoke_scope = "не universal QASM"
        catalog_entries.append(
            {
                "backend_alias": backend_alias,
                "service_name": service_record.get("name"),
                "service_type": str(service_record.get("type", "")),
                "qubits": service_record.get("qubits"),
                "task_classes": service_record.get("task_class_names_list") or [],
                "service_uid": service_record.get("service_id"),
                "smoke_scope": smoke_scope,
            },
        )
    return catalog_entries


def build_report_summary(results: list[dict], *, timeout_seconds: float) -> str:
    runnable_rows = [row for row in results if not row.get("skipped")]
    ok_rows = [row for row in runnable_rows if row.get("success")]
    timeout_rows = [row for row in runnable_rows if row.get("timed_out")]
    fail_rows = [
        row
        for row in runnable_rows
        if not row.get("success") and not row.get("timed_out")
    ]
    skip_rows = [row for row in results if row.get("skipped")]

    ok_names = ", ".join(f"**{row['backend_alias']}**" for row in ok_rows) or "—"
    timeout_names = ", ".join(f"**{row['backend_alias']}**" for row in timeout_rows) or "—"
    fail_names = ", ".join(f"**{row['backend_alias']}**" for row in fail_rows) or "—"

    lines = [
        "Minimal smoke: **1 кубит**, `X`, measure (`smoke_minimal_x.qasm`), **не H₂**. "
        f"Таймаут ожидания результата: **{timeout_seconds:.0f} с** на backend "
        "(для 1 кубита этого должно хватать с запасом).",
        "",
        f"**QUBO-solver'ы исключены** из отчёта (отдельный класс задач). "
        f"Сервисы без `universal` ({len(skip_rows)} шт.) — **SKIP**, OpenQASM туда не отправляли.",
        "",
        f"**OK ({len(ok_rows)}):** {ok_names}.",
        f"**TIMEOUT / медленнее {timeout_seconds:.0f} с ({len(timeout_rows)}):** {timeout_names}.",
        f"**FAIL без таймаута ({len(fail_rows)}):** {fail_names}.",
    ]
    return "\n".join(lines)


def build_markdown_report(report_payload: dict) -> str:
    timeout_seconds = float(report_payload["timeout_seconds"])
    lines: list[str] = []
    lines.append("# Отчёт: smoke-тест платформы ОПКВ (1 кубит)")
    lines.append("")
    lines.append(f"**Дата (UTC):** {report_payload['generated_at_utc']}")
    lines.append(f"**Платформа:** {report_payload['platform_url']}")
    lines.append(
        f"**QASM:** `smoke_minimal_x.qasm` — 1 кубит, `X`, measure "
        f"(ожидание: `{{\"1\": shots}}`)",
    )
    lines.append(f"**Shots:** {report_payload['shots']}")
    lines.append(f"**Таймаут на backend:** {timeout_seconds:.0f} с")
    lines.append("")
    lines.append("## Краткий вывод")
    lines.append("")
    lines.append(build_report_summary(report_payload["results"], timeout_seconds=timeout_seconds))
    lines.append("")
    lines.append("## Результаты smoke (все backend'ы из API, кроме QUBO)")
    lines.append("")
    lines.append(
        "| Backend (UI) | type | service | universal | статус | время, с | counts | ошибка / лог |",
    )
    lines.append("|---|---|---|---|---|---|---|---|")
    for row in report_payload["results"]:
        counts_text = json.dumps(row.get("counts"), ensure_ascii=False) if row.get("counts") else "—"
        status_label = api_status_label(row)
        duration_text = (
            f"{row.get('duration_seconds', 0):.1f}" if not row.get("skipped") else "—"
        )
        error_text = (row.get("error") or "—").replace("|", "\\|").replace("\n", " ")
        if row.get("logs") and error_text == "—":
            error_text = row["logs"][-1].replace("|", "\\|")
        lines.append(
            f"| {row['backend_alias']} | {row.get('service_type', '—')} | "
            f"{row.get('service_name') or '—'} | {row.get('supports_universal', '?')} | "
            f"{status_label} | {duration_text} | {counts_text} | {error_text[:140]} |",
        )
    lines.append("")
    lines.append("## Каталог GET /api/v1/services/ (без QUBO)")
    lines.append("")
    lines.append("| Backend (UI) | type | name | qubits | tasks | в smoke-отчёте |")
    lines.append("|---|---|---|---|---|---|")
    for catalog_row in report_payload.get("service_catalog", []):
        task_text = ",".join(catalog_row.get("task_classes") or [])
        lines.append(
            f"| {catalog_row['backend_alias']} | {catalog_row.get('service_type', '—')} | "
            f"{catalog_row.get('service_name', '—')} | {catalog_row.get('qubits', '—')} | "
            f"{task_text} | {catalog_row.get('smoke_scope', '—')} |",
        )
    excluded = report_payload.get("excluded_from_report") or sorted(QUBO_BACKEND_ALIASES)
    if excluded:
        lines.append("")
        lines.append(f"**Исключено из отчёта (QUBO):** {', '.join(excluded)}.")
    lines.append("")
    lines.append("## Наблюдения пользователя (веб-UI, вручную)")
    lines.append("")
    for backend_alias, note in report_payload.get("manual_observations_ru", MANUAL_OBSERVATIONS_RU).items():
        lines.append(f"- **{backend_alias}:** {note}")
    lines.append("")
    lines.append("## QASM (minimal smoke)")
    lines.append("")
    lines.append("```qasm")
    lines.append(report_payload["qasm_text"].strip())
    lines.append("```")
    lines.append("")
    lines.append("## Контакт поддержки")
    lines.append("")
    lines.append("- Email: opkv-support@quant-digital.ru")
    lines.append(
        "- Просьба: проверить backend'ы с FAIL/TIMEOUT на minimal OpenQASM 2.0 (1 qubit); "
        "уточнить формат входа для IQC Yb+ Simulator; доступ Atom MSU (ЦКТ МГУ).",
    )
    lines.append("")
    return "\n".join(lines)


def write_report_files(output_directory: Path, report_payload: dict) -> None:
    json_path = output_directory / "emulator_smoke_report.json"
    md_path = output_directory / "emulator_smoke_report.md"
    docx_path = output_directory / "emulator_smoke_report.docx"
    json_path.write_text(json.dumps(report_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(build_markdown_report(report_payload), encoding="utf-8")
    from opkv.md_to_docx import markdown_to_docx

    try:
        markdown_to_docx(md_path, docx_path)
    except PermissionError:
        fallback_docx_path = output_directory / "emulator_smoke_report_latest.docx"
        markdown_to_docx(md_path, fallback_docx_path)
        print(f"  docx занят — сохранено: {fallback_docx_path}")


def rebuild_report_from_json(json_path: Path) -> None:
    report_payload = json.loads(json_path.read_text(encoding="utf-8"))
    report_payload["results"] = [
        row
        for row in report_payload.get("results", [])
        if not is_qubo_service({"alias": row.get("backend_alias", "")})
    ]
    load_dotenv_from_project(PROJECT_ROOT)
    client = build_http_client_from_environment(resolve_opkv_base_url(None))
    smoke_run_aliases = {row["backend_alias"] for row in report_payload["results"] if not row.get("skipped")}
    smoke_skip_aliases = {row["backend_alias"] for row in report_payload["results"] if row.get("skipped")}
    report_payload["service_catalog"] = build_service_catalog_entries(
        client.list_services(),
        smoke_run_aliases=smoke_run_aliases,
        smoke_skip_aliases=smoke_skip_aliases,
    )
    report_payload["excluded_from_report"] = sorted(QUBO_BACKEND_ALIASES)
    write_report_files(json_path.parent, report_payload)


def run_smoke_on_all_backends(
    client,
    qasm_text: str,
    all_services: list[dict],
    *,
    shots: int,
    timeout_seconds: float,
) -> list[dict]:
    target_services = select_non_qubo_services(all_services)
    target_services.sort(
        key=lambda service_record: (
            0 if service_supports_universal_qasm(service_record) else 1,
            str(service_record.get("type", "")),
            str(service_record.get("alias") or service_record.get("name")),
        ),
    )

    results: list[dict] = []
    universal_count = sum(
        1 for service_record in target_services if service_supports_universal_qasm(service_record)
    )
    print(f"  backends (без QUBO)={len(target_services)}  universal={universal_count}")
    print()

    run_index = 0
    for service_record in target_services:
        backend_alias = str(service_record.get("alias") or service_record.get("name"))
        service_name = str(service_record.get("name", ""))
        service_type = str(service_record.get("type", ""))
        supports_universal = service_supports_universal_qasm(service_record)

        if not supports_universal:
            print(f"[skip] {backend_alias} ({service_type}) — не universal")
            results.append(
                {
                    "backend_alias": backend_alias,
                    "service_name": service_name,
                    "service_type": service_type,
                    "service_uid": service_record.get("service_id"),
                    "supports_universal": False,
                    "skipped": True,
                    "success": False,
                    "counts": None,
                    "error": SKIP_NON_UNIVERSAL_MESSAGE,
                    "logs": [],
                    "duration_seconds": 0.0,
                    "timed_out": False,
                    "slow_for_1qubit": False,
                    "category": classify_backend(backend_alias, service_type),
                },
            )
            continue

        run_index += 1
        print(f"[{run_index}/{universal_count}] {backend_alias} ({service_type}, {service_name})")
        trial_result = client.submit_qasm_trial(qasm_text, backend_alias, shots=shots)
        trial_result["service_name"] = service_name
        trial_result["service_type"] = service_type
        trial_result["service_uid"] = service_record.get("service_id")
        trial_result["supports_universal"] = True
        trial_result["skipped"] = False
        trial_result["category"] = classify_backend(backend_alias, service_type)
        annotate_trial_result(trial_result, timeout_seconds=timeout_seconds)
        results.append(trial_result)

        status_label = api_status_label(trial_result)
        if trial_result["success"]:
            print(
                f"  {status_label}  counts={trial_result['counts']}  "
                f"({trial_result['duration_seconds']}s)",
            )
        else:
            error_preview = (trial_result.get("error") or "")[:120]
            print(f"  {status_label}  {error_preview}  ({trial_result['duration_seconds']}s)")

    return results


def parse_command_line() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Отчёт smoke по всем backend'ам ОПКВ (кроме QUBO), 1 кубит.",
    )
    parser.add_argument("--shots", type=int, default=1024)
    parser.add_argument(
        "--timeout",
        type=int,
        default=90,
        help="Таймаут ожидания одной задачи, сек. (1 qubit должен уложиться).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output/opkv_qasm"),
    )
    parser.add_argument(
        "--rebuild-from-json",
        action="store_true",
        help="Пересобрать md/docx из emulator_smoke_report.json без новых прогонов.",
    )
    return parser.parse_args()


def main() -> None:
    configure_utf8_stdout()
    args = parse_command_line()
    output_directory = args.output_dir.resolve()
    json_path = output_directory / "emulator_smoke_report.json"
    if args.rebuild_from_json:
        if not json_path.is_file():
            raise SystemExit(f"Нет {json_path}")
        rebuild_report_from_json(json_path)
        print(f"Обновлено: {output_directory / 'emulator_smoke_report.md'}")
        print(f"Обновлено: {output_directory / 'emulator_smoke_report.docx'}")
        return

    load_dotenv_from_project(PROJECT_ROOT)
    base_url = resolve_opkv_base_url(None)
    qasm_path = output_directory / "smoke_minimal_x.qasm"
    if not qasm_path.is_file():
        raise SystemExit(f"Нет {qasm_path}. Запустите: python vqe_h2_opkv_export.py --mode minimal")
    qasm_text = load_qasm_from_path(qasm_path)

    client = build_http_client_from_environment(base_url)
    client.poll_timeout_seconds = float(args.timeout)

    all_services = client.list_services()

    print("=" * 72)
    print("ОПКВ platform smoke — 1 qubit (без QUBO)")
    print("=" * 72)
    print(f"  shots={args.shots}  timeout={args.timeout}s")
    print()

    results = run_smoke_on_all_backends(
        client,
        qasm_text,
        all_services,
        shots=args.shots,
        timeout_seconds=float(args.timeout),
    )
    smoke_run_aliases = {row["backend_alias"] for row in results if not row.get("skipped")}
    smoke_skip_aliases = {row["backend_alias"] for row in results if row.get("skipped")}
    service_catalog = build_service_catalog_entries(
        all_services,
        smoke_run_aliases=smoke_run_aliases,
        smoke_skip_aliases=smoke_skip_aliases,
    )

    report_payload = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "platform_url": base_url,
        "shots": args.shots,
        "timeout_seconds": args.timeout,
        "qasm_file": "smoke_minimal_x.qasm",
        "qasm_text": qasm_text,
        "results": results,
        "service_catalog": service_catalog,
        "excluded_from_report": sorted(QUBO_BACKEND_ALIASES),
        "manual_observations_ru": MANUAL_OBSERVATIONS_RU,
    }
    write_report_files(output_directory, report_payload)
    print()
    print(f"JSON: {output_directory / 'emulator_smoke_report.json'}")
    print(f"Markdown: {output_directory / 'emulator_smoke_report.md'}")
    print(f"DOCX: {output_directory / 'emulator_smoke_report.docx'}")


if __name__ == "__main__":
    main()
