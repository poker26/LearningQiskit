"""
Прототип CLI клиента ОПКВ: submit_qasm(qasm, backend) → counts.

HTTP-автоматизация (рекомендуется):
  python vqe_h2_opkv_run.py --mode smoke --backend "Ideal Emulator" --shots 1024
  python vqe_h2_opkv_run.py --manifest output/opkv_qasm/energy_uccsd/energy_manifest.json --compute-energy

Низкоуровневый CLI:
  python opkv/parser_prototype.py login
  python opkv/parser_prototype.py smoke --client http
  python opkv/parser_prototype.py submit --qasm-file output/opkv_qasm/smoke_hf_measure.qasm --client http
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ibmq_experiment import configure_utf8_stdout, load_dotenv_from_project
from opkv.http_client import build_http_client_from_environment, login_for_tokens
from opkv.models import (
    DEFAULT_KNOWN_BACKENDS,
    DEFAULT_OPKV_API_PREFIX,
    DEFAULT_OPKV_BASE_URL,
    BaseOpkvClient,
    OpkvClientError,
    OpkvJobResult,
)

OPKV_SPA_ROUTES = (
    "/",
    "/auth/sign-in",
    "/auth/sign-up",
    "/password/reset",
    "/dashboard",
    "/circuits/:id/:action?",
    "/backends",
    "/emulators",
    "/tasks/:fileId/:id",
    "/algorithms",
    "/monitoring",
    "/quantum-backends-tasks",
    "/adiabatic/:id",
)

OPKV_API_ROUTES = (
    "POST /api/v1/token/",
    "POST /api/v1/token/refresh/",
    "GET /api/v1/me/",
    "GET /api/v1/services/",
    "POST /api/v1/files/",
    "PATCH /api/v1/files/{uid}/",
    "POST /api/v1/files/{uid}/start/",
    "POST /api/v1/files/{uid}/transpile/",
    "GET /api/v1/tasks/{uid}/results/",
    "POST /api/v1/tiles/start/",
    "GET /api/v1/laboratory/list/",
)


class StubOpkvClient(BaseOpkvClient):
    def submit_qasm(
        self,
        qasm: str,
        backend: str,
        *,
        shots: int = 4096,
    ) -> OpkvJobResult:
        if not qasm.strip().startswith("OPENQASM"):
            raise OpkvClientError("Ожидается OpenQASM 2 (первая строка OPENQASM 2.0;).")
        if backend not in DEFAULT_KNOWN_BACKENDS:
            print(f"[stub] Предупреждение: backend '{backend}' не в списке известных.")
        return OpkvJobResult(
            counts={"0000": shots},
            backend=backend,
            shots=shots,
            job_id="stub-0000",
            raw_response={"mode": "stub"},
        )


def opkv_login_for_access_token(
    base_url: str,
    username: str,
    password: str,
    *,
    remember_me: bool = True,
) -> str:
    del remember_me
    return login_for_tokens(base_url, username, password).access_token


class PlaywrightOpkvClient(BaseOpkvClient):
    def __init__(
        self,
        base_url: str,
        storage_state_path: Path | None = None,
        headless: bool = True,
    ) -> None:
        self.base_url = base_url
        self.storage_state_path = storage_state_path
        self.headless = headless

    def submit_qasm(
        self,
        qasm: str,
        backend: str,
        *,
        shots: int = 4096,
    ) -> OpkvJobResult:
        del qasm, backend, shots
        try:
            from playwright.sync_api import sync_playwright
        except ImportError as import_error:
            raise OpkvClientError(
                "Для PlaywrightOpkvClient: pip install -r opkv/requirements-automation.txt "
                "&& playwright install chromium",
            ) from import_error

        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=self.headless)
            context_kwargs: dict = {}
            if self.storage_state_path and self.storage_state_path.is_file():
                context_kwargs["storage_state"] = str(self.storage_state_path)
            context = browser.new_context(**context_kwargs)
            page = context.new_page()
            page.goto(self.base_url, wait_until="networkidle")
            raise OpkvClientError(
                "PlaywrightOpkvClient не реализован — используйте --client http "
                "или vqe_h2_opkv_run.py.",
            )


def submit_qasm(
    qasm: str,
    backend: str,
    *,
    shots: int = 4096,
    client: BaseOpkvClient | None = None,
) -> dict[str, int]:
    active_client = client or StubOpkvClient()
    job_result = active_client.submit_qasm(qasm, backend, shots=shots)
    return job_result.counts


def build_client_from_args(args: argparse.Namespace) -> BaseOpkvClient:
    if args.client == "stub":
        return StubOpkvClient()
    if args.client == "http":
        return build_http_client_from_environment(
            args.base_url,
            username=args.username,
            password=args.password,
            access_token=args.bearer_token,
        )
    if args.client == "playwright":
        storage_path = Path(args.storage_state) if args.storage_state else None
        return PlaywrightOpkvClient(
            base_url=args.base_url,
            storage_state_path=storage_path,
            headless=not args.no_headless,
        )
    raise ValueError(f"Неизвестный client: {args.client}")


def load_qasm_from_path(qasm_path: Path) -> str:
    if not qasm_path.is_file():
        raise FileNotFoundError(f"QASM не найден: {qasm_path}")
    return qasm_path.read_text(encoding="utf-8")


def run_smoke_check(args: argparse.Namespace) -> OpkvJobResult:
    smoke_qasm_path = PROJECT_ROOT / "output" / "opkv_qasm" / "smoke_hf_measure.qasm"
    if not smoke_qasm_path.is_file():
        print(
            f"[smoke] Файл {smoke_qasm_path} отсутствует. "
            "Сначала: python vqe_h2_opkv_export.py --mode smoke",
        )
        qasm_text = 'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[4];\ncreg c[4];\n'
    else:
        qasm_text = load_qasm_from_path(smoke_qasm_path)

    if args.dry_run:
        print("[smoke] dry-run: QASM загружен, submit не выполняется.")
        print(f"  backend={args.backend!r}, shots={args.shots}, client={args.client}")
        print(f"  QASM length={len(qasm_text)} chars")
        return OpkvJobResult(counts={}, backend=args.backend, shots=args.shots, job_id=None)

    client = build_client_from_args(args)
    return client.submit_qasm(qasm_text, args.backend, shots=args.shots)


def resolve_opkv_base_url(cli_base_url: str | None = None) -> str:
    load_dotenv_from_project(PROJECT_ROOT)
    environment_base_url = os.environ.get("OPKV_BASE_URL", "").strip().rstrip("/")
    if cli_base_url and cli_base_url.rstrip("/") != DEFAULT_OPKV_BASE_URL:
        return cli_base_url.rstrip("/")
    if environment_base_url:
        return environment_base_url
    return DEFAULT_OPKV_BASE_URL


def parse_command_line() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CLI клиента ОПКВ (submit_qasm → counts).")
    parser.add_argument(
        "command",
        choices=["submit", "smoke", "login", "services"],
        help="login/services — API; submit/smoke — QASM.",
    )
    parser.add_argument("--qasm-file", type=Path, help="Путь к .qasm (command=submit).")
    parser.add_argument(
        "--backend",
        default="Ideal Emulator",
        help=f"Backend из UI ОПКВ. Известные: {', '.join(DEFAULT_KNOWN_BACKENDS[:3])}, …",
    )
    parser.add_argument("--shots", type=int, default=4096)
    parser.add_argument(
        "--client",
        choices=["stub", "http", "playwright"],
        default="http",
        help="Реализация клиента (http — REST API).",
    )
    parser.add_argument("--base-url", default=DEFAULT_OPKV_BASE_URL)
    parser.add_argument("--bearer-token", default=None, help="JWT access (или OPKV_ACCESS_TOKEN).")
    parser.add_argument("--session-cookie", default=None, help="Legacy, не используется HTTP-клиентом.")
    parser.add_argument("--storage-state", type=Path, default=None)
    parser.add_argument("--no-headless", action="store_true")
    parser.add_argument("--username", default=None)
    parser.add_argument("--password", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--output-json", type=Path, default=None)
    return parser.parse_args()


def load_credentials_from_env(args: argparse.Namespace) -> tuple[str, str]:
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env")
    username = args.username or os.environ.get("OPKV_USERNAME", "").strip()
    password = args.password or os.environ.get("OPKV_PASSWORD", "").strip()
    if not username or not password:
        raise OpkvClientError("Нужны --username/--password или OPKV_USERNAME/OPKV_PASSWORD в .env")
    return username, password


def run_login_check(args: argparse.Namespace) -> None:
    if args.dry_run:
        print("[login] dry-run: POST /api/v1/token/ не вызывается.")
        return
    username, password = load_credentials_from_env(args)
    access_token = opkv_login_for_access_token(args.base_url, username, password)
    print("[login] OK — access token получен (не печатаем целиком).")
    print(f"  token length={len(access_token)} chars")
    print("  Сохраните в .env: OPKV_ACCESS_TOKEN=... (файл в .gitignore)")


def run_services_list(args: argparse.Namespace) -> None:
    if args.dry_run:
        print("[services] dry-run")
        return
    client = build_client_from_args(args)
    from opkv.http_client import HttpOpkvClient

    if not isinstance(client, HttpOpkvClient):
        raise OpkvClientError("command=services требует --client http")
    for service_record in client.list_services():
        service_uid = service_record.get("id") or service_record.get("uid")
        service_name = service_record.get("name") or service_record.get("title")
        print(f"{service_uid}\t{service_name}")


def main() -> None:
    configure_utf8_stdout()
    load_dotenv_from_project(PROJECT_ROOT)
    args = parse_command_line()
    args.base_url = resolve_opkv_base_url(args.base_url)

    print("=" * 72)
    print("ОПКВ parser prototype — submit_qasm → counts")
    print("=" * 72)
    print(f"  command={args.command}  client={args.client}  backend={args.backend!r}")
    print()

    if args.command == "login":
        run_login_check(args)
        return
    if args.command == "services":
        run_services_list(args)
        return

    if args.command == "smoke":
        job_result = run_smoke_check(args)
    elif args.command == "submit":
        if args.qasm_file is None:
            raise SystemExit("Укажите --qasm-file для command=submit")
        qasm_text = load_qasm_from_path(args.qasm_file.resolve())
        if args.dry_run:
            print(f"[submit] dry-run: {args.qasm_file} ({len(qasm_text)} chars)")
            job_result = OpkvJobResult(counts={}, backend=args.backend, shots=args.shots)
        else:
            client = build_client_from_args(args)
            job_result = client.submit_qasm(qasm_text, args.backend, shots=args.shots)
    else:
        raise SystemExit(f"Неизвестная command: {args.command}")

    if job_result.counts:
        print("Counts:")
        for bitstring, shot_count in sorted(job_result.counts.items()):
            print(f"  {bitstring}: {shot_count}")
        print(f"  total shots: {sum(job_result.counts.values())}")

    if args.output_json:
        output_path = args.output_json
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(job_result.to_counts_json_payload(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"JSON: {output_path}")

    print()
    print("Пакетный запуск: python vqe_h2_opkv_run.py --mode smoke")


if __name__ == "__main__":
    main()
