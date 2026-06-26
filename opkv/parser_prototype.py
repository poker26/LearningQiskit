"""
Прототип клиента ОПКВ: submit_qasm(qasm, backend) → counts.

Платформа без публичного API → два задела:
  - PlaywrightOpkvClient  — UI-автоматизация (TODO: селекторы после HAR/скрина)
  - HttpOpkvClient        — прямой REST (TODO: endpoint'ы из HAR)

Примеры:
  python opkv/parser_prototype.py smoke --dry-run
  python opkv/parser_prototype.py submit --qasm-file output/opkv_qasm/smoke_hf_measure.qasm \\
      --backend "Ideal Emulator" --shots 1024 --client stub
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ibmq_experiment import configure_utf8_stdout, ensure_output_directory


DEFAULT_OPKV_BASE_URL = "https://opkv.quant-digital.ru"
DEFAULT_KNOWN_BACKENDS = (
    "Ideal Emulator",
    "Qiskit Aer Simulator IBM",
    "IQC Yb+ Simulator RQC",
    "IQC Yb+ RQC",
    "Atom MSU",
    "SpinQ Triangulum",
    "IQC Ca+ RQC",
    "Superconducting qubits",
    "Qiskit over opkv-java",
)


@dataclass
class OpkvJobResult:
    """Результат одного прогона на ОПКВ."""

    counts: dict[str, int]
    backend: str
    shots: int
    job_id: str | None = None
    raw_response: dict | None = field(default=None, repr=False)

    def to_counts_json_payload(self) -> dict:
        return {
            "opkv_backend": self.backend,
            "shots": self.shots,
            "counts": self.counts,
            "job_id": self.job_id,
        }


class OpkvClientError(RuntimeError):
    """Ошибка клиента ОПКВ (сеть, UI, парсинг)."""


class BaseOpkvClient(ABC):
    """Базовый интерфейс клиента ОПКВ."""

    @abstractmethod
    def submit_qasm(
        self,
        qasm: str,
        backend: str,
        *,
        shots: int = 4096,
    ) -> OpkvJobResult:
        """Отправить OpenQASM 2 на backend и вернуть counts."""


class StubOpkvClient(BaseOpkvClient):
    """Заглушка для тестов интерфейса без доступа к платформе."""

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


class HttpOpkvClient(BaseOpkvClient):
    """
    HTTP-клиент после reverse-engineering HAR.

    TODO (после HAR от пользователя):
      - OPKV_SUBMIT_PATH, OPKV_POLL_PATH
      - CSRF / Authorization headers
      - парсинг counts из JSON ответа
    """

    def __init__(
        self,
        base_url: str,
        bearer_token: str | None = None,
        session_cookie: str | None = None,
        submit_path: str = "/api/jobs",
        poll_path_template: str = "/api/jobs/{job_id}",
        poll_interval_seconds: float = 2.0,
        poll_timeout_seconds: float = 300.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.bearer_token = bearer_token
        self.session_cookie = session_cookie
        self.submit_path = submit_path
        self.poll_path_template = poll_path_template
        self.poll_interval_seconds = poll_interval_seconds
        self.poll_timeout_seconds = poll_timeout_seconds

    def _build_headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.bearer_token:
            headers["Authorization"] = f"Bearer {self.bearer_token}"
        if self.session_cookie:
            headers["Cookie"] = self.session_cookie
        return headers

    def submit_qasm(
        self,
        qasm: str,
        backend: str,
        *,
        shots: int = 4096,
    ) -> OpkvJobResult:
        try:
            import httpx
        except ImportError as import_error:
            raise OpkvClientError(
                "Для HttpOpkvClient установите: pip install httpx",
            ) from import_error

        if not self.base_url.startswith("http"):
            raise OpkvClientError(
                "Задайте --base-url или OPKV_BASE_URL (см. opkv/AUTOMATION_PLAN.md).",
            )

        submit_url = f"{self.base_url.rstrip('/')}{self.submit_path}"
        payload = {
            "qasm": qasm,
            "backend": backend,
            "shots": shots,
        }

        with httpx.Client(timeout=60.0) as http_client:
            submit_response = http_client.post(
                submit_url,
                json=payload,
                headers=self._build_headers(),
            )
            submit_response.raise_for_status()
            submit_body = submit_response.json()

        job_id = submit_body.get("job_id") or submit_body.get("id")
        if not job_id:
            raise OpkvClientError(
                f"Ответ submit не содержит job_id (TODO: уточнить по HAR): {submit_body!r}",
            )

        deadline = time.monotonic() + self.poll_timeout_seconds
        poll_url = f"{self.base_url}{self.poll_path_template.format(job_id=job_id)}"

        with httpx.Client(timeout=60.0) as http_client:
            while time.monotonic() < deadline:
                poll_response = http_client.get(poll_url, headers=self._build_headers())
                poll_response.raise_for_status()
                poll_body = poll_response.json()
                status = poll_body.get("status", poll_body.get("state", "")).lower()
                if status in {"completed", "done", "success", "finished"}:
                    counts_raw = poll_body.get("counts") or poll_body.get("result", {}).get("counts")
                    if not isinstance(counts_raw, dict):
                        raise OpkvClientError(
                            f"Не удалось извлечь counts (TODO: HAR): {poll_body!r}",
                        )
                    counts = {str(key): int(value) for key, value in counts_raw.items()}
                    return OpkvJobResult(
                        counts=counts,
                        backend=backend,
                        shots=sum(counts.values()),
                        job_id=str(job_id),
                        raw_response=poll_body,
                    )
                if status in {"failed", "error", "cancelled"}:
                    raise OpkvClientError(f"Job {job_id} завершился со статусом {status!r}")
                time.sleep(self.poll_interval_seconds)

        raise OpkvClientError(f"Timeout ожидания job {job_id} ({self.poll_timeout_seconds}s)")


class PlaywrightOpkvClient(BaseOpkvClient):
    """
    UI-автоматизация через Playwright.

    TODO (после login + скрина QASM-страницы):
      - login: поля Login / Password, кнопка Sign in (старт: https://opkv.quant-digital.ru/)
      - сохранить storage_state после ручного входа
      - селекторы textarea QASM, select backend, shots, кнопка Run
      - ожидание блока results
      - parse_counts_from_dom()
    """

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
        try:
            from playwright.sync_api import sync_playwright
        except ImportError as import_error:
            raise OpkvClientError(
                "Для PlaywrightOpkvClient: pip install -r opkv/requirements-automation.txt "
                "&& playwright install chromium",
            ) from import_error

        if not self.base_url.startswith("http"):
            raise OpkvClientError(
                "Задайте --base-url или OPKV_BASE_URL (см. opkv/AUTOMATION_PLAN.md).",
            )

        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=self.headless)
            context_kwargs: dict = {}
            if self.storage_state_path and self.storage_state_path.is_file():
                context_kwargs["storage_state"] = str(self.storage_state_path)
            context = browser.new_context(**context_kwargs)
            page = context.new_page()
            page.goto(self.base_url, wait_until="networkidle")

            raise OpkvClientError(
                "PlaywrightOpkvClient: селекторы UI не заданы. "
                "Пришлите URL, скрин формы и HAR — см. opkv/AUTOMATION_PLAN.md. "
                f"Страница загружена: {page.url}",
            )


def submit_qasm(
    qasm: str,
    backend: str,
    *,
    shots: int = 4096,
    client: BaseOpkvClient | None = None,
) -> dict[str, int]:
    """
    Удобная обёртка: submit_qasm(qasm, backend) -> counts.

    По умолчанию использует StubOpkvClient (без сети).
    """
    active_client = client or StubOpkvClient()
    job_result = active_client.submit_qasm(qasm, backend, shots=shots)
    return job_result.counts


def build_client_from_args(args: argparse.Namespace) -> BaseOpkvClient:
    if args.client == "stub":
        return StubOpkvClient()
    if args.client == "http":
        return HttpOpkvClient(
            base_url=args.base_url,
            bearer_token=args.bearer_token,
            session_cookie=args.session_cookie,
            submit_path=args.submit_path,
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
        return OpkvJobResult(
            counts={},
            backend=args.backend,
            shots=args.shots,
            job_id=None,
        )

    client = build_client_from_args(args)
    return client.submit_qasm(qasm_text, args.backend, shots=args.shots)


def parse_command_line() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Прототип клиента ОПКВ (submit_qasm → counts).")
    parser.add_argument(
        "command",
        choices=["submit", "smoke"],
        help="submit — один QASM-файл; smoke — проверка smoke_hf_measure.qasm.",
    )
    parser.add_argument(
        "--qasm-file",
        type=Path,
        help="Путь к .qasm (для command=submit).",
    )
    parser.add_argument(
        "--backend",
        default="Ideal Emulator",
        help=f"Backend из dropdown ОПКВ. Известные: {', '.join(DEFAULT_KNOWN_BACKENDS[:3])}, …",
    )
    parser.add_argument(
        "--shots",
        type=int,
        default=4096,
        help="Число shots.",
    )
    parser.add_argument(
        "--client",
        choices=["stub", "http", "playwright"],
        default="stub",
        help="Реализация клиента (stub без сети).",
    )
    parser.add_argument(
        "--base-url",
        default=DEFAULT_OPKV_BASE_URL,
        help="Базовый URL платформы ОПКВ.",
    )
    parser.add_argument(
        "--bearer-token",
        default=None,
        help="Bearer token (если найден в HAR).",
    )
    parser.add_argument(
        "--session-cookie",
        default=None,
        help="Cookie header целиком (если session-based auth).",
    )
    parser.add_argument(
        "--submit-path",
        default="/api/jobs",
        help="Путь POST submit (HttpOpkvClient, уточнить по HAR).",
    )
    parser.add_argument(
        "--storage-state",
        type=Path,
        default=None,
        help="Playwright storage_state.json после ручного login.",
    )
    parser.add_argument(
        "--no-headless",
        action="store_true",
        help="Playwright: показать браузер.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Не вызывать платформу (smoke).",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Сохранить counts в JSON (формат vqe_h2_opkv_energy).",
    )
    return parser.parse_args()


def main() -> None:
    configure_utf8_stdout()
    args = parse_command_line()

    print("=" * 72)
    print("ОПКВ parser prototype — submit_qasm → counts")
    print("=" * 72)
    print(f"  command={args.command}  client={args.client}  backend={args.backend!r}")
    print()

    if args.command == "smoke":
        job_result = run_smoke_check(args)
    else:
        if args.qasm_file is None:
            raise SystemExit("Укажите --qasm-file для command=submit")
        qasm_text = load_qasm_from_path(args.qasm_file.resolve())
        if args.dry_run:
            print(f"[submit] dry-run: {args.qasm_file} ({len(qasm_text)} chars)")
            job_result = OpkvJobResult(counts={}, backend=args.backend, shots=args.shots)
        else:
            client = build_client_from_args(args)
            job_result = client.submit_qasm(qasm_text, args.backend, shots=args.shots)

    if job_result.counts:
        print("Counts:")
        for bitstring, shot_count in sorted(job_result.counts.items()):
            print(f"  {bitstring}: {shot_count}")
        print(f"  total shots: {sum(job_result.counts.values())}")

    if args.output_json:
        output_path = args.output_json
        ensure_output_directory(output_path.parent)
        output_path.write_text(
            json.dumps(job_result.to_counts_json_payload(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"JSON: {output_path}")

    print()
    print("Документация: opkv/AUTOMATION_PLAN.md")
    print("Ручной fallback: vqe_h2_opkv_export.py + vqe_h2_opkv_energy.py")


if __name__ == "__main__":
    main()
