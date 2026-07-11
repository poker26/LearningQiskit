"""
HTTP-клиент ОПКВ: QASM → counts без веб-UI.

Цепочка (HAR + reverse-engineering SPA bundle, 2026-06):
  POST /api/v1/files/              — создать circuit (type=universal)
  PATCH /api/v1/files/{uid}/       — загрузить QASM (multipart data_file)
  POST /api/v1/files/{uid}/start/  — запуск {service_uid, params.num_shots}
  GET  /api/v1/tasks/{uid}/results/ — counts в поле results
"""

from __future__ import annotations

import os
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from opkv.models import (
    DEFAULT_KNOWN_BACKENDS,
    DEFAULT_OPKV_API_PREFIX,
    DEFAULT_OPKV_BASE_URL,
    BaseOpkvClient,
    OpkvClientError,
    OpkvJobResult,
)


BACKEND_NAME_ALIASES: dict[str, tuple[str, ...]] = {
    "ideal emulator": ("ideem_ideal", "ideal"),
    "qiskit aer simulator ibm": ("aer", "qiskit"),
    "iqc yb+ simulator rqc": ("yb+", "simulator"),
    "iqc yb+ rqc": ("yb+", "rqc"),
    "atom msu": ("atom", "msu"),
    "spinq triangulum": ("spinq", "triangulum"),
    "iqc ca+ rqc": ("ca+", "rqc"),
    "superconducting qubits": ("superconduct",),
    "qiskit over opkv-java": ("opkv-java", "java"),
}


@dataclass
class OpkvServiceInfo:
    service_uid: str
    service_name: str
    raw: dict[str, Any] = field(repr=False)


@dataclass
class OpkvAuthCredentials:
    access_token: str
    refresh_token: str | None = None


def normalize_backend_label(backend_label: str) -> str:
    return " ".join(backend_label.strip().lower().split())


def slugify_backend_alias(backend_alias: str) -> str:
    import re

    slug_text = backend_alias.strip().lower()
    slug_text = re.sub(r"[^a-z0-9]+", "_", slug_text)
    return slug_text.strip("_") or "backend"


def filter_universal_emulator_services(service_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    universal_emulators: list[dict[str, Any]] = []
    for service_record in service_records:
        if str(service_record.get("type", "")).lower() != "emulator":
            continue
        task_class_names = service_record.get("task_class_names_list") or []
        if "universal" in task_class_names:
            universal_emulators.append(service_record)
    return universal_emulators


def filter_optimization_services(service_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    optimization_services: list[dict[str, Any]] = []
    for service_record in service_records:
        task_class_names = service_record.get("task_class_names_list") or []
        if "optimization" in task_class_names:
            optimization_services.append(service_record)
    return optimization_services


def service_display_alias(service_record: dict[str, Any]) -> str:
    return str(
        service_record.get("alias")
        or service_record.get("title")
        or service_record.get("display_name")
        or service_record.get("name")
        or service_record.get("service_id")
        or "unknown",
    )


def service_matches_backend(service_record: dict[str, Any], backend_label: str) -> bool:
    normalized_backend = normalize_backend_label(backend_label)
    searchable_text_parts: list[str] = []
    for field_name in ("name", "title", "display_name", "description", "alias", "backend_type"):
        field_value = service_record.get(field_name)
        if isinstance(field_value, str) and field_value.strip():
            searchable_text_parts.append(field_value.strip().lower())
    combined_text = " ".join(searchable_text_parts)
    if normalized_backend in combined_text:
        return True
    alias_needles = BACKEND_NAME_ALIASES.get(normalized_backend, ())
    return any(needle in combined_text for needle in alias_needles)


def extract_service_list(services_payload: Any) -> list[dict[str, Any]]:
    if isinstance(services_payload, list):
        return [item for item in services_payload if isinstance(item, dict)]
    if isinstance(services_payload, dict):
        for key in ("results", "data", "services"):
            nested = services_payload.get(key)
            if isinstance(nested, list):
                return [item for item in nested if isinstance(item, dict)]
    raise OpkvClientError(f"Неожиданный формат /services/: {type(services_payload)!r}")


def resolve_service_uid(
    services_payload: Any,
    backend_label: str,
) -> OpkvServiceInfo:
    service_records = extract_service_list(services_payload)
    matched_records = [
        record for record in service_records if service_matches_backend(record, backend_label)
    ]
    if not matched_records:
        available_names = [
            str(record.get("name") or record.get("title") or record.get("uid") or record.get("id"))
            for record in service_records
        ]
        raise OpkvClientError(
            f"Backend {backend_label!r} не найден в GET /services/. "
            f"Доступно: {', '.join(name for name in available_names if name)}",
        )
    if len(matched_records) > 1:
        exact_name_matches = [
            record
            for record in matched_records
            if normalize_backend_label(str(record.get("name", ""))) == normalize_backend_label(backend_label)
        ]
        if len(exact_name_matches) == 1:
            matched_records = exact_name_matches
        else:
            preferred_ideal = [
                record
                for record in matched_records
                if "ideem_ideal" in str(record.get("name", "")).lower()
            ]
            if len(preferred_ideal) == 1:
                matched_records = preferred_ideal
    chosen_record = matched_records[0]
    service_uid = str(
        chosen_record.get("id")
        or chosen_record.get("uid")
        or chosen_record.get("service_id")
        or ""
    )
    service_name = str(chosen_record.get("name") or chosen_record.get("title") or service_uid)
    if not service_uid:
        raise OpkvClientError(f"У сервиса нет id/uid: {chosen_record!r}")
    return OpkvServiceInfo(service_uid=service_uid, service_name=service_name, raw=chosen_record)


def login_for_tokens(base_url: str, username: str, password: str) -> OpkvAuthCredentials:
    try:
        import httpx
    except ImportError as import_error:
        raise OpkvClientError("pip install httpx") from import_error

    token_url = f"{base_url.rstrip('/')}{DEFAULT_OPKV_API_PREFIX}/token/"
    max_attempts = 4
    retryable_exceptions = (
        httpx.ConnectTimeout,
        httpx.ReadTimeout,
        httpx.ConnectError,
        httpx.RemoteProtocolError,
    )
    for attempt_index in range(max_attempts):
        try:
            login_response = httpx.post(
                token_url,
                json={"username": username, "password": password, "remember_me": True},
                timeout=120.0,
            )
            login_response.raise_for_status()
            login_body = login_response.json()
            access_token = login_body.get("access")
            if not access_token:
                raise OpkvClientError(f"Нет access в ответе login: {login_response.text[:200]}")
            refresh_token = login_body.get("refresh")
            return OpkvAuthCredentials(
                access_token=str(access_token),
                refresh_token=str(refresh_token) if refresh_token else None,
            )
        except retryable_exceptions as network_error:
            if attempt_index + 1 >= max_attempts:
                raise OpkvClientError(
                    f"Login ОПКВ: {network_error} (попытка {attempt_index + 1}/{max_attempts})",
                ) from network_error
            time.sleep(2.0 * (attempt_index + 1))
    raise OpkvClientError("Login ОПКВ не удался.")


def build_http_client_from_environment(
    base_url: str | None = None,
    *,
    username: str | None = None,
    password: str | None = None,
    access_token: str | None = None,
) -> "HttpOpkvClient":
    resolved_base_url = (base_url or os.environ.get("OPKV_BASE_URL") or DEFAULT_OPKV_BASE_URL).rstrip("/")
    resolved_access_token = (access_token or os.environ.get("OPKV_ACCESS_TOKEN", "")).strip()
    resolved_username = (username or os.environ.get("OPKV_USERNAME", "")).strip()
    resolved_password = (password or os.environ.get("OPKV_PASSWORD", "")).strip()
    refresh_token = os.environ.get("OPKV_REFRESH_TOKEN", "").strip() or None

    if not resolved_access_token:
        if not resolved_username or not resolved_password:
            raise OpkvClientError(
                "Нужны OPKV_ACCESS_TOKEN или OPKV_USERNAME/OPKV_PASSWORD в .env "
                "(или флаги --username/--password).",
            )
        login_payload = login_for_tokens(resolved_base_url, resolved_username, resolved_password)
        resolved_access_token = login_payload.access_token
        refresh_token = login_payload.refresh_token

    return HttpOpkvClient(
        base_url=resolved_base_url,
        access_token=resolved_access_token,
        refresh_token=refresh_token,
        username=resolved_username or None,
        password=resolved_password or None,
    )


class HttpOpkvClient(BaseOpkvClient):
    """REST-клиент ОПКВ по HAR smoke-прогона (2026-06-26)."""

    def __init__(
        self,
        base_url: str,
        access_token: str,
        refresh_token: str | None = None,
        username: str | None = None,
        password: str | None = None,
        poll_interval_seconds: float = 1.0,
        poll_timeout_seconds: float = 300.0,
        reuse_file_uid: str | None = None,
        delete_file_after_run: bool = False,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.access_token = access_token
        self.refresh_token = refresh_token
        self.username = username
        self.password = password
        self.poll_interval_seconds = poll_interval_seconds
        self.poll_timeout_seconds = poll_timeout_seconds
        self.reuse_file_uid = reuse_file_uid
        self.delete_file_after_run = delete_file_after_run
        self._service_cache: dict[str, OpkvServiceInfo] = {}

    @property
    def api_root(self) -> str:
        return f"{self.base_url}{DEFAULT_OPKV_API_PREFIX}"

    def _authorization_headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.access_token}",
            "Accept": "application/json",
        }

    def _refresh_access_token(self) -> None:
        try:
            import httpx
        except ImportError as import_error:
            raise OpkvClientError("pip install httpx") from import_error

        refresh_url = f"{self.api_root}/token/refresh/"
        if self.refresh_token:
            refresh_response = httpx.post(
                refresh_url,
                json={"refresh": self.refresh_token},
                timeout=60.0,
            )
        else:
            refresh_response = httpx.post(refresh_url, timeout=60.0)
        if refresh_response.status_code >= 400:
            if self.username and self.password:
                login_credentials = login_for_tokens(self.base_url, self.username, self.password)
                self.access_token = login_credentials.access_token
                self.refresh_token = login_credentials.refresh_token
                return
            refresh_response.raise_for_status()
        refresh_body = refresh_response.json()
        new_access = refresh_body.get("access")
        if not new_access:
            raise OpkvClientError(f"Refresh не вернул access: {refresh_response.text[:200]}")
        self.access_token = str(new_access)

    def _request_with_auth(
        self,
        method: str,
        url: str,
        *,
        allowed_status_codes: tuple[int, ...] = (),
        **request_kwargs: Any,
    ) -> Any:
        try:
            import httpx
        except ImportError as import_error:
            raise OpkvClientError("pip install httpx") from import_error

        request_headers = dict(request_kwargs.pop("headers", {}))
        request_headers.update(self._authorization_headers())
        max_attempts = 4
        retryable_exceptions = (
            httpx.ConnectTimeout,
            httpx.ReadTimeout,
            httpx.ConnectError,
            httpx.RemoteProtocolError,
        )
        with httpx.Client(timeout=120.0) as http_client:
            for attempt_index in range(max_attempts):
                try:
                    response = http_client.request(method, url, headers=request_headers, **request_kwargs)
                    if response.status_code == 401:
                        self._refresh_access_token()
                        request_headers.update(self._authorization_headers())
                        response = http_client.request(method, url, headers=request_headers, **request_kwargs)
                    if response.status_code in allowed_status_codes:
                        return None
                    if response.status_code in {502, 503, 504} and attempt_index + 1 < max_attempts:
                        time.sleep(2.0 * (attempt_index + 1))
                        continue
                    response.raise_for_status()
                    if not response.content:
                        return {}
                    return response.json()
                except retryable_exceptions as network_error:
                    if attempt_index + 1 >= max_attempts:
                        raise OpkvClientError(
                            f"Сеть ОПКВ: {network_error} (URL {url}, попытка {attempt_index + 1}/{max_attempts})",
                        ) from network_error
                    time.sleep(2.0 * (attempt_index + 1))
        raise OpkvClientError(f"Не удалось выполнить запрос {method} {url}")

    def _fetch_task_results_if_ready(self, task_uid: str) -> dict[str, int] | None:
        try:
            import httpx
        except ImportError as import_error:
            raise OpkvClientError("pip install httpx") from import_error

        request_headers = self._authorization_headers()
        results_url = f"{self.api_root}/tasks/{task_uid}/results/"
        with httpx.Client(timeout=120.0) as http_client:
            response = http_client.get(results_url, headers=request_headers)
            if response.status_code in {404, 204, 503, 502, 202}:
                return None
            if response.status_code == 401:
                self._refresh_access_token()
                request_headers = self._authorization_headers()
                response = http_client.get(results_url, headers=request_headers)
            if response.status_code in {404, 204, 503, 502, 202}:
                return None
            response.raise_for_status()
            results_body = response.json()
        if not isinstance(results_body, dict):
            return None
        raw_counts = results_body.get("results")
        if isinstance(raw_counts, dict) and raw_counts:
            return {str(key): int(value) for key, value in raw_counts.items()}
        return None

    def list_services(self) -> list[dict[str, Any]]:
        services_payload = self._request_with_auth("GET", f"{self.api_root}/services/")
        return extract_service_list(services_payload)

    def list_all_emulator_aliases(self) -> list[str]:
        emulator_services = [
            service_record
            for service_record in self.list_services()
            if str(service_record.get("type", "")).lower() == "emulator"
        ]
        return [service_display_alias(service_record) for service_record in emulator_services]

    def resolve_backend_service(self, backend_label: str) -> OpkvServiceInfo:
        cache_key = normalize_backend_label(backend_label)
        if cache_key in self._service_cache:
            return self._service_cache[cache_key]
        services_payload = self._request_with_auth("GET", f"{self.api_root}/services/")
        service_info = resolve_service_uid(services_payload, backend_label)
        self._service_cache[cache_key] = service_info
        return service_info

    def create_universal_file(self, alias: str | None = None) -> str:
        file_alias = alias or f"automation_{uuid.uuid4().hex[:8]}"
        create_form = {
            "type": (None, "universal"),
            "alias": (None, file_alias),
        }
        create_body = self._request_with_auth(
            "POST",
            f"{self.api_root}/files/",
            files=create_form,
        )
        file_uid = str(create_body.get("uid") or create_body.get("id") or "")
        if not file_uid:
            raise OpkvClientError(f"POST /files/ не вернул uid: {create_body!r}")
        return file_uid

    def upload_qasm_to_file(self, file_uid: str, qasm_text: str) -> None:
        if not qasm_text.strip().startswith("OPENQASM"):
            raise OpkvClientError("Ожидается OpenQASM 2 (первая строка OPENQASM 2.0;).")
        patch_form = {
            "data_file": ("data_file.txt", qasm_text.encode("utf-8"), "text/plain"),
            "uid": (None, file_uid),
        }
        self._request_with_auth(
            "PATCH",
            f"{self.api_root}/files/{file_uid}/",
            files=patch_form,
        )

    def create_optimization_file(self, alias: str | None = None) -> str:
        file_alias = alias or f"optimization_{uuid.uuid4().hex[:8]}"
        create_form = {
            "type": (None, "optimization"),
            "alias": (None, file_alias),
        }
        create_body = self._request_with_auth(
            "POST",
            f"{self.api_root}/files/",
            files=create_form,
        )
        file_uid = str(create_body.get("uid") or create_body.get("id") or "")
        if not file_uid:
            raise OpkvClientError(f"POST /files/ (optimization) не вернул uid: {create_body!r}")
        return file_uid

    def upload_npy_matrix_to_file(self, file_uid: str, numpy_bytes: bytes) -> None:
        patch_form = {
            "data_file": ("data.npy", numpy_bytes, "application/octet-stream"),
            "uid": (None, file_uid),
        }
        self._request_with_auth(
            "PATCH",
            f"{self.api_root}/files/{file_uid}/",
            files=patch_form,
        )

    def start_optimization_task(self, file_uid: str, service_uid: str) -> str:
        start_body = self._request_with_auth(
            "POST",
            f"{self.api_root}/files/{file_uid}/start/",
            json={"service_uid": service_uid, "params": {}},
        )
        task_uid = str(start_body.get("task") or start_body.get("uid") or start_body.get("id") or "")
        if not task_uid:
            raise OpkvClientError(f"POST /start/ (optimization) не вернул task uid: {start_body!r}")
        return task_uid

    def start_file_task(self, file_uid: str, service_uid: str, shots: int) -> str:
        start_body = self._request_with_auth(
            "POST",
            f"{self.api_root}/files/{file_uid}/start/",
            json={"service_uid": service_uid, "params": {"num_shots": int(shots)}},
        )
        task_uid = str(start_body.get("task") or start_body.get("uid") or start_body.get("id") or "")
        if not task_uid:
            raise OpkvClientError(f"POST /start/ не вернул task uid: {start_body!r}")
        return task_uid

    def _fetch_task_log_entries(self, task_uid: str, after_time: str | None = None) -> list[dict[str, Any]]:
        logs_url = f"{self.api_root}/tasks/{task_uid}/logs/"
        if after_time:
            logs_url = f"{logs_url}?after_time={after_time}"
        logs_body = self._request_with_auth("GET", logs_url)
        if isinstance(logs_body, dict):
            log_results = logs_body.get("results")
            if isinstance(log_results, list):
                return [entry for entry in log_results if isinstance(entry, dict)]
        return []

    def _failure_message_from_logs(self, log_entries: list[dict[str, Any]]) -> str | None:
        error_messages: list[str] = []
        saw_system_fail = False
        for log_entry in log_entries:
            message_text = str(log_entry.get("message", "")).strip()
            level_name = str(log_entry.get("level", "")).strip().lower()
            if not message_text:
                continue
            if level_name == "system" and message_text.upper() == "FAIL":
                saw_system_fail = True
                continue
            lowered_message = message_text.lower()
            if any(
                marker in lowered_message
                for marker in (
                    "ошибка",
                    "error",
                    "формат данных",
                    "json",
                    "не найден",
                    "аккаунт",
                    "recursionerror",
                    "missing option",
                )
            ):
                error_messages.append(message_text)
        if error_messages:
            return error_messages[-1]
        if saw_system_fail:
            return "system:FAIL (см. логи задачи в UI)"
        return None

    def _log_entries_to_text(self, log_entries: list[dict[str, Any]]) -> list[str]:
        formatted_lines: list[str] = []
        for log_entry in log_entries:
            time_stamp = log_entry.get("time", "")
            level_name = log_entry.get("level", "")
            message_text = log_entry.get("message", "")
            formatted_lines.append(f"[{time_stamp}] {level_name}: {message_text}")
        return formatted_lines

    def wait_for_task_results(self, task_uid: str) -> dict[str, int]:
        deadline = time.monotonic() + self.poll_timeout_seconds
        last_task_status = "UNKNOWN"
        last_log_after_time: str | None = None
        while time.monotonic() < deadline:
            ready_counts = self._fetch_task_results_if_ready(task_uid)
            if ready_counts:
                return ready_counts

            log_entries = self._fetch_task_log_entries(task_uid, after_time=last_log_after_time)
            if log_entries:
                last_log_after_time = str(log_entries[-1].get("time") or last_log_after_time or "")
            failure_message = self._failure_message_from_logs(log_entries)
            if failure_message:
                log_preview = "; ".join(self._log_entries_to_text(log_entries)[-5:])
                raise OpkvClientError(
                    f"Задача {task_uid} FAIL: {failure_message}. Лог: {log_preview}",
                )
            if any(str(entry.get("message", "")).upper() == "COMPLETED" for entry in log_entries):
                final_counts = self._fetch_task_results_if_ready(task_uid)
                if final_counts:
                    return final_counts

            task_body = self._request_with_auth("GET", f"{self.api_root}/tasks/{task_uid}")
            last_task_status = str(task_body.get("status") or "UNKNOWN").upper()
            if last_task_status == "FAIL":
                log_entries = self._fetch_task_log_entries(task_uid)
                log_preview = "; ".join(self._log_entries_to_text(log_entries)[-5:])
                raise OpkvClientError(
                    f"Задача {task_uid} завершилась FAIL: {task_body!r}. Лог: {log_preview}",
                )
            if last_task_status == "COMPLETED":
                final_counts = self._fetch_task_results_if_ready(task_uid)
                if final_counts:
                    return final_counts
                raise OpkvClientError(f"Задача COMPLETED, но results пусты для task {task_uid}")
            if task_body.get("finished_at") and last_task_status not in {"COMPLETED", "FAIL"}:
                log_entries = self._fetch_task_log_entries(task_uid)
                failure_message = self._failure_message_from_logs(log_entries)
                if failure_message:
                    log_preview = "; ".join(self._log_entries_to_text(log_entries)[-5:])
                    raise OpkvClientError(
                        f"Задача {task_uid} завершена без results: {failure_message}. Лог: {log_preview}",
                    )
            time.sleep(self.poll_interval_seconds)

        raise OpkvClientError(
            f"Timeout ожидания results для task {task_uid} "
            f"(последний status={last_task_status}, {self.poll_timeout_seconds}s)",
        )

    def _fetch_optimization_results_if_ready(self, task_uid: str) -> dict[str, Any] | None:
        try:
            import httpx
        except ImportError as import_error:
            raise OpkvClientError("pip install httpx") from import_error

        request_headers = self._authorization_headers()
        results_url = f"{self.api_root}/tasks/{task_uid}/results/"
        with httpx.Client(timeout=120.0) as http_client:
            response = http_client.get(results_url, headers=request_headers)
            if response.status_code in {404, 204, 503, 502, 202}:
                return None
            if response.status_code == 401:
                self._refresh_access_token()
                request_headers = self._authorization_headers()
                response = http_client.get(results_url, headers=request_headers)
            if response.status_code in {404, 204, 503, 502, 202}:
                return None
            response.raise_for_status()
            results_body = response.json()
        if not isinstance(results_body, dict):
            return None
        raw_results = results_body.get("results")
        if isinstance(raw_results, dict) and raw_results:
            return dict(raw_results)
        return None

    def wait_for_optimization_results(self, task_uid: str) -> dict[str, Any]:
        deadline = time.monotonic() + self.poll_timeout_seconds
        last_task_status = "UNKNOWN"
        last_log_after_time: str | None = None
        while time.monotonic() < deadline:
            ready_results = self._fetch_optimization_results_if_ready(task_uid)
            if ready_results:
                return ready_results

            log_entries = self._fetch_task_log_entries(task_uid, after_time=last_log_after_time)
            if log_entries:
                last_log_after_time = str(log_entries[-1].get("time") or last_log_after_time or "")
            failure_message = self._failure_message_from_logs(log_entries)
            if failure_message:
                log_preview = "; ".join(self._log_entries_to_text(log_entries)[-5:])
                raise OpkvClientError(
                    f"Задача {task_uid} FAIL: {failure_message}. Лог: {log_preview}",
                )
            if any(str(entry.get("message", "")).upper() == "COMPLETED" for entry in log_entries):
                final_results = self._fetch_optimization_results_if_ready(task_uid)
                if final_results:
                    return final_results

            task_body = self._request_with_auth("GET", f"{self.api_root}/tasks/{task_uid}")
            last_task_status = str(task_body.get("status") or "UNKNOWN").upper()
            if last_task_status == "FAIL":
                log_entries = self._fetch_task_log_entries(task_uid)
                log_preview = "; ".join(self._log_entries_to_text(log_entries)[-5:])
                raise OpkvClientError(
                    f"Задача {task_uid} завершилась FAIL: {task_body!r}. Лог: {log_preview}",
                )
            if last_task_status == "COMPLETED":
                final_results = self._fetch_optimization_results_if_ready(task_uid)
                if final_results:
                    return final_results
                raise OpkvClientError(
                    f"Задача COMPLETED, но optimization results пусты для task {task_uid}",
                )
            if task_body.get("finished_at") and last_task_status not in {"COMPLETED", "FAIL"}:
                log_entries = self._fetch_task_log_entries(task_uid)
                failure_message = self._failure_message_from_logs(log_entries)
                if failure_message:
                    log_preview = "; ".join(self._log_entries_to_text(log_entries)[-5:])
                    raise OpkvClientError(
                        f"Задача {task_uid} завершена без results: {failure_message}. Лог: {log_preview}",
                    )
            time.sleep(self.poll_interval_seconds)

        raise OpkvClientError(
            f"Timeout ожидания optimization results для task {task_uid} "
            f"(последний status={last_task_status}, {self.poll_timeout_seconds}s)",
        )

    def fetch_task_diagnostics(self, task_uid: str) -> dict[str, Any]:
        task_body = self._request_with_auth("GET", f"{self.api_root}/tasks/{task_uid}")
        log_entries = self._fetch_task_log_entries(task_uid)
        return {
            "task": task_body,
            "logs": self._log_entries_to_text(log_entries),
        }

    def list_universal_emulator_aliases(self) -> list[str]:
        universal_emulators = filter_universal_emulator_services(self.list_services())
        return [service_display_alias(service_record) for service_record in universal_emulators]

    def list_optimization_service_aliases(self) -> list[str]:
        optimization_services = filter_optimization_services(self.list_services())
        return [service_display_alias(service_record) for service_record in optimization_services]

    def submit_qubo_trial(
        self,
        numpy_bytes: bytes,
        backend: str,
    ) -> dict[str, Any]:
        """Один QUBO-прогон (.npy матрица Q); для отчётов не бросает."""
        import traceback

        started_at = time.monotonic()
        task_uid: str | None = None
        file_uid: str | None = None
        try:
            service_info = self.resolve_backend_service(backend)
            file_uid = self.create_optimization_file(
                alias=f"qubo_{slugify_backend_alias(backend)}_{uuid.uuid4().hex[:8]}",
            )
            self.upload_npy_matrix_to_file(file_uid, numpy_bytes)
            task_uid = self.start_optimization_task(file_uid, service_info.service_uid)
            optimization_results = self.wait_for_optimization_results(task_uid)
            return {
                "backend_alias": backend,
                "service_name": service_info.service_name,
                "service_uid": service_info.service_uid,
                "success": True,
                "optimization_results": optimization_results,
                "task_uid": task_uid,
                "error": None,
                "logs": [],
                "duration_seconds": round(time.monotonic() - started_at, 2),
            }
        except Exception as run_error:
            logs: list[str] = []
            if task_uid:
                try:
                    diagnostics = self.fetch_task_diagnostics(task_uid)
                    logs = list(diagnostics.get("logs", []))
                except Exception:
                    logs = []
            return {
                "backend_alias": backend,
                "service_name": None,
                "service_uid": None,
                "success": False,
                "optimization_results": None,
                "task_uid": task_uid,
                "error": str(run_error),
                "logs": logs,
                "duration_seconds": round(time.monotonic() - started_at, 2),
                "traceback": traceback.format_exc(limit=3),
            }
        finally:
            if file_uid and self.delete_file_after_run:
                try:
                    self.delete_file(file_uid)
                except OpkvClientError as delete_error:
                    print(f"[http] Не удалось удалить optimization file {file_uid}: {delete_error}")

    def submit_qasm_trial(
        self,
        qasm: str,
        backend: str,
        *,
        shots: int = 1024,
    ) -> dict[str, Any]:
        """Один прогон; при ошибке возвращает dict (не бросает), для отчётов."""
        import traceback

        started_at = time.monotonic()
        task_uid: str | None = None
        try:
            service_info = self.resolve_backend_service(backend)
            file_uid = self.create_universal_file(
                alias=f"report_{slugify_backend_alias(backend)}_{uuid.uuid4().hex[:8]}",
            )
            self.upload_qasm_to_file(file_uid, qasm)
            task_uid = self.start_file_task(file_uid, service_info.service_uid, shots)
            counts = self.wait_for_task_results(task_uid)
            return {
                "backend_alias": backend,
                "service_name": service_info.service_name,
                "service_uid": service_info.service_uid,
                "success": True,
                "counts": counts,
                "task_uid": task_uid,
                "error": None,
                "logs": [],
                "duration_seconds": round(time.monotonic() - started_at, 2),
            }
        except Exception as run_error:
            logs: list[str] = []
            if task_uid:
                try:
                    diagnostics = self.fetch_task_diagnostics(task_uid)
                    logs = list(diagnostics.get("logs", []))
                except Exception:
                    logs = []
            return {
                "backend_alias": backend,
                "service_name": None,
                "service_uid": None,
                "success": False,
                "counts": None,
                "task_uid": task_uid,
                "error": str(run_error),
                "logs": logs,
                "duration_seconds": round(time.monotonic() - started_at, 2),
                "traceback": traceback.format_exc(limit=3),
            }

    def delete_file(self, file_uid: str) -> None:
        self._request_with_auth("DELETE", f"{self.api_root}/files/{file_uid}/")

    def submit_qasm(
        self,
        qasm: str,
        backend: str,
        *,
        shots: int = 4096,
    ) -> OpkvJobResult:
        if backend not in DEFAULT_KNOWN_BACKENDS:
            print(f"[http] Предупреждение: backend {backend!r} не в списке известных UI-имён.")

        service_info = self.resolve_backend_service(backend)
        file_uid = self.reuse_file_uid or self.create_universal_file()
        created_new_file = self.reuse_file_uid is None

        try:
            self.upload_qasm_to_file(file_uid, qasm)
            task_uid = self.start_file_task(file_uid, service_info.service_uid, shots)
            counts = self.wait_for_task_results(task_uid)
            return OpkvJobResult(
                counts=counts,
                backend=backend,
                shots=sum(counts.values()),
                job_id=task_uid,
                raw_response={
                    "file_uid": file_uid,
                    "service_uid": service_info.service_uid,
                    "service_name": service_info.service_name,
                    "task_uid": task_uid,
                },
            )
        finally:
            if created_new_file and self.delete_file_after_run:
                try:
                    self.delete_file(file_uid)
                except OpkvClientError as delete_error:
                    print(f"[http] Не удалось удалить file {file_uid}: {delete_error}")
