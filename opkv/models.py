"""Общие типы и константы клиента ОПКВ."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


DEFAULT_OPKV_BASE_URL = "https://opkv.quant-digital.ru"
DEFAULT_OPKV_API_PREFIX = "/api/v1"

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
    pass


class BaseOpkvClient(ABC):
    @abstractmethod
    def submit_qasm(
        self,
        qasm: str,
        backend: str,
        *,
        shots: int = 4096,
    ) -> OpkvJobResult:
        pass
