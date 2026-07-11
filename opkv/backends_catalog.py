"""
Каталог backend'ов ОПКВ: что интересно для H₂ (4 кубита, JW) vs что есть «и так на Qiskit/IBM».
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class OpkvBackendProfile:
    alias: str
    category: str
    min_qubits_for_h2_jw: int
    notes_ru: str


# Не приоритет — Aer/Ideal/Qiskit-java доступны и вне ОПКВ.
OPKV_GENERIC_EMULATORS: tuple[str, ...] = (
    "Ideal Emulator",
    "Qiskit Aer Simulator IBM",
    "Qiskit over opkv-java",
)

# Уникальные для платформы (учебный фокус).
# Atom MSU — отложен: нужен аккаунт ЦКТ МГУ (см. OPKV_DEFERRED_BACKENDS).
OPKV_UNIQUE_EMULATORS: tuple[str, ...] = (
    "IQC Yb+ Simulator RQC",
)

OPKV_DEFERRED_BACKENDS: dict[str, str] = {
    "Atom MSU": (
        "Нет аккаунта доступа к ЦКТ МГУ на платформе "
        "(«Ошибка получения email/пароля аккаунта доступа», «Аккаунт не найден»). "
        "Запросить у поддержки: opkv-support@quant-digital.ru"
    ),
}

# Universal hardware на платформе (очередь, шум, лимиты qubits/transpile).
OPKV_UNIQUE_HARDWARE: tuple[str, ...] = (
    "IQC Yb+ RQC",
    "SpinQ Triangulum",
    "IQC Ca+ RQC",
    "Superconducting qubits",
    "ICIM RQC",
)

OPKV_BACKEND_PROFILES: tuple[OpkvBackendProfile, ...] = (
    OpkvBackendProfile(
        alias="Atom MSU",
        category="emulator",
        min_qubits_for_h2_jw=4,
        notes_ru=(
            "Эмулятор ЦКТ МГУ; universal QASM, до 36 qubits. "
            "Сейчас недоступен без отдельного аккаунта ЦКТ МГУ на ОПКВ."
        ),
    ),
    OpkvBackendProfile(
        alias="IQC Yb+ Simulator RQC",
        category="emulator",
        min_qubits_for_h2_jw=4,
        notes_ru="Симулятор ионной линии Yb+ (RQC); universal + qudit.",
    ),
    OpkvBackendProfile(
        alias="IQC Yb+ RQC",
        category="hardware",
        min_qubits_for_h2_jw=4,
        notes_ru="Реальное железо Yb+, 8 qubits; очередь, шум, возможен transpile.",
    ),
    OpkvBackendProfile(
        alias="SpinQ Triangulum",
        category="hardware",
        min_qubits_for_h2_jw=4,
        notes_ru="NMR, 3 qubits — H₂ JW (4 qubits) скорее не влезет без редукции.",
    ),
    OpkvBackendProfile(
        alias="IQC Ca+ RQC",
        category="hardware",
        min_qubits_for_h2_jw=4,
        notes_ru="2 qubits — слишком мало для нашего 4-qubit H₂.",
    ),
    OpkvBackendProfile(
        alias="Superconducting qubits",
        category="hardware",
        min_qubits_for_h2_jw=4,
        notes_ru="2 qubits в каталоге — не для текущего H₂ экспорта.",
    ),
    OpkvBackendProfile(
        alias="ICIM RQC",
        category="hardware",
        min_qubits_for_h2_jw=4,
        notes_ru="Только optimization, не universal QASM.",
    ),
)


def backends_for_h2_jw(*backend_aliases: str) -> list[str]:
    profile_by_alias = {profile.alias: profile for profile in OPKV_BACKEND_PROFILES}
    selected: list[str] = []
    for backend_alias in backend_aliases:
        profile = profile_by_alias.get(backend_alias)
        if profile is None:
            selected.append(backend_alias)
            continue
        if profile.min_qubits_for_h2_jw <= 4:
            selected.append(backend_alias)
    return selected


def default_unique_h2_backend_aliases(*, include_hardware: bool = False) -> list[str]:
    backend_aliases = list(OPKV_UNIQUE_EMULATORS)
    if include_hardware:
        backend_aliases.extend(
            profile.alias
            for profile in OPKV_BACKEND_PROFILES
            if profile.category == "hardware" and profile.min_qubits_for_h2_jw <= 4
        )
    return backend_aliases


def is_deferred_backend(backend_alias: str) -> bool:
    return backend_alias in OPKV_DEFERRED_BACKENDS
