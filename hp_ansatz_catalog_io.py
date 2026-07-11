"""Сохранение / загрузка анзацев HP (QPY + параметры) между прогонами."""

from __future__ import annotations

import json
from pathlib import Path

from qiskit import qpy


def save_ansatz_catalog(
    output_directory: Path,
    sequence_slug: str,
    ansatz_catalog: dict[str, dict],
) -> Path:
    metadata_entries: dict[str, dict] = {}
    for catalog_key, catalog_entry in ansatz_catalog.items():
        qpy_path = output_directory / f"hp_{sequence_slug}_ansatz_{catalog_key}.qpy"
        with qpy_path.open("wb") as qpy_file:
            qpy.dump(catalog_entry["circuit"], qpy_file)
        metadata_entries[catalog_key] = {
            "label": catalog_entry["label"],
            "parameters": catalog_entry["parameters"],
            "qpy_file": qpy_path.name,
        }
    catalog_json_path = output_directory / f"hp_{sequence_slug}_ansatz_catalog.json"
    catalog_json_path.write_text(
        json.dumps(metadata_entries, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return catalog_json_path


def load_ansatz_catalog(output_directory: Path, sequence_slug: str) -> dict[str, dict]:
    catalog_json_path = output_directory / f"hp_{sequence_slug}_ansatz_catalog.json"
    if not catalog_json_path.is_file():
        raise FileNotFoundError(
            f"Нет {catalog_json_path}. Сначала: python hp_qaoa_pipeline.py --stages ideal",
        )
    metadata_entries = json.loads(catalog_json_path.read_text(encoding="utf-8"))
    ansatz_catalog: dict[str, dict] = {}
    for catalog_key, metadata in metadata_entries.items():
        qpy_path = output_directory / metadata["qpy_file"]
        with qpy_path.open("rb") as qpy_file:
            circuit = qpy.load(qpy_file)[0]
        ansatz_catalog[catalog_key] = {
            "label": metadata["label"],
            "parameters": metadata["parameters"],
            "circuit": circuit,
        }
    return ansatz_catalog
