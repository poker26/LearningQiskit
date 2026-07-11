"""
Генерация hp-hpphh-konspekt.md из JSON-артеfactов pipeline.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path


def format_row_for_konspekt(row: dict) -> str:
    backend_name = row.get("backend_name") or "—"
    optimization_level = row.get("ibm_optimization_level")
    optimization_text = str(optimization_level) if optimization_level is not None else "—"
    job_identifier = row.get("job_id") or "—"
    expectation_value = row.get("expectation_total_cost")
    expectation_text = f"{expectation_value:.3f}" if expectation_value is not None else "—"
    ground_probability = row.get("ground_state_shot_fraction")
    if ground_probability is None:
        ground_probability = row.get("best_in_sample_probability")
    ground_text = f"{ground_probability:.3f}" if ground_probability is not None else "—"
    return (
        f"| {row['ansatz_label']} | {row['stage']} | {backend_name} | {optimization_text} | "
        f"{expectation_text} | {row['modal_hp_energy']:.1f} | {row['best_in_sample_hp_energy']:.1f} | "
        f"{ground_text} | `{row['modal_bitstring_q0_first']}` | {job_identifier} |"
    )


def rows_for_stage(rows: list[dict], stage: str) -> list[dict]:
    return [row for row in rows if row.get("stage") == stage]


def rows_for_ansatz(rows: list[dict], ansatz_label: str, stage: str | None = None) -> list[dict]:
    filtered_rows = [row for row in rows if row.get("ansatz_label") == ansatz_label]
    if stage is not None:
        filtered_rows = [row for row in filtered_rows if row.get("stage") == stage]
    return filtered_rows


def ground_probability(row: dict) -> float:
    probability = row.get("ground_state_shot_fraction")
    if probability is None:
        probability = row.get("best_in_sample_probability")
    return float(probability or 0.0)


def format_ideal_row_summary(row: dict) -> str:
    probability = ground_probability(row)
    expectation = row.get("expectation_total_cost")
    expectation_text = f"{expectation:.3f}" if expectation is not None else "—"
    return (
        f"| {row['ansatz_label']} | {expectation_text} | {row['modal_hp_energy']:.1f} | "
        f"{probability:.3f} | `{row['modal_bitstring_q0_first']}` |"
    )


def format_warm_ibm_row(row: dict) -> str:
    probability = ground_probability(row)
    expectation = row.get("expectation_total_cost")
    expectation_text = f"{expectation:.3f}" if expectation is not None else "—"
    return (
        f"| {row.get('backend_name', '—')} | {row.get('ibm_optimization_level', '—')} | "
        f"{expectation_text} | {row['modal_hp_energy']:.1f} | {probability:.3f} | "
        f"`{row['modal_bitstring_q0_first']}` | {row.get('job_id', '—')} |"
    )


def build_hp_konspekt_markdown(
    *,
    summary_payload: dict,
    exact_summary: dict | None,
) -> str:
    sequence = summary_payload["sequence"]
    exact_energy = float(summary_payload["exact_ground_energy"])
    rows = summary_payload.get("comparison_rows", [])
    encoding_validation = summary_payload.get("encoding_validation", {})
    warm_bitstring = encoding_validation.get("encoding_best_valid_bitstring", "010100")
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    ideal_rows = rows_for_stage(rows, "ideal")
    noisy_rows = rows_for_stage(rows, "noisy_aer")
    ibm_rows = rows_for_stage(rows, "ibm")
    warm_ibm_rows = [
        row for row in ibm_rows if row.get("ansatz_label", "").startswith("QAOA_warm")
    ]
    warm_ibm_rows_sorted = sorted(
        warm_ibm_rows,
        key=lambda row: (-ground_probability(row), row.get("backend_name", "")),
    )
    best_warm_ibm = warm_ibm_rows_sorted[0] if warm_ibm_rows_sorted else None

    lines: list[str] = []
    lines.append("# HP HPPHH: учебный конспект (сворачивание белка, QAOA/VQE)")
    lines.append("")
    lines.append(f"*Обновлено: {generated_at}*")
    lines.append("")
    lines.append(
        "Следующий трек после **H₂ VQE** — combinatorial optimization через **QAOA** + **Sampler**. "
        "Сводка по H₂: [`vqe-h2-konspekt.md`](vqe-h2-konspekt.md).",
    )
    lines.append("")
    lines.append("## 1. Постановка")
    lines.append("")
    lines.append("- **Модель:** HP (hydrophobic-polar) на 2D-решётке, 5 мономеров **HPPHH**.")
    lines.append("- **Exact ground energy:** **E = −1** (ровно один H–H контакт).")
    lines.append("- **Кодирование:** 6 кубитов (3 поворота × 2 бита), первый шаг фиксирован на Восток.")
    lines.append("- **Exact-перебор:** `hp_lattice_exact.py` → `output/hp_hpphh_exact_summary.json`.")
    lines.append("")
    if exact_summary:
        ground_count = exact_summary.get("unique_ground_state_count", "—")
        lines.append(f"- **Уникальных U-форм (exact):** {ground_count}.")
    lines.append(f"- **Эталонный bitstring (кодирование):** `{warm_bitstring}` → E=−1.")
    matching_count = encoding_validation.get("num_matching_exact", "—")
    valid_count = encoding_validation.get("num_valid_bitstrings", "—")
    lines.append(
        f"- **Валидных конфигураций в кодировании:** {valid_count}; "
        f"совпадают с exact ground: {matching_count}.",
    )
    lines.append("")
    lines.append("## 2. Скрипты")
    lines.append("")
    lines.append("| Скрипт | Назначение |")
    lines.append("|--------|------------|")
    lines.append("| `hp_lattice_exact.py` | Exact SAW + PNG форм |")
    lines.append("| `hp_encoding.py` | 6-qubit кодирование, cost Hamiltonian |")
    lines.append("| `hp_variational.py` | QAOA / warm-QAOA / VQE RA |")
    lines.append("| `hp_qaoa_pipeline.py` | ideal → noisy → IBM + sweeps |")
    lines.append("| `hp_ansatz_catalog_io.py` | QPY-каталог анзацев между прогонами |")
    lines.append("| `hp_write_konspekt.py` | этот конспект из JSON |")
    lines.append("")
    lines.append("## 3. Эксперiment A — ideal (3 анзаца)")
    lines.append("")
    lines.append("| Анзац | ⟨cost⟩ | modal HP E | P(ground) | modal bitstring |")
    lines.append("|-------|-------:|-----------:|----------:|-----------------|")
    for row in ideal_rows:
        lines.append(format_ideal_row_summary(row))
    lines.append("")
    lines.append("**Урок:** QAOA X-mixer минимизирует ⟨H⟩, но **modal measurement** часто даёт развёрнутую цепь (E=0). "
                 f"Warm-start из `{warm_bitstring}` концентрирует ~99% амплитуды на ground.")
    lines.append("")
    lines.append("## 4. Эксперiment B — noisy Aer (GenericBackendV2, 4096 shots)")
    lines.append("")
    if noisy_rows:
        lines.append("| Анзац | ⟨cost⟩ | modal HP E | P(ground) | modal bitstring |")
        lines.append("|-------|-------:|-----------:|----------:|-----------------|")
        for row in noisy_rows:
            lines.append(format_ideal_row_summary(row))
        lines.append("")
        warm_noisy = rows_for_ansatz(noisy_rows, "QAOA_warm_010100_p2")[0] if noisy_rows else None
        if warm_noisy:
            lines.append(
                f"- **Warm QAOA:** modal **`{warm_noisy['modal_bitstring_q0_first']}`**, "
                f"P(ground)≈{ground_probability(warm_noisy):.1%} — первый переход к «измеряемому» сворачиванию.",
            )
    else:
        lines.append("*Noisy-прогон не выполнялся.*")
    lines.append("")
    lines.append("## 5. Эксперiment C — IBM, все 3 анзаца (`ibm_fez`, opt=1)")
    lines.append("")
    ibm_all_ansatze = [
        row for row in ibm_rows
        if row.get("backend_name") == "ibm_fez" and row.get("ibm_optimization_level") == 1
    ]
    if ibm_all_ansatze:
        lines.append("| Анзац | ⟨cost⟩ | modal HP E | P(ground) | modal bitstring | job_id |")
        lines.append("|-------|-------:|-----------:|----------:|-----------------|--------|")
        for row in ibm_all_ansatze:
            probability = ground_probability(row)
            expectation = row.get("expectation_total_cost")
            expectation_text = f"{expectation:.3f}" if expectation is not None else "—"
            lines.append(
                f"| {row['ansatz_label']} | {expectation_text} | {row['modal_hp_energy']:.1f} | "
                f"{probability:.3f} | `{row['modal_bitstring_q0_first']}` | {row.get('job_id', '—')} |",
            )
        lines.append("")
        lines.append(
            "- **QAOA / VQE:** modal E=0 на железе — контрпример «низкий ⟨cost⟩ ≠ modal fold».\n"
            f"- **Warm QAOA:** modal **`{warm_bitstring}`**, E=−1 — единственный анзац с измеряемым сворачиванием.",
        )
    else:
        lines.append("*IBM all-ansatze не выполнялся.*")
    lines.append("")
    lines.append("## 6. Эксперiment D — IBM warm sweep (3 backend × opt 1, 2)")
    lines.append("")
    if warm_ibm_rows:
        lines.append("| backend | opt | ⟨cost⟩ | modal HP E | P(ground) | modal bitstring | job_id |")
        lines.append("|---------|----:|-------:|-----------:|----------:|-----------------|--------|")
        for row in sorted(
            warm_ibm_rows,
            key=lambda row: (row.get("backend_name", ""), row.get("ibm_optimization_level", 0)),
        ):
            lines.append(format_warm_ibm_row(row))
        lines.append("")
        if best_warm_ibm:
            lines.append(
                f"**Лучший hardware-результат:** `{best_warm_ibm.get('backend_name')}` opt="
                f"{best_warm_ibm.get('ibm_optimization_level')}, "
                f"P(ground)≈{ground_probability(best_warm_ibm):.1%}, job `{best_warm_ibm.get('job_id')}`.",
            )
        fez_opt2 = next(
            (
                row for row in warm_ibm_rows
                if row.get("backend_name") == "ibm_fez" and row.get("ibm_optimization_level") == 2
            ),
            None,
        )
        if fez_opt2 and fez_opt2.get("modal_hp_energy", 0) == 0:
            lines.append(
                "- **Аномалия:** `ibm_fez opt=2` — modal E=0 при том же θ; transpile level меняет измеряемый исход.",
            )
    else:
        lines.append("*Warm sweep на IBM не выполнялся.*")
    lines.append("")
    lines.append("## 7. Полная сводная таблица pipeline")
    lines.append("")
    lines.append(
        "| Анзац | Этап | backend | opt | ⟨cost⟩ | modal HP E | best in sample | P(ground) | modal bitstring | job_id |",
    )
    lines.append("|---|---|---|---|---:|---:|---:|---:|---|---|")
    lines.append(
        f"| exact | reference | — | — | {exact_energy:.1f} | {exact_energy:.1f} | {exact_energy:.1f} | 1.000 | — | — |",
    )
    for row in rows:
        lines.append(format_row_for_konspekt(row))
    lines.append("")
    lines.append("## 8. Выводы для учёбы")
    lines.append("")
    lines.append("1. **Exact ≠ variational measurement:** QAOA может иметь амплитуду на E=−1, но modal = развёрнутая цепь.")
    lines.append(f"2. **Warm-start** — problem-informed ansatz: старт из `{warm_bitstring}` даёт modal E=−1 на noisy и большинстве IBM backend.")
    lines.append("3. **Backend и transpile opt** меняют P(ground) при фиксированных θ — см. warm sweep.")
    lines.append("4. **H₂ VQE** использует Estimator + mitigation; здесь **Sampler + counts** — другая физика измерения.")
    lines.append("5. **Не гонять два IBM-sweep параллельно** — дублирует job'ы; при обрыве polling результаты уже в JSON.")
    lines.append("")
    lines.append("## 9. Команды повторного запуска")
    lines.append("")
    lines.append("```text")
    lines.append("python hp_lattice_exact.py")
    lines.append(
        "python hp_qaoa_pipeline.py --stages ideal noisy ibm --ibm-all-ansatze "
        "--ibm-warm-sweep --ibm-backends ibm_fez ibm_kingston ibm_marrakesh --ibm-optimization-levels 1 2",
    )
    lines.append(
        "python hp_qaoa_pipeline.py --stages ibm --load-ansatz-catalog --ibm-warm-sweep "
        "--ibm-backends ibm_kingston --ibm-optimization-levels 2",
    )
    lines.append("python hp_write_konspekt.py")
    lines.append("```")
    lines.append("")
    lines.append("## 10. Артеfactы")
    lines.append("")
    lines.append("- `output/hp_hpphh_exact_summary.json`")
    lines.append("- `output/hp_hpphh_pipeline_summary.json`")
    lines.append("- `output/hp_hpphh_pipeline_table.md`")
    lines.append("- `output/hp_hpphh_pipeline_comparison.png`")
    lines.append("- `output/hp_hpphh_ansatz_catalog.json` + `.qpy` (после ideal)")
    lines.append("- PNG exact-форм: `output/hp_hpphh_ground_*.png`")
    lines.append("")
    lines.append("*Конспект собран из JSON в `output/`. Цифры привязаны к job_id в таблице.*")
    lines.append("")
    return "\n".join(lines)


def write_hp_konspekt(project_root: Path) -> Path:
    output_directory = project_root / "output"
    summary_path = output_directory / "hp_hpphh_pipeline_summary.json"
    exact_path = output_directory / "hp_hpphh_exact_summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Нет {summary_path}")
    summary_payload = json.loads(summary_path.read_text(encoding="utf-8"))
    exact_summary = None
    if exact_path.is_file():
        exact_summary = json.loads(exact_path.read_text(encoding="utf-8"))
    konspekt_text = build_hp_konspekt_markdown(
        summary_payload=summary_payload,
        exact_summary=exact_summary,
    )
    konspekt_path = project_root / "hp-hpphh-konspekt.md"
    konspekt_path.write_text(konspekt_text, encoding="utf-8")
    legacy_path = project_root / "hp-hppph-konspekt.md"
    if legacy_path.is_file() and legacy_path != konspekt_path:
        legacy_path.unlink()
    return konspekt_path


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent
    konspekt_path = write_hp_konspekt(project_root)
    print(f"Конспект: {konspekt_path}")
