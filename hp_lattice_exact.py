"""
HP-модель на 2D-квадратной решётке: exact-перебор всех conformations.

Цепочка из n мономеров (H = гидрофобный, P = полярный) — self-avoiding walk.
Энергия: −1 за каждый контакт двух H, которые соседи на решётке, но не соседи по цепи.

Пример (5 мономеров):
  python hp_lattice_exact.py
  python hp_lattice_exact.py --sequence HPPHH
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt

from ibmq_experiment import configure_utf8_stdout, ensure_output_directory

LATTICE_DIRECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1),
    (1, 0),
    (0, -1),
    (-1, 0),
)


@dataclass(frozen=True)
class HpConformation:
    sequence: str
    positions: tuple[tuple[int, int], ...]
    hh_contact_count: int
    energy: int
    canonical_key: str


def validate_hp_sequence(sequence: str) -> str:
    normalized_sequence = sequence.strip().upper()
    if not normalized_sequence:
        raise ValueError("Последовательность не может быть пустой.")
    invalid_letters = {letter for letter in normalized_sequence if letter not in {"H", "P"}}
    if invalid_letters:
        raise ValueError(f"Допустимы только H и P, получено: {invalid_letters}")
    return normalized_sequence


def count_hh_contacts(sequence: str, positions: tuple[tuple[int, int], ...]) -> int:
    contact_count = 0
    num_monomers = len(sequence)
    for left_index in range(num_monomers):
        if sequence[left_index] != "H":
            continue
        for right_index in range(left_index + 2, num_monomers):
            if sequence[right_index] != "H":
                continue
            left_position = positions[left_index]
            right_position = positions[right_index]
            manhattan_distance = abs(left_position[0] - right_position[0]) + abs(
                left_position[1] - right_position[1]
            )
            if manhattan_distance == 1:
                contact_count += 1
    return contact_count


def hp_energy_from_contacts(hh_contact_count: int) -> int:
    return -hh_contact_count


def enumerate_self_avoiding_walks(num_monomers: int) -> list[tuple[tuple[int, int], ...]]:
    if num_monomers < 1:
        return []

    all_walks: list[tuple[tuple[int, int], ...]] = []
    current_path: list[tuple[int, int]] = [(0, 0)]
    occupied_sites: set[tuple[int, int]] = {(0, 0)}

    def extend_walk() -> None:
        if len(current_path) == num_monomers:
            all_walks.append(tuple(current_path))
            return
        tail_position = current_path[-1]
        for direction in LATTICE_DIRECTIONS:
            candidate_position = (
                tail_position[0] + direction[0],
                tail_position[1] + direction[1],
            )
            if candidate_position in occupied_sites:
                continue
            current_path.append(candidate_position)
            occupied_sites.add(candidate_position)
            extend_walk()
            occupied_sites.remove(candidate_position)
            current_path.pop()

    extend_walk()
    return all_walks


def reflect_position(position: tuple[int, int], axis: str) -> tuple[int, int]:
    row_index, column_index = position
    if axis == "x":
        return (row_index, -column_index)
    if axis == "y":
        return (-row_index, column_index)
    if axis == "diag":
        return (column_index, row_index)
    raise ValueError(f"Неизвестная ось отражения: {axis}")


def normalize_positions(positions: tuple[tuple[int, int], ...]) -> tuple[tuple[int, int], ...]:
    min_row = min(row for row, _ in positions)
    min_column = min(column for _, column in positions)
    return tuple((row - min_row, column - min_column) for row, column in positions)


def canonical_conformation_key(positions: tuple[tuple[int, int], ...]) -> str:
    normalized_positions = normalize_positions(positions)
    symmetry_variants: list[tuple[tuple[int, int], ...]] = []

    for rotation_index in range(4):
        rotated_positions = normalized_positions
        for _ in range(rotation_index):
            rotated_positions = tuple(
                (column, -row) for row, column in rotated_positions
            )
        rotated_positions = normalize_positions(rotated_positions)
        symmetry_variants.append(rotated_positions)
        symmetry_variants.append(
            normalize_positions(
                tuple(reflect_position(point, "x") for point in rotated_positions),
            ),
        )

    def positions_sort_key(positions_to_sort: tuple[tuple[int, int], ...]) -> tuple:
        return tuple(sorted(positions_to_sort))

    best_variant = min(symmetry_variants, key=positions_sort_key)
    return ";".join(f"{row},{column}" for row, column in best_variant)


def score_conformation(sequence: str, positions: tuple[tuple[int, int], ...]) -> HpConformation:
    hh_contact_count = count_hh_contacts(sequence, positions)
    return HpConformation(
        sequence=sequence,
        positions=positions,
        hh_contact_count=hh_contact_count,
        energy=hp_energy_from_contacts(hh_contact_count),
        canonical_key=canonical_conformation_key(positions),
    )


def find_ground_state_conformations(sequence: str) -> tuple[list[HpConformation], int]:
    num_monomers = len(sequence)
    all_walks = enumerate_self_avoiding_walks(num_monomers)
    scored_conformations = [score_conformation(sequence, walk) for walk in all_walks]

    ground_energy = min(conformation.energy for conformation in scored_conformations)
    unique_ground_states: dict[str, HpConformation] = {}
    for conformation in scored_conformations:
        if conformation.energy != ground_energy:
            continue
        unique_ground_states.setdefault(conformation.canonical_key, conformation)

    return list(unique_ground_states.values()), len(all_walks)


def configure_matplotlib_cyrillic() -> None:
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False


def save_conformation_figure(
    conformation: HpConformation,
    output_path: Path,
    *,
    title_suffix: str = "",
) -> None:
    configure_matplotlib_cyrillic()
    figure, axis = plt.subplots(figsize=(6, 6))

    row_indices = [row for row, _ in conformation.positions]
    column_indices = [column for _, column in conformation.positions]
    min_row, max_row = min(row_indices), max(row_indices)
    min_column, max_column = min(column_indices), max(column_indices)

    padding = 1
    axis.set_xlim(min_column - padding, max_column + padding)
    axis.set_ylim(min_row - padding, max_row + padding)
    axis.set_aspect("equal")
    axis.invert_yaxis()
    axis.grid(True, linestyle=":", alpha=0.5)
    axis.set_xlabel("x (решётка)")
    axis.set_ylabel("y (решётка)")

    axis.plot(column_indices, row_indices, "-", color="#555555", linewidth=2, zorder=1)

    for monomer_index, (row, column) in enumerate(conformation.positions):
        letter = conformation.sequence[monomer_index]
        face_color = "#2166AC" if letter == "H" else "#F4A582"
        axis.scatter(
            column,
            row,
            s=420,
            c=face_color,
            edgecolors="black",
            linewidths=1.2,
            zorder=2,
        )
        axis.text(column, row, letter, ha="center", va="center", fontsize=11, fontweight="bold")

    title = (
        f"HP {conformation.sequence}: E={conformation.energy}, "
        f"H-H contacts={conformation.hh_contact_count}"
    )
    if title_suffix:
        title = f"{title} ({title_suffix})"
    axis.set_title(title)
    figure.tight_layout()
    figure.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def conformation_to_dict(conformation: HpConformation) -> dict:
    return {
        "sequence": conformation.sequence,
        "positions": [list(position) for position in conformation.positions],
        "hh_contact_count": conformation.hh_contact_count,
        "energy": conformation.energy,
        "canonical_key": conformation.canonical_key,
    }


def parse_command_line() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Exact-перебор HP-модели на 2D-решётке (ground state).",
    )
    parser.add_argument(
        "--sequence",
        type=str,
        default="HPPHH",
        help="Последовательность H/P (по умолчанию 5: HPPHH — два H на концах могут соприкоснуться).",
    )
    return parser.parse_args()


def main() -> None:
    configure_utf8_stdout()
    args = parse_command_line()
    sequence = validate_hp_sequence(args.sequence)

    print("=" * 72)
    print("HP lattice — exact ground state")
    print("=" * 72)
    print(f"  последовательность: {sequence}  (n={len(sequence)} мономеров)")
    print()

    ground_conformations, total_walk_count = find_ground_state_conformations(sequence)
    ground_energy = ground_conformations[0].energy
    max_contacts = -ground_energy

    print(f"  проверено conformations (SAW): {total_walk_count}")
    print(f"  уникальных ground state (с учётом симметрий): {len(ground_conformations)}")
    print(f"  exact ground energy E: {ground_energy}")
    print(f"  H-H контактов в лучшей форме: {max_contacts}")
    print()

    output_directory = ensure_output_directory()
    sequence_slug = sequence.lower()
    summary_payload = {
        "model": "2d_hp_lattice_exact_enumeration",
        "sequence": sequence,
        "num_monomers": len(sequence),
        "total_self_avoiding_walks": total_walk_count,
        "exact_ground_energy": ground_energy,
        "max_hh_contacts": max_contacts,
        "unique_ground_state_count": len(ground_conformations),
        "ground_state_conformations": [
            conformation_to_dict(conformation) for conformation in ground_conformations
        ],
    }

    summary_json_path = output_directory / f"hp_{sequence_slug}_exact_summary.json"
    summary_json_path.write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    for figure_index, conformation in enumerate(ground_conformations, start=1):
        figure_path = output_directory / f"hp_{sequence_slug}_ground_{figure_index}.png"
        save_conformation_figure(
            conformation,
            figure_path,
            title_suffix=f"форма #{figure_index}",
        )
        print(f"  PNG: {figure_path}")
        print(f"       координаты: {conformation.positions}")

    print()
    print(f"JSON: {summary_json_path}")


if __name__ == "__main__":
    main()
