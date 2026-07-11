"""
Общие функции для экспериментов Aer + IBM Quantum (SamplerV2).
"""

from __future__ import annotations

import sys
from pathlib import Path

from dotenv import load_dotenv
from qiskit import QuantumCircuit
from qiskit.transpiler import generate_preset_pass_manager
from qiskit_aer import AerSimulator


def configure_utf8_stdout() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")


def load_dotenv_from_project(project_root: Path | None = None) -> None:
    if project_root is None:
        project_root = Path(__file__).resolve().parent
    load_dotenv(dotenv_path=project_root / ".env")


def ensure_output_directory(project_root: Path | None = None) -> Path:
    if project_root is None:
        project_root = Path(__file__).resolve().parent
    output_directory = project_root / "output"
    output_directory.mkdir(parents=True, exist_ok=True)
    return output_directory


def save_circuit_figure(
    circuit: QuantumCircuit,
    output_path: Path,
    *,
    style: str = "iqp",
    fold: int = -1,
) -> Path:
    figure = circuit.draw(output="mpl", style=style, fold=fold)
    figure.savefig(output_path, dpi=150, bbox_inches="tight")
    figure.clear()
    return output_path


def run_shot_statistics_on_aer(
    circuit: QuantumCircuit,
    aer_backend: AerSimulator,
    shot_count: int,
) -> dict[str, int]:
    simulation_job = aer_backend.run(circuit, shots=shot_count)
    measurement_result = simulation_job.result()
    return measurement_result.get_counts()


def extract_counts_from_sampler_result(pub_result) -> dict[str, int]:
    register_names = list(pub_result.data)
    if not register_names:
        raise ValueError("В результате Sampler нет классических регистров.")
    if len(register_names) == 1:
        measurement_bit_array = pub_result.data[register_names[0]]
    else:
        measurement_bit_array = pub_result.join_data(register_names)
    return measurement_bit_array.get_counts()


def select_ibm_quantum_backend(runtime_service, backend_name: str | None, min_num_qubits: int):
    if backend_name:
        return runtime_service.backend(backend_name)
    return runtime_service.least_busy(
        min_num_qubits=min_num_qubits,
        operational=True,
        simulator=False,
    )


def transpile_circuit_for_backend(
    circuit: QuantumCircuit,
    selected_backend,
    *,
    optimization_level: int = 1,
) -> QuantumCircuit:
    if optimization_level not in {0, 1, 2, 3}:
        raise ValueError("optimization_level должен быть 0, 1, 2 или 3.")
    pass_manager = generate_preset_pass_manager(
        optimization_level=optimization_level,
        target=selected_backend.target,
    )
    return pass_manager.run(circuit)


def run_transpiled_circuits_on_ibm_quantum_hardware(
    transpiled_circuits: list[QuantumCircuit],
    shot_count: int,
    selected_backend,
    *,
    return_job_metadata: bool = False,
) -> list[dict[str, int]] | tuple[list[dict[str, int]], str, str]:
    from qiskit_ibm_runtime import SamplerV2

    sampler = SamplerV2(mode=selected_backend)
    runtime_job = sampler.run(transpiled_circuits, shots=shot_count)
    print(
        f"Задание IBM Quantum (batch={len(transpiled_circuits)}): "
        f"job_id={runtime_job.job_id()}, backend={selected_backend.name}",
    )
    primitive_result = runtime_job.result()
    hardware_counts_list = [
        extract_counts_from_sampler_result(pub_result)
        for pub_result in primitive_result
    ]
    if return_job_metadata:
        return hardware_counts_list, selected_backend.name, runtime_job.job_id()
    return hardware_counts_list


def run_on_ibm_quantum_hardware(
    circuit: QuantumCircuit,
    shot_count: int,
    backend_name: str | None,
    *,
    min_num_qubits: int,
    optimization_level: int = 1,
    return_job_metadata: bool = False,
) -> tuple[dict[str, int], str] | tuple[dict[str, int], str, str]:
    if optimization_level not in {0, 1, 2, 3}:
        raise ValueError("optimization_level должен быть 0, 1, 2 или 3.")
    from qiskit_ibm_runtime import QiskitRuntimeService

    quantum_channel = "ibm_quantum_platform"
    runtime_service = QiskitRuntimeService(channel=quantum_channel)

    if backend_name:
        selected_backend = runtime_service.backend(backend_name)
    else:
        selected_backend = runtime_service.least_busy(
            min_num_qubits=min_num_qubits,
            operational=True,
            simulator=False,
        )

    circuit_for_backend = transpile_circuit_for_backend(
        circuit,
        selected_backend,
        optimization_level=optimization_level,
    )
    batch_result = run_transpiled_circuits_on_ibm_quantum_hardware(
        [circuit_for_backend],
        shot_count,
        selected_backend,
        return_job_metadata=return_job_metadata,
    )
    if return_job_metadata:
        hardware_counts_list, backend_label, job_id = batch_result
        return hardware_counts_list[0], backend_label, job_id
    return batch_result[0], selected_backend.name
