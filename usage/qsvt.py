import numpy as np

from qiskit.circuit import QuantumCircuit, QuantumRegister, Gate
from qiskit.quantum_info import SparsePauliOp

from block_encoding import encode_LCU


def _apply_projector_phase(
    angle: float,
    circuit: QuantumCircuit,
    index_reg: QuantumRegister,
    ancilla: QuantumRegister,
) -> QuantumCircuit:
    """
    Applies a phase to the states encoding the matrix.
    """
    ctrl_state = "0" * index_reg.num_qubits
    circuit.mcx(index_reg, ancilla, ctrl_state=ctrl_state)
    circuit.rz(angle, ancilla)
    circuit.mcx(index_reg, ancilla, ctrl_state=ctrl_state)

    return circuit


def build_qsvt_circuit(matrix: SparsePauliOp, angles: list[float]) -> QuantumCircuit:
    """
    Builds the circuit implementing the QSVT transformation given a list of angles.
    """
    block_encoding, factor = encode_LCU(matrix)
    psi_reg, index_reg = block_encoding.qregs

    ancilla = QuantumRegister(1, "a")
    qsvt = QuantumCircuit(psi_reg, index_reg, ancilla)
