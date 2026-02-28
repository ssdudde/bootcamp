import numpy as np
from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator
from qiskit import transpile

def build_qcbm(mu: float, sigma: float) -> QuantumCircuit:
    """
    Build a 4-qubit Quantum Circuit Born Machine (QCBM).

    Uses Hadamard (H) for superposition, RY and RZ gates for Angle Encoding
    of mu and sigma, and CNOT gates for entanglement.

    Args:
        mu (float): Historical mean of stock returns.
        sigma (float): Historical volatility of stock returns.

    Returns:
        QuantumCircuit: The constructed 4-qubit quantum circuit.
    """
    n_qubits = 4
    qc = QuantumCircuit(n_qubits)

    # 1. Superposition
    qc.h(range(n_qubits))

    # 2. Angle Encoding using RY and RZ
    # We map mu to RY and sigma to RZ. We can scale these appropriately.
    # We use a simple heuristic to scale mu and sigma to reasonable angles.
    # In a real QCBM, these would be optimized parameters.
    # For the hackathon, we encode mu and sigma directly (scaled).
    # Since mu is small (daily return), we can multiply by a factor to make the angle more pronounced
    # if necessary, or just use it directly. We will multiply by 10 for visibility in the circuit behavior.
    angle_mu = mu * 10.0
    angle_sigma = sigma * 10.0

    for i in range(n_qubits):
        qc.ry(angle_mu * (i + 1), i)
        qc.rz(angle_sigma * (i + 1), i)

    # 3. Entanglement (Linear entanglement with CNOTs)
    for i in range(n_qubits - 1):
        qc.cx(i, i + 1)

    # Optional: Another layer of rotations
    for i in range(n_qubits):
        qc.ry(angle_sigma, i)

    # Measure all qubits
    qc.measure_all()

    return qc

def get_quantum_samples(qc: QuantumCircuit, shots: int = 1024) -> dict:
    """
    Run the circuit on AerSimulator for the specified number of shots and retrieve counts.

    Args:
        qc (QuantumCircuit): The quantum circuit to simulate.
        shots (int): Number of shots.

    Returns:
        dict: The measurement counts.
    """
    simulator = AerSimulator()
    compiled_circuit = transpile(qc, simulator)
    job = simulator.run(compiled_circuit, shots=shots)
    result = job.result()
    counts = result.get_counts(compiled_circuit)
    return counts

def calculate_quantum_var(counts: dict, returns: np.ndarray) -> tuple:
    """
    Map the 16 possible states to the stock's return range to calculate the 95% Value at Risk (VaR).

    Args:
        counts (dict): Measurement counts from the QCBM.
        returns (np.ndarray): Historical returns array to determine the range.

    Returns:
        tuple: (quantum_var_95, mapped_samples)
    """
    n_qubits = 4
    num_states = 2 ** n_qubits
    shots = sum(counts.values())

    # Define the range of returns
    min_return = np.min(returns)
    max_return = np.max(returns)

    # Map each integer state 0-15 to a return value in the range [min_return, max_return]
    state_to_return = np.linspace(min_return, max_return, num_states)

    # Generate samples based on the counts
    mapped_samples = []
    for state_bin, count in counts.items():
        state_int = int(state_bin, 2)
        mapped_val = state_to_return[state_int]
        mapped_samples.extend([mapped_val] * count)

    mapped_samples = np.array(mapped_samples)

    # Calculate 95% VaR (5th percentile)
    # The VaR is typically expressed as a positive number representing the loss,
    # but since returns are negative for losses, the 5th percentile is the return threshold.
    # VaR = - percentile(5)
    quantum_var_95 = -np.percentile(mapped_samples, 5)

    return quantum_var_95, mapped_samples
