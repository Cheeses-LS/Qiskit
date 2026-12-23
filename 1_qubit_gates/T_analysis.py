#!/home/cheeses/Dokumente/vscode/Qiskit/venv/bin/python3
"""Analysis of the T phase gate. Enter your own gate here."""

import numpy as np
from general_gate_analysis import plot_gate_analysis, save_scrollable_html

# ============================================================================
# CUSTOM GATE (enter any 2x2 matrix here)
# ============================================================================
GATE = np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]], dtype=complex)
GATE_NAME = 'T'
FULL_NAME = 'Phase'


def main():
    fig, _ = plot_gate_analysis(GATE, GATE_NAME, full_name=FULL_NAME)
    save_scrollable_html(fig, GATE_NAME)


if __name__ == "__main__":
    main()
