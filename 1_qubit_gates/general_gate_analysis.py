"""
General analysis of quantum gates.

Bases are defined centrally. The gate is passed as a 2x2 matrix.
An optional summary is empty by default.
"""

import os
import webbrowser

import numpy as np
import matplotlib.pyplot as plt
from qiskit.quantum_info import Statevector


# ============================================================================
# BASIS DEFINITIONS (central for all gates)
# ============================================================================

BASES = {
    'Computational': [
        ('|0⟩', Statevector.from_label('0')),
        ('|1⟩', Statevector.from_label('1')),
    ],
    'Hadamard': [
        ('|+⟩', Statevector.from_label('+')),
        ('|−⟩', Statevector.from_label('-')),
    ],
    'Circular': [
        ('|↺⟩', Statevector.from_label('r')),
        ('|↻⟩', Statevector.from_label('l')),
    ],
}


# ============================================================================
# OPTIONAL SUMMARY (empty by default)
# ============================================================================

SUMMARY = ""


def set_summary(text):
    """Set an optional summary (can be called from outside)."""
    global SUMMARY
    SUMMARY = text


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def state_to_bloch_coords(state):
    """Compute Bloch coordinates from a single-qubit state."""
    psi = np.array(state)
    rho = np.outer(psi, np.conj(psi))
    sigma_x = np.array([[0, 1], [1, 0]], dtype=complex)
    sigma_y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    sigma_z = np.array([[1, 0], [0, -1]], dtype=complex)
    return np.array([
        np.real(np.trace(rho @ sigma_x)),
        np.real(np.trace(rho @ sigma_y)),
        np.real(np.trace(rho @ sigma_z)),
    ])


def apply_gate(gate, state):
    """Apply a gate to a state."""
    return Statevector(gate @ np.array(state))


def format_complex(z, precision=3):
    """Format a complex number."""
    if abs(z.imag) < 1e-10:
        return f"{z.real:.{precision}f}"
    elif abs(z.real) < 1e-10:
        return f"{z.imag:.{precision}f}i"
    else:
        return f"{z.real:.{precision}f}{'+' if z.imag >= 0 else '-'}{abs(z.imag):.{precision}f}i"


def matrix_entry(z, precision=3):
    """Format a matrix entry briefly (0, 1, -1, i, -i or a number)."""
    if abs(z.imag) < 1e-10:
        v = z.real
        if abs(v) < 1e-10:
            return "0"
        if abs(v - 1) < 1e-10:
            return "1"
        if abs(v + 1) < 1e-10:
            return "-1"
        return f"{v:.{precision}f}"
    if abs(z.real) < 1e-10:
        v = z.imag
        if abs(v - 1) < 1e-10:
            return "i"
        if abs(v + 1) < 1e-10:
            return "-i"
        return f"{v:.{precision}f}i"
    return format_complex(z, precision)


def matrix_text(gate, name):
    """Create: NAME = (two-dimensional matrix) with Unicode brackets."""
    entries = [[matrix_entry(z) for z in row] for row in gate]
    width = max(len(e) for row in entries for e in row)
    rows = []
    for i, row in enumerate(entries):
        left = '⎛' if i == 0 else ('⎝' if i == len(entries) - 1 else '⎜')
        right = '⎞' if i == 0 else ('⎠' if i == len(entries) - 1 else '⎟')
        rows.append(f"{left} {'  '.join(e.rjust(width) for e in row)} {right}")
    prefix = f"{name} = "
    return '\n'.join([prefix + rows[0]] + [' ' * len(prefix) + r for r in rows[1:]])


def normalize_bases(bases=None):
    """Convert the BASES dict into a flat list of (name, state) pairs."""
    if bases is None:
        bases = BASES
    return [(name, state) for states in bases.values() for name, state in states]


def result_label(gate, state, bases=None):
    """Find the name of the resulting state, otherwise '?'."""
    result_coords = state_to_bloch_coords(apply_gate(gate, state))
    for name, candidate in normalize_bases(bases):
        if np.allclose(state_to_bloch_coords(candidate), result_coords, atol=1e-6):
            return name
    return "?"


# ============================================================================
# BLOCH PLOT (REUSABLE)
# ============================================================================

def draw_bloch_plot(ax, vectors, title=""):
    """
    Draw a Bloch sphere with any number of vectors.

    vectors: list of (coords, color, label, linestyle) tuples
    """
    # Fixed drawing order instead of matplotlib depth sorting:
    # sphere (1) -> black axes (2) -> colored vectors (3) -> points (4).
    ax.computed_zorder = False

    # Sphere surface
    u = np.linspace(0, 2 * np.pi, 40)
    v = np.linspace(0, np.pi, 40)
    x = np.outer(np.cos(u), np.sin(v))
    y = np.outer(np.sin(u), np.sin(v))
    z = np.outer(np.ones(np.size(u)), np.cos(v))
    surface = ax.plot_surface(x, y, z, color='lightblue', alpha=0.15, linewidth=0)
    surface.set_zorder(1)

    # Axes with labels
    axis_specs = [
        ((1.25, 0, 0), '-'),
        ((0, 1.25, 0), '-'),
        ((0, 0, 1.25), '-'),
        ((-1.25, 0, 0), '--'),
        ((0, -1.25, 0), '--'),
        ((0, 0, -1.25), '--'),
    ]
    for (dx, dy, dz), style in axis_specs:
        q = ax.quiver(0, 0, 0, dx, dy, dz, color='black',
                      arrow_length_ratio=0.08, linewidth=1, linestyle=style)
        q.set_zorder(2)

    ax.text(1.35, 0, 0, 'x', fontsize=11, zorder=5)
    ax.text(0, 1.35, 0, 'y', fontsize=11, zorder=5)
    ax.text(0, 0, 1.35, 'z', fontsize=11, zorder=5)
    ax.text(-1.35, 0, 0, '-x', fontsize=11, zorder=5)
    ax.text(0, -1.35, 0, '-y', fontsize=11, zorder=5)
    ax.text(0, 0, -1.35, '-z', fontsize=11, zorder=5)

    ax.set_xlim([-1.4, 1.4])
    ax.set_ylim([-1.4, 1.4])
    ax.set_zlim([-1.4, 1.4])
    ax.set_box_aspect([1, 1, 1])
    ax.view_init(elev=20, azim=45)

    if title:
        ax.set_title(title, fontsize=11)

    # Vectors
    handles = []
    labels = []
    for item in vectors:
        coords, color, label = item[:3]
        linestyle = item[3] if len(item) > 3 else '-'

        q = ax.quiver(0, 0, 0, coords[0], coords[1], coords[2],
                      color=color, arrow_length_ratio=0.15, linewidth=2,
                      linestyle=linestyle)
        q.set_zorder(3)
        h = ax.scatter(coords[0], coords[1], coords[2],
                       s=60, c=color, edgecolors='black', linewidth=0.8, zorder=4)
        handles.append(h)
        labels.append(label)

    if handles:
        ax.legend(handles, labels, loc='upper right', fontsize=8)

    return ax


# ============================================================================
# ANALYSIS FUNCTIONS
# ============================================================================

def analyze_eigen(gate):
    """Compute eigenvalues and eigenvectors of any 2x2 gate."""
    eigenvalues, eigenvectors = np.linalg.eigh(gate)
    eig_info = []
    for i in range(len(eigenvalues)):
        vec = eigenvectors[:, i]
        eig_info.append({
            'value': eigenvalues[i],
            'vector': vec,
            'coords': state_to_bloch_coords(vec),
            'label': f"λ={format_complex(eigenvalues[i])}"
        })
    return eig_info


def plot_gate_analysis(gate, gate_name="Gate", bases=None, show_summary=False, full_name=None):
    """
    Create a large plot with eigenvectors and all
    basis transformations for any 2x2 gate.

    gate: 2x2 numpy array (your own gate)
    gate_name: short symbol for the matrix display (e.g. 'X')
    full_name: optional full name for the headline
    bases: optional custom bases (defaults to BASES from general)
    show_summary: if True, print SUMMARY
    """
    eig_info = analyze_eigen(gate)
    states = normalize_bases(bases)

    active_bases = bases if bases is not None else BASES
    n_bases = len(active_bases)
    n_rows = 1 + n_bases  # Phase 1 + one row per basis
    n_cols = 2            # Column 0 and column 1

    title_name = f"{full_name} ({gate_name})" if full_name else gate_name
    fig = plt.figure(figsize=(12, 6.5 * n_rows))
    fig.suptitle(f"{title_name}: Gate Analysis",
                 fontsize=16, fontweight='bold', y=0.99)
    fig.text(0.5, 0.95,
             "1. General: Gate Matrix and Eigenvectors    |    "
             "2. Application to Basis Vectors",
             ha='center', va='center', fontsize=11)

    # ---- Phase 1: General ----
    ax = fig.add_subplot(n_rows, n_cols, 1)
    ax.axis('off')
    ax.text(0.5, 0.5, matrix_text(gate, gate_name),
            ha='center', va='center', fontsize=24, fontfamily='monospace',
            transform=ax.transAxes)
    ax.set_title("1. General\nGate Matrix", fontsize=12)

    ax = fig.add_subplot(n_rows, n_cols, 2, projection='3d')
    colors = ['blue', 'orange', 'green', 'red', 'purple']
    vectors = [
        (info['coords'], colors[i % len(colors)], info['label'])
        for i, info in enumerate(eig_info)
    ]
    draw_bloch_plot(ax, vectors, "1. General\nEigenvectors")

    # ---- Phase 2: Application to Basis Vectors ----
    plot_idx = 3
    for j, (basis_name, basis_states) in enumerate(active_bases.items(), 1):
        for state_name, state in basis_states:
            ax = fig.add_subplot(n_rows, n_cols, plot_idx, projection='3d')
            coords_before = state_to_bloch_coords(state)
            coords_after = state_to_bloch_coords(apply_gate(gate, state))
            end_name = result_label(gate, state, bases)

            vectors = [
                (coords_before, 'blue', f'{state_name} (Start)'),
                (coords_after, 'orange', f'{end_name} (End)'),
            ]
            draw_bloch_plot(
                ax, vectors,
                f"2.{j} {basis_name}\n{state_name} (Start)\n{end_name} (End)"
            )
            plot_idx += 1

    plt.tight_layout(rect=[0, 0, 1, 0.91], h_pad=4.0, w_pad=2.0)

    if show_summary:
        print_summary(gate, gate_name, eig_info, bases, full_name)

    return fig, eig_info


def print_summary(gate, gate_name="Gate", eig_info=None, bases=None, full_name=None):
    """Print a summary of the analysis."""
    if eig_info is None:
        eig_info = analyze_eigen(gate)

    title_name = f"{full_name} ({gate_name})" if full_name else gate_name
    print("\n" + "=" * 100)
    print(f"SUMMARY: {title_name}")
    print("=" * 100)

    if SUMMARY:
        print(f"\n{SUMMARY}")

    print("\n1. General")
    print("   Gate Matrix:")
    for line in matrix_text(gate, gate_name).splitlines():
        print(f"       {line}")
    print("   Eigenvalues and Eigenvectors:")
    for info in eig_info:
        c = info['coords']
        print(f"       {info['label']}: |v⟩ = {info['vector']}, "
              f"Bloch=({c[0]:.2f}, {c[1]:.2f}, {c[2]:.2f})")

    print("\n2. Application to Basis Vectors:")
    active_bases = bases if bases is not None else BASES
    for j, (basis_name, basis_states) in enumerate(active_bases.items(), 1):
        print(f"\n   2.{j} {basis_name}")
        for state_name, state in basis_states:
            c_before = state_to_bloch_coords(state)
            c_after = state_to_bloch_coords(apply_gate(gate, state))
            end_name = result_label(gate, state, bases)
            print(f"       {state_name} ({c_before[0]:.2f}, {c_before[1]:.2f}, {c_before[2]:.2f}) "
                  f"→ {end_name} ({c_after[0]:.2f}, {c_after[1]:.2f}, {c_after[2]:.2f})")


def save_scrollable_html(fig, gate_name, open_browser=True):
    """
    Save the figure as PNG and create a vertically scrollable
    HTML document in the same folder. Returns the path of the HTML file.
    """
    png_name = f"{gate_name}_gate_analysis.png"
    html_name = f"{gate_name}_gate_analysis.html"

    fig.savefig(png_name, dpi=150, bbox_inches='tight')
    plt.close(fig)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{gate_name} Gate: Analysis</title>
<style>
  body {{ margin: 0; background: #eeeeee; font-family: sans-serif; }}
  .scroll {{ height: 100vh; overflow-y: auto; }}
  img {{ display: block; width: 100%; background: white; }}
</style>
</head>
<body>
<div class="scroll">
  <img src="{png_name}" alt="{gate_name} Gate Analysis">
</div>
</body>
</html>
"""
    with open(html_name, "w", encoding="utf-8") as f:
        f.write(html)

    path = os.path.abspath(html_name)
    print(f"Scrollable document: {path}")
    if open_browser:
        webbrowser.open("file://" + path)
    return path
