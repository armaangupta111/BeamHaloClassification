"""
Beam Halo Simulation — ColliderX
=================================
Monte Carlo simulation of foil-induced multiple Coulomb scattering and
collimator aperture interception, used to generate the labeled dataset
of detector-level observables described in Sections 3-5 of the paper.

This module is a clean, script form of `notebooks/01_simulation.ipynb`.
Running it directly regenerates `data/beam_halo_dataset.csv`.

Usage:
    python src/simulation.py
"""

import itertools
import os

import numpy as np
import pandas as pd

# ── Output paths ─────────────────────────────────────────────────────────
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
OUTPUT_CSV = os.path.join(DATA_DIR, "beam_halo_dataset.csv")

# ── Beamline geometry (mm) ──────────────────────────────────────────────
Z_SOURCE = 0.0       # beam starts here
Z_PREFOIL = 100.0    # DetPreFoil position
Z_FOIL = 200.0       # scattering foil position
Z_POSTFOIL = 210.0   # DetPostFoil position
Z_COLLIMATOR = 700.0 # collimator position
Z_APERTURE = 715.0   # DetAperture position
Z_DOWNSTREAM = 1200.0  # DetDownstream position

# ── Radiation lengths X0 (mm) for each material ─────────────────────────
# Source: Particle Data Group material property tables
X0 = {
    "Al": 88.97,  # aluminium
    "Cu": 14.36,  # copper
}

# ── Parameter sweep (full factorial, 360 conditions) ────────────────────
MATERIALS = ["Al", "Cu"]
THICKNESSES = [0.1, 0.3, 0.5, 1.0, 2.0]       # mm
ENERGIES = [200.0, 500.0, 1000.0]              # MeV kinetic energy
OFFSETS = [(0.0, 0.0), (0.5, 0.0), (1.0, 0.0), (2.0, 0.0)]  # mm
APERTURES = [3.0, 5.0, 8.0]                    # mm
N_PARTICLES = 10000

# Electron rest mass (MeV/c^2)
M_ELECTRON = 0.511

# Beam generation parameters
SIGMA_BEAM = 0.5      # mm, transverse beam size at source
SIGMA_DIVERGENCE = 1e-4  # rad, initial angular divergence

# Beam state label thresholds (Section 5)
NOMINAL_T_MIN = 0.95
NOMINAL_AF_MAX = 0.02
PARTIAL_T_MAX = 0.40
PARTIAL_AF_MIN = 0.45


def compute_momentum(KE_MeV, M_MeV=M_ELECTRON):
    """Relativistic momentum from kinetic energy: p = sqrt((M+KE)^2 - M^2)."""
    return np.sqrt((M_MeV + KE_MeV) ** 2 - M_MeV ** 2)


def highland_rms_angle(p_MeV, material, thickness_mm, z_charge=1):
    """
    Highland-Lynch-Dahl formula for the RMS projected scattering angle.

        theta0 = (13.6 MeV / (p*beta*c)) * z * sqrt(x/X0) * [1 + 0.038 ln(x/X0)]

    Returns theta0 in radians.
    """
    X0_mm = X0[material]
    x_over_X0 = thickness_mm / X0_mm

    E_total = np.sqrt(p_MeV ** 2 + M_ELECTRON ** 2)
    beta = p_MeV / E_total

    theta0 = (
        (13.6 / (p_MeV * beta))
        * z_charge
        * np.sqrt(x_over_X0)
        * (1.0 + 0.038 * np.log(x_over_X0))
    )
    return theta0  # radians


def assign_label(row):
    """Assign a beam state label from transmission and aperture hit fraction."""
    t = row["transmission"]
    af = row["aperture_fraction"]
    if t >= NOMINAL_T_MIN and af < NOMINAL_AF_MAX:
        return "nominal"
    elif t <= PARTIAL_T_MAX or af >= PARTIAL_AF_MIN:
        return "partial_interception"
    else:
        return "halo_growth"


def simulate_condition(material, thickness, energy_MeV, offset_x, offset_y,
                        aperture_radius, n_particles, rng):
    """
    Track n_particles through the full beamline for one parameter
    combination and return a dict of detector-level summary observables.
    """
    p = compute_momentum(energy_MeV)
    theta0 = highland_rms_angle(p, material, thickness)

    # ── Generate beam at source ──────────────────────────────────────────
    x0 = rng.normal(offset_x, SIGMA_BEAM, n_particles)
    y0 = rng.normal(offset_y, SIGMA_BEAM, n_particles)
    ax0 = rng.normal(0, SIGMA_DIVERGENCE, n_particles)
    ay0 = rng.normal(0, SIGMA_DIVERGENCE, n_particles)

    # ── Pre-foil detector (z = 100 mm) ──────────────────────────────────
    x_pre = x0 + ax0 * Z_PREFOIL
    y_pre = y0 + ay0 * Z_PREFOIL

    # ── Multiple Coulomb scattering kick at the foil (z = 200 mm) ──────
    dax = rng.normal(0, theta0, n_particles)
    day = rng.normal(0, theta0, n_particles)
    ax_post = ax0 + dax
    ay_post = ay0 + day

    # ── Post-foil detector (z = 210 mm) ─────────────────────────────────
    x_post = x0 + ax_post * Z_POSTFOIL
    y_post = y0 + ay_post * Z_POSTFOIL

    # ── Collimator plane (z = 700 mm) — aperture interception ──────────
    x_coll = x0 + ax_post * Z_COLLIMATOR
    y_coll = y0 + ay_post * Z_COLLIMATOR
    r_coll = np.sqrt(x_coll ** 2 + y_coll ** 2)

    transmitted = r_coll <= aperture_radius
    intercepted = ~transmitted

    # ── Downstream detector (z = 1200 mm), transmitted particles only ──
    x_down = x0[transmitted] + ax_post[transmitted] * Z_DOWNSTREAM
    y_down = y0[transmitted] + ay_post[transmitted] * Z_DOWNSTREAM

    def rms(arr):
        return float(np.sqrt(np.mean(arr ** 2))) if len(arr) > 0 else 0.0

    n_pre = n_particles
    n_trans = int(transmitted.sum())
    n_intercept = int(intercepted.sum())
    transmission = n_trans / n_pre
    aperture_fraction = n_intercept / n_pre

    # ── Transverse beam-shape and asymmetry features (downstream) ──────
    if n_trans > 0:
        nx_pos, nx_neg = np.sum(x_down > 0), np.sum(x_down < 0)
        ny_pos, ny_neg = np.sum(y_down > 0), np.sum(y_down < 0)
        Ax = (nx_pos - nx_neg) / (nx_pos + nx_neg) if (nx_pos + nx_neg) > 0 else 0.0
        Ay = (ny_pos - ny_neg) / (ny_pos + ny_neg) if (ny_pos + ny_neg) > 0 else 0.0
        x_rms = float(np.sqrt(np.mean((x_down - x_down.mean()) ** 2)))
        y_rms = float(np.sqrt(np.mean((y_down - y_down.mean()) ** 2)))
        r_down = np.sqrt((x_down - x_down.mean()) ** 2 + (y_down - y_down.mean()) ** 2)
        halo_fraction = float(np.sum(r_down > aperture_radius) / n_trans)
    else:
        Ax = Ay = x_rms = y_rms = halo_fraction = 0.0

    theta_rms_mrad = float(np.sqrt(np.mean(dax ** 2 + day ** 2))) * 1000.0
    theta_highland_mrad = theta0 * np.sqrt(2) * 1000.0  # 2D RMS, for validation

    return {
        "material": material,
        "thickness": thickness,
        "energy": energy_MeV,
        "offset_x": offset_x,
        "offset_y": offset_y,
        "aperture": aperture_radius,
        "n_particles": n_pre,
        "n_transmitted": n_trans,
        "n_intercepted": n_intercept,
        "transmission": transmission,
        "loss_fraction": 1 - transmission,
        "aperture_fraction": aperture_fraction,
        "theta_rms_mrad": theta_rms_mrad,
        "theta_highland_mrad": theta_highland_mrad,
        "x_rms": x_rms,
        "y_rms": y_rms,
        "pre_rms_r": rms(np.sqrt(x_pre ** 2 + y_pre ** 2)),
        "post_rms_r": rms(np.sqrt(x_post ** 2 + y_post ** 2)),
        "down_rms_r": rms(np.sqrt(x_down ** 2 + y_down ** 2)) if n_trans > 0 else 0.0,
        "coll_rms_r": rms(r_coll),
        "halo_fraction": halo_fraction,
        "asymmetry_x": Ax,
        "asymmetry_y": Ay,
        "theta0_rad": theta0,
        "momentum_MeV": p,
    }


def run_full_sweep(seed=42, verbose=True):
    """Run the full factorial parameter sweep and return a labeled DataFrame."""
    rng = np.random.default_rng(seed=seed)

    conditions = list(itertools.product(
        MATERIALS, THICKNESSES, ENERGIES, OFFSETS, APERTURES
    ))

    if verbose:
        print(f"Running {len(conditions)} simulation conditions "
              f"({N_PARTICLES} particles each, {len(conditions) * N_PARTICLES:,} total)...")

    rows = []
    for i, (mat, thick, energy, offset, aperture) in enumerate(conditions, 1):
        ox, oy = offset
        row = simulate_condition(mat, thick, energy, ox, oy, aperture, N_PARTICLES, rng)
        rows.append(row)
        if verbose:
            print(f"  [{i:03d}/{len(conditions)}] {mat} {thick}mm {energy}MeV "
                  f"offset=({ox},{oy}) aperture={aperture}mm  "
                  f"T={row['transmission']:.2f}  H={row['halo_fraction']:.2f}")

    df = pd.DataFrame(rows)
    df["beam_state"] = df.apply(assign_label, axis=1)

    if verbose:
        print(f"\nDone. Dataset shape: {df.shape}")
        print("Beam state distribution:")
        print(df["beam_state"].value_counts().to_string())

    return df


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    df = run_full_sweep()
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\nDataset saved to: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
