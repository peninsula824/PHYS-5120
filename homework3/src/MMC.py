# -*- coding: utf-8 -*-
"""
LJ Argon: MD / Metropolis MC / Hamiltonian MC starting from a .gro file.

Author: Refactored for TAN Tianyao
"""

import argparse
import numpy as np
from tqdm import tqdm
import os

# ---------------- 1. Physical constants & unit system ----------------
EPSILON_KB = 119.8           # epsilon/kB [K] for Argon
SIGMA_ANG = 3.405            # sigma [Å]
MOLAR_MASS = 0.03994         # kg/mol
AVOGADRO = 6.02214076e23
KB_J = 1.380649e-23          # Boltzmann [J/K]

def lj_scales(T_real_K):
    """
    Return reduced temperature T*, β, and LJ time scale τ in ps, plus σ in nm.
    """
    T_star = T_real_K / EPSILON_KB
    beta = 1.0 / T_star
    m_kg = MOLAR_MASS / AVOGADRO           # mass per atom
    sigma_m = SIGMA_ANG * 1e-10
    epsilon_J = KB_J * EPSILON_KB
    tau_s = sigma_m * np.sqrt(m_kg / epsilon_J)  # LJ time scale
    tau_ps = tau_s * 1e12
    sigma_nm = SIGMA_ANG / 10.0
    return T_star, beta, tau_ps, sigma_nm

# ---------------- 2. .gro reading (multi-frame robust parser) ----------------
def read_gro_frames(path):
    """
    Generator yielding (positions_nm, velocities_nm_ps_or_None, box_vectors_nm, natoms, title)
    """
    with open(path, 'r') as f:
        lines = f.read().splitlines()

    idx = 0
    n_lines = len(lines)
    while idx < n_lines:
        if idx + 1 >= n_lines: break
        title = lines[idx].strip()
        natoms = int(lines[idx+1].strip())
        atom_start = idx + 2
        atom_end = atom_start + natoms
        if atom_end >= n_lines: break

        pos = np.zeros((natoms, 3), dtype=float)
        vel = np.zeros((natoms, 3), dtype=float)
        has_vel = True
        for i in range(natoms):
            line = lines[atom_start + i]
            # Try fixed columns first (common .gro style), else split fallback
            try:
                x = float(line[20:28]); y = float(line[28:36]); z = float(line[36:44])
                vx = float(line[44:52]); vy = float(line[52:60]); vz = float(line[60:68])
                pos[i] = [x, y, z]
                vel[i] = [vx, vy, vz]
            except ValueError:
                parts = line.split()
                x, y, z = map(float, parts[-3:])
                pos[i] = [x, y, z]
                has_vel = False

        # box line
        box_parts = lines[atom_end].split()
        if len(box_parts) == 1:
            L_nm = float(box_parts[0])
            box_nm = np.array([L_nm, L_nm, L_nm])
        else:
            box_nm = np.array(list(map(float, box_parts[:3])))

        idx = atom_end + 1
        yield pos, (vel if has_vel else None), box_nm, natoms, title

def to_reduced(pos_nm, vel_nm_ps, box_nm, tau_ps, sigma_nm):
    """
    Convert physical nm/nm·ps to reduced units: length/σ, velocity*(τ/σ).
    """
    pos_red = pos_nm / sigma_nm
    box_red = box_nm / sigma_nm
    if vel_nm_ps is None:
        vel_red = None
    else:
        vel_red = vel_nm_ps * (tau_ps / sigma_nm)
    return pos_red, vel_red, box_red

# ---------------- 3. Core physics: PBC, LJ forces (with cutoff & shift) ----------------
def wrap_positions(pos, box_xyz):
    """Wrap to [0, L) for each axis."""
    return np.mod(pos, box_xyz)

def mic(dvec, box_xyz):
    """Minimum image under orthorhombic box."""
    return dvec - box_xyz * np.rint(dvec / box_xyz)

def lj_energy_forces(pos, box_xyz, rcut=2.5):
    """
    Lennard-Jones energy and forces in reduced units (sigma=1, epsilon=1, m=1).
    Cutoff at min(rcut, min(L/2)) with shifted potential U_shift = U(r) - U(rc).
    O(N^2) pair computation (ok for N~100-1000).
    """
    N = len(pos)
    half_box = np.min(box_xyz) / 2.0
    rcut_eff = min(rcut, half_box - 1e-8)
    rcut2 = rcut_eff**2

    disp = pos[:, None, :] - pos[None, :, :]
    disp = mic(disp, box_xyz)
    iu, ju = np.triu_indices(N, k=1)
    rij = disp[iu, ju]
    r2 = np.sum(rij**2, axis=1)

    mask = r2 < rcut2
    rij_c = rij[mask]
    r2_c = r2[mask]
    inv_r2 = 1.0 / r2_c
    inv_r6 = inv_r2**3
    inv_r12 = inv_r6**2

    U_pairs = 4.0 * (inv_r12 - inv_r6)

    inv_rc2 = 1.0 / rcut2
    inv_rc6 = inv_rc2**3
    inv_rc12 = inv_rc6**2
    U_rc = 4.0 * (inv_rc12 - inv_rc6)

    U_total = np.sum(U_pairs) - U_rc * np.sum(mask)  # shifted

    F_scalar = (24.0 * (2.0*inv_r12 - inv_r6)) * inv_r2
    F_pairs = F_scalar[:, None] * rij_c

    F = np.zeros_like(pos)
    np.add.at(F, iu[mask], F_pairs)
    np.subtract.at(F, ju[mask], F_pairs)

    return U_total, F

# ---------------- 4. RDF calculator ----------------
class RDF:
    def __init__(self, n_particles, box_xyz, n_bins=120):
        self.N = n_particles
        self.box = box_xyz
        self.n_bins = n_bins
        self.r_max = np.min(box_xyz)/2.0
        self.edges = np.linspace(0, self.r_max, n_bins+1)
        self.centers = 0.5*(self.edges[:-1] + self.edges[1:])
        self.hist = np.zeros(n_bins, dtype=float)
        self.samples = 0

    def add(self, pos):
        disp = pos[:, None, :] - pos[None, :, :]
        disp = mic(disp, self.box)
        iu, ju = np.triu_indices(self.N, k=1)
        d = np.linalg.norm(disp[iu, ju], axis=1)
        h, _ = np.histogram(d, bins=self.edges)
        self.hist += h
        self.samples += 1

    def finalize(self):
        shell_vol = (4.0/3.0)*np.pi*(self.edges[1:]**3 - self.edges[:-1]**3)
        rho = self.N / np.prod(self.box)
        norm = 0.5*self.N * rho * self.samples
        g = self.hist / (shell_vol * norm + 1e-16)
        return self.centers, g

# ---------------- 5. Algorithms ----------------
def run_md(pos0, vel0, box_xyz, params, T_star, outdir, rcut):
    """
    Velocity-Verlet MD in reduced units.
    If vel0 is None, initialize Maxwell-Boltzmann velocities with T*.
    """
    N = len(pos0)
    pos = wrap_positions(pos0.copy(), box_xyz)
    rng = np.random.default_rng(1234)

    if vel0 is None:
        vel = rng.normal(0.0, np.sqrt(T_star), size=pos.shape)  # MB at T*
        vel -= vel.mean(axis=0)
    else:
        vel = vel0.copy()
        vel -= vel.mean(axis=0)

    rdf = RDF(N, box_xyz, n_bins=params.get('n_bins', 120))
    dt = params['dt']
    U, F = lj_energy_forces(pos, box_xyz, rcut=rcut)

    # equilibration
    for step in tqdm(range(params['eq_steps']), desc="MD Equilibration"):
        vel += 0.5*dt*F
        pos += dt*vel
        pos = wrap_positions(pos, box_xyz)
        U, F = lj_energy_forces(pos, box_xyz, rcut=rcut)
        vel += 0.5*dt*F
        # simple velocity scaling thermostat (keep T*)
        if step % params.get('temp_scale_freq', 20) == 0:
            T_inst = np.sum(vel**2)/(3*N)
            vel *= np.sqrt(T_star / (T_inst + 1e-16))

    # production
    for step in tqdm(range(params['prod_steps']), desc="MD Production"):
        vel += 0.5*dt*F
        pos += dt*vel
        pos = wrap_positions(pos, box_xyz)
        U, F = lj_energy_forces(pos, box_xyz, rcut=rcut)
        vel += 0.5*dt*F
        if step % params['sample_freq'] == 0:
            rdf.add(pos)

    r, g = rdf.finalize()
    np.savetxt(os.path.join(outdir, "rdf_md.txt"),
               np.column_stack([r*SIGMA_ANG, g]),
               header="r(Å) g(r)", fmt="%.6f")
    return r, g

def run_mmc(pos0, box_xyz, params, beta, outdir, rcut):
    """
    Metropolis Monte Carlo (single-particle random displacements).
    Writes energies_metropolis.txt with columns: sweep, E_pot, accepted_fraction.
    """
    N = len(pos0)
    pos = wrap_positions(pos0.copy(), box_xyz)
    rng = np.random.default_rng(2025)
    rdf = RDF(N, box_xyz, n_bins=params.get('n_bins', 120))
    E, _ = lj_energy_forces(pos, box_xyz, rcut=rcut)

    energies_path = os.path.join(outdir, "energies_metropolis.txt")
    ef = open(energies_path, "w")
    ef.write("# sweep  E_pot(reduced)  accepted_fraction\n")

    total_moves = 0
    accepted_moves = 0

    for sweep in tqdm(range(params['total_sweeps']), desc="Metropolis MC"):
        accepted_this = 0
        for _ in range(N):
            i = rng.integers(0, N)
            old = pos[i].copy()
            trial = rng.uniform(-1, 1, 3) * params['displacement']
            pos[i] = wrap_positions(old + trial, box_xyz)

            E_new, _ = lj_energy_forces(pos, box_xyz, rcut=rcut)
            dE = E_new - E
            if dE < 0.0 or rng.random() < np.exp(-beta * dE):
                E = E_new
                if sweep >= params['burn_in_sweeps']:
                    accepted_moves += 1
                    accepted_this += 1
            else:
                pos[i] = old  # reject

            total_moves += 1

        acc_frac = accepted_this / float(N) if sweep >= params['burn_in_sweeps'] else 0.0
        ef.write(f"{sweep:6d}  {E: .8e}  {acc_frac: .6f}\n")

        if sweep >= params['burn_in_sweeps'] and sweep % params['sample_freq'] == 0:
            rdf.add(pos)

    ef.close()
    acc_rate = accepted_moves / max(1, (params['total_sweeps'] - params['burn_in_sweeps']) * N)
    print(f"MMC Final Acceptance Rate: {acc_rate:.3f}")

    r, g = rdf.finalize()
    np.savetxt(os.path.join(outdir, "rdf_metropolis.txt"),
               np.column_stack([r*SIGMA_ANG, g]),
               header="r(Å) g(r)", fmt="%.6f")
    return r, g, acc_rate

def run_hmc(pos0, box_xyz, params, T_star, beta, outdir, rcut):
    """
    Hamiltonian Monte Carlo with leapfrog integration.
    - Momentum ~ N(0, sqrt(T*))
    - Accept with exp(-β ΔH)
    - Wrap positions in each leapfrog step
    Writes energies_hmc.txt with columns: iter, E_pot, K, H, accepted(0/1)
    """
    N = len(pos0)
    pos = wrap_positions(pos0.copy(), box_xyz)
    rng = np.random.default_rng(9090)
    rdf = RDF(N, box_xyz, n_bins=params.get('n_bins', 120))
    U, F = lj_energy_forces(pos, box_xyz, rcut=rcut)

    energies_path = os.path.join(outdir, "energies_hmc.txt")
    ef = open(energies_path, "w")
    ef.write("# iter  E_pot(reduced)  K(reduced)  H(reduced)  accepted\n")

    accepted = 0
    for it in tqdm(range(params['iterations']), desc="Hamiltonian MC"):
        # 1) sample momentum at T*
        p = rng.normal(0.0, np.sqrt(T_star), size=pos.shape)

        # store old state
        pos_old = pos.copy()
        p_old = p.copy()
        U_old = U
        F_old = F.copy()

        # 2) leapfrog
        eps = params['epsilon']
        p += 0.5*eps*F
        for _ in range(params['leapfrog_steps']):
            pos += eps*p
            pos = wrap_positions(pos, box_xyz)
            U, F = lj_energy_forces(pos, box_xyz, rcut=rcut)
            p += eps*F
        p -= 0.5*eps*F  # final half step

        # 3) accept/reject (reverse momentum for detailed balance if you like; not required here)
        K_old = 0.5*np.sum(p_old**2)
        H_old = U_old + K_old
        K_new = 0.5*np.sum(p**2)
        H_new = U + K_new
        dH = H_new - H_old

        accept = False
        if dH < 0.0 or rng.random() < np.exp(-beta * dH):
            accept = True
            if it >= params['burn_in_iter']:
                accepted += 1
        else:
            # reject: restore state
            pos = pos_old
            U = U_old
            F = F_old
            K_new = K_old
            H_new = H_old

        ef.write(f"{it:6d}  {U: .8e}  {K_new: .8e}  {H_new: .8e}  {1 if accept else 0}\n")

        if it >= params['burn_in_iter'] and it % params['sample_freq'] == 0:
            rdf.add(pos)

    ef.close()
    acc_rate = accepted / max(1, (params['iterations'] - params['burn_in_iter']))
    print(f"HMC Final Acceptance Rate: {acc_rate:.3f}")

    r, g = rdf.finalize()
    np.savetxt(os.path.join(outdir, "rdf_hmc.txt"),
               np.column_stack([r*SIGMA_ANG, g]),
               header="r(Å) g(r)", fmt="%.6f")
    return r, g, acc_rate

# ---------------- 6. CLI & main ----------------
def main():
    ap = argparse.ArgumentParser(description="LJ Argon from .gro: MD/MMC/HMC with consistent T*")
    ap.add_argument("--gro", required=True, help="/root/mc/MDMC/argon_trajectory_3000_frames.gro")
    ap.add_argument("--frame", type=int, default=0, help="Which frame to use as initial (0-based)")
    ap.add_argument("--T", type=float, default=173.0, help="Real temperature in K (e.g., 173)")
    ap.add_argument("--rcut", type=float, default=2.5, help="LJ cutoff in units of sigma")
    ap.add_argument("--outdir", type=str, default="results", help="Output directory")
    ap.add_argument("--md", action="store_true", help="Run MD")
    ap.add_argument("--mmc", action="store_true", help="Run Metropolis MC")
    ap.add_argument("--hmc", action="store_true", help="Run Hamiltonian MC")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    # read frame
    frames = list(read_gro_frames(args.gro))
    if len(frames) == 0:
        raise RuntimeError("No frames found in .gro.")
    idx = max(0, min(args.frame, len(frames)-1))
    pos_nm, vel_nm_ps, box_nm, N, title = frames[idx]
    print(f"Using frame {idx}/{len(frames)-1}: {title} | N={N} | box_nm={box_nm}")

    # unit scales
    T_star, beta, tau_ps, sigma_nm = lj_scales(args.T)
    pos0, vel0, box_xyz = to_reduced(pos_nm, vel_nm_ps, box_nm, tau_ps, sigma_nm)

    # default parameters (tuned for ~N=108; feel free to adjust)
    md_params = dict(dt=0.004, eq_steps=3000, prod_steps=10000, sample_freq=25, n_bins=120, temp_scale_freq=20)
    mmc_params = dict(displacement=0.15, total_sweeps=8000, burn_in_sweeps=2000, sample_freq=10, n_bins=120)
    hmc_params = dict(epsilon=0.005, leapfrog_steps=10, iterations=7500, burn_in_iter=1500, sample_freq=5, n_bins=120)

    # run selected methods
    if args.md:
        print("\n--- Running MD ---")
        run_md(pos0, vel0, box_xyz, md_params, T_star, args.outdir, args.rcut)

    if args.mmc:
        print("\n--- Running Metropolis MC ---")
        run_mmc(pos0, box_xyz, mmc_params, beta, args.outdir, args.rcut)

    if args.hmc:
        print("\n--- Running Hamiltonian MC ---")
        run_hmc(pos0, box_xyz, hmc_params, T_star, beta, args.outdir, args.rcut)

if __name__ == "__main__":
    main()