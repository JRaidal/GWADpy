"""
ska_event_map.py — Expected number of individually resolvable SMBHB sources
for SKA PTA in the chirp-mass / redshift plane (à la Ellis+2023 Fig. 7).

Usage
-----
    python ska_event_map.py \\
        --env-chain env_exact.npz --gw-chain gw_exact.npz \\
        --output ska_event_map.pdf
"""

import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from gwadpy.constants import TSun, KPC_TO_SECONDS, YEAR_IN_SEC
from gwadpy.cosmology import DVc, DLz
from gwadpy.cosmology import residence_time
from gwadpy.merger_rates import ModelI
import gwadpy as _gwadpy
from gwadpy.gwad import (_LOGZ_GWAD, _Z_GWAD, _ETA_GWAD,  # R_eff grid axes
                                 _gwad_density)

# ── Dense redshift grid for SKA maps ─────────────────────────────────────────
# 400 points in log10(z) from z=1e-3 to z=8 — smooth enough for pcolormesh.
_SKA_LOGZ  = np.linspace(np.log10(1e-3), np.log10(20.0), 400)
_SKA_Z     = 10.0 ** _SKA_LOGZ
_SKA_DV    = DVc(_SKA_Z) * 1e-9 * _SKA_Z * np.log(10) / (1.0 + _SKA_Z)  # Gpc³

plt.rcParams.update({
    "text.usetex":       True,
    "font.family":       "serif",
    "font.serif":        ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size":         11,
    "axes.labelsize":    12,
    "axes.titlesize":    12,
    "xtick.labelsize":   10,
    "ytick.labelsize":   10,
    "xtick.direction":   "in",
    "ytick.direction":   "in",
    "xtick.top":         True,
    "ytick.right":       True,
    "figure.dpi":        150,
    "savefig.dpi":       300,
    "savefig.bbox":      "tight",
    "savefig.pad_inches": 0.05,
})

# ── Fixed ModelI shape params (not fitted in MCMC) ────────────────────────────
_A_FIXED     = 8.95
_B_FIXED     = 1.4
_SIGMA_FIXED = 0.47

# ── Tabulated sensitivity curve ───────────────────────────────────────────

_CURVE_PATH   = os.path.join(os.path.dirname(os.path.abspath(_gwadpy.__file__)),
                             'data', 'example_skao_like_curve.txt')
_SKA_CSV_GWB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 'SKA_sensitivity_GWB.csv')


def _load_curve(path):
    """Load a sensitivity curve [f Hz, h_c]; return log-space arrays and the f range."""
    data = np.loadtxt(path)
    idx  = np.argsort(data[:, 0])
    f_hz, h_c = data[idx, 0], data[idx, 1]
    return np.log(f_hz), np.log(h_c), f_hz.min(), f_hz.max()


def _load_ska_csv(path):
    """Load a sensitivity CSV [f yr^{-1}, h_c], sort, return log-space arrays."""
    data = np.loadtxt(path, delimiter=',')
    f_hz = data[:, 0] / YEAR_IN_SEC
    h_c  = data[:, 1]
    idx  = np.argsort(f_hz)
    return np.log(f_hz[idx]), np.log(h_c[idx]), f_hz[idx].min(), f_hz[idx].max()


_CSV_LF, _CSV_LHC, _CSV_FMIN, _CSV_FMAX = _load_curve(_CURVE_PATH)
_CSV_GWB = None


def use_curve(path):
    """Replace the single-source sensitivity curve by the one in `path` [f Hz, h_c]."""
    global _CSV_LF, _CSV_LHC, _CSV_FMIN, _CSV_FMAX
    _CSV_LF, _CSV_LHC, _CSV_FMIN, _CSV_FMAX = _load_curve(path)


def _interp_csv(f_hz, lf_table, lhc_table, fmin, fmax):
    """Log-log interpolation helper; returns np.inf outside [fmin, fmax]."""
    f     = np.asarray(f_hz, dtype=float)
    A_min = np.full_like(f, np.inf)
    mask  = (f >= fmin) & (f <= fmax)
    if mask.any():
        A_min[mask] = np.exp(np.interp(np.log(f[mask]), lf_table, lhc_table))
    return A_min


def ska_sensitivity_A_csv(f_hz):
    """
    Characteristic strain h_c of the single-source sensitivity curve (S/N = 1).
    """
    return _interp_csv(f_hz, _CSV_LF, _CSV_LHC, _CSV_FMIN, _CSV_FMAX)


# ── Normalisation of the digitised curve ─────────────────────────────────────
_SKY_AVG_SQ  = 1.0        # orientation average is already in the curve (Hazboun+19 Eq. 73)
_RHO_CURVE_DRAWN = 1.0    # S/N the curve is drawn at
_RHO_RESOLVE     = 3.0    # S/N required to resolve a source (Shannon+25 Sec. 6.2)
_N_PULSARS  = 174         # "such an array can observe 174 MSPs" (Shannon+25)
_ARRAY_GAIN = 5.0 / 4.0   # A_min_eff = A_min sqrt(1 + _KAPPA (_ARRAY_GAIN/N_p) r^2),
_KAPPA      = 3.0         # Inter-pulsar correlation enhancement of the confusion


def ska_amplitude_A(f_hz, T_obs_yr=None):
    """
    Optimal GW amplitude A^(1) at S/N = 1, from the digitised curve.
    """
    if T_obs_yr is None:
        T_obs_yr = _SKA_T_SCAN_YR
    f = np.asarray(f_hz, dtype=float)
    n_cyc = f * T_obs_yr * YEAR_IN_SEC
    return ska_sensitivity_A_csv(f) / (_RHO_CURVE_DRAWN
                                       * np.sqrt(_SKY_AVG_SQ * n_cyc))


def ska_threshold_A(f_hz, rho_th=_RHO_RESOLVE, T_obs_yr=None):
    """
    Amplitude at which a source reaches S/N = rho_th (S/N is linear in A).

    At the default rho_th = _RHO_CURVE_DRAWN this is just the published curve
    converted to an amplitude, since the curve is itself drawn at that S/N.
    """
    return rho_th * ska_amplitude_A(f_hz, T_obs_yr)


def ska_sensitivity_A_csv_gwb(f_hz):
    """
    SKA GWB (stochastic background) detection threshold from SKA_sensitivity_GWB.csv.

    Interpolates in log-log space; returns A_min = h_c [dimensionless strain].
    Returns np.inf outside the CSV frequency range.
    """
    global _CSV_GWB
    if _CSV_GWB is None:
        _CSV_GWB = _load_ska_csv(_SKA_CSV_GWB_PATH)
    return _interp_csv(f_hz, *_CSV_GWB)


# ── GWB confusion noise (Shannon et al. 2025, Sec. 6.2) ──────────────────────

_SKA_T_SCAN_YR = 20.0


def _f_grid(n_f, T_obs_yr=_SKA_T_SCAN_YR, f_cut=True):
    """
    Frequency quadrature grid for the resolvable-source integral.
    """
    f_lo = _CSV_FMIN
    if f_cut:
        f_lo = max(f_lo, 1.0 / (T_obs_yr * YEAR_IN_SEC))
    return np.logspace(np.log10(f_lo), np.log10(_CSV_FMAX), n_f)


_INC_SKY_AVG = 2.0 / 5.0


def confusion_hc(f, A_max, model, env_params, decades=5, n_A=200):
    """
    Characteristic strain of the *unresolved* SMBHB population at frequency f.
    """
    if not np.isfinite(A_max) or A_max <= 0.0:
        return 0.0
    A = np.logspace(np.log10(A_max) - decades, np.log10(A_max), n_A)
    n = _gwad_density(A, f, model, env_params)
    return float(np.sqrt(_INC_SKY_AVG * np.trapezoid(A**3 * n, np.log(A))))


def confusion_cum_table(f_grid, A_anchor, model, env_params, decades=5,
                        pts_per_decade=40, up_decades=2.0, down_pad=0.5):
    """
    Precomputed cumulative integral of A^3 dN/(dA dlnf), one row per frequency.
    """
    f_grid   = np.asarray(f_grid, dtype=float)
    A_anchor = np.asarray(A_anchor, dtype=float)
    span = decades + down_pad + up_decades
    n_A  = int(np.ceil(span * pts_per_decade)) + 1

    with np.errstate(divide='ignore', invalid='ignore'):
        lg0 = np.log10(A_anchor)
    lg0 = np.where(np.isfinite(lg0), lg0, 0.0)          # dead rows -> harmless
    lgA = np.linspace(lg0 - decades - down_pad, lg0 + up_decades, n_A, axis=-1)

    lnA = lgA * np.log(10.0)
    cum = np.zeros_like(lgA)
    for i, f in enumerate(f_grid):
        if not np.isfinite(A_anchor[i]) or A_anchor[i] <= 0.0:
            continue                                     # leaves cum[i] = 0
        y = 10.0**(3.0 * lgA[i]) * _gwad_density(10.0**lgA[i], f, model,
                                                 env_params)
        cum[i, 1:] = np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(lnA[i]))
    return lgA, cum


def hc_from_table(lgA, cum, A_max, decades=5, warn=True):
    """
    h_c,conf at each frequency for thresholds A_max, from confusion_cum_table.

    Equivalent to calling confusion_hc(f_i, A_max[i], ...) for every i, to
    within the interpolation error of the cumulative curve.
    """
    A_max = np.asarray(A_max, dtype=float)
    out   = np.zeros(len(A_max))
    clipped = False
    for i in range(len(A_max)):
        if not np.isfinite(A_max[i]) or A_max[i] <= 0.0 or cum[i, -1] <= 0.0:
            continue
        hi = np.log10(A_max[i])
        if hi > lgA[i, -1] + 1e-9:
            clipped = True
        hi = min(max(hi, lgA[i, 0]), lgA[i, -1])
        lo = min(max(hi - decades, lgA[i, 0]), lgA[i, -1])
        c  = np.interp([lo, hi], lgA[i], cum[i])
        out[i] = np.sqrt(_INC_SKY_AVG * max(c[1] - c[0], 0.0))
    if clipped and warn:
        print("  WARNING: confusion table too narrow (A_min rose above the "
              "tabulated range); raise up_decades in confusion_cum_table.")
    return out


def _extract_map(chain_path, burnin_pct=20.0):
    """Load MCMC chain, apply burn-in, return (param_names, MAP_params)."""
    try:
        data  = np.load(chain_path, allow_pickle=True)
        chain = data['chain']
        lp    = data['log_prob']
        names = list(data['param_names'])
    except Exception as e:
        print(f"  Warning: could not read chain '{chain_path}': {e}")
        return None, None
    burnin = int(len(chain) * burnin_pct / 100.0)
    chain  = chain[burnin:]
    lp     = lp[burnin:]
    finite = np.isfinite(lp)
    chain, lp = chain[finite], lp[finite]
    best = chain[np.argmax(lp)]
    print(f"  MAP from '{chain_path}':  ln L = {lp.max():.3f}")
    for n, v in zip(names, best):
        print(f"    {n:12s} = {v:.5g}")
    return names, best


# ── Core computation ──────────────────────────────────────────────────────────

def _R_eff_tau(model, Mc_centers, z_arr, lz_arr, f_grid, env_params,
               R_eff_2d, verbose=False):
    """
    Sum over η of R_eta(Mc,z,η)·τ(f,Mc,z,η)/yr, shape (n_Mc, n_z, n_f).
    """
    t_ref_yr = env_params.get('t_ref_yr', 0.0)
    alpha_e  = env_params.get('alpha',    0.0)
    beta_e   = env_params.get('beta',     0.0)
    gamma_e  = env_params.get('gamma',    0.0)
    p_eta    = gamma_e - 0.6 * beta_e

    Mc_3d = Mc_centers[:, None, None]
    z_3d  = z_arr[None, :, None]
    f_b_3d = f_grid[None, None, :] * (1.0 + z_3d) / 2.0

    if t_ref_yr == 0.0 or abs(p_eta) <= 1e-12 or not hasattr(model, 'R_eta_eval'):
        tau_3d = residence_time(f_b_3d, Mc_3d, z_3d, t_ref_yr=t_ref_yr,
                                alpha=alpha_e, beta=beta_e,
                                gamma=gamma_e) / YEAR_IN_SEC
        return R_eff_2d[:, :, None] * tau_3d

    # R_eta on the SKA z grid.  R_eff_eval interpolates in z the same way; do it
    # in one vectorised gather rather than n_Mc*n_eta np.interp calls.
    n_Mc = len(Mc_centers)
    Mc_2d = np.broadcast_to(Mc_centers[:, None], (n_Mc, len(_Z_GWAD))).copy()
    R_eta = model.R_eta_eval(Mc_2d, _Z_GWAD)          # (n_Mc, n_z_gwad, n_eta)
    fidx  = np.interp(lz_arr, _LOGZ_GWAD, np.arange(len(_LOGZ_GWAD), dtype=float))
    i0    = np.clip(fidx.astype(np.intp), 0, len(_LOGZ_GWAD) - 2)
    w     = (fidx - i0)[None, :, None]
    R_eta = R_eta[:, i0, :] * (1.0 - w) + R_eta[:, i0 + 1, :] * w   # (n_Mc,n_z,n_eta)

    if verbose:
        print(f"    exact eta: p = {p_eta:+.3f}, {len(_ETA_GWAD)} nodes")

    # tau = (2/3) t_GW * eta^p / (t_GW/T0 + eta^p);  T0 is the η-free part of
    # t_env, so the expensive powers are evaluated once per (Mc, z, f).
    ep     = _ETA_GWAD ** p_eta
    Mc_sec = Mc_centers[:, None] * TSun
    z_2d   = z_arr[None, :]
    T0_f0  = (t_ref_yr * YEAR_IN_SEC * (1.0 + z_2d) * (4.0**gamma_e)
              * (Mc_centers[:, None] / 1e9)**beta_e)
    # B is f-independent, so hoist it out of the frequency loop.
    B   = np.ascontiguousarray(np.moveaxis(R_eta, -1, 0) * ep[:, None, None])
    out = np.empty((n_Mc, len(z_arr), len(f_grid)))
    acc = np.empty((n_Mc, len(z_arr)))
    tmp = np.empty_like(acc)
    for l, f in enumerate(f_grid):
        f_b  = f * (1.0 + z_2d) / 2.0
        t_GW = (5.0/64.0) * (1.0 + z_2d) * Mc_sec**(-5.0/3.0) \
               * (2.0*np.pi*f_b)**(-8.0/3.0)
        c    = t_GW / (T0_f0 * (f_b * 1e9)**alpha_e)
        acc[:] = 0.0
        for k in range(len(ep)):
            np.add(c, ep[k], out=tmp)
            np.divide(B[k], tmp, out=tmp)
            acc += tmp
        out[:, :, l] = (2.0/3.0) * t_GW * acc
    return out / YEAR_IN_SEC


def compute_N_map(model, env_params, n_Mc=200, n_f=80, verbose=True,
                  rho_th=3.0, T_scan_yr=_SKA_T_SCAN_YR,
                  f_cut=True, A_min_fn=None):
    """
    Compute expected number of SKA-resolvable sources per (Mc, z) pixel.

    Parameters
    ----------
    model      : ModelI instance (MAP parameters already set)
    env_params : dict with optional 't_ref_yr', 'alpha', 'beta', 'gamma'  (empty = GW only)
    n_Mc       : number of chirp-mass bins
    n_f        : frequency quadrature points

    Returns
    -------
    lMc_edges : (n_Mc+1,) array — log10(Mc/Msun) bin edges
    lz_edges  : (n_z_out+1,) array — log10(z) bin edges
    N_2d      : (n_Mc, n_z) array — expected N per pixel
    """
    # ── Chirp-mass grid ───────────────────────────────────────────────────────
    lMc_min, lMc_max = 5.0, 11.0
    lMc_step    = (lMc_max - lMc_min) / (n_Mc - 1)
    lMc_centers = np.linspace(lMc_min, lMc_max, n_Mc)
    Mc_centers  = 10.0**lMc_centers          # [Msun]
    delta_lnMc  = np.log(10.0) * lMc_step   # pixel width in ln Mc

    # ── Redshift: dense SKA grid ─────────────────────────────────────────────
    z_arr    = _SKA_Z                              # (n_z,)
    lz_arr   = _SKA_LOGZ                           # log10(z)
    n_z      = len(z_arr)
    DL_sec_z = DLz(z_arr) * KPC_TO_SECONDS         # [s]

    # ── R_eff(Mc, z): evaluate on GWAD grid, then interpolate to SKA grid ──
    if verbose:
        print("  Building R_eff table ...")
    n_z_gwad = len(_Z_GWAD)
    Mc_2d_reff = np.broadcast_to(Mc_centers[:, None], (n_Mc, n_z_gwad)).copy()
    R_eff_gwad = model.R_eff_eval(Mc_2d_reff, _Z_GWAD)   # (n_Mc, n_z_gwad)
    # Interpolate each Mc row from GWAD log10(z) to SKA log10(z)
    R_eff_2d = np.empty((n_Mc, n_z))
    for i in range(n_Mc):
        R_eff_2d[i] = np.interp(lz_arr, _LOGZ_GWAD, R_eff_gwad[i])

    # ── Frequency grid: span the CSV data range ───────────────────────────────
    f_grid = _f_grid(n_f, T_scan_yr, f_cut)
    if A_min_fn is not None:
        A_SKA = A_min_fn(f_grid, model, env_params, verbose=verbose)     # (n_f,)
    else:
        A_SKA = ska_threshold_A(f_grid, rho_th, T_scan_yr)

    # ── 3-D arrays: shape (n_Mc, n_z, n_f) ───────────────────────────────────
    Mc_3d  = Mc_centers[:, None, None]
    z_3d   = z_arr[None, :, None]
    f_3d   = f_grid[None, None, :]
    DL_3d  = DL_sec_z[None, :, None]

    Mc_sec_3d = Mc_3d * TSun
    f_b_3d    = f_3d * (1.0 + z_3d) / 2.0   # rest-frame orbital frequency [Hz]

    # GW amplitude at each (Mc, z, f)
    A_3d = (4.0 * (1.0 + z_3d)
            * Mc_sec_3d**(5.0/3.0)
            * (2.0 * np.pi * f_b_3d)**(2.0/3.0)
            / DL_3d)                              # (n_Mc, n_z, n_f)

    with np.errstate(divide='ignore', invalid='ignore'):
        Mc_min = (A_SKA[None, None, :] * DL_3d
                  / (4.0 * (1.0 + z_3d)
                     * (2.0 * np.pi * f_b_3d)**(2.0 / 3.0)))**(3.0 / 5.0) / TSun
        lMc_thr = np.log10(Mc_min)                     # (1, n_z, n_f)
    detectable = np.clip(
        (lMc_centers[:, None, None] + 0.5 * lMc_step - lMc_thr) / lMc_step,
        0.0, 1.0)
    detectable[~np.isfinite(lMc_thr) & np.ones_like(detectable, dtype=bool)] = 0.0

    # Residence time per unit ln f [yr]
    t_ref_yr = env_params.get('t_ref_yr', 0.0)
    alpha_e  = env_params.get('alpha',    0.0)
    beta_e   = env_params.get('beta',     0.0)
    gamma_e  = env_params.get('gamma',    0.0)
    if verbose:
        print("  Computing residence times ...")
    # R_eff * tau, with tau averaged over eta under the rate where that matters.
    Rtau_3d = _R_eff_tau(model, Mc_centers, z_arr, lz_arr, f_grid, env_params,
                         R_eff_2d, verbose=verbose)      # (n_Mc, n_z, n_f)

    # Rtau_det = ∫ detectable(f) * R_eff*tau(f) d(ln f) — over detectable band
    tau_det_2d = np.trapezoid(detectable * Rtau_3d,
                          x=np.log(f_grid), axis=2)   # (n_Mc, n_z)

    # ── N per pixel (no rebinning — use fine z grid directly) ─────────────────
    dlz = np.diff(lz_arr)
    dlz = np.append(dlz, dlz[-1])  # pad last bin to match length
    N_2d = tau_det_2d * _SKA_DV[None, :] * delta_lnMc * dlz[None, :]

    _integ_z = np.trapezoid(tau_det_2d * _SKA_DV[None, :],
                            x=lz_arr, axis=1)                    # (n_Mc,)
    N_tot = float(np.trapezoid(_integ_z, x=np.log(Mc_centers)))

    # ── Build pixel edges from centres ────────────────────────────────────────
    def _centres_to_edges(c):
        dc = np.diff(c)
        edges = np.empty(len(c) + 1)
        edges[1:-1] = c[:-1] + dc / 2.0
        edges[0]    = c[0]  - dc[0]  / 2.0
        edges[-1]   = c[-1] + dc[-1] / 2.0
        return edges

    lMc_edges = _centres_to_edges(lMc_centers)
    lz_edges  = _centres_to_edges(lz_arr)

    return lMc_edges, lz_edges, N_2d, N_tot


def compute_N_map_corner(model, env_params, n_Mc=200, n_f=150, verbose=True,
                         rho_th=3.0, T_scan_yr=_SKA_T_SCAN_YR,
                         f_cut=True, A_min_fn=None):
    """
    Like compute_N_map but returns all three pairwise projections of the 3-D
    (Mc, z, f) distribution for a corner plot.

    Returns
    -------
    dict with keys
        'lMc_edges'  : (n_Mc+1,)  log10(Mc/Msun) pixel edges
        'lz_edges'   : (n_z+1,)   log10(z) pixel edges  (from GWAD grid)
        'lf_edges'   : (n_f+1,)   log10(f/Hz) pixel edges
        'N_Mc_z'     : (n_Mc, n_z)   — integrated over ln f
        'N_Mc_f'     : (n_Mc, n_f)   — integrated over log10 z
        'N_z_f'      : (n_z, n_f)    — integrated over ln Mc
        'N_tot'      : float  — grand total
    """
    # ── Chirp-mass grid ───────────────────────────────────────────────────────
    lMc_min, lMc_max = 5.0, 11.0
    lMc_step    = (lMc_max - lMc_min) / (n_Mc - 1)
    lMc_centers = np.linspace(lMc_min, lMc_max, n_Mc)
    Mc_centers  = 10.0**lMc_centers
    delta_lnMc  = np.log(10.0) * lMc_step

    # ── Redshift: dense SKA grid ─────────────────────────────────────────────
    z_arr    = _SKA_Z
    lz_arr   = _SKA_LOGZ
    n_z      = len(z_arr)
    DL_sec_z = DLz(z_arr) * KPC_TO_SECONDS

    # ── R_eff(Mc, z): evaluate on GWAD grid, then interpolate to SKA grid ──
    if verbose:
        print("  [corner] Building R_eff table ...")
    n_z_gwad = len(_Z_GWAD)
    Mc_2d_reff = np.broadcast_to(Mc_centers[:, None], (n_Mc, n_z_gwad)).copy()
    R_eff_gwad = model.R_eff_eval(Mc_2d_reff, _Z_GWAD)   # (n_Mc, n_z_gwad)
    R_eff_2d = np.empty((n_Mc, n_z))
    for i in range(n_Mc):
        R_eff_2d[i] = np.interp(lz_arr, _LOGZ_GWAD, R_eff_gwad[i])

    # ── Frequency grid ────────────────────────────────────────────────────────
    f_grid = _f_grid(n_f, T_scan_yr, f_cut)
    if A_min_fn is not None:
        A_SKA = A_min_fn(f_grid, model, env_params, verbose=verbose)
    else:
        A_SKA = ska_threshold_A(f_grid, rho_th, T_scan_yr)

    # ── 3-D arrays ────────────────────────────────────────────────────────────
    Mc_3d = Mc_centers[:, None, None]
    z_3d  = z_arr[None, :, None]
    f_3d  = f_grid[None, None, :]
    DL_3d = DL_sec_z[None, :, None]

    Mc_sec_3d = Mc_3d * TSun
    f_b_3d    = f_3d * (1.0 + z_3d) / 2.0

    A_3d = (4.0 * (1.0 + z_3d)
            * Mc_sec_3d**(5.0/3.0)
            * (2.0 * np.pi * f_b_3d)**(2.0/3.0)
            / DL_3d)

    with np.errstate(divide='ignore', invalid='ignore'):
        Mc_min = (A_SKA[None, None, :] * DL_3d
                  / (4.0 * (1.0 + z_3d)
                     * (2.0 * np.pi * f_b_3d)**(2.0 / 3.0)))**(3.0 / 5.0) / TSun
        lMc_thr = np.log10(Mc_min)                     # (1, n_z, n_f)
    detectable = np.clip(
        (lMc_centers[:, None, None] + 0.5 * lMc_step - lMc_thr) / lMc_step,
        0.0, 1.0)
    detectable[~np.isfinite(lMc_thr) & np.ones_like(detectable, dtype=bool)] = 0.0

    if verbose:
        print("  [corner] Computing residence times ...")
    Rtau_3d = _R_eff_tau(model, Mc_centers, z_arr, lz_arr, f_grid, env_params,
                         R_eff_2d, verbose=verbose)

    # 3-D density: dN / d(lnMc) / d(log10 z) / d(ln f)
    # shape (n_Mc, n_z, n_f)
    integrand_3d = Rtau_3d * detectable * _SKA_DV[None, :, None]

    # ── Project onto 2-D planes (N per pixel for pcolormesh) ────────────────
    # Pixel widths on each axis
    dlz  = np.gradient(lz_arr)                        # d(log10 z) per pixel
    dlnf = np.gradient(np.log(f_grid))                # d(ln f) per pixel

    # N(Mc, z): integrate over ln f, then × Δ(lnMc) × Δ(log10 z)
    N_Mc_z = (np.trapezoid(integrand_3d, x=np.log(f_grid), axis=2)
              * delta_lnMc * dlz[None, :])

    # N(Mc, f): integrate over log10 z, then × Δ(lnMc) × Δ(ln f)
    N_Mc_f = (np.trapezoid(integrand_3d, x=lz_arr, axis=1)
              * delta_lnMc * dlnf[None, :])

    # N(z, f): integrate over ln Mc, then × Δ(log10 z) × Δ(ln f)
    N_z_f = (np.trapezoid(integrand_3d, x=np.log(Mc_centers), axis=0)
             * dlz[:, None] * dlnf[None, :])

    # ── N_tot from proper triple integral ────────────────────────────────────
    int_f  = np.trapezoid(integrand_3d, x=np.log(f_grid), axis=2)   # (n_Mc, n_z)
    int_fz = np.trapezoid(int_f, x=lz_arr, axis=1)                  # (n_Mc,)
    N_tot  = float(np.trapezoid(int_fz, x=np.log(Mc_centers)))

    # ── Build pixel edges from cell centres ──────────────────────────────────
    def _centres_to_edges(c):
        dc = np.diff(c)
        edges = np.empty(len(c) + 1)
        edges[1:-1] = c[:-1] + dc / 2.0
        edges[0]    = c[0]  - dc[0]  / 2.0
        edges[-1]   = c[-1] + dc[-1] / 2.0
        return edges

    lMc_edges = _centres_to_edges(lMc_centers)
    lz_edges  = _centres_to_edges(lz_arr)
    lf_edges  = _centres_to_edges(np.log10(f_grid))

    return dict(
        lMc_edges  = lMc_edges,
        lz_edges   = lz_edges,
        lf_edges   = lf_edges,
        N_Mc_z     = N_Mc_z,
        N_Mc_f     = N_Mc_f,
        N_z_f      = N_z_f,
        N_tot      = N_tot,
    )


# ── Plotting ──────────────────────────────────────────────────────────────────

def plot_N_maps(maps, out_path, show_N1=False, N_outside=1.0,
                candidates=True):
    """
    Parameters
    ----------
    maps      : list of dicts with keys 'N_2d', 'lMc_edges', 'lz_edges',
                'label', 'N_tot'
    show_N1   : if True, overlay a contour enclosing all but `N_outside` sources.
    N_outside : expected number of sources left outside the contour.
    """
    n_panels = len(maps)

    fig, axes = plt.subplots(1, n_panels,
                             figsize=(4.5 * n_panels + 1.0, 4.0),
                             sharey=True)
    if n_panels == 1:
        axes = [axes]
    plt.subplots_adjust(left=0.10, right=0.87, wspace=0.22)

    vmax = _nice_ceil(max(m['N_2d'].max() for m in maps))
    norm = mcolors.LogNorm(vmin=1e-3, vmax=vmax)
    cmap = 'Blues'

    for ax, m in zip(axes, maps):
        N     = np.where(m['N_2d'] >= 1e-3, m['N_2d'], np.nan)
        lMc_e = m['lMc_edges']
        lz_e  = m['lz_edges']
        N_tot = m['N_tot']

        ax.pcolormesh(lMc_e, lz_e, N.T, norm=norm, cmap=cmap,
                      shading='flat', rasterized=True)
        if candidates:
            _mark_candidates(ax, 'Mc', 'z', _candidate_points())
        if show_N1:
            _draw_N1(ax, lMc_e, lz_e, m['N_2d'], N_outside)
        ax.set_xlabel(r'$\log_{10}(\mathcal{M}\,/\,M_\odot)$')
        ax.set_title(
            fr'\textbf{{{m["label"]}}}\ \ $N_{{\rm res}} = {N_tot:.0f}$',
            fontsize=12, pad=6)
        ax.set_aspect('equal')

    axes[0].set_ylabel(r'$\log_{10} z$')

    if candidates:
        axes[0].legend(handles=_candidate_handles(_candidate_points()),
                       loc='upper left', fontsize=9, frameon=True,
                       framealpha=0.85, handlelength=1.2)

    cax = fig.add_axes([0.89, 0.15, 0.02, 0.70])
    cb  = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax)
    cb.set_label(r'$N_{\rm res}$ per pixel')
    _decimal_cbar(cb, vmin=norm.vmin, vmax=norm.vmax)

    plt.savefig(out_path, dpi=300, bbox_inches='tight', pad_inches=0.05)
    plt.close()
    print(f"Saved -> {out_path}")


_Q_MIN = 0.01

# label, z, f_GW [Hz], (Mc_lo, Mc_mid, Mc_hi) [Msun], marker, colour
_CANDIDATES = [
    (r'3C\,66B',  0.021,  60.4e-9,  None, '*', '#ffd24d'),
    (r'Mrk\,501', 0.0336, 192.0e-9, None, 'D', '#8e24aa'),
]

_CAND_MASSES = {
    r'3C\,66B':  ('measured', 1.2e9 - 0.7e9, max(7.0e8 - 6.4e8, 1e6),
                              1.2e9,          7.0e8,
                              1.9e9 + 0.7e9 - (7.0e8 + 4.7e8), 7.0e8 + 4.7e8),
    r'Mrk\,501': ('mtot', 1.0e8, 1.0e9),
}


def _chirp(m1, m2):
    return (m1 * m2)**0.6 / (m1 + m2)**0.2


def _mc_range(label):
    """(Mc_lo, Mc_mid, Mc_hi) for a candidate, in Msun."""
    spec = _CAND_MASSES[label]
    if spec[0] == 'measured':
        _, m1l, m2l, m1m, m2m, m1h, m2h = spec
        return _chirp(m1l, m2l), _chirp(m1m, m2m), _chirp(m1h, m2h)
    _, M_lo, M_hi = spec
    # lowest Mc: lightest total mass at the most extreme mass ratio
    m1 = M_lo / (1.0 + _Q_MIN)
    lo = _chirp(m1, M_lo - m1)
    hi = _chirp(M_hi / 2.0, M_hi / 2.0)          # heaviest total mass, q = 1
    mid = _chirp(np.sqrt(M_lo * M_hi) / 2.0, np.sqrt(M_lo * M_hi) / 2.0)
    return lo, mid, hi


def _candidate_points():
    """(label, log10 Mc lo/mid/hi, log10 z, log10 f, marker, colour)."""
    out = []
    for lab, z, f, _, mk, col in _CANDIDATES:
        lo, mid, hi = _mc_range(lab)
        out.append((lab, np.log10(lo), np.log10(mid), np.log10(hi),
                    np.log10(z), np.log10(f), mk, col))
    return out


def _candidate_handles(pts):
    """Legend handles matching the markers drawn by _mark_candidates."""
    return [Line2D([], [], ls='none', marker=mk,
                   ms=12 if mk == '*' else 7,
                   mfc=col, mec='k', mew=0.8, label=lab)
            for lab, _, _, _, _, _, mk, col in pts]


def _mark_candidates(ax, xkey, ykey, pts):
    """
    Overlay candidates on one panel.  xkey/ykey in {'Mc','z','f'}.

    The chirp-mass uncertainty is drawn as a bar along whichever axis carries
    Mc; z and f are well determined so no bar is drawn for them.
    """
    for lab, lMc_lo, lMc, lMc_hi, lz, lf, mk, col in pts:
        v  = {'Mc': lMc, 'z': lz, 'f': lf}
        ms = 13 if mk == '*' else 8
        if xkey == 'Mc':
            ax.plot([lMc_lo, lMc_hi], [v[ykey]] * 2, color=col, lw=2.2,
                    solid_capstyle='butt', zorder=7, alpha=0.9, clip_on=False)
        elif ykey == 'Mc':
            ax.plot([v[xkey]] * 2, [lMc_lo, lMc_hi], color=col, lw=2.2,
                    solid_capstyle='butt', zorder=7, alpha=0.9, clip_on=False)
        ax.plot(v[xkey], v[ykey], marker=mk, ms=ms, mfc=col, mec='k',
                mew=0.9, ls='none', zorder=8, clip_on=False)


def _nice_ceil(x):
    """Round x up to the next 1, 2 or 5 times a power of ten."""
    if not np.isfinite(x) or x <= 0:
        return 1.0
    e = np.floor(np.log10(x))
    m = x / 10.0**e
    for c in (1.0, 2.0, 5.0):
        if m <= c * (1.0 + 1e-9):
            return c * 10.0**e
    return 10.0**(e + 1)


def _decimal_cbar(cb, vmin=None, vmax=None, lo=1e-5, hi=1e5):
    """
    Label a log colorbar with decimals (0.001, 0.01, 0.1, 1, 10) rather than
    powers of ten.  Values outside [lo, hi] keep scientific notation, where a
    decimal string would be unreadably long.
    """
    def _fmt(x, pos=None):
        if x <= 0:
            return ''
        if x < lo or x > hi:
            return f'$10^{{{int(round(np.log10(x)))}}}$'
        if x >= 1:
            return f'{x:g}'
        n = int(np.ceil(-np.log10(x) - 1e-9))
        return f'{x:.{n}f}'

    if vmin is not None and vmax is not None and vmax > vmin > 0:
        k0 = int(np.ceil(np.log10(vmin) - 1e-9))
        k1 = int(np.floor(np.log10(vmax) + 1e-9))
        ticks = [10.0**k for k in range(k0, k1 + 1)]
        # Label the top of the bar unless a decade already sits there
        if not ticks or vmax / ticks[-1] > 1.05:
            ticks.append(vmax)
        cb.set_ticks(ticks)

    cb.ax.yaxis.set_major_formatter(mticker.FuncFormatter(_fmt))
    cb.ax.yaxis.set_minor_formatter(mticker.NullFormatter())
    return cb


def _level_N_outside(N_2d, N_outside=1.0):
    """
    Find the pixel-value threshold L such that the pixels *below* L contain a
    total of `N_outside` expected sources.
    """
    v = np.asarray(N_2d, dtype=float).ravel()
    v = v[np.isfinite(v) & (v > 0)]
    if v.size == 0:
        return None
    v_sorted = np.sort(v)                 # ascending
    cum      = np.cumsum(v_sorted)        # N held in all pixels up to this value
    if cum[-1] <= N_outside:
        return None
    idx = int(np.searchsorted(cum, N_outside))
    return float(v_sorted[min(idx, v_sorted.size - 1)])


# Enclosed fractions for the "1, 2, 3 sigma" credible regions.
_SIGMA_FRACS = (0.6827, 0.9545, 0.9973)


def _sigma_levels(N_2d, fracs=_SIGMA_FRACS):
    """
    Pixel values enclosing the given fractions of the map's total N_res.
    """
    v = np.asarray(N_2d, dtype=float).ravel()
    v = v[np.isfinite(v) & (v > 0)]
    if v.size == 0:
        return []
    s   = np.sort(v)[::-1]                 # descending
    cum = np.cumsum(s) / s.sum()
    out = []
    for fr in fracs:
        i = int(np.searchsorted(cum, fr))
        if i < s.size:
            out.append(float(s[i]))
    # contour() needs strictly increasing levels; coarse maps can tie.
    return sorted({round(x, 30) for x in out if x > 0})


def _draw_sigma(ax, xe, ye, Z, color='C0', fracs=_SIGMA_FRACS, smooth=1.2,
                alpha=0.20, lw=0.7):
    """
    Nested filled 1/2/3 sigma regions for one projection.
    """
    lv = _sigma_levels(Z, fracs)
    if not lv:
        return []
    xc = 0.5 * (xe[:-1] + xe[1:])
    yc = 0.5 * (ye[:-1] + ye[1:])
    Zs = np.asarray(Z, dtype=float).T
    if smooth:
        try:                               # cosmetic only; contours are noisy
            from scipy.ndimage import gaussian_filter
            Zs = gaussian_filter(Zs, smooth)
        except Exception:
            pass
    top = float(np.nanmax(Zs)) * 10.0 + 1.0
    for L in lv:
        ax.contourf(xc, yc, Zs, levels=[L, top], colors=[color],
                    alpha=alpha, zorder=2)
    ax.contour(xc, yc, Zs, levels=lv, colors=[color], linewidths=lw,
               alpha=0.85, zorder=3)
    return lv


def _draw_N1(ax, xe, ye, Z, N_outside=1.0, color='C3', lw=1.4):
    """Overlay the 'N_outside expected sources outside' contour on one panel."""
    L = _level_N_outside(Z, N_outside)
    if L is None:
        return None
    xc = 0.5 * (xe[:-1] + xe[1:])
    yc = 0.5 * (ye[:-1] + ye[1:])
    ax.contour(xc, yc, Z.T, levels=[L], colors=[color],
               linewidths=lw, linestyles='--', zorder=6)
    return L


def plot_corner(corners, out_path, show_N1=False, N_outside=1.0,
                candidates=True, sigma_contours=False,
                sigma_colors=('C0', 'C3')):
    """
    Corner plot: 3 pairwise projections per model in a triangular layout.

    Parameters
    ----------
    corners   : list of dicts from compute_N_map_corner, each with key 'label'.
    out_path  : str
    show_N1   : if True, overlay a contour enclosing all but `N_outside` sources.
    N_outside : expected number of sources left outside the contour.
    candidates: mark the EM-identified SMBHB candidates of _CANDIDATES.
    sigma_contours : draw nested 1/2/3 sigma credible regions of the N_res
        distribution instead of the log colour scale.  Each model is normalised
        to its own total, so the panels compare the *shape* of the resolvable
        population directly; N_res itself stays in the titles.  A log colour
        scale spanning five decades makes it hard to see where the sources
        actually are, which is what this mode is for.
    sigma_colors : one colour per model, used only in sigma_contours mode.
    """
    pts = _candidate_points() if candidates else []
    n_models = len(corners)
    cmap = 'Blues'
    _thresh = 1e-3

    # Global norm across all models and projections
    vmax = max(max(c['N_Mc_z'].max(), c['N_Mc_f'].max(), c['N_z_f'].max())
               for c in corners)
    vmax = _nice_ceil(vmax)
    norm = mcolors.LogNorm(vmin=_thresh, vmax=vmax)

    # ── Tight axis limits ─────────────────────────────────────────────────────
    def _active_range(arr, edges, margin=0.25):
        centers = 0.5 * (edges[:-1] + edges[1:])
        active  = centers[arr > _thresh]
        if len(active) == 0:
            return edges[0], edges[-1]
        return active.min() - margin, active.max() + margin

    lMc_lo = min(_active_range(c['N_Mc_z'].sum(axis=1), c['lMc_edges'], 0.25)[0]
                 for c in corners)
    lMc_hi = max(_active_range(c['N_Mc_z'].sum(axis=1), c['lMc_edges'], 0.25)[1]
                 for c in corners)
    lz_lo  = min(_active_range(c['N_Mc_z'].sum(axis=0), c['lz_edges'],  0.15)[0]
                 for c in corners)
    lz_hi  = max(_active_range(c['N_Mc_z'].sum(axis=0), c['lz_edges'],  0.15)[1]
                 for c in corners)
    lf_lo  = min(_active_range(c['N_Mc_f'].sum(axis=0), c['lf_edges'],  0.15)[0]
                 for c in corners)
    lf_hi  = max(_active_range(c['N_Mc_f'].sum(axis=0), c['lf_edges'],  0.15)[1]
                 for c in corners)

    if pts:
        m = 0.12
        lMc_lo = min(lMc_lo, min(p[1] for p in pts) - m)
        lMc_hi = max(lMc_hi, max(p[3] for p in pts) + m)
        lz_lo  = min(lz_lo,  min(p[4] for p in pts) - m)
        lz_hi  = max(lz_hi,  max(p[4] for p in pts) + m)
        lf_lo  = min(lf_lo,  min(p[5] for p in pts) - m)
        lf_hi  = max(lf_hi,  max(p[5] for p in pts) + m)

    # ── Figure layout: gridspec with square panels ─────────────────────────────
    total_cols = 2 * n_models + (n_models - 1) + 1  # panels + spacers + cbar
    width_ratios = []
    for mi in range(n_models):
        width_ratios += [1, 1]   # two panels per model
        if mi < n_models - 1:
            width_ratios.append(0.3)  # spacer between models
    width_ratios.append(0.06)  # colorbar

    fig = plt.figure(figsize=(5.5 * n_models + 0.8, 5.5))
    gs = fig.add_gridspec(2, total_cols,
                          width_ratios=width_ratios,
                          height_ratios=[1, 1],
                          left=0.08, right=0.95, bottom=0.10, top=0.93,
                          hspace=0.05, wspace=0.05)

    mappable = plt.cm.ScalarMappable(norm=norm, cmap=cmap)

    for mi, c in enumerate(corners):
        lMc_e = c['lMc_edges']
        lz_e  = c['lz_edges']
        lf_e  = c['lf_edges']
        N_Mz  = c['N_Mc_z']
        N_Mf  = c['N_Mc_f']
        N_zf  = c['N_z_f']
        label = c['label']
        N_tot = c['N_tot']

        # Column offset: 2 panels + 1 spacer per previous model
        col0 = mi * 3 if mi > 0 else 0

        ax_Mz = fig.add_subplot(gs[0, col0])
        ax_Mf = fig.add_subplot(gs[1, col0], sharex=ax_Mz)
        ax_zf = fig.add_subplot(gs[1, col0 + 1], sharey=ax_Mf)

        def _pc(ax, xe, ye, Z):
            Zp = np.where(Z >= _thresh, Z, np.nan)
            return ax.pcolormesh(xe, ye, Zp.T, norm=norm, cmap=cmap,
                                 shading='flat', rasterized=True)

        if sigma_contours:
            col = sigma_colors[mi % len(sigma_colors)]
            _draw_sigma(ax_Mz, lMc_e, lz_e, N_Mz, col)
            _draw_sigma(ax_Mf, lMc_e, lf_e, N_Mf, col)
            _draw_sigma(ax_zf, lz_e,  lf_e, N_zf, col)
        else:
            _pc(ax_Mz, lMc_e, lz_e, N_Mz)
            _pc(ax_Mf, lMc_e, lf_e, N_Mf)
            _pc(ax_zf, lz_e,  lf_e, N_zf)

        if pts:
            _mark_candidates(ax_Mz, 'Mc', 'z', pts)
            _mark_candidates(ax_Mf, 'Mc', 'f', pts)
            _mark_candidates(ax_zf, 'z',  'f', pts)

        if show_N1:
            _draw_N1(ax_Mz, lMc_e, lz_e, N_Mz, N_outside)
            _draw_N1(ax_Mf, lMc_e, lf_e, N_Mf, N_outside)
            _draw_N1(ax_zf, lz_e,  lf_e, N_zf, N_outside)

        # Limits
        ax_Mz.set_xlim(lMc_lo, lMc_hi)
        ax_Mz.set_ylim(lz_lo,  lz_hi)
        ax_Mf.set_ylim(lf_lo,  lf_hi)
        ax_zf.set_xlim(lz_lo,  lz_hi)

        # Hide shared tick labels
        plt.setp(ax_Mz.get_xticklabels(), visible=False)
        plt.setp(ax_zf.get_yticklabels(), visible=False)

        # Labels — only on outer edges
        ax_Mz.set_ylabel(r'$\log_{10} z$')
        ax_Mf.set_xlabel(r'$\log_{10}(\mathcal{M}\,/\,M_\odot)$')
        ax_Mf.set_ylabel(r'$\log_{10}(f\,/\,\mathrm{Hz})$')
        ax_zf.set_xlabel(r'$\log_{10} z$')

        # Title
        ax_Mz.set_title(
            fr'\textbf{{{label}}}\ \ $N_{{\rm res}} = {N_tot:.0f}$',
            fontsize=12, pad=6)

    # ── Shared colorbar in last column ───────────────────────────────────────
    cax = fig.add_subplot(gs[:, -1])
    if sigma_contours:
        cax.axis('off')          # nothing to scale: contours carry fractions
    else:
        cb = fig.colorbar(mappable, cax=cax)
        cb.set_label(r'$N_{\rm res}$ per pixel')
        _decimal_cbar(cb, vmin=norm.vmin, vmax=norm.vmax)

    handles = []
    if sigma_contours:
        # Model identification only.  The nesting reads as 1/2/3 sigma without
        # being spelled out, and three extra grey swatches crowded the panel.
        from matplotlib.patches import Patch
        for mi, c in enumerate(corners):
            col = sigma_colors[mi % len(sigma_colors)]
            handles.append(Patch(facecolor=col, alpha=0.55, edgecolor=col,
                                 label=c['label']))
    if show_N1:
        handles.append(Line2D(
            [], [], color='C3', ls='--', lw=1.4,
            label=(r'$1$ expected source outside' if N_outside == 1 else
                   fr'${N_outside:g}$ expected sources outside')))
    handles += _candidate_handles(pts)
    if handles:
        # Park it in the empty upper-right cell of the last model's triangle
        ax_leg = fig.add_subplot(gs[0, (n_models - 1) * 3 + 1])
        ax_leg.axis('off')
        ax_leg.legend(handles=handles, loc='center', frameon=False,
                      fontsize=11, handlelength=2.4)

    plt.savefig(out_path, dpi=300, bbox_inches='tight', pad_inches=0.05)
    plt.close()
    print(f"Saved -> {out_path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description='Expected SKA-resolvable SMBHB sources in the Mc-z plane.')
    p.add_argument('--env-chain',  default='env_exact.npz',
                   help='MCMC chain for GW+env model')
    p.add_argument('--gw-chain',   default='gw_exact.npz',
                   help='MCMC chain for GW-only model')
    p.add_argument('--burnin-pct', type=float, default=20.0)
    p.add_argument('--output',     default='ska_event_map.pdf')
    p.add_argument('--corner',     default='ska_corner_plot.pdf',
                   help='Output path for the 3-panel corner plot')
    p.add_argument('--n-Mc',       type=int,   default=200,
                   help='Chirp-mass grid points')
    p.add_argument('--n-f',        type=int,   default=150,
                   help='Frequency quadrature points')
    p.add_argument('--N1',         action='store_true',
                   help='Overlay a contour with one expected source outside it')
    p.add_argument('--rho-th',     type=float, default=_RHO_RESOLVE,
                   help='S/N required to resolve a source')
    p.add_argument('--T-obs',      type=float, default=_SKA_T_SCAN_YR,
                   help='Observation time [yr]')
    p.add_argument('--no-f-cut',   action='store_true',
                   help='Disable the f > 1/T_obs cut (counts unresolvable '
                        'sub-baseline sources; for comparison only)')
    p.add_argument('--no-candidates', action='store_true',
                   help='Do not mark the EM-identified SMBHB candidates')
    p.add_argument('--N-outside',  type=float, default=1.0,
                   help='Expected sources left outside the --N1 contour')
    args = p.parse_args()

    # ── GW-only MAP ───────────────────────────────────────────────────────────
    print("\n── GW-only chain ─────────────────────────────────────────────────")
    _, gw_map = _extract_map(args.gw_chain, args.burnin_pct)
    pbh_gw    = float(gw_map[0]) if gw_map is not None else 0.06
    model_gw  = ModelI(a=_A_FIXED, b=_B_FIXED, sigma=_SIGMA_FIXED, pbh=pbh_gw)
    print(f"  pbh = {pbh_gw:.5g}")

    # ── GW+env MAP ────────────────────────────────────────────────────────────
    print("\n── GW+env chain ──────────────────────────────────────────────────")
    _, env_map     = _extract_map(args.env_chain, args.burnin_pct)
    if env_map is not None:
        pbh_env        = float(env_map[0])
        log10_tref_yr  = float(env_map[1])
        alpha_env      = float(env_map[2])
        beta_env       = float(env_map[3]) if len(env_map) > 3 else 5.0/8.0
        gamma_env      = float(env_map[4]) if len(env_map) > 4 else 0.0
        env_params     = {'t_ref_yr': 10**log10_tref_yr, 'alpha': alpha_env,
                          'beta': beta_env, 'gamma': gamma_env}
        print(f"  pbh={pbh_env:.5g}, log10(t_ref_yr)={log10_tref_yr:.3g}, "
              f"alpha={alpha_env:.4g}, beta={beta_env:.4g}, gamma={gamma_env:.4g}")
    else:
        pbh_env    = 0.06
        env_params = {'t_ref_yr': 1e6, 'alpha': 0.0, 'beta': 0.0, 'gamma': 0.0}
    model_env = ModelI(a=_A_FIXED, b=_B_FIXED, sigma=_SIGMA_FIXED, pbh=pbh_env)

    # ── Compute maps ──────────────────────────────────────────────────────────
    print("\n── Computing GW-only N map ───────────────────────────────────────")
    kw = dict(n_Mc=args.n_Mc, n_f=args.n_f,
              rho_th=args.rho_th, T_scan_yr=args.T_obs,
              f_cut=not args.no_f_cut)
    lMc_e, lz_e, N_gw, N_gw_tot = compute_N_map(model_gw, {}, **kw)
    print(f"  Total N_res (GW only)  = {N_gw_tot:.3f}")

    print("\n── Computing GW+env N map ────────────────────────────────────────")
    _, _, N_env, N_env_tot = compute_N_map(model_env, env_params, **kw)
    print(f"  Total N_res (GW + env) = {N_env_tot:.3f}")

    # ── Plot Mc–z maps ────────────────────────────────────────────────────────
    maps = [
        dict(N_2d=N_gw,  lMc_edges=lMc_e, lz_edges=lz_e,
             label='GW only',  N_tot=N_gw_tot),
        dict(N_2d=N_env, lMc_edges=lMc_e, lz_edges=lz_e,
             label='GW + env', N_tot=N_env_tot),
    ]
    plot_N_maps(maps, args.output, show_N1=args.N1,
                N_outside=args.N_outside,
                candidates=not args.no_candidates)

    # ── Corner plots ─────────────────────────────────────────────────────────
    print("\n── Computing corner distributions ────────────────────────────────")
    ckw = dict(n_Mc=args.n_Mc, n_f=args.n_f,
               rho_th=args.rho_th, T_scan_yr=args.T_obs,
               f_cut=not args.no_f_cut)
    c_gw  = compute_N_map_corner(model_gw,  {},         **ckw)
    c_env = compute_N_map_corner(model_env, env_params, **ckw)
    c_gw['label']  = 'GW only'
    c_env['label'] = 'GW + env'
    plot_corner([c_gw, c_env], args.corner, show_N1=args.N1,
                N_outside=args.N_outside,
                candidates=not args.no_candidates)


if __name__ == '__main__':
    main()
