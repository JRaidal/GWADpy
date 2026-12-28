"""
ska_event_map_PSD.py — SKA resolvable-source map with PSD-based confusion noise.

Usage
-----
    python ska_event_map_PSD.py \\
        --env-chain env_exact.npz --gw-chain gw_exact.npz \\
        --output ska_event_map_psd.pdf --corner ska_corner_psd.pdf --N1

    python ska_event_map_PSD.py --no-confusion      # baseline, for comparison
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from gwadpy.constants import YEAR_IN_SEC
from gwadpy.merger_rates import ModelI
from gwadpy.windows import R_MEAN_SQ

import ska_event_map as SEM
from ska_event_map import (_A_FIXED, _B_FIXED, _SIGMA_FIXED, _SKA_T_SCAN_YR,
                           _f_grid, confusion_hc, confusion_cum_table, hc_from_table, ska_sensitivity_A_csv,
                           compute_N_map, compute_N_map_corner,
                           plot_N_maps, plot_corner, _extract_map)


# ── SKAO PTA array parameters (Shannon et al. 2025, Sec. 6) ──────────────────
_N_PULSARS   = SEM._N_PULSARS   # canonical in ska_event_map
_CADENCE_D   = 14.0       # "an observing cadence of two weeks"
_RHO_TH      = 3.0        # "considered resolved if its S/N exceeds 3" (Sec 6.2)
_RHO_RESOLVE = SEM._RHO_RESOLVE

# Array gain coefficient and correlation enhancement; canonical in
# ska_event_map, see A_min_psd for use.
_ARRAY_GAIN = SEM._ARRAY_GAIN
_KAPPA      = SEM._KAPPA


def matched_filter_gain(f, n_pulsars=_N_PULSARS, cadence_days=_CADENCE_D,
                        T_obs_yr=_SKA_T_SCAN_YR, rho_th=_RHO_TH):
    """
    Coefficient K(f) in   A_min(f) = K(f) * sigma_eff(f).
    """
    N_toa = (T_obs_yr * YEAR_IN_SEC) / (cadence_days * 86400.0)
    gain  = np.sqrt(R_MEAN_SQ) * np.sqrt(n_pulsars * N_toa / 2.0)
    return rho_th * 4.0 * np.pi * np.asarray(f, dtype=float) / gain


def sigma_eff_from_curve(f, **kw):
    """
    Effective per-TOA timing rms [s] implied by the digitised SKA curve at f.
    """
    T = kw.pop('T_obs_yr', _SKA_T_SCAN_YR)
    kw.pop('rho_th', None)
    return (np.asarray(SEM.ska_amplitude_A(f, T_obs_yr=T), dtype=float)
            / matched_filter_gain(f, T_obs_yr=T, rho_th=1.0, **kw))


def S_eff_from_curve(f, cadence_days=_CADENCE_D, **kw):
    """Effective residual PSD [s^3] implied by the curve:  S = 2 dt_cad sigma^2."""
    sigma = sigma_eff_from_curve(f, cadence_days=cadence_days, **kw)
    return 2.0 * cadence_days * 86400.0 * sigma**2


def S_gw_from_hc(f, h_c):
    """Residual PSD [s^3] of a background of characteristic strain h_c."""
    f = np.asarray(f, dtype=float)
    return np.asarray(h_c, dtype=float)**2 / (12.0 * np.pi**2 * f**3)


def A_min_psd(f_grid, model, env_params, n_pulsars=_N_PULSARS,
              cadence_days=_CADENCE_D, T_obs_yr=_SKA_T_SCAN_YR,
              rho_th=_RHO_TH, n_iter=25, tol=1e-3, verbose=True,
              rate_scale=1.0, fast=True):
    """
    Self-consistent single-source threshold including GWB confusion.
    """
    f_grid = np.asarray(f_grid, dtype=float)
    # Two different rho's that must not be conflated: the curve is drawn at
    # rho = 1 (Hazboun Eq. 76), while resolvability requires rho_th = 3.
    A0   = np.asarray(SEM.ska_threshold_A(f_grid, rho_th, T_obs_yr), dtype=float)
    hc1  = np.asarray(SEM.ska_sensitivity_A_csv(f_grid), dtype=float)
    coef = _KAPPA * _ARRAY_GAIN / float(n_pulsars)

    if fast:
        lgA_tab, cum_tab = confusion_cum_table(f_grid, A0, model, env_params)

    A_min = A0.copy()
    rel   = np.inf
    for it in range(1, n_iter + 1):
        h_c = (hc_from_table(lgA_tab, cum_tab, A_min) if fast else
               np.array([confusion_hc(f, a, model, env_params)
                         for f, a in zip(f_grid, A_min)]))
        # h_c^2 is linear in the rate, so rate_scale multiplies the ratio.
        with np.errstate(invalid='ignore', divide='ignore'):
            A_new = A0 * np.sqrt(1.0 + coef * rate_scale * (h_c / hc1)**2)
        good  = np.isfinite(A_min) & (A_min > 0)
        rel   = (np.max(np.abs(A_new[good] - A_min[good]) / A_min[good])
                 if good.any() else 0.0)
        A_min = A_new
        if rel < tol:
            break

    if verbose:
        with np.errstate(invalid='ignore', divide='ignore'):
            boost = np.where(np.isfinite(A0) & (A0 > 0), A_min / A0, np.nan)
        print(f"  PSD confusion: {it} iters (rel={rel:.2e}); "
              f"A_min inflated {np.nanmin(boost):.2f}-{np.nanmax(boost):.2f}x")
    return A_min


def print_noise_diagnostic(n_f=9, T_obs_yr=_SKA_T_SCAN_YR, f_cut=True, **kw):
    """
    Print sigma_eff(f) recovered from the curve.
    """
    f = np.clip(_f_grid(n_f, T_obs_yr, f_cut),
                SEM._CSV_FMIN * 1.001, SEM._CSV_FMAX * 0.999)
    sig = sigma_eff_from_curve(f, T_obs_yr=T_obs_yr, **kw)
    print("\n  Implied array noise (normalisation check)")
    print(f"    {'f [nHz]':>9}  {'sigma_eff':>10}")
    for fi, si in zip(f, sig):
        print(f"    {fi*1e9:9.2f}  {si*1e9:8.0f} ns")
    print(f"    white-noise floor ~ {np.min(sig)*1e9:.0f} ns "
          f"(SKAO paper: 'tens of ns' for bright pulsars)")


def main():
    p = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description='SKA resolvable-source map with PSD-based confusion noise.')
    p.add_argument('--env-chain', default='env_exact.npz')
    p.add_argument('--gw-chain',  default='gw_exact.npz')
    p.add_argument('--burnin-pct', type=float, default=20.0)
    p.add_argument('--output',    default='ska_event_map_psd.pdf')
    p.add_argument('--corner',    default='ska_corner_psd.pdf')
    p.add_argument('--n-Mc',      type=int, default=60)
    p.add_argument('--n-f',       type=int, default=150)
    p.add_argument('--N1',        action='store_true',
                   help='Overlay a contour with one expected source outside it')
    p.add_argument('--N-outside', type=float, default=1.0)
    p.add_argument('--sigma-contours', action='store_true',
                   help='Corner plot as nested 1/2/3 sigma credible regions of '
                        'the N_res distribution instead of the log colour '
                        'scale.  Each model is normalised to its own total, so '
                        'the panels compare where the resolvable sources are; '
                        'N_res stays in the titles.')
    p.add_argument('--no-candidates', action='store_true',
                   help='Do not mark the EM-identified SMBHB candidates')
    p.add_argument('--no-f-cut',  action='store_true',
                   help='Disable the f > 1/T_obs cut (comparison only)')
    p.add_argument('--no-confusion', action='store_true',
                   help='Skip confusion noise entirely (baseline for comparison)')
    p.add_argument('--n-pulsars', type=int,   default=_N_PULSARS)
    p.add_argument('--cadence-days', type=float, default=_CADENCE_D)
    p.add_argument('--T-obs',     type=float, default=_SKA_T_SCAN_YR,
                   help='Baseline [yr] of the digitised curve; also sets the '
                        'f > 1/T cut')
    p.add_argument('--rho-th',    type=float, default=_RHO_TH)
    args = p.parse_args()

    nkw = dict(n_pulsars=args.n_pulsars, cadence_days=args.cadence_days,
               T_obs_yr=args.T_obs, rho_th=args.rho_th)

    if not args.no_confusion:
        print_noise_diagnostic(f_cut=not args.no_f_cut, **nkw)
        A_min_fn = lambda f, m, e, verbose=True: A_min_psd(
            f, m, e, verbose=verbose, **nkw)
    else:
        A_min_fn = None

    # ── Models from the two chains ───────────────────────────────────────────
    print("\n── GW-only chain ─────────────────────────────────────────────────")
    _, gw_map = _extract_map(args.gw_chain, args.burnin_pct)
    pbh_gw    = float(gw_map[0]) if gw_map is not None else 0.06
    model_gw  = ModelI(a=_A_FIXED, b=_B_FIXED, sigma=_SIGMA_FIXED, pbh=pbh_gw)

    print("\n── GW+env chain ──────────────────────────────────────────────────")
    _, env_map = _extract_map(args.env_chain, args.burnin_pct)
    if env_map is not None:
        pbh_env    = float(env_map[0])
        env_params = {'t_ref_yr': 10**float(env_map[1]),
                      'alpha': float(env_map[2]),
                      'beta':  float(env_map[3]) if len(env_map) > 3 else 5.0/8.0,
                      'gamma': float(env_map[4]) if len(env_map) > 4 else 0.0}
    else:
        pbh_env, env_params = 0.06, {'t_ref_yr': 1e6, 'alpha': 0.0,
                                     'beta': 0.0, 'gamma': 0.0}
    model_env = ModelI(a=_A_FIXED, b=_B_FIXED, sigma=_SIGMA_FIXED, pbh=pbh_env)

    kw = dict(n_Mc=args.n_Mc, n_f=args.n_f, T_scan_yr=args.T_obs,
              f_cut=not args.no_f_cut, A_min_fn=A_min_fn)

    # ── Maps ─────────────────────────────────────────────────────────────────
    print("\n── Computing GW-only N map ───────────────────────────────────────")
    lMc_e, lz_e, N_gw, N_gw_tot = compute_N_map(model_gw, {}, **kw)
    print(f"  Total N_res (GW only)  = {N_gw_tot:.3f}")

    print("\n── Computing GW+env N map ────────────────────────────────────────")
    _, _, N_env, N_env_tot = compute_N_map(model_env, env_params, **kw)
    print(f"  Total N_res (GW + env) = {N_env_tot:.3f}")

    maps = [dict(N_2d=N_gw,  lMc_edges=lMc_e, lz_edges=lz_e,
                 label='GW only', N_tot=N_gw_tot),
            dict(N_2d=N_env, lMc_edges=lMc_e, lz_edges=lz_e,
                 label='GW + env', N_tot=N_env_tot)]
    plot_N_maps(maps, args.output, show_N1=args.N1,
                N_outside=args.N_outside,
                candidates=not args.no_candidates)

    # ── Corner ───────────────────────────────────────────────────────────────
    print("\n── Computing corner distributions ────────────────────────────────")
    c_gw  = compute_N_map_corner(model_gw,  {},         **kw)
    c_env = compute_N_map_corner(model_env, env_params, **kw)
    c_gw['label'], c_env['label'] = 'GW only', 'GW + env'
    plot_corner([c_gw, c_env], args.corner,
                show_N1=args.N1, N_outside=args.N_outside,
                candidates=not args.no_candidates,
                sigma_contours=args.sigma_contours)


if __name__ == '__main__':
    main()
