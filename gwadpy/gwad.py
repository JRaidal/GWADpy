"""
GW amplitude distribution (GWAD): dN/(dA d ln f).

BrokenPowerLawGWAD  — frequency-independent broken power law (direct parameters).
_gwad_density       — cosmological integral for ModelI / ModelII.
calculate_gwad      — public interface; returns density and number per bin.
"""

import time
import threading
import numpy as np
from scipy.integrate import simpson
from numpy.polynomial.legendre import leggauss

from .constants import KPC_TO_SECONDS, TSun, YEAR_IN_SEC
from .cosmology import DVc, DLz, m1m2, residence_time, env_parameters
from .merger_rates import ModelI, ModelII
from .eccentricity import eccentric_rate, eccentric_rate_env

# ── Optional fine-grained profiling ──────────────────────────────────────────
# Call enable_gwad_profiling() before precompute, then print_gwad_profile() after.
_prof_lock    = threading.Lock()
_prof_enabled = False
_prof_counts  = {}
_prof_totals  = {}

def enable_gwad_profiling():
    global _prof_enabled
    with _prof_lock:
        _prof_enabled = True
        _prof_counts.clear()
        _prof_totals.clear()

def print_gwad_profile():
    with _prof_lock:
        if not _prof_totals:
            print("  (no gwad profile data)")
            return
        n = max(_prof_counts.values())
        total = sum(_prof_totals.values())
        print(f"\n  _gwad_density profile  ({n} calls, Σ={total*1e3:.1f} ms/call × n_calls):")
        for k, v in _prof_totals.items():
            print(f"    {k:<20s}: {v/n*1e3:7.2f} ms/call  ({100*v/total:.1f}%)")

_GL_XI, _GL_WI = leggauss(2)

# ── Cosmological grids (module-level, built once) ─────────────────────────────
_LOGZ_GWAD  = np.linspace(np.log10(1e-9), np.log10(8.0), 150)
_Z_GWAD     = 10.0 ** _LOGZ_GWAD
_DV_GWAD    = DVc(_Z_GWAD) * 1e-9 * _Z_GWAD * np.log(10) / (1.0 + _Z_GWAD)
_DL_SEC_GWAD = DLz(_Z_GWAD) * KPC_TO_SECONDS

# ── η quadrature: Gauss-Legendre in ln(m1/m2), where K(η) dη = d ln(m1/m2) ───
_N_ETA_GWAD = 12
_ETA_MIN_GWAD, _ETA_MAX_GWAD = 1e-3, 0.25
_x_gl, _w_gl = leggauss(_N_ETA_GWAD)
_s_min       = np.sqrt(1.0 - 4.0 * _ETA_MIN_GWAD)
_u_max       = np.log((1.0 + _s_min) / (1.0 - _s_min))
_Q_GWAD      = np.exp(-0.5 * _u_max * (_x_gl + 1.0))            # m2/m1
_ETA_GWAD    = _Q_GWAD / (1.0 + _Q_GWAD)**2
_DISC_GWAD   = ((1.0 - _Q_GWAD) / (1.0 + _Q_GWAD))**2
_KERN_GWAD   = 1.0 / (_ETA_GWAD * np.sqrt(_DISC_GWAD))
_W_ETA_GWAD  = 0.5 * _u_max * _w_gl / _KERN_GWAD

# ── m1/m2 coefficients: m1 = Mc·_M1C_GWAD[k], m2 = Mc·_M2C_GWAD[k] ──────────
_M1C_GWAD = _ETA_GWAD**(-0.6) / (1.0 + _Q_GWAD)
_M2C_GWAD = _ETA_GWAD**(-0.6) * _Q_GWAD / (1.0 + _Q_GWAD)
del _s_min

# ── Weights for the (z, η) double integration ────────────────────────────────
_dlogz     = _LOGZ_GWAD[1] - _LOGZ_GWAD[0]
_W_Z_GWAD  = np.full(len(_LOGZ_GWAD), _dlogz); _W_Z_GWAD[0] *= 0.5; _W_Z_GWAD[-1] *= 0.5
_W2D_GWAD  = _W_Z_GWAD[:, None] * _W_ETA_GWAD[None, :]   # (n_z, n_eta)

# Effective η for rate models without an η-resolved table: geometric mean of 4η
# under the kernel K(η) = 1/(η√(1−4η)).
_ETA_EFF_FOUR = np.exp(
    np.dot(_KERN_GWAD * _W_ETA_GWAD, np.log(4.0 * _ETA_GWAD)) /
    np.dot(_KERN_GWAD, _W_ETA_GWAD)
)


class BrokenPowerLawGWAD:
    r"""
    Frequency-independent broken power-law:
    dN/dA = N_b (p+q)^s / [ q (A/A_b)^{p/s} + p (A/A_b)^{q/s} ]^s
    """
    def __init__(self, N_b, A_b, p, q, s=2.0):
        self.N_b=N_b; self.A_b=A_b; self.p=p; self.q=q; self.s=s

    def __call__(self, A_array, f=None):
        A = np.asarray(A_array, dtype=float)
        x = A / self.A_b
        denom = (self.q * x**(self.p/self.s) + self.p * x**(self.q/self.s))**self.s
        return self.N_b * (self.p + self.q)**self.s / denom


def tau_over_eta(f_b, Mc_Msun, z, t_ref_yr, alpha, beta, gamma, eta):
    """
    residence_time on a grid of η, appended as a trailing axis [s].

    t_GW has no η and t_env = T_0(f_b, Mc, z) · η^(γ − 3β/5), so the powers are
    evaluated once on the η-free grid.
    """
    f_b = np.asarray(f_b, dtype=float)
    Mc  = np.asarray(Mc_Msun, dtype=float)
    z   = np.asarray(z, dtype=float)
    eta = np.asarray(eta, dtype=float)

    t_GW = (5.0/64.0) * (1.0 + z) * (Mc * TSun)**(-5.0/3.0) * (2*np.pi*f_b)**(-8.0/3.0)
    t_GW = np.broadcast_to(t_GW, np.broadcast_shapes(f_b.shape, Mc.shape, z.shape))
    if t_ref_yr == 0.0:
        return np.repeat((2.0/3.0) * t_GW[..., None], len(eta), axis=-1)

    T0 = (t_ref_yr * YEAR_IN_SEC * (1.0 + z) * (4.0**gamma)
          * (f_b * 1e9)**alpha * (Mc / 1e9)**beta)
    tg = t_GW[..., None]
    te = np.asarray(T0)[..., None] * eta**(gamma - 0.6*beta)
    return (2.0/3.0) * tg * te / (tg + te)


def _gwad_density(A_array, f, rate_model, env_params, z_min=0.0):
    """Compute dN/(dA d ln f) at a single frequency f."""
    if isinstance(rate_model, BrokenPowerLawGWAD):
        return rate_model(A_array)

    t_ref_yr, alpha_env, beta_env, gamma_env = env_parameters(env_params)
    env      = env_params or {}
    ecc_mean = env.get('ecc_mean', 0.0)
    if ecc_mean > 0.0 and not hasattr(rate_model, 'R_eff_eval'):
        raise NotImplementedError('eccentricity is implemented for ModelI only')

    logz     = _LOGZ_GWAD
    Z        = _Z_GWAD
    dV_dlogz = _DV_GWAD
    DL_sec   = _DL_SEC_GWAD

    def _t():
        return time.perf_counter() if _prof_enabled else 0.0

    def _acc(key, t0):
        if _prof_enabled:
            with _prof_lock:
                _prof_totals[key]  = _prof_totals.get(key, 0.0)  + time.perf_counter() - t0
                _prof_counts[key]  = _prof_counts.get(key, 0)    + 1

    t0 = _t()
    f_b    = f * (1.0 + Z) / 2.0
    A_arr  = np.asarray(A_array)
    Mc_2d  = ((A_arr[:, None] * DL_sec[None, :]) /
              (4.0 * (1.0 + Z[None, :]) * (2.0*np.pi*f_b[None, :])**(2.0/3.0)))**(3.0/5.0) / TSun
    _acc('f_b+Mc_2d', t0)

    # t_env ∝ η^p_eta, so the residence time depends on η unless p_eta = 0
    p_eta = gamma_env - 0.6 * beta_env
    eta_matters = (t_ref_yr != 0.0) and abs(p_eta) > 1e-12

    if eta_matters and hasattr(rate_model, 'R_eta_slice') and not ecc_mean > 0.0:
        # ModelI with the η-resolved rate table: ∫ K R τ(η) dη summed slice by slice
        t0 = _t()
        flat, t_w = rate_model.R_eta_mc_weights(Mc_2d)
        _acc('R_eta_prep', t0)

        t0 = _t()
        z_2d   = Z[None, :]
        fb_2d  = f_b[None, :]
        t_GW   = (5.0/64.0) * (1.0 + z_2d) * (Mc_2d * TSun)**(-5.0/3.0) \
                 * (2.0*np.pi*fb_2d)**(-8.0/3.0)
        T0     = (t_ref_yr * YEAR_IN_SEC * (1.0 + z_2d) * (4.0**gamma_env)
                  * (fb_2d * 1e9)**alpha_env * (Mc_2d / 1e9)**beta_env)
        c      = t_GW / T0
        ep     = _ETA_GWAD ** p_eta
        _acc('tau_prep', t0)

        t0 = _t()
        acc = np.zeros_like(c)
        Rk  = np.empty_like(c)
        tmp = np.empty_like(c)
        for k in range(len(ep)):
            rate_model.R_eta_slice(k, flat, t_w, out=Rk)
            np.multiply(Rk, ep[k], out=Rk)
            np.add(c, ep[k], out=tmp)
            np.divide(Rk, tmp, out=tmp)
            acc += tmp
        S = (2.0/3.0) * t_GW * acc
        _acc('eta_sum', t0)

        return (S * (0.6 / A_arr[:, None])) @ (dV_dlogz * _W_Z_GWAD / YEAR_IN_SEC)

    t0 = _t()
    tau_2d = residence_time(f_b[None, :], Mc_2d, Z[None, :],
                            t_ref_yr=0.0 if ecc_mean > 0.0 else t_ref_yr,
                            alpha=alpha_env, beta=beta_env,
                            gamma=gamma_env, eta=_ETA_EFF_FOUR / 4.0) / YEAR_IN_SEC
    _acc('tau_2d', t0)

    if isinstance(rate_model, ModelII):
        rate      = rate_model(Mc_2d, np.broadcast_to(Z[None, :], Mc_2d.shape))
        integrand = rate * (0.6 * Mc_2d / A_arr[:, None]) * tau_2d * dV_dlogz[None, :]
        return simpson(integrand, x=logz, axis=1)

    elif hasattr(rate_model, 'R_eff_eval'):
        # ModelI fast path: η-integrated rate precomputed as 2-D table.
        t0 = _t()
        if ecc_mean > 0.0 and t_ref_yr != 0.0:
            R_eff_2d = eccentric_rate_env(rate_model, Mc_2d, Z, f, ecc_mean,
                                          env.get('ecc_f0', 2e-9), t_ref_yr, alpha_env,
                                          beta_env, gamma_env, env.get('ecc_n_max'))
        elif ecc_mean > 0.0:
            R_eff_2d = eccentric_rate(rate_model, Mc_2d, Z, f, ecc_mean,
                                      env.get('ecc_f0', 2e-9), env.get('ecc_n_max'))
        else:
            R_eff_2d = rate_model.R_eff_eval(Mc_2d, Z)
        _acc('R_eff_eval', t0)

        t0 = _t()
        integrand_2d = R_eff_2d * (0.6 / A_arr[:, None]) * tau_2d * dV_dlogz[None, :]
        result = integrand_2d @ _W_Z_GWAD
        _acc('integrate_2d', t0)
        return result

    else:  # generic rate_model(m1, m2, z)
        t0 = _t()
        Mc_3d  = Mc_2d[:, :, None]
        Z_3d   = np.broadcast_to(Z[None, :, None], (*Mc_2d.shape, len(_ETA_GWAD)))
        m1_3d  = Mc_3d * _M1C_GWAD[None, None, :]
        m2_3d  = Mc_3d * _M2C_GWAD[None, None, :]
        _acc('broadcast+m1m2', t0)

        t0 = _t()
        rate = rate_model(m1_3d, m2_3d, Z_3d)
        _acc('rate_model', t0)

        if eta_matters:
            tau_int = tau_over_eta(f_b[None, :], Mc_2d, Z[None, :], t_ref_yr,
                                   alpha_env, beta_env, gamma_env,
                                   _ETA_GWAD) / YEAR_IN_SEC
        else:
            tau_int = tau_2d[:, :, None]

        t0 = _t()
        integrand = (_KERN_GWAD[None, None, :] * rate
                     * (0.6 / A_arr[:, None, None])
                     * tau_int
                     * dV_dlogz[None, :, None])
        _acc('integrand', t0)

        t0 = _t()
        result = np.einsum('ijk,jk->i', integrand, _W2D_GWAD)
        _acc('simpson', t0)
        return result


def calculate_gwad(A_array, f_obs, rate_model, env_params=None, z_min=0.0, f_width=2e-9):
    """Compute dN/(dA d ln f) at f_obs; returns dict with 'density' and 'number'."""
    f_min = max(f_obs - f_width/2.0, f_obs*1e-3)
    f_max = f_obs + f_width/2.0

    if isinstance(rate_model, BrokenPowerLawGWAD):
        density   = rate_model(A_array)
        delta_lnf = np.log(f_max) - np.log(f_min)
        return {'density': density, 'number': density * delta_lnf}

    density  = _gwad_density(A_array, f_obs, rate_model, env_params, z_min)
    ln_lo, ln_hi = np.log(f_min), np.log(f_max)
    f_quad = np.exp(0.5*(ln_lo+ln_hi) + 0.5*(ln_hi-ln_lo)*_GL_XI)
    w_quad = 0.5 * (ln_hi - ln_lo) * _GL_WI
    number = np.zeros(len(A_array))
    for fq, wq in zip(f_quad, w_quad):
        number += wq * _gwad_density(A_array, fq, rate_model, env_params, z_min)
    return {'density': density, 'number': number}
