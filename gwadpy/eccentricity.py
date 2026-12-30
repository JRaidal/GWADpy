"""
Eccentric binaries, GW-driven or with environmental hardening.

peters_g, peters_F  — power in the n-th harmonic and total enhancement (Peters & Mathews 1963).
eccentricity_at     — e(f_b) along a GW-driven inspiral.
eccentric_rate      — rate table convolved with the harmonic kernel; used by gwad._gwad_density.
eccentric_rate_env  — the same with environmental hardening.
suppression         — E(f_r) of arXiv:2406.05125, Eq. (21).
"""

import os
import time

import numpy as np
from scipy.special import jv

_N_MAX   = 1500                 # harmonics
_Y_MAX   = np.log(1e4)          # e < 1 - 1e-4, with y = -ln(1-e)
_N_Y     = 1200
_N_E0    = 160                  # bins of initial eccentricity
_LNU     = np.linspace(np.log(0.02), np.log(1000.0), 90)   # u = (1+z) f / f_0
_LM_LO, _LM_HI = -0.6, 8.5      # range of log10 m


def peters_g(n, e):
    """Relative GW power in the n-th harmonic, g_n(e)."""
    ne  = n * e
    Jm2 = jv(n - 2, ne)
    Jm1 = jv(n - 1, ne)
    J0  = jv(n,     ne)
    Jp1 = jv(n + 1, ne)
    Jp2 = jv(n + 2, ne)
    T1  = (Jm2 - 2*e*Jm1 + (2.0/n)*J0 + 2*e*Jp1 - Jp2)**2
    T2  = (1.0 - e**2) * (Jm2 - 2*J0 + Jp2)**2
    T3  = (4.0/(3.0*n**2)) * J0**2
    return n**4 / 32.0 * (T1 + T2 + T3)


def peters_F(e):
    """Total GW power relative to a circular binary, F(e) = sum_n g_n(e)."""
    e2 = np.asarray(e, dtype=float)**2
    return (1.0 + 73.0/24.0*e2 + 37.0/96.0*e2**2) / (1.0 - e2)**3.5


def _lnh(e):
    """ln of h(e), where f_b ∝ h(e) along a GW-driven inspiral."""
    return 1.5 * (np.log1p(-e**2) - (12.0/19.0)*np.log(e)
                  - (870.0/2299.0)*np.log(304.0 + 121.0*e**2))


_t       = np.linspace(-28.0, 21.0, 8000)
_E_FINE  = 1.0 / (1.0 + np.exp(-_t))
_LNH_INC = _lnh(_E_FINE)[::-1]          # increasing
_E_DEC   = _E_FINE[::-1]
del _t


def eccentricity_at(e0, ratio):
    """Eccentricity at orbital frequency f_b = ratio * f_0 of a binary with e0 at f_0."""
    return np.interp(_lnh(np.asarray(e0, dtype=float)) + np.log(ratio), _LNH_INC, _E_DEC)


def gamma_from_mean(mean_e):
    """Index of P_0(e) = (gamma+1) e^gamma with mean eccentricity mean_e."""
    return (2.0*mean_e - 1.0) / (1.0 - mean_e)


# ── g_n(e) table ──────────────────────────────────────────────────────────────

def _g_table():
    cache = os.path.join(os.path.dirname(os.path.abspath(__file__)), '_ecc_g_table.npz')
    if os.path.exists(cache):
        d = np.load(cache)
        if d['g'].shape == (_N_MAX, _N_Y):
            return d['g']
    print('  gwadpy: building g_n(e) table ...', end='', flush=True)
    t0 = time.perf_counter()
    y = np.linspace(0.0, _Y_MAX, _N_Y)
    e = -np.expm1(-y)
    n = np.arange(1, _N_MAX + 1, dtype=float)
    g = peters_g(n[:, None], e[None, :])
    np.savez(cache, g=g)
    print(f' done ({time.perf_counter() - t0:.1f} s).')
    return g


# ── Harmonic kernel ───────────────────────────────────────────────────────────

class _Basis:
    """Kernel in log10 m for each (u, initial eccentricity bin), on a grid of step lm_step."""

    def __init__(self, lm_step, n_max=_N_MAX):
        self.step = lm_step
        self.k_lo = int(np.floor(_LM_LO / lm_step))
        self.k_hi = int(np.ceil(_LM_HI / lm_step))
        self.n_k  = self.k_hi - self.k_lo + 1
        x = 0.5 * (1.0 - np.cos(np.pi * np.arange(_N_E0 + 1) / _N_E0))
        self.e0_edges = x
        self.e0       = 0.5 * (x[1:] + x[:-1])

        g_tab = _g_table()
        n     = np.arange(1, n_max + 1, dtype=float)[:, None]
        lnh0  = _lnh(self.e0)[None, :]
        dy    = _Y_MAX / (_N_Y - 1)
        rows  = np.arange(n_max)[:, None]
        cols  = np.arange(_N_E0)[None, :] * self.n_k
        self.table = np.zeros((len(_LNU), _N_E0, self.n_k))
        for iu, lnu in enumerate(_LNU):
            e  = np.interp(lnh0 + lnu - np.log(n), _LNH_INC, _E_DEC)
            fy = -np.log1p(-e) / dy
            ok = fy < _N_Y - 1
            iy = np.minimum(fy.astype(np.intp), _N_Y - 2)
            ty = fy - iy
            g  = g_tab[rows, iy] * (1.0 - ty) + g_tab[rows, iy + 1] * ty
            ok &= g > 0
            a  = (2.0 / n) * np.sqrt(np.where(ok, g, 1.0))
            w  = np.where(ok, a * (n / 2.0)**2 / peters_F(e), 0.0)
            fk = (-0.6 * np.log10(a) + 0.4 * np.log10(n / 2.0)) / lm_step - self.k_lo
            w  = np.where((fk >= 0) & (fk < self.n_k - 1), w, 0.0)
            k  = np.clip(fk.astype(np.intp), 0, self.n_k - 2)
            tk = fk - k
            flat = (cols + k).ravel()
            size = _N_E0 * self.n_k
            self.table[iu] = (np.bincount(flat,     (w * (1.0 - tk)).ravel(), size)
                              + np.bincount(flat + 1, (w * tk).ravel(),       size)
                              ).reshape(_N_E0, self.n_k)

    def kernel(self, mean_e, u):
        """Kernel K[u, k] for the initial distribution with mean eccentricity mean_e."""
        p0 = np.diff(self.e0_edges ** (gamma_from_mean(mean_e) + 1.0))
        K  = np.tensordot(self.table, p0, axes=(1, 0))          # (n_u, n_k)
        fu = (np.log(np.atleast_1d(u)) - _LNU[0]) / (_LNU[1] - _LNU[0])
        fu = np.clip(fu, 0.0, len(_LNU) - 1.0001)
        iu = fu.astype(np.intp)
        t  = (fu - iu)[:, None]
        return K[iu] * (1.0 - t) + K[iu + 1] * t


_basis = {}

def _get_basis(lm_step, n_max=None):
    n_max = _N_MAX if n_max is None else min(int(n_max), _N_MAX)
    key = (round(lm_step, 12), n_max)
    if key not in _basis:
        _basis[key] = _Basis(lm_step, n_max)
    return _basis[key]


def suppression(u, mean_e, n_max=None, lm_step=8.0/299.0):
    """E(f_r) of arXiv:2406.05125 Eq. (21), with u = f_r / f_0."""
    b = _get_basis(lm_step, n_max)
    m = 10.0 ** ((np.arange(b.n_k) + b.k_lo) * b.step)
    return b.kernel(mean_e, u) @ m**(-5.0/3.0)


def eccentric_rate(rate_model, Mc_2d, Z, f, mean_e, f0, n_max=None):
    """
    Rate R_ecc(Mc, z) at observed frequency f, on the (n_A, n_z) chirp masses
    Mc_2d of circular binaries.  Replaces rate_model.R_eff_eval.
    """
    rate_model._ensure_R_eff()
    R    = rate_model._R_eff_grid                       # (n_Mc, n_z)
    step = rate_model._R_eff_lMc_step
    b    = _get_basis(step, n_max)
    K    = b.kernel(mean_e, (1.0 + Z) * f / f0)         # (n_z, n_k)

    # masses below the table take its first row, as in R_eff_eval; above it the rate is zero
    n_lo = b.k_hi
    Rp   = np.concatenate([np.repeat(R[:1], n_lo - b.k_lo, axis=0), R,
                           np.zeros((b.k_hi, R.shape[1]))], axis=0)
    j0   = max(int(np.searchsorted(Z, 1e-3)) - 1, 0)
    win  = np.lib.stride_tricks.sliding_window_view(Rp[:, j0:], b.n_k, axis=0)
    conv = np.einsum('ijk,jk->ij', win, K[j0:])         # (n_lo + n_Mc, n_z - j0)
    conv = np.concatenate([np.repeat(conv[:, :1], j0, axis=1), conv], axis=1)

    lMc_min = rate_model._R_eff_lMc_min - n_lo * step
    fidx = (np.log10(np.maximum(Mc_2d, 1e-300)) - lMc_min) / step
    fidx = np.clip(fidx, 0.0, conv.shape[0] - 1.0001)
    idx  = fidx.astype(np.intp)
    t    = fidx - idx
    j    = np.arange(Mc_2d.shape[1])[None, :]
    return conv[idx, j] * (1.0 - t) + conv[idx + 1, j] * t


# ── Environmental hardening ───────────────────────────────────────────────────

_X0   = np.linspace(-10.0, 10.0, 41)        # ln(f_0/f_x); the last row is GW-only
_DY   = np.linspace(-12.0, 7.5, 781)        # ln(f_b/f_0) along a trajectory
_Z_SAME    = 1e-3
_N_MAX_ENV = 400
_N_E0_ENV  = 64
_LNU_ENV   = np.linspace(np.log(0.3), np.log(300.0), 48)


def _dedy(e, y, kappa):
    e2 = e * e
    F  = (1.0 + 73.0/24.0*e2 + 37.0/96.0*e2*e2) / (1.0 - e2)**3.5
    G  = (304.0*e + 121.0*e2*e) / (1.0 - e2)**2.5
    return -G / (288.0 * F) / (1.0 + np.exp(-kappa * y) / F)


def eccentricity_flow(e0, x0, kappa):
    """
    e(ln(f_b/f_0)) on the grid _DY for binaries with eccentricity e0 at f_0 and
    crossover frequency f_x = f_0 exp(-x0).  Returns an array of shape
    broadcast(e0, x0).shape + (len(_DY),).
    """
    e0, x0 = np.broadcast_arrays(np.asarray(e0, float), np.asarray(x0, float))
    out = np.empty(e0.shape + (len(_DY),))
    i0  = int(np.argmin(np.abs(_DY)))
    out[..., i0] = e0
    for sgn, idx in ((1, range(i0, len(_DY) - 1)), (-1, range(i0, 0, -1))):
        e = e0.copy()
        for i in idx:
            h  = _DY[i + sgn] - _DY[i]
            y  = x0 + _DY[i]
            k1 = _dedy(e, y, kappa)
            k2 = _dedy(np.clip(e + 0.5*h*k1, 1e-12, 1 - 1e-12), y + 0.5*h, kappa)
            k3 = _dedy(np.clip(e + 0.5*h*k2, 1e-12, 1 - 1e-12), y + 0.5*h, kappa)
            k4 = _dedy(np.clip(e + h*k3, 1e-12, 1 - 1e-12), y + h, kappa)
            e  = np.clip(e + h*(k1 + 2*k2 + 2*k3 + k4)/6.0, 1e-12, 1 - 1e-12)
            out[..., i + sgn] = e
    return out


class _EnvKernel:
    """Kernel K[u, x0, k] for given κ and mean initial eccentricity."""

    def __init__(self, lm_step, kappa, mean_e, n_max=None):
        n_max = _N_MAX_ENV if n_max is None else min(int(n_max), _N_MAX)
        self.step  = lm_step
        self.kappa = kappa
        self.k_lo = int(np.floor(_LM_LO / lm_step))
        self.k_hi = int(np.ceil(_LM_HI / lm_step))
        self.n_k  = self.k_hi - self.k_lo + 1
        x  = 0.5 * (1.0 - np.cos(np.pi * np.arange(_N_E0_ENV + 1) / _N_E0_ENV))
        e0 = 0.5 * (x[1:] + x[:-1])
        p0 = np.diff(x ** (gamma_from_mean(mean_e) + 1.0))

        n_x  = len(_X0)
        flow = eccentricity_flow(e0[None, :], _X0[:, None], kappa)       # (n_x, n_e0, n_dy)
        flow[-1] = eccentricity_at(e0[:, None], np.exp(_DY)[None, :])    # GW-only row
        g_tab = _g_table()
        n     = np.arange(1, n_max + 1, dtype=float)
        dy    = _Y_MAX / (_N_Y - 1)
        ddy   = _DY[1] - _DY[0]
        rows  = np.arange(n_max)[None, None, :]
        cols  = (np.arange(n_x) * self.n_k)[:, None, None]
        self.table = np.zeros((len(_LNU_ENV), n_x, self.n_k))
        if _HAVE_NUMBA:
            _build_env_table(self.table, _LNU_ENV, _X0, flow, p0, g_tab, kappa, n_max,
                             lm_step, self.k_lo, dy, _DY[0], ddy)
            return
        for iu, lnu in enumerate(_LNU_ENV):
            d  = lnu - np.log(n)                                         # ln(f_b/f_0), (n_max,)
            fd = np.clip((d - _DY[0]) / ddy, 0.0, len(_DY) - 1.0001)
            jd = fd.astype(np.intp)
            td = fd - jd
            e  = flow[:, :, jd] * (1.0 - td) + flow[:, :, jd + 1] * td   # (n_x, n_e0, n_max)
            r  = np.exp(-kappa * (_X0[:, None, None] + d[None, None, :]))
            r[-1] = 0.0
            fy = -np.log1p(-e) / dy
            ok = (fy < _N_Y - 1) & (d >= _DY[0])[None, None, :]
            iy = np.minimum(fy.astype(np.intp), _N_Y - 2)
            ty = fy - iy
            g  = g_tab[rows, iy] * (1.0 - ty) + g_tab[rows, iy + 1] * ty
            ok &= g > 0
            a  = (2.0 / n) * np.sqrt(np.where(ok, g, 1.0))
            w  = np.where(ok, p0[None, :, None] * a * (n / 2.0)**2 / (peters_F(e) + r), 0.0)
            fk = (-0.6 * np.log10(a) + 0.4 * np.log10(n / 2.0)) / lm_step - self.k_lo
            w  = np.where((fk >= 0) & (fk < self.n_k - 1), w, 0.0)
            k  = np.clip(fk.astype(np.intp), 0, self.n_k - 2)
            tk = fk - k
            flat = (cols + k).ravel()
            size = n_x * self.n_k
            self.table[iu] = (np.bincount(flat,     (w * (1.0 - tk)).ravel(), size)
                              + np.bincount(flat + 1, (w * tk).ravel(),       size)
                              ).reshape(n_x, self.n_k)
            # stored times 1 + r of the n = 2 harmonic, which is divided out again in
            # the convolution: the remainder varies slowly with x0 and u
            self.table[iu, :-1] *= (1.0 + np.exp(-kappa * (_X0[:-1] + lnu - np.log(2.0))))[:, None]


_env_kernels = {}

def _get_env_kernel(lm_step, kappa, mean_e, n_max=None):
    key = (round(lm_step, 12), round(kappa, 8), round(mean_e, 8), n_max)
    if key not in _env_kernels:
        if len(_env_kernels) >= 4:
            _env_kernels.pop(next(iter(_env_kernels)))
        _env_kernels[key] = _EnvKernel(lm_step, kappa, mean_e, n_max)
    return _env_kernels[key]


def crossover_frequency(Mc_Msun, t_ref_yr, alpha, beta, gamma, eta=0.25):
    """Orbital frequency f_x [Hz] at which t_env equals the circular GW timescale."""
    from .constants import TSun, YEAR_IN_SEC
    lnf = (np.log(5.0/64.0) - (5.0/3.0)*np.log(Mc_Msun * TSun) - (8.0/3.0)*np.log(2*np.pi)
           - np.log(t_ref_yr * YEAR_IN_SEC) - gamma*np.log(4.0 * eta) - alpha*np.log(1e9)
           - beta*np.log(Mc_Msun / eta**0.6 / 1e9)) / (alpha + 8.0/3.0)
    return np.exp(lnf)


try:
    from numba import njit, prange

    @njit(parallel=True, cache=True)
    def _conv_env(K, iu, tu, ix, tx, G, n_out):
        # K (n_u, n_x, n_k); ix, tx, G (n_pad, n_z)
        n_x = K.shape[1]
        n_k = K.shape[2]
        n_z = G.shape[1]
        out = np.zeros((n_out, n_z))
        for j in prange(n_z):
            Kz = K[iu[j]] * (1.0 - tu[j]) + K[iu[j] + 1] * tu[j]
            for i in range(n_out):
                s = 0.0
                for k in range(n_k):
                    p = i + k
                    g = G[p, j]
                    if g > 0.0:
                        x = ix[p, j]; t = tx[p, j]
                        s += ((1.0 - t) * Kz[x, k] + t * Kz[x + 1, k]) * g
                out[i, j] = s
        return out

    @njit(parallel=True, cache=True)
    def _build_env_table(table, lnu, x0, flow, p0, g_tab, kappa, n_max, lm_step, k_lo, dy_g, dy0, ddy):
        n_u, n_x, n_k = table.shape
        n_e = flow.shape[1]
        n_d = flow.shape[2]
        n_y = g_tab.shape[1]
        ln2 = np.log(2.0)
        for iu in prange(n_u):
            for n in range(1, n_max + 1):
                d  = lnu[iu] - np.log(float(n))
                fd = (d - dy0) / ddy
                if fd < 0.0:
                    continue
                if fd > n_d - 1.0001:
                    fd = n_d - 1.0001
                jd = int(fd); td = fd - jd
                half = 0.5 * n
                c0 = 0.4 * np.log10(half)
                for ix in range(n_x):
                    r = 0.0 if ix == n_x - 1 else np.exp(-kappa * (x0[ix] + d))
                    for ie in range(n_e):
                        e  = flow[ix, ie, jd] * (1.0 - td) + flow[ix, ie, jd + 1] * td
                        fy = -np.log1p(-e) / dy_g
                        if fy >= n_y - 1:
                            continue
                        iy = int(fy); ty = fy - iy
                        g  = g_tab[n - 1, iy] * (1.0 - ty) + g_tab[n - 1, iy + 1] * ty
                        if g <= 0.0:
                            continue
                        a  = np.sqrt(g) / half
                        e2 = e * e
                        o  = 1.0 - e2
                        F  = (1.0 + 73.0/24.0*e2 + 37.0/96.0*e2*e2) / (o * o * o * np.sqrt(o))
                        fk = (c0 - 0.6 * np.log10(a)) / lm_step - k_lo
                        if fk < 0.0 or fk >= n_k - 1:
                            continue
                        k  = int(fk); tk = fk - k
                        w  = p0[ie] * a * half * half / (F + r)
                        table[iu, ix, k]     += w * (1.0 - tk)
                        table[iu, ix, k + 1] += w * tk
            for ix in range(n_x - 1):
                sfac = 1.0 + np.exp(-kappa * (x0[ix] + lnu[iu] - ln2))
                for k in range(n_k):
                    table[iu, ix, k] *= sfac
    _HAVE_NUMBA = True
except ImportError:
    _HAVE_NUMBA = False

    def _conv_env(K, iu, tu, ix, tx, G, n_out):
        n_k = K.shape[2]
        out = np.empty((n_out, G.shape[1]))
        for j in range(G.shape[1]):
            Kz = K[iu[j]] * (1.0 - tu[j]) + K[iu[j] + 1] * tu[j]
            B  = (Kz[ix[:, j]] * (1.0 - tx[:, j])[:, None]
                  + Kz[ix[:, j] + 1] * tx[:, j][:, None]) * G[:, j][:, None]
            s0, s1 = B.strides
            out[:, j] = np.lib.stride_tricks.as_strided(
                B, shape=(n_out, n_k), strides=(s0, s0 + s1)).sum(axis=1)
        return out


def eccentric_rate_env(rate_model, Mc_2d, Z, f, mean_e, f0, t_ref_yr, alpha, beta, gamma,
                       n_max=None):
    """
    As eccentric_rate, with environmental hardening.  The factor 1/(1 + t_GW/t_env)
    of the residence time is part of the kernel, so the result multiplies the
    circular GW-driven residence time.
    """
    rate_model._ensure_R_eff()
    step = rate_model._R_eff_lMc_step
    kap  = alpha + 8.0/3.0
    ker  = _get_env_kernel(step, kap, mean_e, n_max)
    if abs(gamma - 0.6 * beta) > 1e-12:
        from .gwad import _ETA_GWAD
        R, eta = rate_model._R_eta_grid, _ETA_GWAD              # (n_eta, n_Mc, n_z)
    else:
        R, eta = rate_model._R_eff_grid[None], np.array([0.25])

    n_lo  = ker.k_hi
    n_low = n_lo - ker.k_lo
    Rp    = np.ascontiguousarray(np.concatenate(
        [np.repeat(R[:, :1], n_low, axis=1), R, np.zeros((R.shape[0], ker.k_hi, R.shape[2]))], axis=1))
    n_out = n_lo + R.shape[1]

    # x0 = ln(f_0/f_x) on the padded mass grid, for each mass ratio
    lMc = rate_model._R_eff_lMc_min + (np.arange(Rp.shape[1]) - n_low) * step
    x0  = np.log(f0 / crossover_frequency(10.0**lMc[None, :], t_ref_yr, alpha, beta, gamma,
                                          eta[:, None]))
    lnu = np.log((1.0 + Z) * f / f0)
    fu  = np.clip((lnu - _LNU_ENV[0]) / (_LNU_ENV[1] - _LNU_ENV[0]), 0.0, len(_LNU_ENV) - 1.0001)
    iu  = fu.astype(np.intp)
    tu  = fu - iu
    ex  = np.where(x0 < _X0[-1], np.exp(-kap * np.maximum(x0, -200.0)), 0.0)
    eu  = np.exp(-kap * (lnu - np.log(2.0)))

    # The suppression 1/(1 + r) is summed over the mass ratio exactly; the slowly
    # varying remainder of the kernel is taken at the weighted mean x0.
    W   = Rp / (1.0 + ex[:, :, None] * eu[None, None, :])       # (n_eta, n_pad, n_z)
    G   = W.sum(axis=0)
    x0e = np.where(G > 0, (W * x0[:, :, None]).sum(axis=0) / np.where(G > 0, G, 1.0),
                   x0.mean(axis=0)[:, None])
    fx  = np.clip((x0e - _X0[0]) / (_X0[1] - _X0[0]), 0.0, len(_X0) - 1.0001)
    ix  = fx.astype(np.intp)
    tx  = fx - ix
    # below z = 1e-3 neither u nor the rate changes: one column serves them all
    j0   = max(int(np.searchsorted(Z, _Z_SAME)) - 1, 0)
    conv = _conv_env(ker.table, iu[j0:], tu[j0:], np.ascontiguousarray(ix[:, j0:]),
                     np.ascontiguousarray(tx[:, j0:]), np.ascontiguousarray(G[:, j0:]), n_out)
    conv = np.concatenate([np.repeat(conv[:, :1], j0, axis=1), conv], axis=1)

    lMc_min = rate_model._R_eff_lMc_min - n_lo * step
    fidx = (np.log10(np.maximum(Mc_2d, 1e-300)) - lMc_min) / step
    fidx = np.clip(fidx, 0.0, conv.shape[0] - 1.0001)
    idx  = fidx.astype(np.intp)
    t    = fidx - idx
    j    = np.arange(Mc_2d.shape[1])[None, :]
    return conv[idx, j] * (1.0 - t) + conv[idx + 1, j] * t
