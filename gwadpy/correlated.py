"""
Joint distribution of the variance in several Fourier modes.

footprint         — share w_k(f) of a source at frequency f in mode k.
leaky_measure     — source measure of circular binaries on (ln x, f) with the footprints.
eccentric_measure — the same for eccentric binaries, summed over their harmonics.
joint_lnL         — log-likelihood against free-spectrum posteriors.
sample, draw      — Monte Carlo realisations of the mode variances and of the loud sources.

Both measures hold source types t (a frequency, and an eccentricity) with
footprints W[t, k], cells lx[t, i] in ln x of width dlx and expected numbers
m[t, i] for p_BH = 1, and the marginal nu[k] = dN/dlnx of every mode on lnx.
"""

from pathlib import Path

import numpy as np

from .constants import TSun, YEAR_IN_SEC
from .cosmology import residence_time
from .gwad import (_gwad_density, env_parameters, _Z_GWAD, _DV_GWAD, _DL_SEC_GWAD, _W_Z_GWAD,
                   _ETA_GWAD)
from .fourier import variance_pdf, _PREF
from . import eccentricity as ecc


def footprint(f, f_k, T, slope=13.0 / 3.0, f_noise=None, n_leak=2):
    """w[k, q] for source frequencies f[q] and mode frequencies f_k[k]."""
    f, f_k = np.asarray(f, dtype=float), np.asarray(f_k, dtype=float)
    floor = 0.0 if f_noise is None else f_noise**(-slope)
    P  = lambda v: v**(-slope) + floor
    d  = T * (f[None, :] - f_k[:, None])
    w  = np.sinc(d)**2 * P(f_k)[:, None] / P(f)[None, :]
    w[np.abs(d) > n_leak + 0.5] = 0.0
    return w


class leaky_measure:
    """
    nu2[q, i] = dN / dlnx dlnf at frequency f[q] and lnx[i] for p_BH = 1,
    dlnf[q] the quadrature weights, w[k, q] the footprints and nu[k, i] the
    marginal dN/dlnx of mode k, footprints included.
    """
    def __init__(self, rate_model, env_params, T_obs, n_modes, A=None, n_sub=12, n_x=6000,
                 n_tab=None, f_lo=0.3, window='whitened', **kw):
        if A is None:
            A = np.logspace(-27, -9, 240)
        n_leak = kw.get('n_leak', 2)
        if window == 'tophat':
            n_leak, f_lo = 0, 0.5
        f_hi = n_modes + 0.5 + n_leak
        if n_tab is None:
            n_tab = 3 * n_modes + 12
        lnA = np.log(A)
        self.T, self.f_k = T_obs, np.arange(1, n_modes + 1) / T_obs

        edges = np.linspace(f_lo, f_hi, int(round((f_hi - f_lo) * n_sub)) + 1) / T_obs
        self.f    = 0.5 * (edges[1:] + edges[:-1])
        self.dlnf = np.diff(edges) / self.f
        lf = np.log(self.f)

        lnf_tab = np.linspace(np.log(edges[0]), np.log(edges[-1]), n_tab)
        lnD = np.array([np.log(np.maximum(_gwad_density(A, v, rate_model, env_params), 1e-300))
                        for v in np.exp(lnf_tab)])
        lnD += np.log(0.5) + lnA[None, :]

        lnx_min = np.log(_PREF) + 2 * lnA[0] - 2 * lf[-1]
        lnx_max = np.log(_PREF) + 2 * lnA[-1] - 2 * lf[0]
        self.lnx = np.linspace(lnx_min, lnx_max, n_x)
        fi = np.clip((lf - lnf_tab[0]) / (lnf_tab[1] - lnf_tab[0]), 0.0, n_tab - 1.0001)
        i0 = fi.astype(np.intp); t = fi - i0
        self.nu2 = np.empty((len(lf), n_x))
        for q in range(len(lf)):
            row = lnD[i0[q]] * (1.0 - t[q]) + lnD[i0[q] + 1] * t[q]
            self.nu2[q] = np.exp(np.interp(self.lnx, np.log(_PREF) + 2 * lnA - 2 * lf[q], row,
                                           left=-np.inf, right=-np.inf))

        if window == 'tophat':
            self.w = (np.abs(T_obs * (self.f[None, :] - self.f_k[:, None])) < 0.5).astype(float)
        else:
            self.w = footprint(self.f, self.f_k, T_obs, n_leak=n_leak,
                               **{k: v for k, v in kw.items() if k != 'n_leak'})

        self.nu = np.zeros((n_modes, n_x))
        for k in range(n_modes):
            for q in np.nonzero(self.w[k] > 1e-8)[0]:
                self.nu[k] += self.dlnf[q] * np.interp(self.lnx - np.log(self.w[k, q]), self.lnx,
                                                       self.nu2[q], left=0.0, right=0.0)
        dlnx     = self.lnx[1] - self.lnx[0]
        self.W   = self.w.T.copy()
        self.lx  = np.broadcast_to(self.lnx, self.nu2.shape)
        self.m   = self.nu2 * dlnx * self.dlnf[:, None]
        self.dlx = dlnx


_footprints = {}


def _harmonic_footprints(fT, y, n_modes, n_max, window, kw, n_avg=8):
    """W[q, j, k] = sum_n g_n(e_j) (2/n)^4 w_k(n f_q / 2), averaged over the cell of f_q."""
    key = (fT.tobytes(), y.tobytes(), n_modes, n_max, window, tuple(sorted(kw.items())))
    if key in _footprints:
        return _footprints[key]
    g_tab = ecc._g_table()[:n_max]
    yg    = np.linspace(0.0, ecc._Y_MAX, g_tab.shape[1])
    n     = np.arange(1, n_max + 1.0)
    g     = np.array([np.interp(y, yg, row) for row in g_tab]).T * (2.0 / n)**4     # (n_e, n_max)
    edges = np.concatenate([[fT[0]**1.5 / fT[1]**0.5], np.sqrt(fT[1:] * fT[:-1]), [fT[-1]**1.5 / fT[-2]**0.5]])
    k     = np.arange(1, n_modes + 1.0)
    W     = np.zeros((len(fT), len(y), n_modes))
    for q in range(len(fT)):
        for u in (np.arange(n_avg) + 0.5) / n_avg:
            fn = 0.5 * n * (edges[q] + u * (edges[q + 1] - edges[q]))
            if window == 'tophat':
                w = (np.abs(fn[None, :] - k[:, None]) < 0.5).astype(float)
            else:
                w = footprint(fn, k, 1.0, **kw)
            W[q] += g @ w.T
    W /= n_avg
    if len(_footprints) >= 4:
        _footprints.pop(next(iter(_footprints)))
    _footprints[key] = W
    return W


class eccentric_measure:
    """
    Eccentric binaries, GW-driven or with environmental hardening, with
    P_0(e) = (gamma+1) e^gamma of mean env_params['ecc_mean'] at the rest-frame
    orbital frequency env_params['ecc_f0'].  A type is a frequency f of the
    second harmonic and an eccentricity.
    """
    def __init__(self, rate_model, env_params, T_obs, n_modes, A=None, n_sub=16, n_x=6000,
                 n_tab=80, n_max=600, window='whitened', **kw):
        if A is None:
            A = np.logspace(-27, -9, 240)
        mean_e = env_params['ecc_mean']
        f0     = env_params.get('ecc_f0', 2e-9)
        n_leak = 0 if window == 'tophat' else kw.get('n_leak', 2)
        lnA    = np.log(A)
        dlnA   = lnA[1] - lnA[0]

        hi  = n_modes + 0.5 + n_leak
        fhi = 0.2 + (np.arange(int(round((hi - 0.2) * n_sub))) + 0.5) / n_sub
        lo  = 1.0 / n_max
        flo = np.exp(np.linspace(np.log(lo), np.log(0.2), int(np.log(0.2 / lo) / 0.12) + 1, endpoint=False))
        fT  = np.concatenate([flo, fhi])
        dlnf = np.gradient(np.log(fT))
        dlnf[len(flo):] = 1.0 / (n_sub * fhi)
        dlnf[:len(flo)] = np.log(flo[1] / flo[0])
        self.T, self.f, self.dlnf = T_obs, fT / T_obs, dlnf
        self.f_k = np.arange(1, n_modes + 1) / T_obs

        y   = np.concatenate([np.linspace(0.0, 1.0, 11), np.arange(1.25, 7.01, 0.25)])
        n_e = len(y)
        kwT = dict(kw)
        if kwT.get('f_noise') is not None:
            kwT['f_noise'] *= T_obs
        Wf  = _harmonic_footprints(fT, y, n_modes, n_max, window, kwT)

        # e-resolved weight (1 + r) / (F(e) + r) on (x0, ln(f_b/f_0)), r = t_GW / t_env
        t_ref, alpha, beta, gam = env_parameters(env_params)
        kap  = alpha + 8.0 / 3.0
        xe   = 0.5 * (1.0 - np.cos(np.pi * np.arange(ecc._N_E0_ENV + 1) / ecc._N_E0_ENV))
        e0   = 0.5 * (xe[1:] + xe[:-1])
        p0   = np.diff(xe ** (ecc.gamma_from_mean(mean_e) + 1.0))
        X0   = ecc._X0 if t_ref != 0.0 else ecc._X0[-1:]
        dg   = ecc._DY[::3]
        flow = (ecc.eccentricity_flow(e0[None, :], X0[:, None], kap)[:, :, ::3] if t_ref != 0.0
                else np.empty((1, len(e0), len(dg))))
        flow[-1] = ecc.eccentricity_at(e0[:, None], np.exp(dg)[None, :])
        r    = np.exp(-kap * (X0[:, None, None] + dg[None, None, :]))
        r[-1] = 0.0
        ye   = np.minimum(-np.log1p(-flow), y[-1])
        j    = np.clip(np.searchsorted(y, ye, side='right') - 1, 0, n_e - 2)
        t    = (ye - y[j]) / (y[j + 1] - y[j])
        w    = p0[None, :, None] * (1.0 + r) / (ecc.peters_F(flow) + r)
        ix_  = np.arange(len(X0))[:, None, None] + 0 * j
        id_  = np.arange(len(dg))[None, None, :] + 0 * j
        Tab  = np.zeros((len(X0), len(dg), n_e))
        np.add.at(Tab, (ix_, id_, j), w * (1.0 - t))
        np.add.at(Tab, (ix_, id_, j + 1), w * t)

        # binaries per dlnA dlnf at the table frequencies, resolved in eccentricity
        rate_model._ensure_R_eff()
        Z     = _Z_GWAD
        lft   = np.linspace(np.log(self.f[0]), np.log(self.f[-1]), n_tab)
        slices = t_ref != 0.0 and abs(gam - 0.6 * beta) > 1e-12
        eta   = _ETA_GWAD if slices else np.array([0.25])
        if t_ref != 0.0:
            # x0 = ln(f_0 / f_x) = x0_1 + sl ln Mc + dx(eta)
            fx1  = ecc.crossover_frequency(np.array([1.0, np.e]), t_ref, alpha, beta, gam, 0.25)
            sl   = -np.log(fx1[1] / fx1[0])
            dx   = -np.log(ecc.crossover_frequency(1.0, t_ref, alpha, beta, gam, eta) / fx1[0])
            x0_1 = np.log(f0 / fx1[0])
        nz, nX, nd = len(Z), len(X0), len(dg)
        zc    = np.arange(nz)[None, :]
        nu3   = np.empty((n_tab, len(A), n_e))
        for i, f in enumerate(np.exp(lft)):
            f_b   = f * (1.0 + Z) / 2.0
            Mc    = ((A[:, None] * _DL_SEC_GWAD[None, :]) /
                     (4.0 * (1.0 + Z[None, :]) * (2.0 * np.pi * f_b[None, :])**(2.0 / 3.0)))**0.6 / TSun
            tau   = residence_time(f_b[None, :], Mc, Z[None, :]) / YEAR_IN_SEC
            d     = np.log(f_b / f0)
            fd    = np.clip((d - dg[0]) / (dg[1] - dg[0]), 0.0, nd - 1.0001)
            jd    = fd.astype(np.intp); td = fd - jd
            Tz    = Tab[:, jd] * (1.0 - td)[None, :, None] + Tab[:, jd + 1] * td[None, :, None]   # (n_X, n_z, n_e)
            vol   = (_DV_GWAD * _W_Z_GWAD * (d >= dg[0]))[None, :]
            if t_ref == 0.0:
                nu3[i] = (rate_model.R_eff_eval(Mc, Z) * 0.6 * tau * vol) @ Tz[0]
                continue
            xb = x0_1 + sl * np.log(np.clip(Mc, 1e-30, 1e30))
            if slices:
                flat, tw = rate_model.R_eta_mc_weights(Mc)
            G = np.zeros(Mc.shape); x0e = np.zeros(Mc.shape)
            for k in range(len(eta)):
                Rk  = rate_model.R_eta_slice(k, flat, tw) if slices else rate_model.R_eff_eval(Mc, Z)
                x0  = xb + dx[k]
                Rk  = Rk / (1.0 + np.where(x0 < X0[-1], np.exp(-kap * (np.maximum(x0, -200.0) + d[None, :])), 0.0))
                G  += Rk; x0e += Rk * x0
            x0e = np.where(G > 0, x0e / np.where(G > 0, G, 1.0), X0[-1])
            fx  = np.clip((x0e - X0[0]) / (X0[1] - X0[0]), 0.0, nX - 1.0001)
            jx  = fx.astype(np.intp); tx = fx - jx
            C   = G * 0.6 * tau * vol
            Cx  = np.zeros((len(A), nX * nz))
            rows = np.arange(len(A))[:, None]
            Cx[rows, jx * nz + zc]       += C * (1.0 - tx)
            Cx[rows, (jx + 1) * nz + zc] += C * tx
            nu3[i] = Cx @ Tz.reshape(nX * nz, n_e)

        fi  = np.clip((np.log(self.f) - lft[0]) / (lft[1] - lft[0]), 0.0, n_tab - 1.0001)
        i0  = fi.astype(np.intp); t = (fi - i0)[:, None, None]
        l3  = np.log(np.maximum(nu3, 1e-300))
        nu3 = np.exp(l3[i0] * (1.0 - t) + l3[i0 + 1] * t)                      # (n_q, n_A, n_e)

        n_q      = len(fT)
        self.W   = Wf.reshape(n_q * n_e, n_modes)
        self.m   = (nu3 * dlnA * dlnf[:, None, None]).transpose(0, 2, 1).reshape(n_q * n_e, len(A))
        self.lx  = np.repeat(np.log(_PREF) + 2 * lnA[None, :] - 2 * np.log(self.f)[:, None], n_e, axis=0)
        self.dlx = 2 * dlnA
        keep     = (self.W.max(axis=1) > 1e-12) & (self.m.sum(axis=1) > 0)
        self.W, self.m, self.lx = self.W[keep], self.m[keep], self.lx[keep]

        lW  = np.log(np.maximum(self.W, 1e-300))
        self.lnx = np.linspace(self.lx.min() - 12.0, self.lx.max() + lW.max() + self.dlx, n_x)
        dlnx = self.lnx[1] - self.lnx[0]
        box  = max(int(round(self.dlx / dlnx)), 1)
        self.nu = np.zeros((n_modes, n_x))
        for k in range(n_modes):
            ok  = self.W[:, k] > 1e-12
            pos = (self.lx[ok] + lW[ok, k][:, None] - self.lnx[0]) / dlnx
            mm  = np.where(pos >= 0, self.m[ok], 0.0).ravel()
            pos = np.clip(pos.ravel(), 0.0, n_x - 1.0001)
            j   = pos.astype(np.intp); t = pos - j
            h   = np.bincount(j, mm * (1.0 - t), n_x) + np.bincount(j + 1, mm * t, n_x + 1)[:n_x]
            self.nu[k] = np.convolve(h, np.ones(box) / box, mode='same') / dlnx


def free_spectrum(pta_data_dir, n_modes, T_obs, n_fine=4000):
    """Grid L of log10(sigma) and the normalised posterior density P[k] of every mode on it."""
    d      = Path(pta_data_dir)
    prob   = np.load(d / 'density.npy')[0]
    L10rho = np.load(d / 'log10rhogrid.npy')
    fNG    = np.load(d / 'freqs.npy')
    f_k    = np.arange(1, n_modes + 1) / T_obs
    L      = np.linspace(L10rho.min(), L10rho.max(), n_fine)
    P      = np.zeros((n_modes, n_fine))
    for j, fj in enumerate(fNG[:n_modes]):
        k = int(np.argmin(np.abs(f_k - fj)))
        p_raw = np.exp(prob[j])
        P[k]  = np.interp(L, L10rho, p_raw / np.trapezoid(p_raw, L10rho))
    return L, P


def shifted_pdfs(lnx, pnu, S, pdf, Sg, s):
    """dP/dS of S + s on the grid Sg for every shift s; shape (len(s), len(Sg))."""
    lpn = np.log(np.maximum(pnu, 1e-300))
    out = np.empty((len(s), len(Sg)))
    for i, si in enumerate(s):
        v   = Sg - si
        pd  = np.interp(v, S, pdf, left=0.0, right=0.0)
        hi  = v > S[-1]
        if hi.any():
            pd[hi] = np.exp(np.interp(np.log(v[hi]), lnx, lpn)) / v[hi]
        out[i] = pd
    return out


def shift_grid(S, pdf, S_top, n_s):
    """Shifts from zero to S_top, logarithmic from 1e-6 of the median of S."""
    c = np.cumsum(pdf)
    S_med = S[np.searchsorted(c, 0.5 * c[-1])]
    return np.concatenate([[0.0], np.logspace(np.log10(S_med) - 6.0, np.log10(S_top), n_s)])


def connected(W, lx, m, p, ls, dh):
    """
    ln{1 + p int dN [prod_k h_k - 1 - sum_k (h_k - 1)]} over the source types
    (W, lx, m), with h_k - 1 = dh[k] tabulated on ls[k] = ln s.
    """
    multi = (W > 1e-8).sum(axis=1) > 1
    W, lx, m = W[multi], lx[multi], m[multi]
    lW  = np.log(np.maximum(W, 1e-300))
    # cells where every mode responds linearly: the bracket is sum_{k<l} a_k a_l W_k W_l x^2
    a   = dh[:, 0] * np.exp(-ls[:, 0])
    big = lx + np.max(lW - ls[:, 0][None, :], axis=1)[:, None] > 0.0
    aW  = W * a[None, :]
    c2  = 0.5 * (aW.sum(axis=1)**2 - (aW**2).sum(axis=1))
    tot = np.sum(np.where(big, 0.0, m * np.exp(2.0 * lx)) * c2[:, None])
    it, ii = np.nonzero(big)
    lxb, mb = lx[it, ii], m[it, ii]
    lg = np.zeros(len(it)); sm = np.zeros(len(it))
    for k in range(W.shape[1]):
        sel = np.nonzero(W[it, k] > 1e-8)[0]
        lsk = lxb[sel] + lW[it[sel], k]
        d   = np.interp(lsk, ls[k], dh[k], right=-1.0)
        lo  = lsk < ls[k, 0]
        d[lo] = dh[k, 0] * np.exp(lsk[lo] - ls[k, 0])
        d   = np.maximum(d, -1.0 + 1e-15)
        lg[sel] += np.log1p(d); sm[sel] += d
    tot += np.sum(mb * (np.expm1(lg) - sm))
    return float(np.log1p(max(p * tot, -0.99)))


def joint_lnL(meas, p, L, P, n_s=160, full=False):
    """
    Log-likelihood of the population scaled by p against the per-mode
    posteriors P on the grid L.  Returns (independent, connected); their sum
    is ln Z.  With full=True the per-mode terms and the tables of h are
    returned as well.
    """
    lnx, n_modes = meas.lnx, meas.nu.shape[0]
    Sg   = 10.0**(2.0 * L)
    jac  = 2.0 * Sg * np.log(10.0) * (L[1] - L[0])
    lnH0 = np.empty(n_modes)
    ls   = np.empty((n_modes, n_s)); dh = np.empty((n_modes, n_s))
    for k in range(n_modes):
        S, pdf = variance_pdf(lnx, meas.nu[k], p)
        s      = shift_grid(S, pdf, Sg[-1], n_s)
        H      = shifted_pdfs(lnx, p * meas.nu[k], S, pdf, Sg, s) @ (P[k] * jac)
        lnH0[k] = np.log(H[0]) if H[0] > 0 else -np.inf
        ls[k], dh[k] = np.log(s[1:]), H[1:] / max(H[0], 1e-300) - 1.0
    conn = connected(meas.W, meas.lx, meas.m, p, ls, dh)
    if full:
        return lnH0, conn, ls, dh
    return float(np.sum(lnH0[np.isfinite(lnH0)])), conn


def loud_sources(meas, p, n_loud=3000.0):
    """
    Split for sampling: the n_loud sources on average with the largest share
    of any mode, as (expected number, cdf over cells, type and ln x of every
    cell), and the mean variance S_lo[k] of the rest.
    """
    m, lx = p * meas.m, meas.lx
    S_bar = (m * np.exp(lx)).sum(axis=1) @ meas.W
    score = lx + np.log(np.maximum((meas.W / S_bar).max(axis=1), 1e-300))[:, None]
    order = np.argsort(score, axis=None)[::-1]
    cum   = np.cumsum(m.ravel()[order])
    n     = min(int(np.searchsorted(cum, n_loud)) + 1, len(order))
    loud  = order[:n]
    quiet = np.ones(m.size, bool); quiet[loud] = False
    S_lo  = ((m * np.exp(lx)).ravel() * quiet).reshape(m.shape).sum(axis=1) @ meas.W
    return cum[n - 1], cum[:n] / cum[n - 1], loud // m.shape[1], lx.ravel()[loud], S_lo


def draw(meas, split, rng):
    """Types and x of the loud sources of one realisation."""
    lam, cdf, t_of, lx_l, _ = split
    j = np.searchsorted(cdf, rng.random(rng.poisson(lam)))
    return t_of[j], np.exp(lx_l[j] + (rng.random(len(j)) - 0.5) * meas.dlx)


def sample(meas, p, n_real, rng, n_loud=3000.0):
    """
    Variances S[i, k] of n_real realisations: the loud sources are drawn one
    by one with their footprints, the rest enter through their mean.
    """
    split = loud_sources(meas, p, n_loud)
    out   = np.empty((n_real, meas.W.shape[1]))
    for r in range(n_real):
        t, xs = draw(meas, split, rng)
        out[r] = split[4] + xs @ meas.W[t]
    return out
