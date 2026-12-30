"""
Distribution of the timing-residual variance from a Fourier transform.

source_measure   — expected number of sources per unit ln x in each mode (p_BH = 1).
variance_pdf     — PDF of the variance for a given p_BH.
likelihood       — overlap with the free-spectrum posteriors.
loudest_pdf      — distribution of the loudest source in a mode.
rest_pdf         — PDF of the variance from all other sources given the loudest.
n_detectable     — expected number of sources above a detection threshold.
with_inclination — source measure with the inclination of every binary kept.

Top-hat window only.
"""

from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss

from .gwad import _gwad_density

_PREF = 1.0 / (30.0 * np.pi**2)


def _below(lnx, lnx_cut):
    """Fraction of each ln x cell below lnx_cut."""
    dlnx = lnx[1] - lnx[0]
    return np.clip((lnx_cut - lnx) / dlnx + 0.5, 0.0, 1.0)


def source_measure(rate_model, env_params, T_obs, n_modes, A=None, n_f=12, n_x=6000,
                   n_tab=None, A_det=None):
    """
    Returns (lnx, nu) with nu[k] = dN/dlnx in mode k for p_BH = 1, where
    x = A^2 / (30 pi^2 f^2) is the contribution of one source to the variance.

    The GWAD is tabulated at n_tab frequencies across the band and interpolated
    to the quadrature nodes of each mode.

    A_det : callable f [Hz] -> amplitude above which a source is individually
            detectable.  If given, returns (lnx, nu, nu_det) with nu_det the
            part of nu from detectable sources.
    """
    if A is None:
        A = np.logspace(-27, -9, 240)
    if n_tab is None:
        n_tab = 3 * n_modes + 4
    xi, wi = leggauss(n_f)
    lnA = np.log(A)
    f_k = np.arange(1, n_modes + 1) / T_obs
    f_lo, f_hi = f_k - 0.5 / T_obs, f_k + 0.5 / T_obs

    lnf_tab = np.linspace(np.log(f_lo[0]), np.log(f_hi[-1]), n_tab)
    lnD = np.array([np.log(np.maximum(_gwad_density(A, f, rate_model, env_params), 1e-300))
                    for f in np.exp(lnf_tab)])                      # (n_tab, n_A)
    lnD += np.log(0.5) + lnA[None, :]                               # ln dN/dlnx dlnf
    dlf = lnf_tab[1] - lnf_tab[0]

    lnx_min = np.log(_PREF) + 2 * lnA[0] - 2 * np.log(f_hi[-1])
    lnx_max = np.log(_PREF) + 2 * lnA[-1] - 2 * np.log(f_lo[0])
    lnx = np.linspace(lnx_min, lnx_max, n_x)
    nu  = np.zeros((n_modes, n_x))
    nu_det = np.zeros((n_modes, n_x)) if A_det is not None else None
    for k in range(n_modes):
        a, b = np.log(f_lo[k]), np.log(f_hi[k])
        for q in range(n_f):
            lf = 0.5 * (a + b) + 0.5 * (b - a) * xi[q]
            fi = min(max((lf - lnf_tab[0]) / dlf, 0.0), n_tab - 1.0001)
            i0 = int(fi); t = fi - i0
            row = lnD[i0] * (1.0 - t) + lnD[i0 + 1] * t
            lx  = np.log(_PREF) + 2 * lnA - 2 * lf
            dn  = 0.5 * (b - a) * wi[q] * np.exp(
                np.interp(lnx, lx, row, left=-np.inf, right=-np.inf))
            nu[k] += dn
            if A_det is not None:
                cut = np.log(_PREF) + 2 * np.log(A_det(np.exp(lf))) - 2 * lf
                nu_det[k] += dn * (1.0 - _below(lnx, cut))
    if A_det is not None:
        return lnx, nu, nu_det
    return lnx, nu


def with_inclination(lnx, nu, n=24):
    """
    Measure of x g(iota) in place of the inclination average x, with
    g = [(1 + c^2)^2 / 4 + c^2] / (4/5), c = cos(iota) uniform: the share of a
    source in the variance of an array of pulsars.  Works along the last axis.
    """
    xi, wi = leggauss(n)
    c   = 0.5 * (xi + 1.0)
    lg  = np.log(((1.0 + c**2)**2 / 4.0 + c**2) / 0.8)
    nu  = np.asarray(nu)
    out = np.zeros(nu.shape)
    flat, of = nu.reshape(-1, nu.shape[-1]), out.reshape(-1, nu.shape[-1])
    for r in range(flat.shape[0]):
        for q in range(n):
            of[r] += 0.5 * wi[q] * np.interp(lnx - lg[q], lnx, flat[r], left=0.0, right=0.0)
    return out


def n_detectable(rate_model, env_params, A_det, f_min, f_max, A=None, n_f=32):
    """Expected number of sources above A_det(f) between f_min and f_max for p_BH = 1."""
    if A is None:
        A = np.logspace(-18, -9, 600)
    lnA = np.log(A)
    xi, wi = leggauss(n_f)
    a, b = np.log(f_min), np.log(f_max)
    N = 0.0
    for q in range(n_f):
        f = np.exp(0.5 * (a + b) + 0.5 * (b - a) * xi[q])
        D = _gwad_density(A, f, rate_model, env_params) * A
        lo = np.log(A_det(f))
        g = np.linspace(max(lo, lnA[0]), lnA[-1], 400)
        N += 0.5 * (b - a) * wi[q] * np.trapezoid(
            np.exp(np.interp(g, lnA, np.log(np.maximum(D, 1e-300)))), g)
    return N


def loudest_pdf(lnx, nu, p=1.0):
    """dP/dlnx of the loudest source in one mode."""
    dlnx = lnx[1] - lnx[0]
    dn   = p * nu * dlnx
    N_gt = np.cumsum(dn[::-1])[::-1] - 0.5 * dn
    return p * nu * np.exp(-N_gt)


def rest_pdf(lnx, nu, lnx_max, p=1.0, **kw):
    """PDF of the variance from all sources below the loudest one, at lnx_max."""
    return variance_pdf(lnx, nu * _below(lnx, lnx_max), p, **kw)


def variance_pdf(lnx, nu, p=1.0, eps=1e-3, n_max=2**21):
    """
    PDF of the variance S for one mode with the rate scaled by p.

    Sources above x_cut, where their expected number is eps, are left out of the
    transform and enter as a single-source tail.  Sources below half a grid cell
    enter through their mean and variance.

    Returns (S, pdf): pdf is dP/dS on the grid S.
    """
    dlnx = lnx[1] - lnx[0]
    x    = np.exp(lnx)
    dn   = p * nu * dlnx                                  # sources per element
    N_gt = np.cumsum(dn[::-1])[::-1]                      # N(> x)
    if N_gt[0] <= 0:
        raise ValueError('empty source measure')

    i_cut = min(int(np.searchsorted(-N_gt, -eps)), len(x) - 1)
    x_cut = x[i_cut]
    i_one = min(int(np.searchsorted(-N_gt, -1.0)), len(x) - 1)
    core  = np.arange(len(x)) < i_cut
    mean  = np.sum((dn * x)[core])
    std   = np.sqrt(np.sum((dn * x**2)[core]))

    delta = min(x[i_one] / 8.0, std / 12.0)
    span  = mean + 12.0 * std + 1.5 * x_cut
    n     = int(2 ** np.ceil(np.log2(span / delta)))
    if n > n_max:
        n, delta = n_max, span / n_max
    weak  = core & (x < 0.5 * delta)
    mu_w  = np.sum((dn * x)[weak])
    var_w = np.sum((dn * x**2)[weak])

    # Fine elements are placed on the grid conserving their mean; where they are
    # wider than a cell the counts come from differences of N(>x) instead.
    j_sw  = int(np.ceil(1.0 / dlnx))
    x_sw  = (j_sw - 0.5) * delta
    s     = core & ~weak & (x < x_sw)
    pos   = x[s] / delta
    j     = np.floor(pos).astype(np.intp)
    t     = pos - j
    lam   = (np.bincount(j, dn[s] * (1.0 - t), minlength=n + 1)[:n]
             + np.bincount(j + 1, dn[s] * t, minlength=n + 2)[:n])
    j_top = min(int(x_cut / delta + 0.5), n - 1)
    if j_top > j_sw:
        edges = (np.arange(j_sw, j_top + 1) - 0.5) * delta
        edges[-1] = min(edges[-1], x_cut)
        lnN   = np.log(np.maximum(N_gt, 1e-300))
        N_e   = np.exp(np.interp(np.log(edges), lnx - 0.5 * dlnx, lnN))
        lam[j_sw:j_top] += N_e[:-1] - N_e[1:]

    w   = 2.0 * np.pi * np.arange(n // 2 + 1) / (n * delta)
    phi = np.exp(np.fft.rfft(lam) - lam.sum() - 0.5 * var_w * w**2)
    pmf = np.maximum(np.fft.irfft(phi, n), 0.0)
    S   = mu_w + delta * np.arange(n)
    pdf = pmf / delta * np.exp(-N_gt[i_cut])

    # single loud source on top of the typical sum
    S_med = S[np.searchsorted(np.cumsum(pmf), 0.5 * pmf.sum())]
    big   = S - S_med
    tail  = big > x_cut
    pdf[tail] += np.exp(np.interp(np.log(big[tail]), lnx, np.log(np.maximum(p * nu, 1e-300)))) / big[tail]
    return S, pdf


def pdf_log10_sigma(lnx, nu, p, L10, **kw):
    """dP/dlog10(sigma) on the grid L10, sigma = sqrt(S)."""
    S, pdf = variance_pdf(lnx, nu, p, **kw)
    Sg  = 10.0 ** (2.0 * np.asarray(L10))
    out = np.interp(Sg, S, pdf, left=0.0, right=0.0) * 2.0 * Sg * np.log(10.0)
    hi  = Sg > S[-1]
    if hi.any():                                           # beyond the grid: single-source tail
        out[hi] = (np.exp(np.interp(np.log(Sg[hi]), lnx, np.log(np.maximum(p * nu, 1e-300))))
                   * 2.0 * np.log(10.0))
    return out


def likelihood(lnx, nu, p, pta_data_dir, T_obs, mode='tail', n_fine=4000, nu_det=None):
    """
    Per-mode and total log-likelihood against free-spectrum posteriors.

    mode   : 'tail' uses the full distribution, 'lognormal' a Gaussian in
             log10(sigma) with its mean and width, 'delta' a delta function at
             the mean variance.
    nu_det : detectable part of nu from source_measure.  If given, the
             likelihood is for the free spectrum together with no individual
             detection in the fitted modes.
    """
    d      = Path(pta_data_dir)
    prob   = np.load(d / 'density.npy')[0]
    L10rho = np.load(d / 'log10rhogrid.npy')
    fNG    = np.load(d / 'freqs.npy')
    n_modes = nu.shape[0]
    f_k    = np.arange(1, n_modes + 1) / T_obs
    L      = np.linspace(L10rho.min(), L10rho.max(), n_fine)
    dlnx   = lnx[1] - lnx[0]
    out    = np.full(n_modes, np.nan)
    if nu_det is not None:
        N_det = p * nu_det.sum(axis=1) * dlnx
        nu    = np.maximum(nu - nu_det, 0.0)
    for j, fj in enumerate(fNG[:n_modes]):
        k = int(np.argmin(np.abs(f_k - fj)))
        p_raw = np.exp(prob[j])
        norm  = np.trapezoid(p_raw, L10rho)
        if norm <= 0:
            continue
        p_dat = np.interp(L, L10rho, p_raw / norm)
        if mode == 'delta':
            s0 = 0.5 * np.log10(p * np.sum(nu[k] * np.exp(lnx)) * dlnx)
            Lk = float(np.interp(s0, L, p_dat, left=0.0, right=0.0))
        elif mode == 'lognormal':
            S, pdf = variance_pdf(lnx, nu[k], p)
            w  = pdf * (S[1] - S[0])
            ls = 0.5 * np.log10(np.maximum(S, 1e-300))
            mu = np.sum(w * ls) / np.sum(w)
            sd = np.sqrt(np.sum(w * (ls - mu)**2) / np.sum(w))
            Lm = np.linspace(mu - 8 * sd, mu + 8 * sd, n_fine)
            g  = np.exp(-0.5 * ((Lm - mu) / sd)**2) / (sd * np.sqrt(2 * np.pi))
            Lk = np.trapezoid(g * np.interp(Lm, L10rho, p_raw / norm, left=0.0, right=0.0), Lm)
        else:
            Lk = np.trapezoid(pdf_log10_sigma(lnx, nu[k], p, L) * p_dat, L)
        out[k] = np.log(Lk) if Lk > 0 else -np.inf
        if nu_det is not None:
            out[k] -= N_det[k]
    return out, float(np.sum(out[np.isfinite(out)]))
