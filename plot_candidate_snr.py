"""
plot_candidate_snr.py — detectability of the SMBHB candidates with SKA.

Usage
-----
    python plot_candidate_snr.py --env-chain env_exact.npz
    python plot_candidate_snr.py --figures forest --n-samples 200000
    python plot_candidate_snr.py --figures time --T-max 30 --n-T 24
"""

import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import ska_event_map as SEM
import ska_event_map_PSD as PSD
from gwadpy.merger_rates import ModelI
from candidates import build_candidates
from gwadpy.windows import R_MEAN_SQ

plt.rcParams.update({
    'text.usetex':    True,
    'font.family':    'serif',
    'font.serif':     ['Times', 'Times New Roman', 'DejaVu Serif'],
    'font.size':      25,
    'axes.labelsize': 28,
    'xtick.labelsize': 24,
    'ytick.labelsize': 24,
})

_T_SCAN  = PSD._SKA_T_SCAN_YR      # baseline of the digitised curve [yr]
_RHO_TH  = PSD._RHO_TH             # S/N required to call a source resolved
_SQRT_R2 = np.sqrt(R_MEAN_SQ)
YEAR_S   = 365.25 * 86400.0

# Candidates with no A_sampler: only the quoted sigma range is available.
_LOWER_LIMIT_ONLY = ('J1536',)     # M_tot is a lower limit -> SNR is a bound

_EDGE = 1.0 - 1e-12


def _csv_span(T_yr):
    """(f_lo, f_hi) of the digitised curve, floored at 1/T_obs."""
    return (max(SEM._CSV_FMIN, 1.0 / (T_yr * YEAR_S)) / _EDGE,
            SEM._CSV_FMAX * _EDGE)


# ── Threshold ─────────────────────────────────────────────────────────────────

def _pct(frac):
    """
    P(>thr) as a percentage, with a bound below the printing precision.
    """
    pc = 100.0 * float(frac)
    return r'$<0.1$\%' if pc < 0.05 else f'{pc:.1f}\\%'


def A_min_curve(f, model, env, T_yr, rate_scale=1.0, confusion=True,
                n_pulsars=PSD._N_PULSARS, cadence_days=PSD._CADENCE_D,
                n_iter=25, tol=1e-3):
    """
    S/N = 1 sensitivity amplitude at baseline T_yr, with GWB confusion.
    """
    f  = np.asarray(f, dtype=float)
    A0 = np.asarray(SEM.ska_amplitude_A(f, T_obs_yr=T_yr), dtype=float)

    if not confusion:
        return A0

    hc1  = np.asarray(SEM.ska_sensitivity_A_csv(f), dtype=float)
    coef = SEM._KAPPA * SEM._ARRAY_GAIN / float(n_pulsars)

    A_thr0 = _RHO_TH * A0
    A_thr  = A_thr0.copy()
    lgA, cum = SEM.confusion_cum_table(f, A_thr0, model, env)
    for _ in range(n_iter):
        h_c = SEM.hc_from_table(lgA, cum, A_thr, warn=False)
        with np.errstate(invalid='ignore', divide='ignore'):
            A_new = A_thr0 * np.sqrt(1.0 + coef * rate_scale * (h_c / hc1)**2)
        good  = np.isfinite(A_thr) & (A_thr > 0)
        rel   = (np.max(np.abs(A_new[good] - A_thr[good]) / A_thr[good])
                 if good.any() else 0.0)
        A_thr = A_new
        if rel < tol:
            break
    return A_thr / _RHO_TH


def _self_check(model, env, rate_scale):
    """
    A_min_curve is the S/N = 1 sensitivity; A_min_psd is the S/N = rho_th
    threshold.  They must therefore differ by exactly rho_th.
    """
    f_lo, f_hi = _csv_span(_T_SCAN)
    f = np.logspace(np.log10(f_lo), np.log10(f_hi), 12)
    a = A_min_curve(f, model, env, _T_SCAN, rate_scale=rate_scale) * _RHO_TH
    b = PSD.A_min_psd(f, model, env, rate_scale=rate_scale, verbose=False)
    dev = np.nanmax(np.abs(a / b - 1.0))
    print(f"  self-check: rho_th x A_min_curve vs A_min_psd at "
          f"T={_T_SCAN:g} yr: max deviation {dev:.2e}")
    if dev > 1e-6:
        raise SystemExit("A_min_curve disagrees with A_min_psd -- "
                         "the T-scaling refactor is wrong.")


def _make_A_min_fn(model, env, T_yr, rate_scale, confusion, n_grid=64):
    """
    Build the confusion fixed point ONCE for this baseline, return an
    interpolator.  The fixed point is the only expensive step here, and it does
    not depend on which candidate is asking -- computing it per candidate made
    the time figure 7x slower than it needed to be.
    """
    f_lo, f_hi = _csv_span(T_yr)
    grid = np.logspace(np.log10(f_lo), np.log10(f_hi), n_grid)
    A_g  = A_min_curve(grid, model, env, T_yr, rate_scale, confusion)
    ok   = np.isfinite(A_g) & (A_g > 0)

    def _fn(f_query):
        f_query = np.asarray(f_query, dtype=float)
        out = np.full_like(f_query, np.nan)
        if not ok.any():
            return out
        inside = (f_query >= grid[ok][0]) & (f_query <= grid[ok][-1])
        out[inside] = 10.0**np.interp(np.log10(f_query[inside]),
                                      np.log10(grid[ok]), np.log10(A_g[ok]))
        return out
    return _fn


# ── Candidate amplitudes ──────────────────────────────────────────────────────

def _candidate_A(c, n, rng, fallback='loguniform'):
    """
    (f_arr, A_arr) for one candidate.

    f_arr is (n_harm,) and A_arr is (n, n_harm).  Circular candidates have
    n_harm = 1; OJ 287 carries its harmonic ladder.
    """
    if c.get('harmonics') is not None:
        f_arr, sig_arr, _ = c['harmonics']
        # sigma_n = A_n sqrt(<R^2>)/(4 pi f_n)  (candidates.sigma_from_A)
        A_arr = sig_arr * 4.0 * np.pi * f_arr / _SQRT_R2
        return np.asarray(f_arr), np.tile(A_arr, (n, 1))

    f = np.array([c['f_GW_obs']])
    if c.get('A_sampler') is not None:
        return f, np.asarray(c['A_sampler'](n, rng), dtype=float)[:, None]

    lo, hi = sorted([c['sigma_lo'], c['sigma_hi']])
    lo = max(lo, 1e-30)
    if fallback == 'loguniform':
        sig = 10.0**rng.uniform(np.log10(lo), np.log10(hi), size=n)
    else:
        sig = rng.uniform(lo, hi, size=n)
    return f, (sig * 4.0 * np.pi * f[0] / _SQRT_R2)[:, None]


def precompute(cands, n, rng, fallback='loguniform'):
    """
    Per candidate: (f_arr, A_arr), drawn once.
    """
    out = []
    for c in cands:
        out.append(_candidate_A(c, n, rng, fallback))
    return out


def snr_from(pre, A_min_fn):
    """SNR draws for one precomputed candidate.  NaN if outside the curve."""
    f_arr, A_arr = pre
    A_min = A_min_fn(f_arr)
    with np.errstate(invalid='ignore', divide='ignore'):
        snr_n = A_arr / A_min[None, :]
    if not np.isfinite(snr_n).any():
        return np.full(A_arr.shape[0], np.nan)
    # Harmonics outside the curve contribute nothing rather than poisoning the sum.
    return np.sqrt(np.nansum(snr_n**2, axis=1))


# ── Model from a chain ────────────────────────────────────────────────────────

def _model_from_chain(path, burnin_pct=20.0):
    """(base model with pbh=1, env dict, rate_scale) at a chain's MAP."""
    base = ModelI(a=8.95, b=1.4, sigma=0.47, pbh=1.0)
    if path is None:
        return base, {}, 1.0
    names, best = SEM._extract_map(path, burnin_pct)
    if names is None:
        raise SystemExit(f"could not read chain '{path}'")
    names = [str(x) for x in names]
    g = lambda k, d: (float(best[names.index(k)]) if k in names else d)
    env = ({'t_ref_yr': 10.0**g('log10_tref_yr', 6.0), 'alpha': g('alpha', 0.0),
            'beta': g('beta', 0.0), 'gamma': g('gamma', 0.0)}
           if 'log10_tref_yr' in names else {})
    return base, env, g('pbh', 1.0)


# ── Figures ───────────────────────────────────────────────────────────────────

_LEVELS = ((99.0, 0.9, 0.22), (95.0, 2.6, 0.42), (68.0, 6.2, 0.75))  # lvl, lw, alpha


def fig_forest(cands, snr, snr_noconf, out, thresh):
    """Nested 68/95/99% SNR bars, ordered by median."""
    order = sorted(range(len(cands)),
                   key=lambda i: (np.nanmedian(snr[i])
                                  if np.isfinite(snr[i]).any() else -np.inf))
    fig, ax = plt.subplots(figsize=(10.4, 0.86 * len(cands) + 2.7))

    for row, i in enumerate(order):
        s = snr[i][np.isfinite(snr[i])]
        col = cands[i]['color']
        if s.size == 0:
            ax.text(thresh, row, r'  outside the digitised band',
                    va='center', fontsize=21, color='0.45')
            continue
        for lvl, lw, alpha in _LEVELS:
            lo, hi = np.percentile(s, [50 - lvl / 2, 50 + lvl / 2])
            ax.plot([lo, hi], [row, row], color=col, lw=lw, alpha=alpha,
                    solid_capstyle='butt', zorder=3)
        med = np.median(s)
        ax.plot([med], [row], 'o', color='white', ms=5.4, mec=col, mew=1.6,
                zorder=5)
        # Confusion-free median: how much the background costs this candidate.
        sn = snr_noconf[i][np.isfinite(snr_noconf[i])]
        if sn.size:
            ax.plot([np.median(sn)], [row], '|', color=col, ms=11, mew=1.6,
                    alpha=0.85, zorder=4)
        frac = float(np.mean(s > thresh))
        ax.text(1.012, row, _pct(frac), transform=ax.get_yaxis_transform(),
                va='center', fontsize=23, color=col)
        if sn.size:
            ax.text(1.30, row, _pct(float(np.mean(sn > thresh))),
                    transform=ax.get_yaxis_transform(), va='center',
                    fontsize=23, color=col, alpha=0.55)

    ax.axvline(thresh, color='k', ls='--', lw=1.3, zorder=2)
    # Nudged just off the dashed line; the multiplier is a shift in log-x, so
    # it stays put regardless of the axis range.
    ax.text(thresh * 1.07, -0.88, f'  SNR $= {thresh:g}$', fontsize=23,
            va='bottom')
    ax.set_yticks(range(len(cands)))
    ax.set_yticklabels([cands[i]['name'] for i in order])
    ax.set_ylim(-1.0, len(cands) - 0.35)
    ax.set_xscale('log')
    fin    = [v[np.isfinite(v)] for v in snr if np.isfinite(v).any()]
    hi_all = max((np.percentile(v, 99.5) for v in fin), default=1e2)
    lo_all = min((np.percentile(v, 0.5)  for v in fin), default=1e-2)
    # Keep the threshold and its label comfortably inside the frame.
    lo = min(lo_all / 1.6, thresh / 4.0)
    ax.set_xlim(lo, hi_all * 2.5)
    ax.set_xlabel(r'SNR')
    ax.text(1.012, len(cands) - 0.35, r'$P(>\!$thr$)$',
            transform=ax.get_yaxis_transform(), fontsize=23, va='bottom')
    ax.text(1.30, len(cands) - 0.35, r'no conf.',
            transform=ax.get_yaxis_transform(), fontsize=23, va='bottom',
            alpha=0.55)
    ax.tick_params(which='both', direction='in', top=True)
    ax.grid(axis='x', alpha=0.25, lw=0.6)
    ax.set_axisbelow(True)

    handles = [Line2D([], [], color='0.35', lw=6.2, alpha=0.75, label=r'68\%'),
               Line2D([], [], color='0.35', lw=2.6, alpha=0.42, label=r'95\%'),
               Line2D([], [], color='0.35', lw=0.9, alpha=0.22, label=r'99\%')]
    # The '|' tick marking the confusion-free median is left unlabelled here --
    # it is explained in the caption instead.
    ax.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, 1.015),
              ncol=3, fontsize=23, frameon=False, handlelength=1.2,
              columnspacing=1.0)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"  -> {out}")


def fig_time(cands, T_grid, med, lo, hi, out, thresh):
    """SNR against observing baseline, 68% band per candidate."""
    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    for i, c in enumerate(cands):
        if not np.isfinite(med[i]).any():
            continue
        ax.fill_between(T_grid, lo[i], hi[i], color=c['color'], alpha=0.18, lw=0)
        ax.plot(T_grid, med[i], color=c['color'], lw=1.9,
                label=c['name'])
    ax.axhline(thresh, color='k', ls='--', lw=1.3)
    ax.text(T_grid[0], thresh * 1.12, f'SNR $= {thresh:g}$', fontsize=9.5)
    ax.set_xlabel(r'SKA observing baseline $T_{\rm obs}$ [yr]')
    ax.set_ylabel(r'SNR')
    ax.set_yscale('log')
    ax.set_xlim(T_grid[0], T_grid[-1])
    ax.tick_params(which='both', direction='in', top=True, right=True)
    ax.grid(alpha=0.25, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(fontsize=8.5, ncol=2, loc='upper left', frameon=True,
              edgecolor='black', fancybox=False, framealpha=0.95)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"  -> {out}")


def fig_budget(cands, model, env, rate_scale, T_yr, out):
    """Confusion share of the total noise PSD at each candidate frequency."""
    f = np.array([c['f_GW_obs'] for c in cands])
    A_c = _make_A_min_fn(model, env, T_yr, rate_scale, True)(f)
    A_0 = _make_A_min_fn(model, env, T_yr, rate_scale, False)(f)
    with np.errstate(invalid='ignore', divide='ignore'):
        infl  = A_c / A_0                      # threshold inflation
        share = 1.0 - 1.0 / infl**2            # S_GW / (S_GW + S_n)

    order = np.argsort(f)
    fig, ax = plt.subplots(figsize=(7.2, 0.62 * len(cands) + 1.9))
    for row, i in enumerate(order):
        if not np.isfinite(share[i]):
            ax.text(0.02, row, r'  outside the digitised band', va='center',
                    fontsize=8, color='0.45')
            continue
        ax.barh(row, 1.0 - share[i], color='0.72', edgecolor='k', lw=0.6,
                height=0.62, zorder=3)
        ax.barh(row, share[i], left=1.0 - share[i], color=cands[i]['color'],
                edgecolor='k', lw=0.6, height=0.62, zorder=3)
        ax.text(1.012, row, rf'$\times{infl[i]:.2f}$',
                transform=ax.get_yaxis_transform(), va='center', fontsize=9.5)

    ax.set_yticks(range(len(cands)))
    ax.set_yticklabels([cands[i]['name'] + '\n'
                        + rf"\footnotesize ${f[i]*1e9:.1f}$\,nHz"
                        for i in order])
    ax.set_ylim(-0.6, len(cands) - 0.4)
    ax.set_xlim(0, 1)
    ax.set_xlabel(r'share of the residual PSD at the candidate frequency')
    ax.text(1.012, len(cands) - 0.4, r'$A_{\rm min}$ infl.',
            transform=ax.get_yaxis_transform(), fontsize=9, va='bottom')
    ax.tick_params(which='both', direction='in', top=True)
    ax.legend(handles=[
        matplotlib.patches.Patch(facecolor='0.72', edgecolor='k',
                                 label='instrumental'),
        matplotlib.patches.Patch(facecolor='0.35', edgecolor='k',
                                 label='SMBHB confusion')],
        loc='lower center', bbox_to_anchor=(0.5, 1.02), ncol=2, fontsize=9,
        frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"  -> {out}")


# ── Driver ────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description='SKA detectability of the SMBHB candidates.')
    p.add_argument('--env-chain', default='env_exact.npz',
                   help='Chain whose MAP sets the confusion background. '
                        'Pass "none" for the bare curve with no confusion.')
    p.add_argument('--burnin-pct', type=float, default=20.0)
    p.add_argument('--figures', nargs='+',
                   default=['forest', 'time', 'budget'],
                   choices=['forest', 'time', 'budget'])
    p.add_argument('--n-samples', type=int, default=100_000,
                   help='Draws per candidate for the SNR distribution')
    p.add_argument('--T-obs', type=float, default=_T_SCAN,
                   help='Baseline [yr] for the forest and budget figures')
    p.add_argument('--T-min', type=float, default=3.0)
    p.add_argument('--T-max', type=float, default=30.0)
    p.add_argument('--n-T', type=int, default=20,
                   help='Baselines sampled for the time figure')
    p.add_argument('--snr-threshold', type=float, default=_RHO_TH,
                   help='Detection threshold drawn on the figures. Does not '
                        'change A_min, which the digitised curve fixes at 3.')
    p.add_argument('--no-confusion', action='store_true',
                   help='Bare instrumental threshold everywhere')
    p.add_argument('--fallback', default='loguniform',
                   choices=['loguniform', 'uniform'],
                   help='Prior on sigma for candidates lacking an A_sampler')
    p.add_argument('--prefix', default='candidate_snr',
                   help='Output filename prefix')
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()

    rng   = np.random.default_rng(args.seed)
    cands = build_candidates()
    chain = None if args.env_chain.lower() == 'none' else args.env_chain
    model, env, rate_scale = _model_from_chain(chain, args.burnin_pct)
    if args.no_confusion:
        rate_scale = 0.0
    print(f"\n  {len(cands)} candidates; rate_scale (p_BH) = {rate_scale:.4g}")
    _self_check(model, env, rate_scale)

    conf = not args.no_confusion

    if 'forest' in args.figures or 'time' in args.figures:
        pre = precompute(cands, args.n_samples, rng, args.fallback)
        fn  = _make_A_min_fn(model, env, args.T_obs, rate_scale, conf)
        fn0 = _make_A_min_fn(model, env, args.T_obs, rate_scale, False)
        snr  = [snr_from(p_, fn)  for p_ in pre]
        snr0 = [snr_from(p_, fn0) for p_ in pre]
        print(f"\n  SNR at T = {args.T_obs:g} yr"
              f"{' (no confusion)' if not conf else ''}:")
        print(f"    {'candidate':22s} {'median':>9} {'68% CI':>21} "
              f"{'P(>thr)':>9} {'no conf.':>9}")
        for c, s, s0 in zip(cands, snr, snr0):
            v = s[np.isfinite(s)]
            v0 = s0[np.isfinite(s0)]
            nm = c['name'].replace('\\,', ' ').replace('$', '')
            if v.size == 0:
                print(f"    {nm:22s} {'--':>9}   outside digitised band")
                continue
            q = np.percentile(v, [16, 50, 84])
            print(f"    {nm:22s} {q[1]:9.2f} "
                  f"[{q[0]:8.2f}, {q[2]:8.2f}] "
                  f"{100*np.mean(v > args.snr_threshold):8.2f}% "
                  f"{100*np.mean(v0 > args.snr_threshold):8.2f}%")

    if 'forest' in args.figures:
        fig_forest(cands, snr, snr0, f'{args.prefix}_forest.pdf',
                   args.snr_threshold)

    if 'time' in args.figures:
        T_grid = np.linspace(args.T_min, args.T_max, args.n_T)
        med = np.full((len(cands), args.n_T), np.nan)
        lo  = np.full_like(med, np.nan)
        hi  = np.full_like(med, np.nan)
        print(f"\n  time figure: {args.n_T} baselines "
              f"{args.T_min:g}-{args.T_max:g} yr ...")
        # Same draws at every baseline: the curves then vary only through
        # A_min(T), which is what makes them smooth.
        pre_t = precompute(cands, max(args.n_samples // 5, 5000), rng,
                           args.fallback)
        for j, T in enumerate(T_grid):
            fn = _make_A_min_fn(model, env, T, rate_scale, conf)
            for i in range(len(cands)):
                v = snr_from(pre_t[i], fn)
                v = v[np.isfinite(v)]
                if v.size:
                    lo[i, j], med[i, j], hi[i, j] = np.percentile(v, [16, 50, 84])
            print(f"      {j+1}/{args.n_T}", end='\r', flush=True)
        print(f"      {args.n_T}/{args.n_T}")
        fig_time(cands, T_grid, med, lo, hi, f'{args.prefix}_vs_time.pdf',
                 args.snr_threshold)

    if 'budget' in args.figures:
        fig_budget(cands, model, env, rate_scale, args.T_obs,
                   f'{args.prefix}_budget.pdf')


if __name__ == '__main__':
    main()
