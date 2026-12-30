"""
count_N_candidates.py — Posterior-predictive distribution of N(>A_cand, >f_cand).

Usage
-----
    python count_N_candidates.py env_exact.npz --gw-chain gw_exact.npz \\
        --burnin-pct 20 --n-subsample 5000 --output N_posterior.pdf
"""

import argparse
import os
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from gwadpy.gwad import _gwad_density
from gwadpy.merger_rates import ModelI
from gwadpy.windows import R_MEAN_SQ
from candidates import build_candidates

# ── Fixed ModelI params (match mcmc_fit defaults) ─────────────────────────────
_A_FIXED     = 8.95
_B_FIXED     = 1.4
_SIGMA_FIXED = 0.47

# ── Default integration limits ────────────────────────────────────────────────
_A_MAX        = 1e-9     # upper amplitude limit (well above any realistic source)
_F_MAX_FACTOR = 50.0     # integrate f from f_cand up to f_cand * this factor
_N_A          = 25       # A grid points (log-spaced)
_N_F          = 12       # f grid points (log-spaced)


# Chain colours, matched to plot_mcmc.py so the two figures agree
_C_ENV, _C_GW = 'C0', 'C2'


def _plain_log_label(v, _pos=None):
    """
    Tick label for a log axis: plain numbers at and above 0.1, powers below.
    """
    import numpy as _np
    if not _np.isfinite(v) or v <= 0:
        return ''
    e = _np.log10(v)
    is_decade = abs(e - round(e)) < 1e-6
    if v >= 0.1:
        return (rf'$10^{{{int(round(e))}}}$' if (is_decade and v >= 1e6)
                else f'{v:g}')
    # Below 0.1: the compact power form on decades, plain otherwise.
    return rf'$10^{{{int(round(e))}}}$' if is_decade else f'{v:g}'


def _fmt_N(x):
    """Readable N_bar: integers at/above 1, plain decimals below. No 1e+01."""
    if not np.isfinite(x) or x <= 0:
        return '0'
    if x >= 1:
        return f'{x:.0f}'
    d = int(np.ceil(-np.log10(x))) + 1
    return f'{x:.{min(d, 4)}f}'


def _powerlaw_integral(x, y):
    """Integral of y dx for y a power law of x between neighbouring points."""
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
    out = 0.0
    for x1, x2, y1, y2 in zip(x[:-1], x[1:], y[:-1], y[1:]):
        if y1 <= 0 or y2 <= 0:
            out += 0.5 * (y1 + y2) * (x2 - x1)
            continue
        s = np.log(y2 / y1) / np.log(x2 / x1)
        if abs(s + 1.0) < 1e-8:
            out += x1 * y1 * np.log(x2 / x1)
        else:
            out += (x2 * y2 - x1 * y1) / (s + 1.0)
    return out


def _N_above(A_min, f_min, base_model, pbh, env_params,
             f_max_factor=_F_MAX_FACTOR, n_A=_N_A, n_f=_N_F,
             f_band_hz=None):
    """
    Compute N(A > A_min, f > f_min) for one posterior sample.
    """
    A_grid = np.logspace(np.log10(A_min), np.log10(_A_MAX), n_A)
    if f_band_hz is None:
        f_lo, f_hi = f_min, f_min * f_max_factor
    else:
        f_lo = max(f_min - 0.5 * f_band_hz, 0.05 * f_min)
        f_hi = f_min + 0.5 * f_band_hz
    f_grid   = np.logspace(np.log10(f_lo), np.log10(f_hi), n_f)

    N_per_lnf = np.zeros(n_f)
    for i, f in enumerate(f_grid):
        dens = _gwad_density(A_grid, f, base_model, env_params)  # (n_A,)
        N_per_lnf[i] = _powerlaw_integral(A_grid, dens)             # integral dN/dA dA

    return _powerlaw_integral(f_grid, N_per_lnf / f_grid) * pbh     # integral ... d ln f


# ── Chain loading helper ──────────────────────────────────────────────────────

def _chain_n_strong(path, default=50):
    """n_strong recorded by mcmc_fit.py, or `default` for untagged chains."""
    try:
        d = np.load(path, allow_pickle=True)
        if 'n_strong' in d:
            return int(d['n_strong'])
    except Exception:
        pass
    return default


def _load_chain(path, burnin_pct, n_subsample, rng):
    """Load, burn-in, and subsample an MCMC chain. Returns (samples, param_names)."""
    data        = np.load(path, allow_pickle=True)
    chain_flat  = data['chain']
    param_names = (list(data['param_names']) if 'param_names' in data
                   else ['pbh', 'fref_nHz', 'alpha', 'beta'])
    n_total = len(chain_flat)
    burnin  = int(n_total * burnin_pct / 100.0)
    chain_flat = chain_flat[burnin:]
    lp = data['log_prob'][burnin:] if 'log_prob' in data else np.zeros(len(chain_flat))
    chain_flat = chain_flat[np.isfinite(lp)]
    idx = rng.choice(len(chain_flat),
                     size=min(n_subsample, len(chain_flat)), replace=False)
    print(f"  {path}: {n_total} total, {len(chain_flat)} after burn-in, "
          f"{len(idx)} subsampled.  params={param_names}")
    return chain_flat[idx], param_names


def _make_env_extractor(param_names):
    """Return a function (row) -> (pbh, env_dict) for this chain's format."""
    gw_only = (param_names == ['pbh'])
    new_fmt = 'log10_tref_yr' in param_names

    def _get(row, key, default):
        return float(row[param_names.index(key)]) if key in param_names else default

    def _extract(row):
        pbh = float(row[0])
        if gw_only:
            return pbh, {}
        elif new_fmt:
            t_ref_yr = 10.0 ** _get(row, 'log10_tref_yr', 6.0)
            return pbh, {'t_ref_yr': t_ref_yr,
                         'alpha':    _get(row, 'alpha', 0.0),
                         'beta':     _get(row, 'beta',  0.0),
                         'gamma':    _get(row, 'gamma', 0.0)}
        else:
            return pbh, {'f_ref':  _get(row, 'fref_nHz', 0.0) * 1e-9,
                         'alpha':  _get(row, 'alpha', 8/3),
                         'beta':   _get(row, 'beta',  5/8),
                         'gamma':  _get(row, 'gamma', 0.0)}
    return _extract


def _spectrum_band(samples, param_names, base_model, n_spec, n_strong, label,
                   rng):
    """
    Posterior band of the predicted sigma_0(f) spectrum for one chain.
    """
    import mcmc_fit as MF
    from gwadpy.sigma0 import _sigma2_mean

    extract = _make_env_extractor(param_names)
    idx = rng.choice(len(samples), size=min(n_spec, len(samples)),
                     replace=False)

    saved = MF.N_STRONG
    MF.N_STRONG = n_strong
    out, f_obs = [], None
    try:
        print(f"\n[{label}] spectra for {len(idx)} posterior samples "
              f"(n_strong={n_strong}) ...")
        for n, i in enumerate(idx):
            pbh, env = extract(samples[i])
            t_ref_yr = env.get('t_ref_yr', 0.0)
            sim = MF._get_sim(base_model, t_ref_yr,
                              env.get('alpha', 0.0),
                              beta=env.get('beta', 0.0),
                              gamma=env.get('gamma', 0.0))
            f_obs = sim.f_obs
            # sigma_0^2 scales linearly with the rate, i.e. with pbh
            out.append(np.sqrt(np.maximum(pbh * _sigma2_mean(sim), 1e-120)))
            if (n + 1) % 25 == 0:
                print(f"      {n+1}/{len(idx)}", end='\r', flush=True)
    finally:
        MF.N_STRONG = saved
    print(f"      {len(idx)}/{len(idx)}")
    return f_obs, np.array(out)


def _f_band_hz(args):
    """Fourier-bin width 1/T_obs in Hz, or None when counting all f > f_cand."""
    T = getattr(args, 'f_band_T_obs', 0.0) or 0.0
    return None if T <= 0 else 1.0 / (T * 365.25 * 86400.0)


def _run_chain(samples, param_names, cands, base_model, args, rng, label):
    """Evaluate N_bar for all candidates across all samples of one chain."""
    n_samples = len(samples)
    extract_env = _make_env_extractor(param_names)

    # Draw A_min samples (one per MCMC row) for candidates with A_sampler
    A_mins = {}
    for c in cands:
        sampler = c.get('A_sampler')
        if sampler is not None:
            A_mins[c['name']] = sampler(n_samples, rng)
        else:
            A_mins[c['name']] = np.full(n_samples, c['A_min'])

    def _worker(j):
        row = samples[j]
        pbh, env = extract_env(row)
        out = {}
        for c in cands:
            A_min = float(A_mins[c['name']][j])
            out[c['name']] = _N_above(A_min, c['f_GW_obs'], base_model, pbh, env,
                                      f_max_factor=args.f_max_factor,
                                      n_A=args.n_A, n_f=args.n_f,
                                      f_band_hz=_f_band_hz(args))
        return out

    N_results = {c['name']: np.empty(n_samples) for c in cands}
    print(f"\n[{label}] Computing N_bar for {len(cands)} candidates "
          f"x {n_samples} samples ({args.n_workers} threads) ...")

    with ThreadPoolExecutor(max_workers=args.n_workers) as pool:
        for j, res in enumerate(pool.map(_worker, range(n_samples), chunksize=50)):
            for name, N in res.items():
                N_results[name][j] = N
            if (j + 1) % 2000 == 0 or j + 1 == n_samples:
                print(f"  {j+1:>7d}/{n_samples}", flush=True)

    # Print summary
    for c in cands:
        N_arr  = N_results[c['name']]
        med    = np.median(N_arr)
        p_zero = np.mean(np.exp(-N_arr))
        print(f"  {c['name']:20s}  median N_bar = {med:.3e}   "
              f"P(count=0|data) = {p_zero:.3f}")

    return N_results


def main():
    p = argparse.ArgumentParser(
        description='Posterior-predictive N(>A_cand, >f_cand) for SMBHB candidates.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument('chain',          nargs='?', default='env_exact.npz',
                   help='Path to env MCMC chain .npz file')
    p.add_argument('--gw-chain',     default='gw_exact.npz',
                   help='Path to GW-only MCMC chain .npz file (set "none" to skip)')
    p.add_argument('--burnin-pct',   type=float, default=20.0,
                   help='Fraction of chain to discard as burn-in [%%]')
    p.add_argument('--n-subsample',  type=int,   default=5000,
                   help='Random subset of posterior samples to evaluate per chain')
    p.add_argument('--output',       default='N_candidates_posterior.pdf')
    p.add_argument('--spectra-output', default=None,
                   help='Also write a diagnostic plot of the sigma_0(f) '
                        'spectrum implied by each chain, for comparison')
    p.add_argument('--n-spectra',    type=int,   default=150,
                   help='Posterior samples per chain for the spectrum plot')
    p.add_argument('--pta-data-dir', default='30f_fs{hd}_ceffyl',
                   help='NANOGrav free-spectrum directory, overlaid on the '
                        'spectrum diagnostic')
    p.add_argument('--y-decades',    type=float, default=3.0,
                   help='Decades of PDF shown below the peak on the log y-axis')
    p.add_argument('--f-max-factor', type=float, default=_F_MAX_FACTOR,
                   help='Integrate f up to f_cand * this factor')
    p.add_argument('--f-band-T-obs', type=float, default=0.0,
                   help='If > 0, count sources in the single Fourier bin '
                        'f_cand +/- 1/(2 T_obs) with T_obs in years, instead '
                        'of everything above f_cand')
    p.add_argument('--n-A',          type=int,   default=_N_A,
                   help='Number of amplitude grid points')
    p.add_argument('--n-f',          type=int,   default=_N_F,
                   help='Number of frequency grid points')
    p.add_argument('--n-workers',    type=int,   default=os.cpu_count(),
                   help='Number of parallel threads')
    args = p.parse_args()

    rng = np.random.default_rng(42)

    # ── Build base ModelI once (pbh=1, loads from cache) ─────────────────────
    print("Loading ModelI rate grid (pbh=1) ...")
    base_model = ModelI(a=_A_FIXED, b=_B_FIXED, sigma=_SIGMA_FIXED, pbh=1.0)
    print("Done.\n")

    # ── Candidate selection ──────────────────────────────────────────────────
    _KEEP = {'Mrk\\,501', 'MCG$+$11-11-032', '3C\\,66B'}
    cands_all = build_candidates()
    cands = [c for c in cands_all if c['name'] in _KEEP]
    for c in cands:
        f = c['f_GW_obs']
        c['A_min'] = c['sigma_hi'] * 4.0 * np.pi * f / np.sqrt(R_MEAN_SQ)

    # ── Load chains ──────────────────────────────────────────────────────────
    print("Loading env chain:")
    env_samples, env_names = _load_chain(args.chain, args.burnin_pct,
                                         args.n_subsample, rng)
    has_gw = (args.gw_chain.lower() != 'none'
              and os.path.isfile(args.gw_chain))
    if has_gw:
        print("Loading GW-only chain:")
        gw_samples, gw_names = _load_chain(args.gw_chain, args.burnin_pct,
                                            args.n_subsample, rng)

    # ── Run the chains ───────────────────────────────────────────────────────
    env_results = _run_chain(env_samples, env_names, cands, base_model, args,
                             rng, 'GW+env')
    if has_gw:
        gw_results = _run_chain(gw_samples, gw_names, cands, base_model, args,
                                rng, 'GW-only')

    # ── Plot ──────────────────────────────────────────────────────────────────
    plt.rcParams.update({
        'text.usetex':  True,
        'font.family':  'serif',
        'font.size':      19,
        'axes.labelsize': 24,
        'xtick.labelsize': 21,
        'ytick.labelsize': 21,
    })

    n_c = len(cands)
    y_max_all = 0.0
    # sharey: one common density scale, so only the leftmost panel needs a
    # label and the panel heights are directly comparable.
    fig, axes = plt.subplots(1, n_c, figsize=(6.2 * n_c, 5.4), sharey=True)
    axes_flat = np.atleast_1d(axes)

    for ax, c in zip(axes_flat, cands):
        name = c['name']
        N_env = env_results[name]

        # Determine shared bin edges across both chains
        all_pos = N_env[N_env > 0]
        if has_gw:
            N_gw = gw_results[name]
            gw_pos = N_gw[N_gw > 0]
            if len(gw_pos) > 0:
                all_pos = np.concatenate([all_pos, gw_pos])

        if len(all_pos) < 2:
            continue

        # Track y-max for placing text labels
        y_max = 0.0

        # ── GW-only KDE (behind, shaded) ─────────────────────────────────
        if has_gw:
            med_gw    = np.median(N_gw)
            p_zero_gw = np.mean(np.exp(-N_gw))
            log_gw = np.log10(N_gw[N_gw > 0])
            if len(log_gw) > 10:
                kde_gw = gaussian_kde(log_gw, bw_method=0.15)
                x_kde  = np.linspace(log_gw.min(), log_gw.max(), 300)
                y_kde  = kde_gw(x_kde)
                y_max  = max(y_max, y_kde.max())
                ax.fill_between(10**x_kde, 1e-30, y_kde, color='C2', alpha=0.3,
                                label='GW only')
                ax.plot(10**x_kde, y_kde, color='C2', lw=2.0, alpha=0.9)
                # Median line + inline label
                ax.axvline(med_gw, color='C2', lw=1.2, ls=':')

        # ── Env KDE (in front, shaded) ───────────────────────────────────
        med_env    = np.median(N_env)
        p_zero_env = np.mean(np.exp(-N_env))
        log_env = np.log10(N_env[N_env > 0])
        if len(log_env) > 10:
            kde_env = gaussian_kde(log_env, bw_method=0.15)
            x_kde   = np.linspace(log_env.min(), log_env.max(), 300)
            y_kde   = kde_env(x_kde)
            y_max   = max(y_max, y_kde.max())
            ax.fill_between(10**x_kde, 1e-30, y_kde, color=_C_ENV, alpha=0.3,
                            label=r'GW$+$env')
            ax.plot(10**x_kde, y_kde, color=_C_ENV, lw=2.0, alpha=0.9)
            # Median line + inline label
            ax.axvline(med_env, color=_C_ENV, lw=1.2, ls=':')

        # ── N=1 reference line ───────────────────────────────────────────
        ax.axvline(1.0, color='k', lw=1.5, ls='--')

        # ── Vertical labels alongside each line, so the dashed/dotted lines
        _yf = 0.42
        _span   = float(np.log10(all_pos.max()) - np.log10(all_pos.min()))
        _dx_min = 0.075 * max(_span, 1.0)
        _placed = []                       # (log10 x, y fraction) already drawn

        def _place(x, txt, col, size):
            lx, level = np.log10(x), 0
            while any(abs(lx - px) < _dx_min and lv == level
                      for px, lv in _placed):
                level += 1
            _placed.append((lx, level))
            y, va = (_yf, 'center') if level == 0 else (0.97 - 0.03 * (level - 1),
                                                        'top')
            ax.text(x, y, txt, color=col, fontsize=size,
                    transform=ax.get_xaxis_transform(),
                    rotation=90, ha='right', va=va)

        _place(1.0, r'$\bar{N}=1$', 'k', 17)
        med_labels = []
        if len(log_env) > 10:
            med_labels.append((med_env, _C_ENV))
        if has_gw and len(log_gw) > 10:
            med_labels.append((med_gw, _C_GW))
        for m, col in med_labels:
            _place(m, fr'$\tilde{{N}}={_fmt_N(m)}$', col, 16)

        ax.set_xscale('log')
        ax.set_yscale('log')
        # Plain numbers on the N_bar axis: 1, 10, 100 rather than 10^0, 10^1.
        from matplotlib.ticker import (LogLocator, FuncFormatter,
                                       NullFormatter)
        for _axis in (ax.xaxis, ax.yaxis):
            _axis.set_major_locator(LogLocator(base=10.0, numticks=20))
            _axis.set_major_formatter(FuncFormatter(_plain_log_label))
            _axis.set_minor_formatter(NullFormatter())
        ax.set_xlabel(
            r'$\bar{N}(>A_{*},\,f_{*}\pm 1/2T)$' if _f_band_hz(args) is not None
            else r'$\bar{N}(>A_{*},\,>f_{*})$', fontsize=24)
        if ax is axes_flat[0]:
            # gaussian_kde is built on log10(N) and evaluated on a log10 grid,
            # so the plotted density is per dex, not per unit N.
            ax.set_ylabel(r'${\rm d}P/{\rm d}\log_{10}\bar{N}$', fontsize=24)
        ax.tick_params(which='both', labelsize=21)
        y_max_all = max(y_max_all, y_max)

        # Caption: source name only.  The numbers go inside the frame.
        ax.set_title(fr'{name}', fontsize=24)

        # P(0) block, top right, colour-coded to match the curves
        rows = [(fr'$P(0) = {p_zero_env:.2f}$', _C_ENV)]
        if has_gw:
            rows.append((fr'$P(0) = {p_zero_gw:.2f}$', _C_GW))
        rows.insert(0, (fr'$f = {c["f_GW_obs"]*1e9:.1f}$\,nHz', 'k'))
        for j, (txt, col) in enumerate(rows):
            ax.text(0.97, 0.95 - 0.075 * j, txt, transform=ax.transAxes,
                    color=col, fontsize=17, ha='right', va='top')

        ax.legend(fontsize=17, loc='lower left')

    # One shared range, set from the largest peak across panels (sharey means
    # setting it on any single axis applies to all).
    if y_max_all > 0:
        axes_flat[0].set_ylim(bottom=y_max_all * 10**(-args.y_decades),
                              top=y_max_all * 3.0)

    plt.tight_layout()
    plt.savefig(args.output, dpi=200)
    plt.close()
    print(f"\nSaved -> {args.output}")

    # ── Diagnostic: predicted spectra ────────────────────────────────────────
    if args.spectra_output:
        runs = [(env_samples, env_names, args.chain, 'GW$+$env', _C_ENV)]
        if has_gw:
            runs.append((gw_samples, gw_names, args.gw_chain,
                         'GW only', _C_GW))

        fig2, ax2 = plt.subplots(figsize=(7.5, 5.5))

        # NANOGrav free spectrum: 68/95% of the per-frequency posteriors
        try:
            dd = Path(args.pta_data_dir)
            prob = np.exp(np.load(dd / 'density.npy')[0])
            L10  = np.load(dd / 'log10rhogrid.npy')
            fNG  = np.load(dd / 'freqs.npy')
            qs = []
            for j in range(len(fNG)):
                pj = prob[j] / np.trapezoid(prob[j], L10)
                cdf = np.cumsum(pj) / np.sum(pj)
                qs.append(np.interp([0.025, 0.5, 0.975], cdf, L10))
            qs = np.array(qs)
            ax2.fill_between(fNG, 10**qs[:, 0], 10**qs[:, 2], color='0.6',
                             alpha=0.35, zorder=1, label=r'NANOGrav 15yr (95\%)')
            ax2.plot(fNG, 10**qs[:, 1], color='0.35', lw=1.2, zorder=2)
        except Exception as e:
            print(f"  (could not overlay PTA data: {e})")

        for smp, nms, path, lbl, col in runs:
            n_st = _chain_n_strong(path)
            f_obs, sig = _spectrum_band(smp, nms, base_model,
                                        args.n_spectra, n_st, lbl, rng)
            lo, med, hi = np.percentile(sig, [2.5, 50, 97.5], axis=0)
            ax2.fill_between(f_obs, lo, hi, color=col, alpha=0.25, zorder=3)
            ax2.plot(f_obs, med, color=col, lw=2.0, zorder=4, label=lbl)

        ax2.set_xscale('log'); ax2.set_yscale('log')
        ax2.set_xlabel(r'$f\;[{\rm Hz}]$')
        ax2.set_ylabel(r'$\sigma_0\;[{\rm s}]$')
        ax2.set_title('Predicted spectra (diagnostic)', fontsize=15)
        ax2.legend(fontsize=11)
        plt.tight_layout()
        plt.savefig(args.spectra_output, dpi=200)
        plt.close()
        print(f"Saved -> {args.spectra_output}")


if __name__ == '__main__':
    main()
