"""
mcmc_fit.py — fit of the SMBH binary population to PTA free-spectrum posteriors.

Samples the binary fraction pbh and the environmental hardening parameters
(log10_tref_yr, alpha, beta, gamma) with emcee.  The distribution of the
spectrum comes from a Fourier transform (--method fourier, the default), from
the joint distribution of the modes with source footprints (--method correlated)
or from Monte Carlo realisations (--method montecarlo).  --ecc adds the mean
eccentricity as a parameter.

Usage
-----
    python mcmc_fit.py --pta-data-dir './30f_fs{hd}_ceffyl' \\
        --nwalkers 16 --nsteps 2000 --nburn 200 --parallel \\
        --output chain.npz modelI --a 8.95 --b 1.4 --sigma 0.47

    # GW-driven binaries only (one parameter, pbh)
    python mcmc_fit.py --pta-data-dir './30f_fs{hd}_ceffyl' --gw-only \\
        --output chain_gw.npz modelI

    # Footprints and correlations between the modes, with eccentricity
    python mcmc_fit.py --pta-data-dir './30f_fs{hd}_ceffyl' --method correlated --ecc \\
        --parallel --output chain_ecc.npz modelI

    # Resume from a checkpoint
    python mcmc_fit.py ... --resume chain.npz
"""

import argparse
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import emcee

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from gwadpy.constants import YEAR_IN_SEC
from gwadpy.merger_rates import ModelI, ModelISC, ModelII
from gwadpy.gwad import _gwad_density
from gwadpy.windows import WINDOWS
from gwadpy.simulator import GlobalResidualsSimulator
from gwadpy.analysis import compute_sigma0_likelihood
from gwadpy import fourier, correlated

# ── Fixed simulation parameters ───────────────────────────────────────────────
T_OBS          = 16.0 * YEAR_IN_SEC
N_MODES        = 14
LIKE_MODE      = 'tail'   # 'tail' | 'lognormal'; 'delta' is n_strong = 0
METHOD         = 'fourier'   # 'fourier' | 'correlated' | 'montecarlo'
FOOTPRINT      = {}          # footprint of a source over the modes, for 'correlated'
_FS            = {}
ECC            = False       # sample the mean eccentricity at ECC_F0 as the last parameter
ECC_F0         = 2e-9
N_STRONG       = 50
A_COMMON       = np.logspace(-27, -9, 206)
SOURCE_F_EDGES = np.linspace(1e-10, 100e-9, 104)

WINDOW         = WINDOWS['tophat']

# ── Prior bounds (uniform) ────────────────────────────────────────────────────
_PRIOR = {
    'pbh':            (0.0,   1.0),
    'log10_tref_yr':  (0.0,  12.0),
    'alpha':          (-2, 2),
    'beta':           (-2, 2),
    'gamma':          (-1,  1),
    'ecc':            (0.0, 0.95),
}


def _get_sim(base_model, t_ref_yr, alpha, beta=0.0, gamma=0.0):
    """Build a GlobalResidualsSimulator and precompute bin stats."""
    import io, contextlib
    env = {'t_ref_yr': t_ref_yr, 'alpha': alpha, 'beta': beta, 'gamma': gamma}
    sim = GlobalResidualsSimulator(
        gwad_model     = base_model,
        env_params     = env,
        T_obs          = T_OBS,
        n_modes        = N_MODES,
        source_f_edges = SOURCE_F_EDGES,
        A_common       = A_COMMON,
        window_fn      = WINDOW,
        cache_dir      = None,
    )
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        sim.precompute_bin_stats(n_strong=N_STRONG)
    msg = buf.getvalue().strip()
    if 'done (' in msg:
        print(f"  bin stats rebuilt: log10_tref_yr={np.log10(t_ref_yr):.2f} α={alpha:.3f}  {msg.split('done ')[-1]}",
              flush=True)
    return sim


# ── p_BH-only scan (GW-only, no MCMC) ────────────────────────────────────────

def _run_pbh_scan(args, base_model):
    """1-D p_BH scan with env hardening fixed to zero."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    like = 'delta' if N_STRONG == 0 else LIKE_MODE
    if METHOD == 'fourier':
        lnx, nu = fourier.source_measure(base_model, {}, T_OBS, N_MODES)
    else:
        sim = GlobalResidualsSimulator(
            gwad_model     = base_model,
            env_params     = {},
            T_obs          = T_OBS,
            n_modes        = N_MODES,
            source_f_edges = SOURCE_F_EDGES,
            A_common       = A_COMMON,
            window_fn      = WINDOW,
        )
        sim.precompute_bin_stats(n_strong=N_STRONG)

    pbh_grid = np.geomspace(args.pbh_min, args.pbh_max, args.n_pbh)
    lnL      = np.zeros(len(pbh_grid))
    rng      = np.random.default_rng(args.seed)

    rate_tag = 'SC' if (args.model == 'modelI' and args.sc) else 'EPS'
    print(f"\nScanning p_BH over {args.n_pbh} points "
          f"[{args.pbh_min:.3f}, {args.pbh_max:.3f}]  ({rate_tag}, GW-only) ...")
    for i, pbh in enumerate(pbh_grid):
        if METHOD == 'fourier':
            _, lnL[i] = fourier.likelihood(lnx, nu, pbh, args.pta_data_dir, T_OBS, mode=like)
        else:
            _, lnL[i] = compute_sigma0_likelihood(
                sim, args.n_real, args.pta_data_dir,
                pbh_scale=pbh, rng=rng, mode=LIKE_MODE,
            )
        print(f"  p_BH = {pbh:.4f}  →  ln L = {lnL[i]:.3f}")

    ibest    = int(np.argmax(lnL))
    pbh_best = pbh_grid[ibest]
    print(f"\n  Best-fit p_BH = {pbh_best:.4f}  (ln L = {lnL[ibest]:.3f})")

    # ── Write it out as a chain, so the plotting scripts can consume it ──────
    n_draw = int(args.scan_chain_samples)
    if n_draw > 0:
        fine = np.linspace(pbh_grid[0], pbh_grid[-1], 20001)
        lf   = np.interp(fine, pbh_grid, lnL)
        w    = np.exp(lf - lf.max())
        cdf  = np.cumsum(w); cdf /= cdf[-1]
        # Warn if the scan window clips the posterior: the tails must be dead.
        if w[0] > 1e-3 or w[-1] > 1e-3:
            print(f"  WARNING: posterior is not contained in "
                  f"[{pbh_grid[0]:.3g}, {pbh_grid[-1]:.3g}] "
                  f"(edge weights {w[0]:.2e}, {w[-1]:.2e}); widen --pbh-min/max.")
        draws = np.interp(rng.random(n_draw), cdf, fine)
        chain = draws.reshape(-1, 1)
        lp    = np.interp(draws, pbh_grid, lnL)
        q = np.percentile(draws, [16, 50, 84])
        print(f"  p_BH posterior: {q[1]:.4f} +{q[2]-q[1]:.4f} -{q[1]-q[0]:.4f} "
              f"(median, 68%)")
        np.savez(out_npz := Path(args.output).with_suffix('.npz'),
                 chain=chain, log_prob=lp, param_names=np.array(['pbh']),
                 likelihood=LIKE_MODE, n_strong=N_STRONG, n_real=args.n_real,
                 nwalkers=1, pbh_grid=pbh_grid, lnL=lnL, pbh_best=pbh_best)
        print(f"  Chain ({n_draw} samples drawn from the 1-D posterior) "
              f"saved → {out_npz}")
    else:
        out_npz = Path(args.output).with_suffix('.npz')
        np.savez(out_npz, pbh_grid=pbh_grid, lnL=lnL, pbh_best=pbh_best)
        print(f"  Data saved → {out_npz}")

    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(pbh_grid, lnL, 'o-', color='C2', ms=4)
    ax.axvline(pbh_best, color='C2', lw=1.2, ls='--',
               label=rf'Best $p_{{\rm BH}}={pbh_best:.3f}$')
    ax.set(xscale='log',
           xlabel=r'$p_{\rm BH}$',
           ylabel=r'$\ln L_{\rm total}$',
           title=rf'GW-only $p_{{\rm BH}}$ scan ({rate_tag})')
    ax.legend(frameon=True, fancybox=False, edgecolor='black')
    plt.tight_layout()
    out_pdf = Path(args.output).with_suffix('.pdf')
    plt.savefig(out_pdf)
    plt.close()
    print(f"  Plot saved  → {out_pdf}")


# ── Log-probability ───────────────────────────────────────────────────────────

def log_prob(theta, base_model, pta_data_dir, n_real,
             fixed_gamma=None, gw_only=False, fixed_sim=None):
    theta = list(theta)
    ecc = 0.0
    if ECC:
        ecc = theta.pop()
        lo, hi = _PRIOR['ecc']
        if not (lo < ecc < hi):
            return -np.inf
    if gw_only:
        pbh,  = theta
        log10_tref_yr, alpha, beta, gamma = 0.0, 0.0, 0.0, 0.0
        active_keys = ['pbh']
    elif fixed_gamma is not None:
        pbh, log10_tref_yr, alpha, beta = theta
        gamma = fixed_gamma
        active_keys = ['pbh', 'log10_tref_yr', 'alpha', 'beta']
    else:
        pbh, log10_tref_yr, alpha, beta, gamma = theta
        active_keys = ['pbh', 'log10_tref_yr', 'alpha', 'beta', 'gamma']
    for val, key in zip(theta, active_keys):
        lo, hi = _PRIOR[key]
        if not (lo < val < hi):
            return -np.inf

    try:
        t_ref_yr = 10.0**log10_tref_yr if log10_tref_yr != 0.0 else 0.0
        if METHOD == 'correlated':
            env = {'t_ref_yr': t_ref_yr, 'alpha': alpha, 'beta': beta, 'gamma': gamma}
            if ECC:
                env.update(ecc_mean=ecc, ecc_f0=ECC_F0)
            if pta_data_dir not in _FS:
                _FS[pta_data_dir] = correlated.free_spectrum(pta_data_dir, N_MODES, T_OBS)
            build = correlated.eccentric_measure if ECC else correlated.leaky_measure
            meas  = build(base_model, env, T_OBS, N_MODES, **FOOTPRINT)
            log_L = sum(correlated.joint_lnL(meas, pbh, *_FS[pta_data_dir]))
        elif METHOD == 'fourier':
            if fixed_sim is not None:
                lnx, nu = fixed_sim
            else:
                env = {'t_ref_yr': t_ref_yr, 'alpha': alpha, 'beta': beta, 'gamma': gamma}
                if ECC:
                    env.update(ecc_mean=ecc, ecc_f0=ECC_F0)
                lnx, nu = fourier.source_measure(base_model, env, T_OBS, N_MODES)
            _, log_L = fourier.likelihood(lnx, nu, pbh, pta_data_dir, T_OBS,
                                          mode='delta' if N_STRONG == 0 else LIKE_MODE)
        else:
            rng = np.random.default_rng()
            sim = (fixed_sim if fixed_sim is not None else
                   _get_sim(base_model, t_ref_yr, alpha, beta=beta, gamma=gamma))
            _, log_L = compute_sigma0_likelihood(
                sim, n_real, pta_data_dir,
                pbh_scale=pbh, rng=rng, mode=LIKE_MODE,
            )
    except Exception as exc:
        warnings.warn(f"log_likelihood failed for theta={theta}: {exc}")
        return -np.inf

    return float(log_L)


# ── Main ──────────────────────────────────────────────────────────────────────

def _init_worker(n_strong, like_mode='tail', method='fourier', ecc=False, ecc_f0=2e-9, footprint=None):
    """Propagate N_STRONG into a Pool worker.
    """
    global N_STRONG, LIKE_MODE, METHOD, ECC, ECC_F0, FOOTPRINT
    N_STRONG  = n_strong
    LIKE_MODE = like_mode
    METHOD    = method
    ECC, ECC_F0 = ecc, ecc_f0
    FOOTPRINT = footprint or {}


def main():
    args = build_parser().parse_args()

    global N_STRONG, LIKE_MODE, METHOD, ECC, ECC_F0, FOOTPRINT
    METHOD = args.method
    ECC, ECC_F0 = args.ecc, args.ecc_f0
    if ECC and METHOD == 'montecarlo':
        raise SystemExit('--ecc requires --method fourier or correlated')
    FOOTPRINT = {'window': args.footprint}
    if args.footprint == 'whitened' and args.noise_mode > 0:
        FOOTPRINT['f_noise'] = args.noise_mode / T_OBS
    like = 'delta' if args.gaussian else args.likelihood
    LIKE_MODE = 'tail' if like == 'delta' else like
    N_STRONG  = 0 if like == 'delta' else args.n_strong
    if like == 'delta':
        print("Likelihood: delta function at the mean (EPTA-style); "
              "n_strong = 0, no heavy tail")
    elif like == 'lognormal':
        print("Likelihood: lognormal in Omega_GW (NANOGrav-style), fitted from "
              "the log-space mean and variance of the true distribution")

    # ── Build base merger rate model (pbh=1) ──────────────────────────────────
    rate_tag = 'SC' if (args.model == 'modelI' and args.sc) else 'EPS'
    print(f"Building base merger rate model (pbh=1, halo merger rate: {rate_tag}) ...")
    if args.model == 'modelI':
        cls = ModelISC if args.sc else ModelI
        base_model = cls(a=args.a, b=args.b, sigma=args.sigma, pbh=1.0)
    else:
        base_model = ModelII(R0=args.R0, M_star=args.M_star,
                             c=args.c, d=args.d, z0=args.z0)

    # Trigger R_eff table build for ModelI fast path before MCMC starts
    print("  Warming up R_eff table ...")
    _gwad_density(A_COMMON[:5], 10e-9, base_model, {})
    print("  Done.\n")

    if args.pbh_scan:
        _run_pbh_scan(args, base_model)
        return

    rng         = np.random.default_rng(args.seed)   # for initial positions only
    gw_only     = args.gw_only
    fixed_gamma = args.gamma0 if (args.fix_gamma and not gw_only) else None
    if gw_only:
        ndim = 1
    elif fixed_gamma is not None:
        ndim = 4
    else:
        ndim = 5
    if ECC:
        ndim += 1

    # ── Initial positions ─────────────────────────────────────────────────────
    prior_chain = None
    prior_lp    = None
    if args.resume is not None and Path(args.resume).exists():
        saved = np.load(args.resume, allow_pickle=True)
        prior_chain = saved['chain']                    # (n_total, ndim)
        prior_lp    = saved['log_prob']
        n_walkers   = args.nwalkers
        pos = prior_chain[-n_walkers:].reshape(n_walkers, ndim)
        prev_like = (str(saved['likelihood']) if 'likelihood' in saved
                     else None)
        cur_like  = 'delta' if N_STRONG == 0 else LIKE_MODE
        if prev_like is not None and prev_like != cur_like:
            raise SystemExit(
                f"--resume '{args.resume}' was produced with likelihood "
                f"'{prev_like}' but this run uses '{cur_like}'. Appending "
                f"would mix samples from two different posteriors.")
        if prev_like is None:
            print(f"  Warning: '{args.resume}' predates likelihood tagging; "
                  f"cannot verify it used '{cur_like}'.")
        print(f"Resumed from {args.resume} "
              f"({len(prior_chain)//n_walkers} steps recorded)\n")
    else:
        if gw_only:
            p0_list   = [args.pbh0]
            active_keys = ['pbh']
        elif fixed_gamma is not None:
            p0_list   = [args.pbh0, args.log10_tref0, args.alpha0, args.beta0]
            active_keys = ['pbh', 'log10_tref_yr', 'alpha', 'beta']
        else:
            p0_list   = [args.pbh0, args.log10_tref0, args.alpha0, args.beta0, args.gamma0]
            active_keys = ['pbh', 'log10_tref_yr', 'alpha', 'beta', 'gamma']
        if ECC:
            p0_list.append(args.ecc0)
            active_keys.append('ecc')
        p0  = np.array(p0_list)
        pos = p0 + 1e-3 * rng.standard_normal((args.nwalkers, ndim))
        for d, key in enumerate(active_keys):
            lo, hi = _PRIOR[key]
            pos[:, d] = np.clip(pos[:, d], lo + 0.01, hi - 0.01)

    # ── Pre-build simulator when env params are fixed ─────────────────────────
    if gw_only and not ECC:
        print("GW-only mode: precomputing bin stats once (pbh enters only as a scale) ...")
        fixed_sim = (fourier.source_measure(base_model, {}, T_OBS, N_MODES)
                     if METHOD == 'fourier' else _get_sim(base_model, 0.0, 0.0))
        print("  Done.\n")
    else:
        fixed_sim = None

    # ── Sampler ───────────────────────────────────────────────────────────────
    lp_args = (base_model, args.pta_data_dir, args.n_real, fixed_gamma, gw_only, fixed_sim)

    if args.parallel:
        from multiprocessing import Pool
        pool = Pool(initializer=_init_worker,
                    initargs=(N_STRONG, LIKE_MODE, METHOD, ECC, ECC_F0, FOOTPRINT))
        print(f"Parallel mode: {pool._processes} worker processes\n")
    else:
        pool = None

    sampler = emcee.EnsembleSampler(
        args.nwalkers, ndim, log_prob,
        args=lp_args, pool=pool,
    )

    # Burn-in
    if args.nburn > 0 and args.resume is None:
        print(f"Burning in ({args.nburn} steps × {args.nwalkers} walkers) ...")
        pos, _, _ = sampler.run_mcmc(pos, args.nburn, progress=True)
        sampler.reset()
        print("  Burn-in complete.\n")

    # Production run with periodic saves
    out = Path(args.output)
    print(f"Sampling ({args.nsteps} steps × {args.nwalkers} walkers) ...")
    for i, (pos, log_p, _) in enumerate(
            sampler.sample(pos, iterations=args.nsteps, progress=True)):
        if (i + 1) % args.save_every == 0 or (i + 1) == args.nsteps:
            chain  = sampler.get_chain(flat=True)   # (steps*walkers, ndim)
            lp_out = sampler.get_log_prob(flat=True)
            if prior_chain is not None:
                chain  = np.concatenate([prior_chain, chain],  axis=0)
                lp_out = np.concatenate([prior_lp,    lp_out], axis=0)
            np.savez(out,
                     chain       = chain,
                     log_prob    = lp_out,
                     likelihood  = np.array(
                         'delta' if N_STRONG == 0 else LIKE_MODE),
                     n_strong    = np.array(N_STRONG),
                     n_real      = np.array(args.n_real),
                     # autocorr.py needs this to reshape the flat chain;
                     # a wrong walker count silently yields nonsense.
                     nwalkers    = np.array(args.nwalkers),
                     param_names = np.array(
                         (['pbh'] if gw_only else
                          (['pbh', 'log10_tref_yr', 'alpha', 'beta'] if fixed_gamma is not None else
                           ['pbh', 'log10_tref_yr', 'alpha', 'beta', 'gamma']))
                         + (['ecc'] if ECC else [])))
            print(f"  Checkpoint at step {i+1} → {out}")

    if pool is not None:
        pool.close()

    af = sampler.acceptance_fraction.mean()
    print(f"\nDone.  Mean acceptance fraction: {af:.3f}")
    print(f"Chain saved to {out}")
    _print_summary(sampler.get_chain(flat=True))


def _print_summary(chain):
    lookup = {1: ['pbh'],
              4: ['pbh', 'log10_tref_yr', 'alpha', 'beta'],
              5: ['pbh', 'log10_tref_yr', 'alpha', 'beta', 'gamma']}
    n = chain.shape[1] - (1 if ECC else 0)
    names = lookup.get(n, [f'p{i}' for i in range(n)]) + (['ecc'] if ECC else [])
    print("\nPosterior summary (median  [16th, 84th]):")
    for i, name in enumerate(names):
        med = np.median(chain[:, i])
        lo  = np.percentile(chain[:, i], 16)
        hi  = np.percentile(chain[:, i], 84)
        print(f"  {name:12s}: {med:.4f}  [{lo:.4f}, {hi:.4f}]")


# ── CLI ───────────────────────────────────────────────────────────────────────

def build_parser():
    p = argparse.ArgumentParser(
        prog='python mcmc_fit.py',
        description='MCMC fit of the SMBH binary population to PTA free-spectrum posteriors.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument('--pta-data-dir', required=True,
                   help='Directory with density.npy, log10rhogrid.npy, freqs.npy')
    p.add_argument('--output',     default='mcmc_chain.npz',
                   help='Output file for chain (.npz)')
    p.add_argument('--resume',     default=None,
                   help='Resume from existing chain .npz (skips burn-in)')
    p.add_argument('--nwalkers',   type=int,   default=16)
    p.add_argument('--nsteps',     type=int,   default=1000)
    p.add_argument('--nburn',      type=int,   default=200,
                   help='Burn-in steps (skipped if --resume)')
    p.add_argument('--n-real',     type=int,   default=20_000,
                   help='MC draws of σ₀ per likelihood evaluation')
    p.add_argument('--save-every', type=int,   default=50,
                   help='Save chain every N steps')
    p.add_argument('--parallel',   action='store_true',
                   help='Evaluate walkers in parallel via multiprocessing.Pool')
    p.add_argument('--pbh-scan',   action='store_true',
                   help='Run a 1-D p_BH scan (GW-only, env off) instead of MCMC')
    p.add_argument('--pbh-min',    type=float, default=0.01,
                   help='Minimum p_BH for scan')
    p.add_argument('--pbh-max',    type=float, default=1.0,
                   help='Maximum p_BH for scan')
    p.add_argument('--n-pbh',      type=int,   default=100,
                   help='Number of scan points (log-spaced)')
    p.add_argument('--scan-chain-samples', type=int, default=0,
                   help='With --pbh-scan, also resample the 1-D posterior into '
                        'a chain-format .npz with this many samples (0 = off)')
    p.add_argument('--seed',       type=int,   default=42)
    p.add_argument('--sc',         action='store_true',
                   help='Use spherical-collapse (Lacey-Cole) halo merger rate '
                        'instead of EPS (only applies to modelI subcommand)')
    # Starting point
    p.add_argument('--beta0',        type=float, default=0.0,
                   help='Initial beta')
    p.add_argument('--gamma0',       type=float, default=0.0,
                   help='Initial gamma')
    p.add_argument('--fix-gamma',    action='store_true',
                   help='Fix gamma = --gamma0 and do not sample it')
    p.add_argument('--n-strong',     type=int, default=N_STRONG,
                   help='Expected strong sources per source frequency bin')
    p.add_argument('--method',       choices=['fourier', 'correlated', 'montecarlo'], default='fourier',
                   help="How the distribution of the spectrum is obtained: 'fourier' "
                        "from its characteristic function with independent modes, "
                        "'correlated' the same with every source spread over the modes "
                        "by --footprint, 'montecarlo' by sampling realisations (uses "
                        "--n-real and --n-strong)")
    p.add_argument('--footprint',    choices=['whitened', 'tophat'], default='whitened',
                   help="With --method correlated: share of a source in every mode")
    p.add_argument('--noise-mode',   type=float, default=5.0,
                   help="With --footprint whitened: mode above which white noise "
                        "dominates the spectrum that weights the data (0 for none)")
    p.add_argument('--ecc',          action='store_true',
                   help='Also sample the mean eccentricity at --ecc-f0')
    p.add_argument('--ecc0',         type=float, default=0.5,
                   help='Initial mean eccentricity')
    p.add_argument('--ecc-f0',       type=float, default=2e-9,
                   help='Rest-frame orbital frequency [Hz] at which the eccentricity '
                        'distribution is specified')
    p.add_argument('--likelihood',   choices=['tail', 'lognormal', 'delta'],
                   default='tail',
                   help="Shape of dP/dOmega_GW: 'tail' full distribution, "
                        "'lognormal' Gaussian fitted in log space, "
                        "'delta' delta function at the mean")
    p.add_argument('--gaussian',     action='store_true',
                   help='Shorthand for --likelihood delta')
    p.add_argument('--gw-only',      action='store_true',
                   help='GW-only mode: only sample pbh (ndim=1), env effects off')
    p.add_argument('--pbh0',         type=float, default=0.37,
                   help='Initial pbh')
    p.add_argument('--log10-tref0',  type=float, default=6.0,
                   help='Initial log10(t_ref / yr)')
    p.add_argument('--alpha0',       type=float, default=0.0,
                   help='Initial alpha')

    sub = p.add_subparsers(dest='model', required=True, title='merger rate model')

    mI = sub.add_parser('modelI',
                         formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    mI.add_argument('--a',     type=float, default=8.95)
    mI.add_argument('--b',     type=float, default=1.4)
    mI.add_argument('--sigma', type=float, default=0.47)

    mII = sub.add_parser('modelII',
                          formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    mII.add_argument('--R0',     type=float, default=4e-14)
    mII.add_argument('--M-star', type=float, default=2.5e9)
    mII.add_argument('--c',      type=float, default=-0.2)
    mII.add_argument('--d',      type=float, default=6.0)
    mII.add_argument('--z0',     type=float, default=0.3)

    return p


if __name__ == '__main__':
    main()
