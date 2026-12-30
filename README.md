# GWADpy

Timing residuals of pulsar timing arrays (PTAs) from a population of supermassive black hole binaries: Monte Carlo simulation, PDF estimation and likelihood evaluation against observational data.

## How to cite

If you use GWADpy, please cite [arXiv:2604.08506](https://arxiv.org/abs/2604.08506).

This code builds on analysis first developed in [arXiv:2306.17021](https://arxiv.org/abs/2306.17021).

## What it does

1. Computes the GW amplitude distribution (GWAD) from a chosen merger rate model.
2. Simulates realisations of the complex timing residual vector across all PTA Fourier modes.
3. Estimates the residual PDF at each mode via a three-region composite: CLT low tail, KDE bulk, and a full GWAD integral high tail.
4. Produces a validation plot (PDF breakdown for k=1,7,14).
5. Optionally (`--variance`): computes `dP/d ln σ₀²`, plots it alongside a σ₀² violin vs NANOGrav 15yr data, and evaluates the overlap likelihood.
6. Computes the distribution of σ₀² without sampling (`gwadpy.fourier`), and jointly over the Fourier modes with the footprint of every source (`gwadpy.correlated`), for circular or eccentric binaries (`gwadpy.eccentricity`). See [Variance distribution without sampling](#variance-distribution-without-sampling).

## Package layout

| Module | Contents |
|---|---|
| `constants.py` | Physical and cosmological constants |
| `cosmology.py` | Luminosity distance, comoving volume, GW orbital mechanics |
| `merger_rates.py` | `ModelI` (numerical), `ModelII` (analytic) |
| `gwad.py` | `BrokenPowerLawGWAD`, cosmological GWAD integral |
| `windows.py` | PTA window functions, GW response sampler |
| `simulator.py` | `GlobalResidualsSimulator` |
| `analysis.py` | `compute_pdfs`, `compute_variance_likelihood` |
| `plotting.py` | `make_validation_plot` |
| `sigma0.py` | `sample_sigma2`, `compute_sigma0_tail`, `composite_sigma0_pdf`, `make_variance_plot` |
| `fourier.py` | `source_measure`, `variance_pdf`, `likelihood`: distribution of σ₀² from a Fourier transform |
| `correlated.py` | `footprint`, `leaky_measure`, `eccentric_measure`, `joint_lnL`, `sample`: joint distribution of the modes |
| `eccentricity.py` | `peters_g`, `peters_F`, `eccentric_rate`, `eccentric_rate_env`: eccentric binaries |
| `_nb_kernels.py` | Numba JIT kernels for residual and σ₀ MC sampling |
| `__main__.py` | CLI entry point |

## Usage

Run from the parent directory:

```bash
python -m gwadpy [global options] {modelI|modelII|bpl} [model options]
```

### Global options

| Flag | Default | Description |
|---|---|---|
| `--output-dir` | `.` | Output directory |
| `--prefix` | `gw_residuals` | Filename prefix |
| `--t-obs` | `16.0` | Observation time [years] |
| `--n-modes` | `14` | Number of PTA Fourier modes |
| `--n-real` | `10000` | Monte Carlo realisations |
| `--n-strong` | `10` | Strong-source threshold per frequency bin |
| `--f-start` | `1e-10` | Source frequency grid start [Hz] |
| `--f-end` | `100e-9` | Source frequency grid end [Hz] |
| `--n-bins` | `103` | Number of source frequency bins |
| `--window` | `tophat` | Window function: `sinc`, `tm`, `tophat`, `whitened` |
| `--env-t-ref` | *(omit)* | Environmental hardening timescale `t_ref` [yr]; omit for GW-only |
| `--env-alpha` | `0` | Frequency power-law index of `t_env` |
| `--env-beta` | `0` | Total-mass power-law index of `t_env` |
| `--env-gamma` | `0` | Mass-ratio power-law index of `t_env` |
| `--env-f-ref` | *(omit)* | Reference frequency [Hz] of the earlier parametrisation (see below) |
| `--n-workers` | auto | Worker threads for bin precomputation and simulation |
| `--kde-bw` | `0.1` | KDE bandwidth (in log10 space) |
| `--kde-max-pts` | `10000` | Maximum realisations used to fit each per-mode KDE |
| `--gaussian` | off | Treat all sources as Gaussian; disables strong sources and the high-residual tail |
| `--variance` | off | Also produce a combined `dP/d ln σ₀²` + σ₀² violin plot |
| `--variance-n-real` | `100000` | MC realisations for the σ₀² histogram bulk |
| `--pta-data-dir` | *(omit)* | Path to PTA data directory (enables likelihood) |

### Environmental hardening

The binary hardening timescale is `1/t_hard = 1/t_GW + 1/t_env` with

`t_env = t_ref (1+z) (4η)^γ (f_b/nHz)^α (M/10⁹ M☉)^β`,

where `f_b` is the rest-frame orbital frequency, `M` the total mass and `η` the symmetric mass ratio ([arXiv:2609.13363](https://arxiv.org/abs/2609.13363)).

The parametrisation of [arXiv:2604.08506](https://arxiv.org/abs/2604.08506), `t_env = t_GW (2 f_b/f_ref)^α' (M_c/10⁹ M☉)^(α'β')`, is still accepted: with `--env-f-ref`, `--env-alpha` and `--env-beta` are read as `α'` and `β'` (defaults `8/3` and `5/8`) and converted exactly, `α = α' − 8/3`, `β = α'β' − 5/3`, `γ = 3β/5`. In Python the same holds for `env_params={'f_ref': ..., 'alpha': ..., 'beta': ...}`; use `{'t_ref_yr': ..., 'alpha': ..., 'beta': ..., 'gamma': ...}` for the new form.

### Model options

**`modelI`** — halo merger rate from the excursion-set formalism with ellipsoidal collapse ([arXiv:2504.20043](https://arxiv.org/abs/2504.20043)), convolved with a log-normal black hole–stellar mass relation `log10(m/M☉) = a + b log10(M*/10¹¹ M☉)` of scatter `sigma` and the stellar-to-halo mass relation of [Girelli et al. (2020)](https://arxiv.org/abs/2001.02230). `pbh` is the fraction of halo mergers that lead to a black hole merger:

```bash
python -m gwadpy modelI [--a 8.95] [--b 1.4] [--sigma 0.47] [--pbh 0.06]
```

The rate grid is built once and cached to `.cache/` for reuse. The cache is keyed on `a`, `b`, `sigma` and `pbh` only, so it has to be deleted by hand after a change to the merger-rate code. `ModelISC` is the same model with spherical collapse (Press–Schechter mass function and the Lacey–Cole merger kernel).

**`modelII`** — analytic phenomenological rate:

```bash
python -m gwadpy modelII [--R0 4e-14] [--M-star 2.5e9] [--c -0.2] [--d 6.0] [--z0 0.3]
```

**`bpl`** — broken power-law GWAD specified directly (bypasses the merger rate integral):

```bash
python -m gwadpy bpl --N-b <float> --A-b <float> --p <float> --q <float> [--s 2.0]
```

### Examples

```bash
# ModelI with environmental hardening, compared to NANOGrav data
python -m gwadpy --env-t-ref 4e4 --env-alpha 1.0 --env-beta -0.5 \
    --pta-data-dir ./30f_fs{hd}_ceffyl \
    modelI --a 8.95 --b 1.4 --sigma 0.47 --pbh 0.46

# ModelII, custom output location
python -m gwadpy --output-dir results --prefix run_mII modelII

# BPL GWAD, sinc window, fewer bins for a quick test
python -m gwadpy --window sinc --n-bins 30 --n-real 2000 \
    bpl --N-b 1e10 --A-b 1e-15 --p 4.0 --q 1.5
```

## Population fit

`mcmc_fit.py` fits the binary fraction `pbh` and the environmental hardening parameters to free-spectrum posteriors with [emcee](https://emcee.readthedocs.io):

```bash
python mcmc_fit.py --pta-data-dir './30f_fs{hd}_ceffyl' --nwalkers 16 --nsteps 2000 \
    --parallel --output chain.npz modelI --a 8.95 --b 1.4 --sigma 0.47
```

| Flag | Default | Description |
|---|---|---|
| `--method` | `fourier` | `fourier`: σ₀² distribution of every mode from a Fourier transform, top-hat bins, modes independent. `correlated`: joint distribution of the modes with source footprints. `montecarlo`: realisations from `GlobalResidualsSimulator` |
| `--footprint` | `whitened` | With `--method correlated`: `whitened` or `tophat` |
| `--noise-mode` | `5` | With `--footprint whitened`: mode above which white noise dominates the spectrum that weights the data (`0` for none) |
| `--ecc` | off | Also sample the mean eccentricity (needs `fourier` or `correlated`) |
| `--ecc-f0` | `2e-9` | Rest-frame orbital frequency [Hz] at which the eccentricity distribution is defined |
| `--likelihood` | `tail` | Shape assumed for the distribution of the spectrum: `tail` (full), `lognormal`, `delta` |
| `--gw-only` | off | Sample `pbh` alone |
| `--pbh-scan` | off | Replace the sampler by a one-dimensional scan in `pbh` |
| `--resume` | *(omit)* | Continue a saved chain |

The PTA data are not distributed with this repository; see [PTA data format](#pta-data-format).

## Variance distribution without sampling

A source of amplitude `A` at frequency `f` contributes `x = A²/(30π²f²)` to the variance σ₀² of each of the two quadratures of a Fourier mode, averaged over sky position, polarisation and inclination. The sources are a Poisson population, so the characteristic function of σ₀² in a mode is `exp[∫ dN (e^{itx} − 1)]` and its PDF follows from one Fourier transform, in place of Monte Carlo realisations:

```python
from gwadpy import fourier
from gwadpy.merger_rates import ModelI

rm      = ModelI(a=8.95, b=1.4, sigma=0.47, pbh=1.0)
lnx, nu = fourier.source_measure(rm, env_params, T_obs, n_modes)     # dN/dlnx per mode, for pbh = 1
S, pdf  = fourier.variance_pdf(lnx, nu[0], p=0.1)                    # dP/dσ₀² in the first mode
per_mode, lnL = fourier.likelihood(lnx, nu, 0.1, pta_data_dir, T_obs)
```

Sources so loud that fewer than `eps = 10⁻³` are expected above them are left out of the transform and attached as a single-source tail, which carries the `σ₀⁻³` asymptote. `pbh` rescales the measure, so a scan in `pbh` needs one call to `source_measure`. With a detection threshold `A_det(f)`, `source_measure` also returns the detectable part of the measure and `likelihood(..., nu_det=...)` is the likelihood of the free spectrum together with no individual detection.

### Footprints and correlated modes

`fourier` assigns every source to the top-hat bin `|f − f_k| < 1/(2T)` that contains it. `correlated` instead lets a source at `f` add `x w_k(f)` to every mode `k`, with the footprint

`w_k(f) = sinc²[T (f − f_k)] P(f_k) / P(f)`,   `P(f) ∝ f^(−13/3) + f_n^(−13/3)`,

the response of a spectrum estimate that weights the data by the inverse of a smooth total spectrum `P`: the whitened window of [arXiv:2604.08506](https://arxiv.org/abs/2604.08506), squared, with a white-noise floor above `f_n` (`f_noise`) and cut `n_leak = 2` bins from the source. For a spectrum `∝ f^(−13/3)` the footprint returns close to the spectral density at the mode frequency times `1/T`, while a top-hat bin integrates the spectrum over its width and collects 2.9, 1.3 and 1.1 times as much in the first three modes, mostly from sources below `1/T`.

A loud source raises its neighbouring modes together. The likelihood treats the modes as independent with their exact marginals and adds the connected part of the single-source term,

`ln Z = Σ_k ln H_k(0) + ln{1 + ∫ dN [Π_k h_k − 1 − Σ_k (h_k − 1)]}`,

with `L_k` the posterior of mode `k` as a function of σ₀², `H_k(s) = E[L_k(σ₀² + s)]` and `h_k = H_k(x w_k)/H_k(0)`:

```python
from gwadpy import correlated

L, P  = correlated.free_spectrum(pta_data_dir, n_modes, T_obs)
meas  = correlated.leaky_measure(rm, env_params, T_obs, n_modes, f_noise=5.0 / T_obs)
independent, connected = correlated.joint_lnL(meas, 0.1, L, P)        # ln Z is their sum
S     = correlated.sample(meas, 0.1, 1000, rng)                       # realisations of σ₀² in every mode
```

`leaky_measure(..., window='tophat')` reproduces the independent top-hat bins.

### Eccentric binaries

Adding `'ecc_mean'` (and optionally `'ecc_f0'`, `'ecc_n_max'`) to `env_params` gives the binaries an eccentricity distribution `P_0(e) = (γ+1) e^γ` of that mean at the rest-frame orbital frequency `ecc_f0` (default 2 nHz), evolved along the inspiral as in [arXiv:2406.05125](https://arxiv.org/abs/2406.05125). The `n`-th harmonic of a binary with orbital frequency `f_b` is observed at `f = n f_b/(1+z)` with amplitude

`A_n = (2/n) √g_n(e) A_c(f_b)`,

`A_c` being the amplitude of a circular binary at the same `f_b` and `g_n` the harmonic power of Peters & Mathews (1963), and the residence time is shortened by `1/F(e)`, `F = Σ_n g_n`. At fixed `(A, f)` a harmonic probes the chirp mass `M_c m` with `m = a^(−3/5) (n/2)^(2/5)`, `a = (2/n)√g_n`, so the eccentric GWAD is the circular one with the rate replaced by

`R_ecc(M_c, z) = Σ_n ∫ de P(e|f_b) a (n/2)² / F(e) R(M_c m, z)`.

With environmental hardening the ratio of the circular GW timescale to `t_env` is `r = (f_b/f_x)^(−κ)`, `κ = α + 8/3`, with a crossover frequency `f_x` that depends on the masses only. The environment is assumed not to change `de/dt`, so

`de/dy = −G(e) / (288 F(e)) / (1 + e^(−κy)/F(e))`,   `y = ln(f_b/f_x)`,

and the residence time is the circular one divided by `F(e) + r`. Harmonics up to `n = 1500` are summed (400 with environment; `ecc_n_max` sets another cut-off). In `fourier` every harmonic is an independent source; `correlated.eccentric_measure` keeps the harmonics of a binary together, with the footprint `W_k(f, e) = Σ_n g_n(e) (2/n)⁴ w_k(n f/2)` for a binary labelled by the frequency `f` of its second harmonic. Eccentricity is implemented for `ModelI`.

## Individually resolvable sources

The scripts next to the package apply the GWAD to individual sources, following [arXiv:2609.13363](https://arxiv.org/abs/2609.13363):

| Script | Contents |
|---|---|
| `ska_event_map.py` | Sensitivity-curve handling, confusion background of the unresolved population, expected number of resolvable sources in chirp mass, redshift and frequency |
| `ska_event_map_PSD.py` | Detection threshold including the confusion noise, iterated to a fixed point; maps of resolvable sources |
| `candidates.py` | Electromagnetically identified SMBH binary candidates and their GW amplitudes |
| `count_N_candidates.py` | Expected number of binaries louder than a candidate, `N(>A, >f)`, over a posterior chain |
| `plot_candidate_snr.py` | Signal-to-noise ratios of the candidates |

They read the posterior chains written by `mcmc_fit.py`: `.npz` files with arrays `chain` (samples × parameters), `log_prob` and `param_names` (`pbh` for GW-only; `pbh`, `log10_tref_yr`, `alpha`, `beta`, `gamma` with environmental effects).

`gwadpy/data/example_skao_like_curve.txt` is an example single-source sensitivity curve (characteristic strain at S/N = 1 against frequency), digitised from Fig. 3 of [Shannon et al. (2025)](https://arxiv.org/abs/2512.16163). It is approximate and is not the official SKAO sensitivity curve. Any curve in the same two-column format can be used instead with `ska_event_map.use_curve(path)`.

## Outputs

| File | Description |
|---|---|
| `<prefix>_pdfs.npz` | Arrays: `f_modes`, `dt_grids`, `pdf`, `tail_norm`, `dt_cross` |
| `<prefix>_validation.pdf` | Three-panel PDF breakdown for k=1,7,14 |
| `<prefix>_variance.npz` | Arrays: `f_modes`, `sw`, `s2_draws`, `univ_grid`, `tail_all` (with `--variance`) |
| `<prefix>_variance.pdf` | `dP/d ln σ₀²` panels + σ₀² violin vs PTA data (with `--variance`) |
| stdout | Per-mode and total σ₀² log-likelihood (if `--variance` and `--pta-data-dir` both given) |

## PTA data format

The directory passed to `--pta-data-dir` must contain:

- `density.npy` — shape `(1, n_modes, n_bins)`, log-probability values
- `log10rhogrid.npy` — shape `(n_bins,)`, log10(σ_k/s) grid
- `freqs.npy` — shape `(n_modes,)`, mode frequencies [Hz]

This matches the output format of the Ceffyl free-spectrum analysis (NANOGrav 15yr).

## PDF construction

The residual PDF at each mode is a three-region composite:

- **Low tail** (`|δt| < x_lo`): analytic Rayleigh form `A · |δt|²`, matching the CLT limit for many weak sources.
- **Bulk** (`x_lo ≤ |δt| ≤ x_hi`): KDE fitted to the Monte Carlo realisations.
- **High tail** (`|δt| > x_hi`): full GWAD integral

  `dP/d ln|δt| ≈ ∫ d|R| p(|R|) ∫ d ln f ⟨A* · dN/(dA d ln f)⟩_δ`,   `A* = 4πfx / (|R| |e^{iδ} w_k^+(f) − e^{−iδ} w_k^-(f)|)`

  which asymptotes to `Λ_k |δt|^{-3}` at large |δt|. The crossover `x_hi` is set at the last histogram bin containing at least `min_counts` samples, ensuring a data-driven transition. The tail normalisation Λ_k is computed deterministically via the window-function integral

  `Λ_k = (1/256π³) ∫ df/f⁴ C(f) ⟨|e^{iδ} w_k^+(f) − e^{−iδ} w_k^-(f)|³⟩_δ`

  with no Monte Carlo sampling.

## Development note

GWADpy started as Mathematica code and was rewritten in Python by the authors. Claude (Anthropic) was then used to help clean up, optimise and extend the code. The authors have validated the results and take responsibility for the code.
