"""
candidates.py — electromagnetically identified SMBH binary candidates.
"""

import numpy as np
from scipy.special import jv

from gwadpy.constants import YEAR_IN_SEC, TSun, KPC_TO_SECONDS
from gwadpy.cosmology import DLz
from gwadpy.windows import R_MEAN_SQ


# ── GW amplitude for a circular binary (paper eq. 1) ─────────────────────────

def gw_amplitude_circular(m1_msun, m2_msun, z, P_obs_yr):
    """
    Returns (A, f_GW_obs_Hz) for a circular SMBHB.

    Parameters
    ----------
    m1_msun, m2_msun : component masses [M_sun]
    z                : redshift
    P_obs_yr         : observed orbital period [yr]  (f_GW = 2/P_obs)
    """
    M_chirp_s = ((m1_msun * m2_msun)**0.6
                 / (m1_msun + m2_msun)**0.2) * TSun   # chirp mass in seconds
    D_L_s     = DLz(z) * KPC_TO_SECONDS               # luminosity distance in seconds

    f_GW_obs = 2.0 / (P_obs_yr * YEAR_IN_SEC)         # observer-frame GW freq [Hz]
    f_b_rest = f_GW_obs * (1.0 + z) / 2.0             # rest-frame orbital freq [Hz]

    A = (4.0 * (1.0 + z) * M_chirp_s**(5.0/3.0)
         * (2.0 * np.pi * f_b_rest)**(2.0/3.0) / D_L_s)
    return float(A), float(f_GW_obs)


def sigma_from_A(A, f_GW_obs):
    """sigma = A sqrt(<|R|^2>) / (4 pi f_GW), averaged over orientation and sky."""
    return A * np.sqrt(R_MEAN_SQ) / (4.0 * np.pi * f_GW_obs)


# ── Candidate source definitions ──────────────────────────────────────────────

_Q_MIN = 0.01   # conservative lower bound on mass ratio when q is unknown


def _make_q_Mtot_sampler(M_tot_lo, M_tot_hi, z, T_yr, q_min=_Q_MIN):
    """
    Return a callable(n, rng) -> np.array of n GW amplitude samples.

    Priors: M_tot ~ Uniform(M_tot_lo, M_tot_hi),  q ~ Uniform(q_min, 1).
    T_yr is the observer-frame orbital period (fixed at median value).
    """
    def _sample(n, rng):
        M_tot = rng.uniform(M_tot_lo, M_tot_hi, size=n)
        q     = rng.uniform(q_min, 1.0,         size=n)
        m1    = M_tot / (1.0 + q)
        m2    = q * m1
        return np.array([
            gw_amplitude_circular(m1[i], m2[i], z=z, P_obs_yr=T_yr)[0]
            for i in range(n)
        ])
    return _sample


def _make_3c66b_sampler():
    """
    Return a callable(n, rng) -> np.array of n GW amplitude samples for 3C 66B.
    """
    _z = 0.021; _T = 1.05
    _M_lo = 1.2e9; _M_hi = 2.6e9
    _m2_lo = 6.0e7; _m2_hi = 1.17e9

    def _sample(n, rng):
        A_out  = np.empty(n)
        filled = 0
        while filled < n:
            batch  = max(4 * n, 200)
            M_tot  = rng.uniform(_M_lo, _M_hi,  size=batch)
            m2     = rng.uniform(_m2_lo, _m2_hi, size=batch)
            valid  = m2 < M_tot / 2.0
            M_tot  = M_tot[valid]; m2 = m2[valid]
            m1     = M_tot - m2
            take   = min(len(m1), n - filled)
            for i in range(take):
                A_out[filled + i] = gw_amplitude_circular(
                    m1[i], m2[i], z=_z, P_obs_yr=_T)[0]
            filled += take
        return A_out
    return _sample


def _q_range_sigma(m_tot_msun, z, P_obs_yr, q_min=_Q_MIN):
    """
    σ bounds for a source with unknown mass ratio q ∈ [q_min, 1].
    """
    # q = 1 → equal masses
    m_eq = m_tot_msun / 2.0
    A_hi, f_gw = gw_amplitude_circular(m_eq, m_eq, z, P_obs_yr)
    sigma_q1 = sigma_from_A(A_hi, f_gw)

    # q = q_min → extreme mass ratio
    m1_lo = m_tot_msun / (1.0 + q_min)
    m2_lo = m_tot_msun - m1_lo
    A_lo, _ = gw_amplitude_circular(m1_lo, m2_lo, z, P_obs_yr)
    sigma_qmin = sigma_from_A(A_lo, f_gw)

    return f_gw, sigma_q1, sigma_qmin


def _peters_g(n, e):
    """
    Peters & Mathews (1963) spectral power coefficient at harmonic n.
    """
    ne = n * e
    Jm2 = jv(n - 2, ne)
    Jm1 = jv(n - 1, ne)
    J0  = jv(n,     ne)
    Jp1 = jv(n + 1, ne)
    Jp2 = jv(n + 2, ne)

    T1  = (Jm2 - 2*e*Jm1 + (2.0/n)*J0 + 2*e*Jp1 - Jp2)**2
    T2  = (1.0 - e**2) * (Jm2 - 2*J0 + Jp2)**2
    T3  = (4.0/(3.0*n**2)) * J0**2
    return n**4 / 32.0 * (T1 + T2 + T3)


def build_candidates():
    """
    Returns a list of candidate source dicts.  Each dict has:
        name      : LaTeX label string
        f_GW_obs  : observer-frame GW frequency [Hz]
        sigma_hi  : σ at q=1 (main marker; maximum chirp mass for given M_tot)  [s]
        sigma_lo  : σ at q=q_min (lower tip of error bar; None if q is known)   [s]
        marker    : matplotlib marker string
        color     : matplotlib color
        note      : short description for legend tooltip
    """
    candidates = []

    # ── Mrk 501 ───────────────────────────────────────────────────────────────
    # Ghisellini+2009, Britzen+2026; z=0.0336; M_tot ∈ [1e8, 1e9] Msun; T=0.33 yr.
    f_mrk, s_hi, _  = _q_range_sigma(1e9, z=0.0336, P_obs_yr=0.33)
    _,     _, s_lo   = _q_range_sigma(1e8, z=0.0336, P_obs_yr=0.33)
    candidates.append(dict(
        name      = r'Mrk\,501',
        f_GW_obs  = f_mrk,
        sigma_hi  = s_hi,
        sigma_lo  = s_lo,
        marker    = 'D',
        color     = 'C1',
        note      = r'$M_{\rm tot}\in[10^8,10^9]\,M_\odot$, $T=0.33\,{\rm yr}$',
        A_sampler = _make_q_Mtot_sampler(1e8, 1e9, z=0.0336, T_yr=0.33),
    ))

    # ── MCG+11-11-032 ─────────────────────────────────────────────────────────
    # Severgnini+2018; z=0.0362; M_tot=(5+5-2.5)×10^8 Msun; T=2.19 yr; q unknown.
    f_mcg, s_hi, _  = _q_range_sigma(10e8, z=0.0362, P_obs_yr=2.19)
    _,     _, s_lo   = _q_range_sigma(2.5e8, z=0.0362, P_obs_yr=2.19)
    candidates.append(dict(
        name      = r'MCG$+$11-11-032',
        f_GW_obs  = f_mcg,
        sigma_hi  = s_hi,
        sigma_lo  = s_lo,
        marker    = 's',
        color     = 'C4',
        note      = r'$M_{\rm tot}=(5^{+5}_{-2.5})\times10^8\,M_\odot$, $T=2.19\,{\rm yr}$',
        A_sampler = _make_q_Mtot_sampler(2.5e8, 10e8, z=0.0362, T_yr=2.19),
    ))

    # ── OJ 287 ────────────────────────────────────────────────────────────────
    # Lehto+1996, Laine+2020; z=0.306; m1+m2=1.85e10, m2=1.5e8 Msun; T=12 yr; e=0.65.
    # Eccentric orbit → GW emission at all harmonics n×f_orb.
    _e_oj  = 0.65
    _m1_oj = 1.85e10 - 1.5e8   # m1 = M_tot - m2
    A_oj, f_oj = gw_amplitude_circular(_m1_oj, 1.5e8, z=0.306, P_obs_yr=12.0)
    _sigma_circ_oj = sigma_from_A(A_oj, f_oj)
    _f_orb_oj = f_oj / 2.0      # f_GW_circ = 2 * f_orb

    _ns = np.arange(1, 51)
    _gn = np.array([_peters_g(n, _e_oj) for n in _ns])
    # σ_n = σ_circ × 4√g(n,e) / n²;  f_n = n × f_orb
    _f_arr     = _ns * _f_orb_oj
    _sigma_arr = _sigma_circ_oj * 4.0 * np.sqrt(_gn) / _ns**2

    # Keep only harmonics with g_n > 0.5% of peak (removes negligible ones)
    _gn_max = _gn.max()
    _mask   = _gn >= 0.005 * _gn_max
    _oj_harmonics = (_f_arr[_mask], _sigma_arr[_mask], _gn[_mask])

    # sigma_hi stored at n_peak (dominant harmonic) for backward compatibility
    _n_peak_idx = np.argmax(_gn)
    candidates.append(dict(
        name      = r'OJ\,287',
        f_GW_obs  = _f_arr[_n_peak_idx],
        sigma_hi  = _sigma_arr[_n_peak_idx],
        sigma_lo  = None,
        harmonics = _oj_harmonics,          # (f_arr, sigma_arr, g_arr) for banana
        marker    = '*',
        color     = 'C3',
        note      = r'$m_1=1.835\times10^{10}$, $m_2=1.5\times10^{8}\,M_\odot$, $\epsilon=0.65$',
    ))

    # ── PG 1302-102 ───────────────────────────────────────────────────────────
    # Graham+2015; z=0.2784; M ∈ [0.2, 2.5]×10^9 Msun; T=5.16 yr; q unknown.
    f_pg2, s_hi, _ = _q_range_sigma(2.5e9, z=0.2784, P_obs_yr=5.16)
    _,     _, s_lo = _q_range_sigma(0.2e9, z=0.2784, P_obs_yr=5.16)
    candidates.append(dict(
        name      = r'PG\,1302$-$102',
        f_GW_obs  = f_pg2,
        sigma_hi  = s_hi,
        sigma_lo  = s_lo,
        marker    = 'P',
        color     = 'C6',
        note      = r'$M=(0.2\text{--}2.5)\times10^9\,M_\odot$, $T=5.16\,{\rm yr}$',
        A_sampler = _make_q_Mtot_sampler(0.2e9, 2.5e9, z=0.2784, T_yr=5.16),
    ))

    # ── Mrk 915 ───────────────────────────────────────────────────────────────
    # Serafinelli+2020; z=0.0241; M=(1.1±0.4)×10^8 Msun; T=2.92 yr; q unknown.
    _, s_hi, _      = _q_range_sigma(1.5e8, z=0.0241, P_obs_yr=2.92)
    f_m915, _, s_lo = _q_range_sigma(0.7e8, z=0.0241, P_obs_yr=2.92)
    candidates.append(dict(
        name     = r'Mrk\,915',
        f_GW_obs = f_m915,
        sigma_hi = s_hi,
        sigma_lo = s_lo,
        marker   = 'v',
        color    = 'C7',
        note     = r'$M=(1.1\pm0.4)\times10^8\,M_\odot$, $T=35\,{\rm month}$',
        A_sampler = _make_q_Mtot_sampler(0.7e8, 1.5e8, z=0.0241, T_yr=2.92),
    ))

    # ── J1536+0441 ────────────────────────────────────────────────────────────
    # NANOGrav+2025; z=0.379; M_tot > 6.61e8 Msun (lower limit); T=3.04 yr; q unknown.
    f_j1536, s_hi, s_lo = _q_range_sigma(6.61e8, z=0.379, P_obs_yr=3.04)
    candidates.append(dict(
        name     = r'J1536$+$0441',
        f_GW_obs = f_j1536,
        sigma_hi = s_hi,
        sigma_lo = s_lo,
        marker   = 'o',
        color    = 'C2',
        note     = r'$M_{\rm tot}>6.61\times10^8\,M_\odot$, $T=3.04\,{\rm yr}$',
        A_sampler = _make_q_Mtot_sampler(6.61e8, 6.61e8, z=0.379, T_yr=3.04),
    ))

    # ── 3C 66B ────────────────────────────────────────────────────────────────
    # Sudou+2003, Iguchi+2010; z=0.021; T=1.05 yr;
    # m1+m2 = (1.9±0.7)×10^9 Msun; m2 = (7.0+4.7-6.4)×10^8 Msun.
    _z_3c   = 0.021
    _T_3c   = 1.05          # yr (observer-frame orbital period)
    _m2_3c_cent = 7.0e8;  _m2_3c_hi = 7.0e8 + 4.7e8;  _m2_3c_lo = max(7.0e8 - 6.4e8, 1e6)
    _Mt_3c_cent = 1.9e9;  _Mt_3c_hi = 1.9e9 + 0.7e9;  _Mt_3c_lo = 1.9e9 - 0.7e9
    # Ensure m2 ≤ M_tot/2 (heavier body is m1)
    _m2_3c_hi = min(_m2_3c_hi, _Mt_3c_hi / 2.0)
    _m1_3c_hi = _Mt_3c_hi - _m2_3c_hi
    _m1_3c_lo = _Mt_3c_lo - _m2_3c_lo
    _A_3c_hi, _f_3c = gw_amplitude_circular(_m1_3c_hi, _m2_3c_hi, _z_3c, _T_3c)
    _A_3c_lo, _     = gw_amplitude_circular(_m1_3c_lo, _m2_3c_lo, _z_3c, _T_3c)
    candidates.append(dict(
        name      = r'3C\,66B',
        f_GW_obs  = _f_3c,
        sigma_hi  = sigma_from_A(_A_3c_hi, _f_3c),
        sigma_lo  = sigma_from_A(_A_3c_lo, _f_3c),
        marker    = 'X',
        color     = 'C8',
        note      = (r'$m_1+m_2=(1.9\pm0.7)\times10^9\,M_\odot$, '
                     r'$m_2=(7.0^{+4.7}_{-6.4})\times10^8\,M_\odot$, $T=1.05\,{\rm yr}$'),
        A_sampler = _make_3c66b_sampler(),
    ))

    return candidates
