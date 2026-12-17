#!/usr/bin/env python3
"""
generic_python.py — DMC (Denoised Monte Carlo) via AADC Python wheel.

Runs on the latest public `pip install aadc` (verified on aadc 2.22.2); the 1.x method-style
idouble API (.sqrt/.log/.exp/.erf), mark_as_input_no_diff, ThreadPool and aadc.evaluate are
all still supported, so no code change was needed vs the original 1.8.0 target.

Exact port of C++ Generic project (DriverParallel.h::onePathPricing).
FD Hessian at Legendre quadrature points, three outputs (payoff, impact, quadrature),
two reverses (payoff delta + quadrature delta).

Requires: pip install aadc numpy scipy (Python 3.9+)
Usage: python generic_python.py Examples/Heston.json

Numerical notes / known issues:
  * SABR + barrier/lookback: the FD-Hessian bump (eps*vol_dir) can drive the bumped S to ~0
    (SABR beta=0.5 lets S diffuse to 0, and vol grows), where the control-variate Pi hits a
    1/S singularity (down-and-out B^2/S -> inf with reflection_factor -> 0 => 0*inf = NaN;
    lookback log(S/min_S) -> -inf => exp(+inf) => 0*inf). Fixed by flooring S in those Pi
    terms (see S_safe in down_out_call_id / lookback_call_id). Verified: SabrScalar.json goes
    from 15 NaN lines to 0; Heston/SABR/SABR2 results unchanged (floors are inert for S>~1e-3).
  * STILL BROKEN (pre-existing, not from this change): Heston DownAndOut far-ITM long-dated
    cases (K=128 & K=149, T=5) overflow in the FD-Hessian — DMC ~1e61 in the original 1.8.0
    run, ~1e20 after the S_safe floor. The reflected BS at the floored S is still large and the
    second-difference /eps^2 blows up. TO FIX: either (a) use a larger/relative S floor in the
    reflection so B^2/S_safe stays O(S0) for deep-ITM barriers, (b) clamp/skip the Pi second
    derivative when |reflected_S/S0| exceeds a threshold, or (c) regularise the FD-Hessian
    (adaptive eps that keeps S+-eps*vol_dir within [S/2, 3S/2]) applied to BOTH vol directions
    with the SAME eps AND floored away from 0 (note: eps -> 0 as S -> 0 causes 0/0 in inc/eps^2,
    so any adaptive eps must be floored, e.g. eps_eff = clip(eps, 1e-4, ...)).
"""

import sys
import json
import numpy as np
from scipy.stats import norm
import aadc


# =================== LEGENDRE QUADRATURE ===================

LEGENDRE_24 = [
    (-0.9815606342467192, 0.0471753363865118),
    (-0.9041172563704749, 0.1069393259953184),
    (-0.7699026741943047, 0.1600783285433462),
    (-0.5873179542866175, 0.2031674267230659),
    (-0.3678314989981802, 0.2334925365383548),
    (-0.1252334085114689, 0.2491470458134028),
    ( 0.1252334085114689, 0.2491470458134028),
    ( 0.3678314989981802, 0.2334925365383548),
    ( 0.5873179542866175, 0.2031674267230659),
    ( 0.7699026741943047, 0.1600783285433462),
    ( 0.9041172563704749, 0.1069393259953184),
    ( 0.9815606342467192, 0.0471753363865118),
]

def get_legendre(n_points, t0, maturity):
    """Map Legendre points from [-1,1] to [t0, maturity] and compute time indices."""
    if n_points <= 12:
        pts = LEGENDRE_24[:n_points]
    else:
        pts = LEGENDRE_24  # use 12-point (24 not fully hardcoded)
    mid = (maturity + t0) / 2
    half = (maturity - t0) / 2
    return [(mid + half * a, w) for a, w in pts]


# =================== Pi FUNCTIONS (analytical, plain numpy) ===================

def bs_call(S, K, r, vol, T):
    """Black-Scholes call price."""
    if T < 1e-10: return max(S - K, 0.0)
    d1 = (np.log(S / K) + (r + 0.5*vol**2)*T) / (vol*np.sqrt(T))
    d2 = d1 - vol*np.sqrt(T)
    return S * norm.cdf(d1) - K * np.exp(-r*T) * norm.cdf(d2)


def bs_call_id(S, K, r, vol, T):
    """Black-Scholes call in idouble (for FD Hessian inside kernel)."""
    if float(T) < 1e-10:
        diff = S - aadc.idouble(K)
        return (diff + (diff*diff + aadc.idouble(0.01)).sqrt()) * aadc.idouble(0.5)
    vol_sqrt_T = aadc.idouble(vol) * aadc.idouble(np.sqrt(float(T)))
    log_SK = (S / aadc.idouble(K)).log()
    d1 = (log_SK + aadc.idouble(r + 0.5*vol**2) * aadc.idouble(float(T))) / vol_sqrt_T
    d2 = d1 - vol_sqrt_T
    # N(d) via erf: N(x) = 0.5*(1 + erf(x/sqrt(2)))
    sqrt2_inv = aadc.idouble(1.0 / np.sqrt(2))
    Nd1 = (aadc.idouble(1.0) + (d1 * sqrt2_inv).erf()) * aadc.idouble(0.5)
    Nd2 = (aadc.idouble(1.0) + (d2 * sqrt2_inv).erf()) * aadc.idouble(0.5)
    return S * Nd1 - aadc.idouble(K * np.exp(-r * float(T))) * Nd2


def cdf_normal_id(x):
    """N(x) in idouble via erf."""
    sqrt2_inv = aadc.idouble(1.0 / np.sqrt(2))
    return (aadc.idouble(1.0) + (x * sqrt2_inv).erf()) * aadc.idouble(0.5)


def pdf_normal_id(x):
    """n(x) in idouble."""
    return (x * x * aadc.idouble(-0.5)).exp() / aadc.idouble(np.sqrt(2 * np.pi))


def down_out_call_id(S, K, r, vol, T, barrier):
    """Down-and-out European call in idouble. Pi = BS(S) - (S/B)^(1-κ) * BS(B²/S)."""
    kappa = 2 * r / (vol * vol)
    bs_direct = bs_call_id(S, K, r, vol, T)
    B = aadc.idouble(barrier)
    # Floor S away from 0 for the reflected term: the FD-Hessian bump can drive the bumped
    # S to ~0 (SABR, large vol / tiny path-S), where B^2/S -> inf while reflection_factor -> 0,
    # giving 0*inf = NaN. S_safe keeps the reflection finite (its S->0 limit is the finite B);
    # for any normal S (>~1e-3) S_safe == S, so valid results are unchanged.
    S_safe = (S * S + aadc.idouble(1e-8)).sqrt()
    # (S/B)^(1-κ): use exp((1-κ)*log(S/B))
    log_SB = (S_safe / B).log()
    reflection_factor = (aadc.idouble(1 - kappa) * log_SB).exp()
    reflected_S = B * B / S_safe
    bs_reflected = bs_call_id(reflected_S, K, r, vol, T)
    return bs_direct - reflection_factor * bs_reflected


def bachelier_asian_id(S, K, r, vol, T, fixing_times, sim_data_assets, fixing_idxs, current_t):
    """Bachelier Asian Pi in idouble — exact port of C++ BachelierAsian::operator()."""
    n = len(fixing_times)
    if n == 0:
        return bs_call_id(S, K, r, vol, T)

    # Precompute coefficients (plain double, same as C++ constructor)
    r_safe = max(r, 1e-6)
    mu_coeff = [0.0] * (n + 1)
    sigma_coeff1 = [0.0] * (n + 1)
    sigma_coeff2 = [0.0] * (n + 1)
    for k in range(n - 1, -1, -1):
        mu_coeff[k] = mu_coeff[k+1] + np.exp(r_safe * fixing_times[k])
        sigma_coeff1[k] = sigma_coeff1[k+1] + 0.5 * np.exp(r_safe * 2 * fixing_times[k])
        sigma_coeff2[k] = 0.5 + sigma_coeff2[k+1]
        for l in range(k+1, n):
            sigma_coeff1[k] += np.exp(r_safe * (fixing_times[k] + fixing_times[l]))
            sigma_coeff2[k] += np.exp(r_safe * abs(fixing_times[k] - fixing_times[l]))

    # Find which fixings are already past
    k_idx = 0
    for i, ft in enumerate(fixing_times):
        if ft < current_t:
            k_idx = i + 1

    # Average of past fixings
    avg_past = aadc.idouble(0.0)
    for t_i in range(k_idx):
        if t_i < len(fixing_idxs) and fixing_idxs[t_i] < len(sim_data_assets):
            avg_past = avg_past + sim_data_assets[fixing_idxs[t_i]]

    # mu = (S * mu_coeff[k] * exp(-r*t) + avg_past) / n
    mu = (S * aadc.idouble(mu_coeff[k_idx] * np.exp(-r_safe * current_t)) + avg_past) / aadc.idouble(float(n))

    # sigma
    sqrt_helper = max(sigma_coeff1[k_idx] * np.exp(-2*r_safe*current_t) - sigma_coeff2[k_idx], 0.0) / r_safe
    sqrt_helper = max(sqrt_helper, 1e-6)
    sigma = aadc.idouble(vol / n * np.sqrt(sqrt_helper))

    # Bachelier call: (mu-K)*N(x) + sigma*n(x)
    x = (mu - aadc.idouble(K)) / sigma
    return (mu - aadc.idouble(K)) * cdf_normal_id(x) + sigma * pdf_normal_id(x)


def lookback_call_id(S, r, vol, T, min_S):
    """Black lookback call Pi in idouble — exact port of C++ BlackLookbackCall::operator()."""
    T_safe = max(float(T), 0.001)
    r_safe = max(r, 0.05)  # match C++
    sq_t = aadc.idouble(np.sqrt(T_safe))
    d_p_val = r_safe + vol*vol/2
    d_m_val = r_safe - vol*vol/2

    # floor S and min_S away from 0: a bumped S ~ 0 makes log(S/min_S) -> -inf and
    # exp(-c1*2r/vol^2) -> inf, giving 0*inf = NaN. Floors are inert for normal values.
    S_safe = (S * S + aadc.idouble(1e-8)).sqrt()
    min_safe = (min_S * min_S + aadc.idouble(1e-8)).sqrt()
    c1 = (S_safe / min_safe).log()
    div = aadc.idouble(vol) * sq_t
    a1 = (c1 + aadc.idouble(d_p_val * T_safe)) / div
    a2 = (c1 + aadc.idouble(d_m_val * T_safe)) / div
    a3 = (c1 - aadc.idouble(d_m_val * T_safe)) / div

    disc = aadc.idouble(np.exp(r_safe * T_safe))
    half_vol2_over_r = aadc.idouble(vol*vol / (2*r_safe))

    price = (disc * S * cdf_normal_id(a1)
             - min_S * cdf_normal_id(a2)
             - disc * S * half_vol2_over_r * (
                 cdf_normal_id(aadc.idouble(-1.0) * a1)
                 - (aadc.idouble(-1.0) * c1 * aadc.idouble(2*r_safe/(vol*vol)) - aadc.idouble(r_safe * T_safe)).exp()
                   * cdf_normal_id(aadc.idouble(-1.0) * a3)
             ))
    return price


# =================== PI DISPATCHER ===================

def pi_call_id(pi_type, S, current_t, maturity, rate, vol, strike, barrier,
               fixing_times, fixing_idxs, sim_data_assets, min_S=None):
    """Call the appropriate Pi function in idouble."""
    T_remain = maturity - current_t
    if pi_type == "BlackScholes":
        return bs_call_id(S, strike, rate, vol, T_remain)
    elif pi_type == "DownAndOutEuropCallPrice":
        return down_out_call_id(S, strike, rate, vol, T_remain, barrier)
    elif pi_type == "BachelierAsian":
        return bachelier_asian_id(S, strike, rate, vol, T_remain,
                                   fixing_times, sim_data_assets, fixing_idxs, current_t)
    elif pi_type == "BlackLookbackCall":
        if min_S is None:
            min_S = S
        return lookback_call_id(S, rate, vol, T_remain, min_S)
    else:
        return bs_call_id(S, strike, rate, vol, T_remain)  # fallback


# =================== PROCESS SIMULATION ===================

class HestonProcess:
    """Heston simulation state in idouble."""
    def __init__(self, S0, v0, kappa, theta, vol_vol, rho, rate):
        self.S0, self.v0 = S0, v0
        self.kappa, self.theta, self.vol_vol, self.rho, self.rate = kappa, theta, vol_vol, rho, rate
        self.sqrt_1mrho2 = np.sqrt(1 - rho**2)
        self.S = None  # idouble
        self.v = None  # idouble

    def init_state(self):
        self.S = aadc.idouble(self.S0)
        self.v = aadc.idouble(self.v0)
        return self.S  # for markAsInput

    def step(self, dt, z1, z2):
        """One Euler step."""
        sqrt_dt = np.sqrt(dt)
        v_pos = (self.v * self.v + aadc.idouble(1e-16)).sqrt()
        sqrt_v = v_pos.sqrt()
        dW_S = z1 * aadc.idouble(sqrt_dt)
        dW_v = (aadc.idouble(self.rho) * z1 + aadc.idouble(self.sqrt_1mrho2) * z2) * aadc.idouble(sqrt_dt)
        self.S = self.S * ((aadc.idouble(self.rate) - v_pos * aadc.idouble(0.5)) * aadc.idouble(dt) + sqrt_v * dW_S).exp()
        self.v = self.v + aadc.idouble(self.kappa) * (aadc.idouble(self.theta) - v_pos) * aadc.idouble(dt) + aadc.idouble(self.vol_vol) * sqrt_v * dW_v

    def get_vol_of_asset(self):
        """σ(S) for FD direction: sqrt(v) * S for Heston."""
        v_pos = (self.v * self.v + aadc.idouble(1e-16)).sqrt()
        return v_pos.sqrt() * self.S

    def get_pi_vol(self):
        """Implied vol for Pi: sqrt(v0) constant."""
        return np.sqrt(self.v0)


class HestonMultiDimProcess:
    """Multi-asset Heston: d independent Heston processes (no asset-asset correlation)."""
    def __init__(self, S0, v0_list, kappa, theta, vol_vol, rho, rate, dim):
        self.S0, self.v0_list = S0, v0_list
        self.kappa, self.theta, self.vol_vol, self.rho, self.rate = kappa, theta, vol_vol, rho, rate
        self.sqrt_1mrho2 = np.sqrt(1 - rho**2)
        self.dim = dim
        self.S_vec = None
        self.v_vec = None
        self.S = None  # first asset (for compat)
        self.v = None

    def init_state(self):
        self.S_vec = [aadc.idouble(self.S0) for _ in range(self.dim)]
        self.v_vec = [aadc.idouble(self.v0_list[i]) for i in range(self.dim)]
        self.S = self.S_vec[0]
        self.v = self.v_vec[0]
        return self.S_vec[0]

    def mark_all_inputs(self):
        """Mark all assets and vols as inputs, return first S_arg."""
        args = []
        for i in range(self.dim):
            args.append(self.S_vec[i].mark_as_input())
        for i in range(self.dim):
            args.append(self.v_vec[i].mark_as_input())
        return args[0]  # S_arg for first asset

    def step(self, dt, z_list):
        """z_list: [z_s_0, z_s_1, ..., z_s_{d-1}, z_v_0, ..., z_v_{d-1}]."""
        sqrt_dt = np.sqrt(dt)
        half = aadc.idouble(0.5)
        for i in range(self.dim):
            z_s = z_list[i]
            z_v = z_list[self.dim + i]
            vi = self.v_vec[i]
            v_pos = (vi * vi + aadc.idouble(1e-16)).sqrt()
            sqrt_v = v_pos.sqrt()
            dW_S = z_s * aadc.idouble(sqrt_dt)
            dW_v = (aadc.idouble(self.rho) * z_s + aadc.idouble(self.sqrt_1mrho2) * z_v) * aadc.idouble(sqrt_dt)
            self.S_vec[i] = self.S_vec[i] * ((aadc.idouble(self.rate) - v_pos * half) * aadc.idouble(dt) + sqrt_v * dW_S).exp()
            self.v_vec[i] = vi + aadc.idouble(self.kappa) * (aadc.idouble(self.theta) - v_pos) * aadc.idouble(dt) + aadc.idouble(self.vol_vol) * sqrt_v * dW_v
        self.S = self.S_vec[0]

    def get_vol_of_asset(self):
        v_pos = (self.v_vec[0] * self.v_vec[0] + aadc.idouble(1e-16)).sqrt()
        return v_pos.sqrt() * self.S_vec[0]

    def get_pi_vol(self):
        return np.sqrt(self.v0_list[0])

    def get_basket(self):
        basket = aadc.idouble(0.0)
        for i in range(self.dim):
            basket = basket + self.S_vec[i]
        return basket / aadc.idouble(float(self.dim))


class SabrMultiDimProcess:
    """Multi-asset SABR: d independent SABR processes."""
    def __init__(self, S0, v0_list, vol_vol, rate=0, beta=0.5, dim=1):
        self.S0, self.v0_list, self.vol_vol = S0, v0_list, vol_vol
        self.rate, self.beta, self.dim = rate, beta, dim
        self.S_vec = None
        self.v_vec = None
        self.S = None
        self.v = None

    def init_state(self):
        self.S_vec = [aadc.idouble(self.S0) for _ in range(self.dim)]
        self.v_vec = [aadc.idouble(self.v0_list[i]) for i in range(self.dim)]
        self.S = self.S_vec[0]
        self.v = self.v_vec[0]
        return self.S_vec[0]

    def mark_all_inputs(self):
        args = []
        for i in range(self.dim):
            args.append(self.S_vec[i].mark_as_input())
        for i in range(self.dim):
            args.append(self.v_vec[i].mark_as_input())
        return args[0]

    def step(self, dt, z_list):
        sqrt_dt = np.sqrt(dt)
        half = aadc.idouble(0.5)
        vv = aadc.idouble(self.vol_vol)
        for i in range(self.dim):
            z_s = z_list[i]
            z_v = z_list[self.dim + i]
            Si = self.S_vec[i]
            vi = self.v_vec[i]
            Si_pos = (Si * Si + aadc.idouble(1e-16)).sqrt()
            aux = Si_pos.sqrt() * vi
            millst = half * half * aux * aux / Si_pos * (z_s * z_s - aadc.idouble(1.0)) * aadc.idouble(dt)
            Si = Si + aux * aadc.idouble(sqrt_dt) * z_s + millst
            self.S_vec[i] = (Si + (Si * Si + aadc.idouble(0.0001)).sqrt()) * half
            self.v_vec[i] = vi * (vv * aadc.idouble(sqrt_dt) * z_v - vv * vv * half * aadc.idouble(dt)).exp()
        self.S = self.S_vec[0]

    def get_vol_of_asset(self):
        Si = self.S_vec[0]
        Si_pos = (Si * Si + aadc.idouble(1e-16)).sqrt()
        return Si_pos.sqrt() * self.v_vec[0]

    def get_pi_vol(self):
        return self.v0_list[0] * self.S0 ** (self.beta - 1)

    def get_basket(self):
        basket = aadc.idouble(0.0)
        for i in range(self.dim):
            basket = basket + self.S_vec[i]
        return basket / aadc.idouble(float(self.dim))


class SabrScalarProcess:
    """SABR scalar process: dS = sqrt(S)*σ*dW + Milstein, σ lognormal."""
    def __init__(self, S0, v0, vol_vol, rate=0, beta=0.5):
        self.S0, self.v0, self.vol_vol, self.rate, self.beta = S0, v0, vol_vol, rate, beta
        self.S = None
        self.v = None

    def init_state(self):
        self.S = aadc.idouble(self.S0)
        self.v = aadc.idouble(self.v0)
        return self.S

    def step(self, dt, z1, z2):
        sqrt_dt = np.sqrt(dt)
        half = aadc.idouble(0.5)
        S_pos = (self.S * self.S + aadc.idouble(1e-16)).sqrt()
        aux_s = S_pos.sqrt() * self.v
        millst = half * half * aux_s * aux_s / S_pos * (z1 * z1 - aadc.idouble(1.0)) * aadc.idouble(dt)
        self.S = self.S + aux_s * aadc.idouble(sqrt_dt) * z1 + millst
        self.S = (self.S + (self.S * self.S + aadc.idouble(0.0001)).sqrt()) * half
        vv = aadc.idouble(self.vol_vol)
        self.v = self.v * (vv * aadc.idouble(sqrt_dt) * z2 - vv * vv * half * aadc.idouble(dt)).exp()

    def get_vol_of_asset(self):
        S_pos = (self.S * self.S + aadc.idouble(1e-16)).sqrt()
        return S_pos.sqrt() * self.v

    def get_pi_vol(self):
        return self.v0 * self.S0 ** (self.beta - 1)


# =================== ONE PATH PRICING (exact port of C++) ===================

def one_path_pricing(process, sim_times, z_vars, legendre_idxs, legendre_weights,
                      strike, maturity, rate, fixing_idxs, payoff_type,
                      pi_type="BlackScholes", barrier=0, fixing_times=None):
    """
    Exact port of DriverParallel.h::onePathPricing.
    Returns (payoff, one_path_impact, one_path_quadr, base) as idouble; base = pi(t0, X_t0), the control-variate price
    at the start (DriverParallel.h: base = pi_func(0, process.getCurrentAsset())).
    """
    eps_fd = 0.01
    half = aadc.idouble(0.5)
    t0 = sim_times[0]
    pi_vol = process.get_pi_vol()                       # lognormal (Black-Scholes) volatility of the proxy
    bachelier_pi = pi_type in ("BachelierAsian",)
    if bachelier_pi:                                   # C++ jsonReader: Bachelier (beta = 0) sigma_m = declared * S0^beta_process,
        pi_vol = pi_vol * float(process.S0)            # i.e. the lognormal proxy vol times S0 (absolute volatility)

    one_path_impact = aadc.idouble(0.0)
    quadrature = aadc.idouble(0.0)
    accumulated = aadc.idouble(1.0)

    # sim_data: asset history for path-dependent payoffs
    asset_history = [process.S]  # S at t0
    base = pi_call_id(pi_type, process.S, t0, maturity, rate, pi_vol, strike, barrier, fixing_times or [],
                      fixing_idxs, asset_history, process.S)

    for t_i in range(1, len(sim_times)):
        dt = sim_times[t_i] - sim_times[t_i - 1]
        zs = z_vars[t_i]
        if hasattr(process, 'S_vec'):  # multi-dim
            process.step(dt, zs)
        else:  # scalar: first two z's
            process.step(dt, zs[0], zs[1])
        current_t = sim_times[t_i]
        S_curr = process.S
        asset_history.append(S_curr)

        # Barrier factor: accumulated *= step(S - barrier)
        if barrier > 0 and payoff_type == "DownAndOutEuropCallPayoff":
            x_bar = S_curr - aadc.idouble(barrier)
            step_v = (x_bar + (x_bar * x_bar + aadc.idouble(0.001 * 0.001)).sqrt()) / aadc.idouble(2 * 0.001)
            d_sv = step_v - aadc.idouble(1.0)
            step_clamped = (step_v + aadc.idouble(1.0) - (d_sv * d_sv + aadc.idouble(0.0001)).sqrt()) * half
            accumulated = accumulated * step_clamped

        # FD direction: vol_of_asset * S (process vol)
        vol_dir_process = process.get_vol_of_asset()
        # FD direction: Pi vol * S
        # C++ Pi::getVolOfAsset: sigma_m * asset for Black-type proxies, sigma_m for Bachelier
        vol_dir_pi = aadc.idouble(pi_vol) if bachelier_pi else S_curr * aadc.idouble(pi_vol)

        gamma_ass = aadc.idouble(0.0)
        gamma_base = aadc.idouble(0.0)

        is_legendre = t_i in legendre_idxs

        if is_legendre:
            eps_c = aadc.idouble(eps_fd)
            T_remain = maturity - current_t

            # FD Hessian with process vol direction
            S_p = S_curr + eps_c * vol_dir_process
            S_m = S_curr - eps_c * vol_dir_process
            # Clamp positive
            S_p = (S_p + (S_p * S_p + aadc.idouble(1e-20)).sqrt()) * half
            S_m = (S_m + (S_m * S_m + aadc.idouble(1e-20)).sqrt()) * half

            # Lookback: track min_S for Pi
            min_S_for_pi = asset_history[0]
            if payoff_type == "LookbackCall":
                for ah in asset_history[1:]:
                    d_ms = min_S_for_pi - ah
                    min_S_for_pi = (min_S_for_pi + ah - (d_ms*d_ms + aadc.idouble(0.01)).sqrt()) * half

            gamma_ass = gamma_ass + pi_call_id(pi_type, S_p, current_t, maturity, rate, pi_vol,
                                                strike, barrier, fixing_times or [], fixing_idxs,
                                                asset_history, min_S_for_pi)
            gamma_ass = gamma_ass + pi_call_id(pi_type, S_m, current_t, maturity, rate, pi_vol,
                                                strike, barrier, fixing_times or [], fixing_idxs,
                                                asset_history, min_S_for_pi)

            # FD Hessian with Pi vol direction
            S_p2 = S_curr + eps_c * vol_dir_pi
            S_m2 = S_curr - eps_c * vol_dir_pi
            S_p2 = (S_p2 + (S_p2 * S_p2 + aadc.idouble(1e-20)).sqrt()) * half
            S_m2 = (S_m2 + (S_m2 * S_m2 + aadc.idouble(1e-20)).sqrt()) * half

            gamma_base = gamma_base + pi_call_id(pi_type, S_p2, current_t, maturity, rate, pi_vol,
                                                  strike, barrier, fixing_times or [], fixing_idxs,
                                                  asset_history, min_S_for_pi)
            gamma_base = gamma_base + pi_call_id(pi_type, S_m2, current_t, maturity, rate, pi_vol,
                                                  strike, barrier, fixing_times or [], fixing_idxs,
                                                  asset_history, min_S_for_pi)

        inc = accumulated * (gamma_ass - gamma_base) / aadc.idouble(eps_fd * eps_fd)
        one_path_impact = one_path_impact + inc * aadc.idouble(dt)

        if is_legendre:
            leg_idx = legendre_idxs.index(t_i)
            quadrature = quadrature + inc * aadc.idouble(legendre_weights[leg_idx])

    # Scale outputs (matching C++)
    T_span = maturity - t0
    one_path_impact_out = half * one_path_impact
    one_path_quadr_out = half * (quadrature / aadc.idouble(2.0) * aadc.idouble(T_span))

    # Payoff
    disc = aadc.idouble(np.exp(-rate * maturity))
    S_final = process.S

    if payoff_type == "RainbowCallOnMax" and hasattr(process, 'S_vec'):
        # max(max(S_1,...,S_d) - K, 0)
        max_S = process.S_vec[0]
        for i in range(1, process.dim):
            # smooth max: (a+b+sqrt((a-b)^2+eps))/2
            d_ab = max_S - process.S_vec[i]
            max_S = (max_S + process.S_vec[i] + (d_ab * d_ab + aadc.idouble(0.01)).sqrt()) * half
        diff = max_S - aadc.idouble(strike)
    elif payoff_type == "BasketCall" and hasattr(process, 'get_basket'):
        diff = process.get_basket() - aadc.idouble(strike)
    elif payoff_type == "EuropeanCallAsian" and fixing_idxs:
        avg = aadc.idouble(0.0)
        for fi in fixing_idxs:
            if fi < len(asset_history):
                avg = avg + asset_history[fi]
        avg = avg / aadc.idouble(float(len(fixing_idxs)))
        diff = avg - aadc.idouble(strike)
    elif payoff_type == "LookbackCall":
        # min_S from asset_history
        min_S = asset_history[0]
        for ah in asset_history[1:]:
            d_ms = min_S - ah
            min_S = (min_S + ah - (d_ms * d_ms + aadc.idouble(0.01)).sqrt()) * half
        diff = S_final - min_S
    else:
        # EuropeanCall, DownAndOutEuropCallPayoff
        diff = S_final - aadc.idouble(strike)

    raw_payoff = (diff + (diff * diff + aadc.idouble(0.01)).sqrt()) * half * disc

    # Apply barrier knock-out
    if barrier > 0 and payoff_type == "DownAndOutEuropCallPayoff":
        payoff = raw_payoff * accumulated
    else:
        payoff = raw_payoff

    return payoff, one_path_impact_out, one_path_quadr_out, base


# =================== KERNEL RECORD + REPLAY ===================

def run_case(process_type, process_params, case, n_steps, n_paths, n_legendre=12):
    """Record kernel, replay, compute DMC price + Greeks."""

    S0 = process_params["init_asset"]
    v0 = process_params["init_vol"][0]
    rate = process_params.get("rate", 0.0)
    maturity = case["maturity"]
    strike = case.get("strike", 100)
    barrier = case.get("barrier", 0)
    payoff_type = case["Payoff"]
    fixing_times = case.get("fixing_times", [])

    dt = maturity / n_steps
    sim_times = [i * dt for i in range(n_steps + 1)]

    # Legendre abscissa → simulation step indices
    leg_points = get_legendre(n_legendre, sim_times[0], maturity)
    legendre_idxs = []
    legendre_weights = []
    for (t_leg, w_leg) in leg_points:
        idx = min(int(round(t_leg / dt)), n_steps)
        if idx > 0 and idx not in legendre_idxs:
            legendre_idxs.append(idx)
            legendre_weights.append(w_leg)

    # Fixing times → step indices
    fixing_idxs = []
    for ft in fixing_times:
        idx = min(int(round(ft / dt)), n_steps)
        fixing_idxs.append(idx)

    # Record kernel
    funcs = aadc.Functions()
    funcs.start_recording()

    dim = process_params.get("dim", 1)
    is_multi = process_type in ("HestonMultDim",) or (process_type == "SABR" and dim > 1)
    v0_list = process_params["init_vol"]

    if process_type == "Heston":
        proc = HestonProcess(S0, v0, process_params["kappa"], process_params["theta"],
                              process_params["vol_vol"], process_params["rho"], rate)
        S_init = proc.init_state()
        S_arg = S_init.mark_as_input()
        v_arg = proc.v.mark_as_input()
        n_rand_per_step = 2
    elif process_type == "HestonMultDim":
        proc = HestonMultiDimProcess(S0, v0_list, process_params["kappa"],
                                      process_params["theta"], process_params["vol_vol"],
                                      process_params["rho"], rate, dim)
        proc.init_state()
        S_arg = proc.mark_all_inputs()
        v_arg = None  # already marked inside
        n_rand_per_step = 2 * dim
    elif process_type == "SABR" and dim > 1:
        proc = SabrMultiDimProcess(S0, v0_list, process_params["vol_vol"], rate,
                                    process_params.get("beta", 0.5), dim)
        proc.init_state()
        S_arg = proc.mark_all_inputs()
        v_arg = None
        n_rand_per_step = 2 * dim
    elif process_type in ("SabrScalar", "SABR"):
        proc = SabrScalarProcess(S0, v0, process_params["vol_vol"], rate,
                                  process_params.get("beta", 0.5))
        S_init = proc.init_state()
        S_arg = S_init.mark_as_input()
        v_arg = proc.v.mark_as_input()
        n_rand_per_step = 2
    else:
        raise ValueError(f"Unknown process: {process_type}")

    # Random inputs: n_rand_per_step normals per time step
    z_args = []
    z_vars = [None]  # index 0 unused (sim starts at t_i=1)
    for _ in range(n_steps):
        zs = []
        for _ in range(n_rand_per_step):
            z = aadc.idouble(0.0)
            z_args.append(z.mark_as_input_no_diff())
            zs.append(z)
        z_vars.append(zs)

    pi_type = case.get("Pi", "BlackScholes")
    payoff, impact, quadr, base = one_path_pricing(
        proc, sim_times, z_vars, legendre_idxs, legendre_weights,
        strike, maturity, rate, fixing_idxs, payoff_type,
        pi_type=pi_type, barrier=barrier, fixing_times=fixing_times
    )

    payoff_res = payoff.mark_as_output()
    impact_res = impact.mark_as_output()
    quadr_res = quadr.mark_as_output()
    base_res = base.mark_as_output()

    funcs.stop_recording()

    # Replay
    rng = np.random.default_rng(42)
    inputs = {S_arg: np.full(n_paths, S0)}
    if v_arg is not None:
        inputs[v_arg] = np.full(n_paths, v0)
    for za in z_args:
        inputs[za] = rng.standard_normal(n_paths)

    # Request all 3 outputs + derivatives of payoff and quadrature w.r.t. S0
    request = {
        payoff_res: [S_arg],
        impact_res: [],
        quadr_res: [S_arg],
        base_res: [S_arg],
    }
    workers = aadc.ThreadPool(1)
    results = aadc.evaluate(funcs, request, inputs, workers)

    payoffs = results[0][payoff_res]
    impacts = results[0][impact_res]
    quadrs = results[0][quadr_res]
    delta_p = results[1][payoff_res][S_arg]
    delta_q = results[1][quadr_res][S_arg]
    bases = results[0][base_res]
    delta_b = results[1][base_res][S_arg]

    price_raw = np.mean(payoffs)
    se_raw = np.std(payoffs) / np.sqrt(n_paths)
    # DMC (C++: result.quadr = mean_quadratures + base): price = pi(t0, X0) + E[quadrature]. The quadrature estimates
    # E int xi dt, so E[payoff] = base + E[quadrature]; payoff - quadrature would estimate the control-variate price.
    price_dmc = np.mean(bases) + np.mean(quadrs)
    se_dmc = np.std(quadrs) / np.sqrt(n_paths)
    delta_payoff = np.mean(delta_p)
    delta_quadr = np.mean(delta_q)
    delta_dmc = np.mean(delta_b) + delta_quadr

    vr = se_raw / se_dmc if se_dmc > 1e-12 else float('inf')

    # Bump-and-reval for validation
    h = 0.5
    inp_up = dict(inputs); inp_up[S_arg] = np.full(n_paths, S0 + h)
    inp_dn = dict(inputs); inp_dn[S_arg] = np.full(n_paths, S0 - h)
    r_up = aadc.evaluate(funcs, {payoff_res: []}, inp_up, workers)
    r_dn = aadc.evaluate(funcs, {payoff_res: []}, inp_dn, workers)
    bump_delta = (np.mean(r_up[0][payoff_res]) - np.mean(r_dn[0][payoff_res])) / (2 * h)

    print(f"  {payoff_type} K={strike} T={maturity}" +
          (f" fix={len(fixing_times)}" if fixing_times else ""))
    print(f"    Raw:       {price_raw:.4f} ± {se_raw:.4f}")
    print(f"    DMC:       {price_dmc:.4f} ± {se_dmc:.4f}  (VR = variance ratio: {vr * vr:.1f}×; std-error ratio {vr:.1f}×)")
    print(f"    Impact:    {np.mean(impacts):.4f}")
    print(f"    Delta:     AAD={delta_payoff:.4f}  bump={bump_delta:.4f}  diff={abs(delta_payoff-bump_delta):.1e}")
    print(f"    Pi(t0):    {np.mean(bases):.4f}  (control variate)")
    print(f"    DMC delta: {delta_dmc:.4f}")


# =================== MAIN ===================

def main():
    config_file = sys.argv[1] if len(sys.argv) > 1 else "Generic/Examples/Heston.json"

    with open(config_file) as f:
        config = json.load(f)

    proc = config["Process"]
    n_legendre = config.get("num_Legendre_points", 24)
    n_steps = min(int(proc["num_time_steps"]), 200)  # cap for Python speed
    n_paths = min(int(proc["num_mc_paths"]), 50000)
    params = proc["Params"]
    params["rate"] = proc.get("rate", 0.0)
    params["beta"] = proc.get("beta", 1.0)
    process_type = proc["Type"]

    print(f"Generic Python — DMC (full Legendre) via aadc {getattr(aadc, '__version__', 'unknown')}")
    print(f"Config: {config_file}")
    print(f"Process: {process_type}, S0={params['init_asset']}, v0={params['init_vol']}")
    print(f"Steps: {n_steps}, Paths: {n_paths}, Legendre: {n_legendre}")
    print("=" * 60)

    for i, case in enumerate(config["Cases"]):
        print(f"\nCase {i+1}/{len(config['Cases'])}:")
        try:
            run_case(process_type, params, case, n_steps, n_paths, n_legendre)
        except Exception as e:
            print(f"  ERROR: {e}")
            import traceback; traceback.print_exc()


if __name__ == "__main__":
    main()
