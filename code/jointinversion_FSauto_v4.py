#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
 JOINT INVERSION OF RAYLEIGH DISPERSION and ELLIPTICITY
 for Vs profile and Vs30, with model-space ensemble uncertainty.

 Independent cross-check of the Geopsy/dinver workflow, which we built on:
     disba    -> forward modelling (Rayleigh phase velocity + ellipticity)
     evodcinv -> global optimisation (CPSO) over layered-earth parameterisations

 Mirrors the dinver approach of running SEVERAL parameterisations
 (LN = layering by number, LR = layering by ratio) and POOLING the
 accepted models, rather than trusting a single layer count.

 Outputs
   <SITE>_QC_parameterisations.png  : best model of each parameterisation
                                      (transparent basis for excluding
                                       non-converged runs)
   <SITE>_RESULT.png                : ensemble median + p16-p84 band
   <SITE>_profile.csv               : Vs(z) median / p16 / p84
   <SITE>_summary.csv               : Vs30 stats, misfits, exclusions
   <SITE>_ensemble.pkl              : all models + misfits (re-plot without re-running)

 Software used (please cite these if you use this code)
   Forward modelling of Rayleigh-wave dispersion and ellipticity:
     disba (Luu, 2024), a Python/numba implementation of the surf96 codes of
     Computer Programs in Seismology (Herrmann, 2013).
   Inversion and optimiser:
     evodcinv (Luu, 2023b), with competitive particle swarm optimisation
     (Luu et al., 2018) from stochopy (Luu, 2023a).
   Layering-by-number and layering-by-ratio parameterisations follow the ideas
   of Geopsy/dinver (Wathelet et al., 2020), Cox & Teague (2016) and
   Vantassel & Cox (2020).

 References
   Cox, B. R., & Teague, D. P. (2016). Geophys. J. Int., 207(1), 422-438.
     https://doi.org/10.1093/gji/ggw282
   Herrmann, R. B. (2013). Seismol. Res. Lett., 84(6), 1081-1088.
     https://doi.org/10.1785/0220110096
   Luu, K. (2023a). stochopy v2.3.0. Zenodo. https://doi.org/10.5281/zenodo.8007841
   Luu, K. (2023b). evodcinv v2.2.2. Zenodo. https://doi.org/10.5281/zenodo.10112876
   Luu, K. (2024). disba v0.7.0. Zenodo. https://doi.org/10.5281/zenodo.14534395
   Luu, K., Noble, M., Gesret, A., Belayouni, N., & Roux, P.-F. (2018).
     Comput. Geosci., 113, 81-93. https://doi.org/10.1016/j.cageo.2018.01.016
   Vantassel, J. P., & Cox, B. R. (2020). Geophys. J. Int., 224(2), 1141-1156.
     https://doi.org/10.1093/gji/ggaa426
   Wathelet, M., et al. (2020). Seismol. Res. Lett., 91(3), 1878-1889.
     https://doi.org/10.1785/0220190360

 Contact: Thuany Costa de Lima, Geoscience Australia
          thuany.costadelima@ga.gov.au
================================================================================
"""

import os
import pickle

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")            # file output only; drop this line for interactive
import matplotlib.pyplot as plt
import matplotlib.cm as cm

from disba import PhaseDispersion, Ellipticity
from evodcinv import EarthModel, Layer, Curve

# =============================================================================
# 1. CONFIGURATION  -- edit this block per site
# =============================================================================
SITE = "MSWL3"

# --- input files: give the ACTUAL paths (lets you point at flagged files) ----
# Dispersion: col0 = frequency (Hz), col1 = SLOWNESS (s/m). Extra columns
#             (stddev, weight, ...) and '#' header lines are ignored.
DISP_FILE = "invfiles/MSWL3_inv/MSWL3_Rayleigh_FittedCurve.txt"
DISP_COL_IS_SLOWNESS = True

# Ellipticity: "# ...comments...\n Freq_Hz  Ellipticity_median  Geom_MAD".
#              Point this at the FLAGGED file when you have excluded nodes -
#              its header records which nodes were dropped (good for the report).
ELL_FILE = "Ellipticity/RayDec_curves/MSWL3/ellipticity_MSWL3_median_flagged.txt"

# Where outputs go
OUTDIR = os.path.join("jointinv", SITE)

# Optional reference profile to overlay (set to None to skip)
REF_PROFILE = None
REF_LABEL = "Reza (dinver)"
REF_VS30 = None

# --- frequency windows actually inverted ------------------------------------
DISP_FMIN, DISP_FMAX = None, None    # None = use the whole dispersion file
ELL_FMIN,  ELL_FMAX  = 10.0, 16.0    # ellipticity band (peak + descending flank)

N_DISP_RESAMPLE = 25                 # log-spaced points (frequency space)

# --- data uncertainties (these WEIGHT the misfit) ----------------------------
DISP_REL_SIGMA = 1.0 / 20.0          # 5% of phase velocity
ELL_SIGMA_FLOOR = 0.05               # minimum absolute sigma on H/V

# --- model space -------------------------------------------------------------
VS_MIN, VS_MAX = 0.30, 3.60          # km/s, every layer
HALFSPACE_THICK = [0.010, 0.400]     # km  (deepened for MSWL1: data sees ~300 m)
ALLOW_VELOCITY_INVERSION = True      # MSWL3 needs a shallow stiff-over-soft layer

LN_LAYERS = [3, 4, 5, 6, 7]          # layering-by-number parameterisations
LR_RATIOS = [1.2, 1.5, 2.0, 3.0]     # layering-by-ratio parameterisations
LR_DMAX, LR_T0, LR_MAXLAY = 0.300, 0.003, 14  # deepened for MSWL1 (was 0.075, 9)
LN_DMAX = 0.300      # LN total stacked depth cap (match LR ~300 m)

# --- FINE-SURFACE parameterisation (for sites with a sharp shallow contrast
#     producing a strong ellipticity peak, e.g. MSWL3's velocity inversion).
#     When FINE_SURFACE is True, a set of fine near-surface layers is used with
#     SOFT near-surface Vs bounds, so the model can form the sharp shallow
#     contrast a high-amplitude ellipticity peak requires. Off by default so
#     other sites are unaffected.
FINE_SURFACE = False
# thicknesses (km) of the fine near-surface stack, then the rest grows;
# the sum plus the halfspace reaches ~ZMAX.
FS_THICKS = [0.002, 0.002, 0.003, 0.004, 0.006, 0.010, 0.016, 0.026, 0.040]
# per-layer Vs bounds (km/s): soft at top, wider deeper (allows the inversion)
FS_VS_TOP   = [0.18, 0.45]   # top 2 layers: soft near-surface
FS_VS_MID   = [0.30, 1.30]   # layers 3-4: the contrast zone
FS_VS_DEEP  = [0.30, 2.20]   # deeper layers
FS_VS_CAP   = None           # optional upper-Vs cap (km/s) on ALL fine-surface
                             # layers + half-space; set via --fs-vs-cap.
                             # None = use the bounds above unchanged.
FS_BRIDGE   = 0              # bridge layers between fine stack and half-space.
                            #   0             : off (fine stack -> half-space)
                            #   N > 0         : fixed N bridge layers (legacy)
                            #   -1 ("auto")   : auto-fill from the base of the fine
                            #                   stack down to ZMAX so the model is
                            #                   LAYERED (constrained) all the way to
                            #                   the empirical max depth, then a thin
                            #                   half-space. Layer count set by the gap
                            #                   size, not fixed by hand.
FS_BRIDGE_T0  = 0.010       # auto-bridge: first bridge-layer thickness (km, ~10 m)
FS_BRIDGE_R   = 1.4         # auto-bridge: geometric thickening ratio with depth
FS_BRIDGE_MAX = 12          # auto-bridge: hard cap on number of bridge layers
                             # between the fine stack and the half-space, so
                             # layering continues to depth instead of jumping to
                             # a half-space at ~20 m. 0 = original behaviour.
FS_SOFT_SCALE = 1.0         # multiply all fine-surface layer thicknesses, to push
                             # the soft/contrast zone deeper for sites with thick
                             # soft cover (e.g. 2.5 moves the contrast zone from
                             # ~6-18 m to ~15-45 m). 1.0 = original.
FS_NLAYERS  = [5, 6, 7, 8, 9]      # how many fine layers to use (pooled)
ELL_WEIGHT  = 1.0            # >1 up-weights ellipticity in the joint misfit

# --- Poisson's ratio search range (v4) ----------------------------------------
# evodcinv searches Poisson's ratio per layer; when no range is passed it uses
# [0.2, 0.4] (Vp/Vs <= 2.45), which cannot represent water-saturated sediment
# (nu ~ 0.48-0.49). v3 relied on that default. v4 passes the range explicitly;
# the default below reproduces v3 exactly. Raise the top with --nu-max.
NU_MIN, NU_MAX = 0.20, 0.40

# --- optimiser ---------------------------------------------------------------
POPSIZE, MAXITER, MAXRUN, SEED = 25, 140, 2, 5

# --- ensemble / QC -----------------------------------------------------------
MISFIT_EXCLUDE = None                # no automatic exclusion: every
                                     # parameterisation is kept and its score
                                     # reported; bad ones are removed by hand
                                     # from the QC figure via replot.py
ENSEMBLE_FRACTION = 0.10             # keep best 10% of each parameterisation
QC_NBEST = 100                       # retained only for the faint p16-p84
                                     # band on the QC figure; the convergence
                                     # score now uses ENSEMBLE_FRACTION
                                     # best models per parameterisation
PLOT_FMIN, PLOT_FMAX = 5.0, 21.0
DISP_RAW = None                      # raw dispersion picks (freq Hz, vel m/s), set in load_dispersion
PLOT_AUTORANGE = True                # set frequency axes from the observed data extent
PLOT_LOGFREQ = True                  # log frequency axis on the two curve panels
ZMAX = 300.0    # deepened for MSWL1 (was 80)


# =============================================================================
# 2. DATA LOADING
# =============================================================================
def _read_cols(path, ncol=3):
    """Read a whitespace text file, skipping '#' comments."""
    rows = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            p = line.split()
            if len(p) >= ncol:
                rows.append([float(x) for x in p[:ncol]])
    return np.array(rows)


def load_dispersion():
    """Return (periods_s ascending, velocity_km_s, sigma_km_s)."""
    d = _read_cols(DISP_FILE, 2)
    f, c = d[:, 0], d[:, 1]
    v = 1.0 / c if DISP_COL_IS_SLOWNESS else c        # -> m/s
    keep = np.ones_like(f, dtype=bool)
    if DISP_FMIN is not None:
        keep &= f >= DISP_FMIN
    if DISP_FMAX is not None:
        keep &= f <= DISP_FMAX
    f, v = f[keep], v[keep]
    o = np.argsort(f)
    f, v = f[o], v[o]

    # resample log-uniformly so the point count doesn't dominate the misfit
    ft = np.exp(np.linspace(np.log(f.min()), np.log(f.max()), N_DISP_RESAMPLE))
    vt = np.interp(ft, f, v) / 1000.0                 # -> km/s for disba

    # keep the RAW picks (freq Hz, vel m/s) for plotting: markers + axis range
    global DISP_RAW
    DISP_RAW = (f.copy(), v.copy())

    per = 1.0 / ft
    j = np.argsort(per)                               # disba wants ascending period
    return per[j], vt[j], vt[j] * DISP_REL_SIGMA


def load_ellipticity():
    """Return (periods_s ascending, H/V, sigma, MAD factor, full curve)."""
    d = _read_cols(ELL_FILE, 3)
    f, hv, mad = d[:, 0], d[:, 1], d[:, 2]
    m = (f >= ELL_FMIN) & (f <= ELL_FMAX)
    fs, hs, ms = f[m], hv[m], mad[m]

    per = 1.0 / fs
    j = np.argsort(per)
    per, hs, ms = per[j], hs[j], ms[j]

    # geometric MAD is multiplicative: convert to an additive sigma via log
    sig = np.clip(hs * np.log(np.clip(ms, 1.01, None)), ELL_SIGMA_FLOOR, None)
    # up-weight ellipticity in the joint misfit by dividing its sigma
    sig = sig / ELL_WEIGHT
    return per, hs, sig, ms, (f, hv)


# =============================================================================
# 3. PARAMETERISATIONS
# =============================================================================
def _configure(model):
    model.configure(
        optimizer="cpso",              # competitive particle swarm
        misfit="rmse",                 # sigma-weighted root-mean-square error
        density="nafe-drake",          # density from Vp (not a free parameter)
        optimizer_args={"popsize": POPSIZE, "maxiter": MAXITER, "seed": SEED},
        increasing_velocity=not ALLOW_VELOCITY_INVERSION,
    )
    return model


def build_ln(n):
    """Layering by number: n free layers over a half-space.
    Deeper layers are allowed to be thicker. Total stacked depth is capped
    near LN_DMAX so all parameterisations reach a consistent depth."""
    m = EarthModel()
    # growth weights 1,2,...,n so deeper layers are thicker; scale so the
    # sum of maximum thicknesses equals LN_DMAX regardless of n.
    weights = [i + 1 for i in range(n)]
    wsum = sum(weights)
    for i in range(n):
        tmax = LN_DMAX * weights[i] / wsum
        tmin = min(0.002, 0.3 * tmax)   # keep min below tmax for very shallow models
        m.add(Layer([tmin, tmax], [VS_MIN, VS_MAX], [NU_MIN, NU_MAX]))
    m.add(Layer(HALFSPACE_THICK, [VS_MIN, VS_MAX], [NU_MIN, NU_MAX]))
    return _configure(m)


def build_lr(ratio):
    """Layering by ratio: thickness grows geometrically with depth,
    giving many thin layers near the surface for small ratios."""
    ths, z, t = [], 0.0, LR_T0
    while z < LR_DMAX and len(ths) < LR_MAXLAY:
        ths.append(t)
        z += t
        t *= ratio
    m = EarthModel()
    for th in ths:
        m.add(Layer([max(0.001, 0.4 * th), 1.8 * th], [VS_MIN, VS_MAX], [NU_MIN, NU_MAX]))
    m.add(Layer(HALFSPACE_THICK, [VS_MIN, VS_MAX], [NU_MIN, NU_MAX]))
    return _configure(m)


def build_fs(nl):
    """Fine-surface parameterisation: thin near-surface layers with soft
    near-surface Vs bounds, so a sharp shallow contrast can form (needed for
    a strong ellipticity peak). Uses the first `nl` entries of FS_THICKS,
    then a half-space. Total depth is capped near ZMAX."""
    m = EarthModel()

    # optional shallow-velocity cap: clamp the UPPER Vs bound of every
    # fine-surface layer (and the half-space) so the optimiser cannot build an
    # unphysically fast shallow layer. The LOWER bound is untouched, so velocity
    # inversions are still allowed. Justify the cap from a nearby borehole
    # (e.g. soft sand cover -> Vs should stay low near the surface).
    def _cap(vsb):
        if FS_VS_CAP is None:
            return [vsb[0], vsb[1]]
        return [min(vsb[0], FS_VS_CAP), min(vsb[1], FS_VS_CAP)]

    used = 0.0
    for i in range(nl):
        th = FS_THICKS[i] if i < len(FS_THICKS) else FS_THICKS[-1]
        # optional stretch of the fine-surface stack so the soft/contrast zone
        # sits deeper (for sites with thick soft cover, e.g. a deep soft-to-rock
        # contrast indicated by the dispersion). Loosens the layer geometry; does
        # NOT change the Vs bounds (not a velocity prior).
        th = th * FS_SOFT_SCALE
        if i < 2:
            vsb = FS_VS_TOP
        elif i < 4:
            vsb = FS_VS_MID
        else:
            vsb = FS_VS_DEEP
        vsb = _cap(vsb)
        m.add(Layer([max(0.0015, 0.4 * th), 1.6 * th], [vsb[0], vsb[1]], [NU_MIN, NU_MAX]))
        used += 1.6 * th

    # optional BRIDGE layers: continue proper layering from the base of the fine
    # stack down toward ZMAX, instead of jumping straight to a half-space. This
    # lets a velocity inversion / competent-rock transition form at its true
    # depth (e.g. 40-107 m) rather than being pinned into the half-space. Most
    # useful for the lower-nl members, whose fine stack ends shallow (~27-43 m)
    # and would otherwise leave the entire mid-depth as a single half-space.
    # Thicknesses grow by a ratio so they coarsen with depth.
    if FS_BRIDGE == -1:
        # AUTO: fill from the base of the fine stack down to ZMAX with
        # geometrically-thickening layers, so the model is constrained all the
        # way to the empirical maximum depth. The number of layers is set by the
        # gap, not fixed by hand: keep adding thickening layers until the
        # remaining gap is small, then let a thin half-space close it out.
        gap = max(0.0, (ZMAX / 1000.0) - used)
        if gap > 0.02:
            target = gap * 0.92          # leave a little for the half-space
            th = FS_BRIDGE_T0
            acc = 0.0
            nb = 0
            while acc < target and nb < FS_BRIDGE_MAX:
                this = min(th, target - acc)
                if this < 0.005:
                    break
                bvsb = _cap([0.30, VS_MAX])
                m.add(Layer([max(0.003, 0.5 * this), 1.4 * this], [bvsb[0], bvsb[1]], [NU_MIN, NU_MAX]))
                used += this
                acc += this
                nb += 1
                th *= FS_BRIDGE_R         # coarsen with depth
    elif FS_BRIDGE and FS_BRIDGE > 0:
        gap = max(0.0, (ZMAX / 1000.0) - used)   # from base of fine stack to ZMAX
        if gap > 0.02:                            # only if there is a real gap
            bridge_span = gap * 0.85              # reserve a little for the halfspace
            r = 1.5
            weights = [r ** k for k in range(FS_BRIDGE)]
            wsum = sum(weights)
            for k in range(FS_BRIDGE):
                th = bridge_span * weights[k] / wsum
                # allow the full inversion range (soft lower bound so a reversal
                # can form) up to competent rock (capped if --fs-vs-cap set)
                bvsb = _cap([0.30, VS_MAX])
                m.add(Layer([max(0.003, 0.5 * th), 1.4 * th], [bvsb[0], bvsb[1]], [NU_MIN, NU_MAX]))
                used += th

    # half-space fills the rest to ~ZMAX
    hs_min = 0.010
    hs_max = max(0.050, (ZMAX / 1000.0) - used)
    hs_vsb = _cap([FS_VS_DEEP[0], VS_MAX])
    m.add(Layer([hs_min, hs_max], [hs_vsb[0], hs_vsb[1]], [NU_MIN, NU_MAX]))
    return _configure(m)


def all_parameterisations():
    if FINE_SURFACE:
        return {f"FS{nl}": build_fs(nl) for nl in FS_NLAYERS}
    p = {f"LN{n}": build_ln(n) for n in LN_LAYERS}
    p.update({f"LR{r}": build_lr(r) for r in LR_RATIOS})
    return p


# =============================================================================
# 4. FORWARD MODELLING + PROFILE HELPERS
# =============================================================================
ZGRID = np.linspace(0.0, ZMAX, 401)
# FGRID spans a wide band (log-spaced) so the modelled curves are drawn across
# whatever frequency window the figure autoranges to; the axis xlim zooms in.
FGRID = np.logspace(np.log10(0.1), np.log10(25.0), 160)
PGRID = np.sort(1.0 / FGRID)


def forward(model_row):
    """Predicted dispersion (m/s) and ellipticity on FGRID.

    NOTE: disba returns results ordered by ASCENDING PERIOD, i.e. DESCENDING
    frequency. np.interp requires ascending x, so the frequency axis must be
    sorted before interpolating -- otherwise the curves come out as garbage
    and silently vanish from the plots.
    """
    try:
        c = PhaseDispersion(*model_row.T)(PGRID, mode=0, wave="rayleigh")
        fq = 1.0 / c.period
        o = np.argsort(fq)
        disp = np.interp(FGRID, fq[o], c.velocity[o] * 1000.0,
                         left=np.nan, right=np.nan)
    except Exception:
        disp = np.full(FGRID.size, np.nan)

    try:
        e = Ellipticity(*model_row.T)(PGRID, mode=0)
        fq = 1.0 / e.period
        o = np.argsort(fq)
        ell = np.interp(FGRID, fq[o], e.ellipticity[o],
                        left=np.nan, right=np.nan)
    except Exception:
        ell = np.full(FGRID.size, np.nan)

    return disp, ell


def to_profile(model_row):
    """Layer parameters -> stepped Vs(z) in m/s on ZGRID."""
    th = model_row[:, 0] * 1000.0
    vs = model_row[:, 2] * 1000.0
    tops, z = [0.0], 0.0
    for i in range(len(th)):
        z += th[i] if i < len(th) - 1 else 10 * ZMAX      # extend half-space
        tops.append(z)
    prof = np.zeros_like(ZGRID)
    for i in range(len(th)):
        prof[(ZGRID >= tops[i]) & (ZGRID < tops[i + 1])] = vs[i]
    prof[ZGRID >= tops[-2]] = vs[-1]
    return prof


def vs30_exact(model_row):
    """Time-averaged shear velocity over the top 30 m, computed grid-free from
    the exact layer thicknesses (model_row is in km / km-s).

        Vs30 = 30 / sum_i (dz_i / Vs_i)

    This is the reported standard. It is IDENTICAL to the vs30_exact used in
    replot.py, compare_ensemble.py and build_site_table.py, so summary.csv,
    the figures and the master table all agree exactly.

    The previous implementation integrated the stepped profile on ZGRID. That
    was wrong twice over: the `[:-1]` slice integrated the travel time over
    only (n-1)*dz metres while still dividing by 30, and to_profile snaps each
    layer boundary to the nearest grid node. Both errors scale with dz, i.e.
    with ZMAX, so the same model gave different Vs30 depending only on the plot
    depth (up to ~13 m/s between ZMAX=80 and ZMAX=300).
    """
    th = model_row[:, 0] * 1000.0
    vs = model_row[:, 2] * 1000.0
    rem, slow = 30.0, 0.0
    for i in range(len(th)):
        t = th[i] if i < len(th) - 1 else 1e9      # last layer = half-space
        take = min(t, rem)
        slow += take / vs[i]
        rem -= take
        if rem <= 0:
            break
    if rem > 0:                                    # model shallower than 30 m
        slow += rem / vs[-1]
    return 30.0 / slow


# =============================================================================
# 5. RUN THE INVERSIONS
# =============================================================================
def run_all(curves):
    results = {}
    print(f"\n{'parameterisation':<18}{'best misfit':>12}")
    print("-" * 30)
    for name, model in all_parameterisations().items():
        r = model.invert(curves, maxrun=MAXRUN)
        results[name] = (r.models, r.misfits)
        print(f"{name:<18}{r.misfits.min():>12.3f}")
    return results


# =============================================================================
# 6. FIGURES
# =============================================================================
def _param_score(misfits):
    """Convergence score for a parameterisation: the MEDIAN misfit of its best
    ENSEMBLE_FRACTION of models.

    This is the same subset that the QC figure curves and the reported
    ensemble are built from, so the exclusion test, the plotted curves and
    the final statistics all refer to one population. The floor of 20 models
    matches the one used elsewhere for very small runs.
    """
    n_frac = max(20, int(ENSEMBLE_FRACTION * len(misfits)))
    idx = np.argsort(misfits)[:n_frac]
    return float(np.median(misfits[idx]))


def figure_qc(results, obs, ell_full, ref):
    """Median of the best ENSEMBLE_FRACTION of models of each parameterisation.

    A single best model can be a lucky outlier; the median of the best N
    reflects where that parameterisation actually converged. This figure is
    the transparent basis for excluding non-converged parameterisations.
    """
    per_d, v_d, s_d, per_e, hv_e, s_e, mad_e = obs
    fig, ax = plt.subplots(1, 4, figsize=(21, 6))
    colors = cm.tab10(np.linspace(0, 1, len(results)))

    # dispersion is only physically meaningful near/above the data band; below
    # ~2 Hz the fundamental-mode forward calc degenerates (wavelength >> model
    # depth) and returns spurious extreme velocities. Mask those for plotting.
    dmask = (FGRID >= 2.0)
    def _clip_d(arr):
        a = np.array(arr, float)
        a[..., ~dmask] = np.nan
        a[a > 4000.0] = np.nan        # m/s ceiling: drop low-freq numerical spikes
        return a

    for (name, (models, misfits)), col in zip(results.items(), colors):
        # best ENSEMBLE_FRACTION (e.g. 10%) of THIS parameterisation's models,
        # so the per-parameterisation median and band reflect a meaningful
        # fraction of its full solution set rather than an arbitrary fixed count.
        # Cap the number actually forward-modelled for the figure (a random
        # sub-sample of that top fraction) so plotting stays fast; the median
        # and percentiles are statistically unchanged.
        n_frac = max(20, int(ENSEMBLE_FRACTION * len(misfits)))
        idx = np.argsort(misfits)[:n_frac]
        if len(idx) > 300:
            rng = np.random.default_rng(0)
            idx = rng.choice(idx, 300, replace=False)
        D, E, V = [], [], []
        for j in idx:
            d, e = forward(models[j])
            D.append(d)
            E.append(e)
            V.append(to_profile(models[j]))
        D = _clip_d(D)
        E = np.array(E, float)
        V = np.array(V, float)
        score = _param_score(misfits)
        # MISFIT_EXCLUDE is None by default: nothing is dimmed or dropped, all
        # parameterisations are drawn solid so they can be compared by eye.
        excl = MISFIT_EXCLUDE is not None and score > MISFIT_EXCLUDE
        ls = "--" if excl else "-"
        lw = 1.4 if excl else 1.8
        alpha = 0.55 if excl else 1.0
        lab = (f"{name} (φ={score:.2f}, excluded)" if excl
               else f"{name} (φ={score:.2f})")
        dmed = np.nanmedian(D, axis=0)
        emed = np.nanmedian(E, axis=0)
        vmed = np.median(V, axis=0)
        ax[0].plot(FGRID, dmed, color=col, lw=lw, ls=ls, alpha=alpha, label=lab)
        ax[1].plot(FGRID, emed, color=col, lw=lw, ls=ls, alpha=alpha)
        ax[2].plot(vmed, ZGRID, color=col, lw=lw, ls=ls, alpha=alpha)
        ax[3].plot(vmed, ZGRID, color=col, lw=lw, ls=ls, alpha=alpha)  # 35 m zoom
        # faint p16-p84 band of this parameterisation's best-QC_NBEST models
        if not excl:
            d16, d84 = np.nanpercentile(D, [16, 84], axis=0)
            e16, e84 = np.nanpercentile(E, [16, 84], axis=0)
            v16, v84 = np.percentile(V, [16, 84], axis=0)
            ax[0].fill_between(FGRID, d16, d84, color=col, alpha=0.20, lw=0)
            ax[1].fill_between(FGRID, e16, e84, color=col, alpha=0.20, lw=0)
            ax[2].fill_betweenx(ZGRID, v16, v84, color=col, alpha=0.20, lw=0)
            ax[3].fill_betweenx(ZGRID, v16, v84, color=col, alpha=0.20, lw=0)

    if DISP_RAW is not None:
        # resampled points -> BLACK (used in inversion); raw picks -> grey
        h_inv = ax[0].errorbar(1 / per_d, v_d * 1000, yerr=s_d * 1000, fmt="ko",
                       ms=5, capsize=2, elinewidth=1.0, zorder=10,
                       label="Inverted data")
        h_pick, = ax[0].plot(DISP_RAW[0], DISP_RAW[1], "o", mfc="none", mec="0.55",
                   mew=1.1, ms=6, zorder=9, label="Disp manual picks")
        ax[0].legend(handles=[h_inv, h_pick], loc="lower left", fontsize=9,
                     framealpha=0.9)
    else:
        ax[0].errorbar(1 / per_d, v_d * 1000, yerr=s_d * 1000, fmt="ko",
                       ms=5, capsize=3, zorder=9, label="Observed")

    h_ell, = ax[1].plot(*ell_full, color="0.55", lw=1.4, alpha=.85, zorder=1,
               label="Rayleigh ellipticity")
    lo, hi = hv_e / mad_e, hv_e * mad_e
    h_einv = ax[1].errorbar(1 / per_e, hv_e, yerr=[hv_e - lo, hi - hv_e], fmt="ko",
                   ms=6, capsize=3, zorder=9, label="Inverted data")
    ax[1].legend(handles=[h_ell, h_einv], loc="upper left", fontsize=9,
                 framealpha=0.9)
    if ref is not None:
        ax[2].plot(ref[0], ref[1], "k-", lw=2.6, zorder=9)
        ax[3].plot(ref[0], ref[1], "k-", lw=2.6, zorder=9)
        ax[0].plot([], [], "k-", lw=2.6, label=REF_LABEL)      # legend proxy

    _style(ax, per_axis_legend=False, obs=obs, ell_full=ell_full)
    _shared_legend(fig, ax[0], ncol=5, y=-0.03)
    fig.text(0.5, -0.14,
             rf"Curves are the median of the best {int(ENSEMBLE_FRACTION*100)}% of models of each "
             rf"parameterisation; $\varphi$ = their mean misfit",
             ha="center", va="top", fontsize=11)
    fig.savefig(os.path.join(OUTDIR, f"{SITE}_QC_parameterisations.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)


def figure_result(ens, obs, ell_full, ref, stats, retained, excluded):
    """Clean deliverable: ensemble median + p16-p84 band."""
    per_d, v_d, s_d, per_e, hv_e, s_e, mad_e = obs
    D, E, VS = ens
    band, red = "#3498db", "#c0392b"

    d16, d50, d84 = np.nanpercentile(D, [16, 50, 84], axis=0)
    e16, e50, e84 = np.nanpercentile(E, [16, 50, 84], axis=0)
    v16, v50, v84 = np.percentile(VS, [16, 50, 84], axis=0)
    vmean = VS.mean(axis=0)

    pct = int(ENSEMBLE_FRACTION * 100)
    fig, ax = plt.subplots(1, 4, figsize=(21, 6))
    ax[0].fill_between(FGRID, d16, d84, color=band, alpha=.30, label="p16–p84")
    ax[0].plot(FGRID, d50, color=band, lw=2.2, label="Ensemble median")
    ax[0].plot([], [], color=band, lw=1.6, ls="--", label="Ensemble mean")
    if DISP_RAW is not None:
        # resampled points -> BLACK (used in inversion); raw picks -> grey
        ax[0].errorbar(1 / per_d, v_d * 1000, yerr=s_d * 1000, fmt="ko",
                       ms=5, capsize=2, elinewidth=1.0, zorder=10,
                       label="Inverted data")
        ax[0].plot(DISP_RAW[0], DISP_RAW[1], "o", mfc="none", mec="0.55",
                   mew=1.1, ms=6, zorder=9, label="Disp manual picks")
    else:
        ax[0].errorbar(1 / per_d, v_d * 1000, yerr=s_d * 1000, fmt="ko",
                       ms=5, capsize=3, zorder=9, label="Observed ±σ")
    ax[0].plot([], [], color="0.55", lw=1.4, label="Rayleigh ellipticity")
    if ref is not None:
        ax[0].plot([], [], color=red, lw=2.4, label=REF_LABEL)

    ax[1].plot(*ell_full, color="0.55", lw=1.4, alpha=.85, zorder=1)
    ax[1].fill_between(FGRID, e16, e84, color=band, alpha=.30)
    ax[1].plot(FGRID, e50, color=band, lw=2.2)
    lo, hi = hv_e / mad_e, hv_e * mad_e
    ax[1].errorbar(1 / per_e, hv_e, yerr=[hv_e - lo, hi - hv_e], fmt="ko",
                   ms=6, capsize=3, zorder=9)

    for k in (2, 3):                       # full profile (2) and 35 m zoom (3)
        ax[k].fill_betweenx(ZGRID, v16, v84, color=band, alpha=.30)
        ax[k].plot(v50, ZGRID, color=band, lw=2.4)
        ax[k].plot(vmean, ZGRID, color=band, lw=1.6, ls="--")
        if ref is not None:
            ax[k].plot(ref[0], ref[1], color=red, lw=2.4)

    _style(ax, per_axis_legend=False, obs=obs, ell_full=ell_full)
    _shared_legend(fig, ax[0], ncol=5, y=-0.03)
    med, mean, p16, p84 = stats
    txt = (rf"Median & mean from the best {pct}% of pooled models" + "\n"
           rf"$\widetilde{{V}}_{{S30}}$ = {med:.0f} m/s      "
           rf"$\overline{{V}}_{{S30}}$ = {mean:.0f} m/s      "
           rf"p$_{{16}}$–p$_{{84}}$: {p16:.0f}–{p84:.0f} m/s"
           + (rf"      |      {REF_LABEL}: {REF_VS30:.0f} m/s"
              if REF_VS30 else ""))
    fig.text(0.5, -0.13, txt, ha="center", va="top", fontsize=12.5)
    fig.savefig(os.path.join(OUTDIR, f"{SITE}_RESULT.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)


def _shared_legend(fig, ax_source, ncol=6, y=-0.02):
    """One legend for the whole figure, below the panels: parameterisation
    curves only. Data/pick/ellipticity entries live inside their own panels."""
    handles, labels = ax_source.get_legend_handles_labels()
    skip = {"Inverted data", "Disp manual picks", "Rayleigh ellipticity", "Observed"}
    pairs = [(h, l) for h, l in zip(handles, labels) if l not in skip]
    if pairs:
        handles, labels = zip(*pairs)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, y),
               ncol=ncol, fontsize=11, frameon=False)


def _style(ax, per_axis_legend=True, obs=None, ell_full=None):
    LB = 14
    ZOOM = 35.0                          # depth (m) of the Vs zoom panel
    # --- frequency range spans the WHOLE observed data window --------------
    fmin, fmax = PLOT_FMIN, PLOT_FMAX
    vlo, vhi = 600, 2700
    if PLOT_AUTORANGE and obs is not None:
        per_d, v_d, s_d, per_e, hv_e = obs[0], obs[1], obs[2], obs[3], obs[4]
        f_d = 1.0 / per_d
        f_e = 1.0 / per_e
        fmin = min(f_d.min(), f_e.min())
        fmax = max(f_d.max(), f_e.max())
        # include the FULL ellipticity curve extent (e.g. down to 0.1 Hz),
        # not just the inverted band, so the whole data window is shown
        if ell_full is not None:
            ff = np.asarray(ell_full[0])
            fmin = min(fmin, ff.min())
            fmax = max(fmax, ff.max())
        pad = 1.08
        fmin, fmax = fmin / pad, fmax * pad
        if DISP_RAW is not None:
            vraw = DISP_RAW[1]
            vlo, vhi = 0.9 * vraw.min(), 1.1 * vraw.max()
        else:
            vlo, vhi = 0.9 * v_d.min() * 1000, 1.1 * v_d.max() * 1000

    # dispersion panel: clip lower limit to ~1.5 Hz (below that the modelled
    # curve is masked as a low-frequency numerical artifact); ellipticity keeps
    # the full range since its data extend to low frequency
    ax[0].set(xlim=(max(1.5, fmin), fmax), ylim=(vlo, vhi))
    ax[0].set_xlabel("Frequency (Hz)", fontsize=LB)
    ax[0].set_ylabel("Phase velocity (m/s)", fontsize=LB)
    # site name, no frame
    ax[0].text(0.03, 0.05, SITE, transform=ax[0].transAxes, fontsize=16,
               fontweight="bold")
    ax[1].set(xlim=(fmin, fmax), ylim=(0, 3))
    ax[1].set_xlabel("Frequency (Hz)", fontsize=LB)
    ax[1].set_ylabel("Ellipticity", fontsize=LB)
    if PLOT_LOGFREQ:
        from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
        def _hz(x, _):
            if x >= 1:   return f"{x:.0f}"
            if x >= 0.1: return f"{x:.1f}"
            return f"{x:.2f}"
        for a in (ax[0], ax[1]):
            a.set_xscale("log")
            a.xaxis.set_major_locator(LogLocator(base=10, numticks=12))
            a.xaxis.set_major_formatter(FuncFormatter(_hz))
            a.xaxis.set_minor_formatter(NullFormatter())   # no clutter on minors
    ax[2].set(ylim=(ZMAX, 0), xlim=(0, 4000))
    ax[2].set_xlabel("Vs (m/s)", fontsize=LB)
    ax[2].set_ylabel("Depth (m)", fontsize=LB)
    if len(ax) > 3:                      # 35 m Vs zoom panel
        ax[3].set(ylim=(ZOOM, 0), xlim=(0, 2000))
        ax[3].set_xlabel("Vs (m/s)", fontsize=LB)
        ax[3].set_ylabel("Depth (m)", fontsize=LB)
        ax[3].set_title(f"Top {ZOOM:.0f} m", fontsize=12)
    # panel labels a, b, c, d
    for a, lb in zip(ax, "abcd"):
        a.text(0.02, 0.98, f"({lb})", transform=a.transAxes, fontsize=14,
               fontweight="bold", va="top", ha="left")
    for a in ax:
        a.grid(alpha=.3)
        a.tick_params(labelsize=12)
        if per_axis_legend:
            a.legend(fontsize=10.5,
                     loc="lower left" if a in (ax[2], ax[-1]) else "best")


# =============================================================================
# 7. MAIN
# =============================================================================
def _parse_args():
    """Command-line overrides. Bare `python joint_inversion.py SITE` uses the
    CONFIG defaults above; any argument given overrides that default."""
    import argparse
    p = argparse.ArgumentParser(
        description="Joint dispersion + RayDec ellipticity inversion.")
    p.add_argument("site", nargs="?", default=SITE,
                   help="site name (used for labels and default output dir)")
    p.add_argument("--disp", default=None, help="dispersion file (freq, slowness)")
    p.add_argument("--ell", default=None,
                   help="ellipticity file (freq, median, Geom_MAD) - point at "
                        "the flagged file to use your excluded-node set")
    p.add_argument("--ell-band", nargs=2, type=float, metavar=("FMIN", "FMAX"),
                   default=None, help="ellipticity fit window in Hz, e.g. 7 16")
    p.add_argument("--disp-band", nargs=2, type=float, metavar=("FMIN", "FMAX"),
                   default=None, help="dispersion fit window in Hz "
                                      "(default: whole file)")
    p.add_argument("--outdir", default=None,
                   help="output directory (default: jointinv/<site>)")
    p.add_argument("--no-inversion", action="store_true",
                   help="force monotonically increasing Vs (default: velocity "
                        "inversions allowed)")
    p.add_argument("--max-depth", type=float, default=None,
                   help="max stacked-layer depth in METRES for LN & LR "
                        "(default 300). Deep sites ~300; shallow sites ~130.")
    p.add_argument("--fine-surface", action="store_true",
                   help="use the fine near-surface parameterisation with soft "
                        "near-surface Vs bounds (for a sharp shallow contrast / "
                        "strong ellipticity peak, e.g. MSWL3)")
    p.add_argument("--ell-weight", type=float, default=None,
                   help="up-weight the ellipticity in the joint misfit "
                        "(e.g. 2.0). Default 1.0.")
    p.add_argument("--fs-vs-cap", type=float, default=None,
                   help="cap (km/s) on the UPPER Vs bound of ALL fine-surface "
                        "layers + half-space, so the shallow model cannot run "
                        "away to hard-rock velocities (e.g. --fs-vs-cap 1.5 for "
                        "1500 m/s). Velocity inversions still allowed. Only used "
                        "with --fine-surface. Default: uncapped (2.20).")
    p.add_argument("--fs-bridge", type=str, default="0",
                   help="bridge layers between the fine near-surface stack and "
                        "the half-space (fine-surface only). 'auto' fills layering "
                        "all the way to the empirical max depth (ZMAX) so the model "
                        "is constrained to full depth, then a thin half-space; an "
                        "integer N uses a fixed N bridge layers (legacy). "
                        "Default 0 = fine-then-halfspace.")
    p.add_argument("--fs-soft-scale", type=float, default=1.0,
                   help="multiply all fine-surface layer thicknesses (fine-surface "
                        "only), to push the soft/contrast zone deeper for sites "
                        "with thick soft cover. E.g. 2.5 moves the contrast zone "
                        "from ~6-18 m to ~15-45 m. Use when the dispersion places "
                        "the soft-to-rock contrast deeper than the model wants to. "
                        "Default 1.0 = original layer depths.")
    p.add_argument("--fs-nlayers", nargs="+", type=int, default=None,
                   help="which fine-layer counts to pool (fine-surface only), "
                        "e.g. --fs-nlayers 3 4 5 for a coarser, simpler model "
                        "that shows only data-resolvable structure. Default "
                        "5 6 7 8 9. Use fewer/smaller for sites over-parameterised "
                        "by the default (avoids shallow wiggles and unconstrained "
                        "deep detail).")
    p.add_argument("--fs-deep-max", type=float, default=None,
                   help="upper Vs bound (km/s) of the DEEPER fine-surface "
                        "layers (5th fine layer downward). Default 2.20, as in "
                        "v3. Use 3.60 to test whether a profile sitting on the "
                        "2.20 bound is limited by it. Only with --fine-surface.")
    p.add_argument("--maxrun", type=int, default=None,
                   help="number of independent optimiser runs per "
                        "parameterisation (default 2, as in v3). More runs "
                        "give the swarm more chances to find the best-fitting "
                        "region; run time scales in proportion.")
    p.add_argument("--nu-max", type=float, default=None,
                   help="upper bound of the Poisson's ratio search range for "
                        "every layer (default 0.40, as in v3). Use 0.49 to "
                        "allow water-saturated sediment. Must be < 0.5.")
    return p.parse_args()


def main():
    global SITE, DISP_FILE, ELL_FILE, OUTDIR
    global ELL_FMIN, ELL_FMAX, DISP_FMIN, DISP_FMAX, ALLOW_VELOCITY_INVERSION
    global LR_DMAX, LN_DMAX, HALFSPACE_THICK, ZMAX
    global FINE_SURFACE, ELL_WEIGHT, FS_VS_CAP, FS_BRIDGE, FS_SOFT_SCALE, FS_NLAYERS
    global NU_MAX, FS_VS_DEEP, MAXRUN

    a = _parse_args()
    if a.fs_deep_max is not None:
        FS_VS_DEEP = [FS_VS_DEEP[0], a.fs_deep_max]
        print(f"  deeper fine-surface layers: Vs upper bound {a.fs_deep_max:.2f} km/s")
    if a.maxrun is not None:
        MAXRUN = a.maxrun
        print(f"  optimiser runs per parameterisation: {MAXRUN}")
    if a.nu_max is not None:
        if not (NU_MIN < a.nu_max < 0.5):
            raise SystemExit("--nu-max must be between %.2f and 0.5" % NU_MIN)
        NU_MAX = a.nu_max
    print(f"  Poisson's ratio search range: {NU_MIN:.2f}-{NU_MAX:.2f}")
    if a.fine_surface:
        FINE_SURFACE = True
    if a.ell_weight:
        ELL_WEIGHT = a.ell_weight
    if a.fs_vs_cap is not None:
        FS_VS_CAP = a.fs_vs_cap
        if not a.fine_surface:
            print("  note: --fs-vs-cap has no effect without --fine-surface")
    if a.fs_bridge and a.fs_bridge != "0":
        FS_BRIDGE = -1 if str(a.fs_bridge).lower() == "auto" else int(a.fs_bridge)
        if not a.fine_surface:
            print("  note: --fs-bridge has no effect without --fine-surface")
    if a.fs_soft_scale and a.fs_soft_scale != 1.0:
        FS_SOFT_SCALE = a.fs_soft_scale
        if not a.fine_surface:
            print("  note: --fs-soft-scale has no effect without --fine-surface")
    if a.fs_nlayers:
        FS_NLAYERS = a.fs_nlayers
        if not a.fine_surface:
            print("  note: --fs-nlayers has no effect without --fine-surface")
    SITE = a.site
    if a.disp:
        DISP_FILE = a.disp
    if a.ell:
        ELL_FILE = a.ell
    if a.ell_band:
        ELL_FMIN, ELL_FMAX = a.ell_band
    if a.disp_band:
        DISP_FMIN, DISP_FMAX = a.disp_band
    OUTDIR = a.outdir or os.path.join("jointinv", SITE)
    if a.no_inversion:
        ALLOW_VELOCITY_INVERSION = False
    if a.max_depth:
        d_km = a.max_depth / 1000.0        # metres -> km
        LR_DMAX = d_km
        LN_DMAX = d_km
        HALFSPACE_THICK = [0.010, max(0.050, d_km)]
        ZMAX = a.max_depth                  # plot depth follows model depth
        print(f"  max stacked-layer depth set to {a.max_depth:.0f} m")

    os.makedirs(OUTDIR, exist_ok=True)

    for f in (DISP_FILE, ELL_FILE):
        if not os.path.exists(f):
            raise SystemExit(
                f"\nMissing input for site {SITE}:\n    {f}\n\n"
                f"Check the --disp / --ell paths (or the CONFIG defaults).\n")

    per_d, v_d, s_d = load_dispersion()
    per_e, hv_e, s_e, mad_e, ell_full = load_ellipticity()
    obs = (per_d, v_d, s_d, per_e, hv_e, s_e, mad_e)
    print(f"{SITE}: {len(per_d)} dispersion points "
          f"({1/per_d.max():.1f}-{1/per_d.min():.1f} Hz), "
          f"{len(per_e)} ellipticity points "
          f"({ELL_FMIN:.0f}-{ELL_FMAX:.0f} Hz)")

    curves = [
        Curve(per_d, v_d, 0, "rayleigh", "phase", 1.0, s_d),
        Curve(per_e, hv_e, 0, "rayleigh", "ellipticity", 1.0, s_e),
    ]

    results = run_all(curves)
    with open(os.path.join(OUTDIR, f"{SITE}_ensemble.pkl"), "wb") as fh:
        pickle.dump(results, fh)

    ref = None
    if REF_PROFILE and os.path.exists(REF_PROFILE):
        r = pd.read_csv(REF_PROFILE)
        ref = (r["BestN_Median_Vs_ms"].values, r["Depth_m"].values)

    figure_qc(results, obs, ell_full, ref)

    # --- report the convergence score; exclusion is done by hand -------------
    # Nothing is dropped automatically. Every parameterisation is carried
    # through and its score printed, so bad ones can be identified from the
    # QC figure and removed with replot.py --exclude.
    scores = {k: _param_score(m) for k, (_, m) in results.items()}
    retained = sorted(results, key=lambda k: scores[k])
    excluded = []
    print(f"\nConvergence score (median misfit of the best "
          f"{int(ENSEMBLE_FRACTION * 100)}% of each parameterisation):")
    for k in retained:
        print(f"    {k:<8s} {scores[k]:.3f}")
    print("  No parameterisation excluded automatically. Inspect the QC "
          "figure and re-run replot.py to drop any that fit poorly.")

    # RESULT ensemble = variability ACROSS parameterisations. For each retained
    # parameterisation, take the best ENSEMBLE_FRACTION of ITS models and form
    # that parameterisation's median dispersion, ellipticity, Vs profile and
    # Vs30. The reported curves are then the median (and mean) across those
    # per-parameterisation medians, and the band is their 16-84 percentile.
    Dm, Em, VSm, V30m = [], [], [], []
    rng = np.random.default_rng(1)
    for k in retained:
        mo, mi = results[k]
        n_frac = max(20, int(ENSEMBLE_FRACTION * len(mi)))
        idx = np.argsort(mi)[:n_frac]
        VSm.append(np.median([to_profile(mo[i]) for i in idx], axis=0))
        V30m.append(np.median([vs30_exact(mo[i]) for i in idx]))
        # forward-model a capped sub-sample for the curve medians (speed)
        sub = idx if len(idx) <= 300 else rng.choice(idx, 300, replace=False)
        fw = [forward(mo[i]) for i in sub]
        Dm.append(np.nanmedian([a for a, _ in fw], axis=0))
        Em.append(np.nanmedian([b for _, b in fw], axis=0))

    VS = np.array(VSm)                    # one median profile per parameterisation
    D  = np.array(Dm)                     # one median dispersion per parameterisation
    E  = np.array(Em)                     # one median ellipticity per parameterisation
    V30 = np.array(V30m)                  # one median Vs30 per parameterisation
    stats = (np.median(V30), V30.mean(),
             np.percentile(V30, 16), np.percentile(V30, 84))
    print(f"\nVs30  median {stats[0]:.0f}   mean {stats[1]:.0f}   "
          f"p16-p84 {stats[2]:.0f}-{stats[3]:.0f} m/s   "
          f"(median-of-parameterisation-medians, best {int(ENSEMBLE_FRACTION*100)}%)")

    figure_result((D, E, VS), obs, ell_full, ref, stats, retained, excluded)

    pd.DataFrame({
        "Depth_m": ZGRID,
        "Vs_median_ms": np.median(VS, axis=0),
        "Vs_mean_ms": VS.mean(axis=0),
        "Vs_p16_ms": np.percentile(VS, 16, axis=0),
        "Vs_p84_ms": np.percentile(VS, 84, axis=0),
    }).to_csv(os.path.join(OUTDIR, f"{SITE}_profile.csv"), index=False)

    pd.DataFrame([{
        "Site": SITE,
        "Vs30_median_ms": round(stats[0]),
        "Vs30_mean_ms": round(stats[1]),
        "Vs30_p16_ms": round(stats[2]),
        "Vs30_p84_ms": round(stats[3]),
        "N_params_pooled": len(retained),
        "Best_misfit": round(min(_param_score(results[k][1]) for k in retained), 4),
        "Parameterisations_retained": " ".join(retained),
        "Parameterisations_excluded": " ".join(excluded) if excluded else "none",
        "Disp_band_Hz": f"{1/per_d.max():.1f}-{1/per_d.min():.1f}",
        "Ell_band_Hz": f"{ELL_FMIN:.0f}-{ELL_FMAX:.0f}",
        "Velocity_inversion_allowed": ALLOW_VELOCITY_INVERSION,
        "Poisson_range": f"{NU_MIN:.2f}-{NU_MAX:.2f}",
        "Optimiser_runs": MAXRUN,
        "FS_deep_Vs_max_kms": FS_VS_DEEP[1],
    }]).to_csv(os.path.join(OUTDIR, f"{SITE}_summary.csv"), index=False)

    print(f"\nWrote {SITE}_QC_parameterisations.png, {SITE}_RESULT.png, "
          f"{SITE}_profile.csv, {SITE}_summary.csv, {SITE}_ensemble.pkl")


if __name__ == "__main__":
    main()
