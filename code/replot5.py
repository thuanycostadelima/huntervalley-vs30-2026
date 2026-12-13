#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
replot5.py  -- regenerate the QC and RESULT figures from a saved ensemble,
WITHOUT re-running the inversion. Reads <SITE>_ensemble.pkl.

Use this to tweak axis limits, the plotted frequency range, colours, etc.
Edit the CONFIG block, or use the command-line options (see --help).

The model curves are computed with disba (Luu, 2024,
https://doi.org/10.5281/zenodo.14534395). See jointinversion_FSauto_v4.py for
the full list of software and references.

Contact: Thuany Costa de Lima, Geoscience Australia
         thuany.costadelima@ga.gov.au
"""

import os
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from disba import PhaseDispersion, Ellipticity

# =============================================================================
# CONFIG  -- must match how the inversion was run, plus the axis tweaks you want
# =============================================================================
SITE = "MSWL3"
BASE_DIR = "jointinv"
OUTDIR = os.path.join(BASE_DIR, SITE)

DISP_FILE = os.path.join(BASE_DIR, SITE, f"{SITE}_Rayleigh_FittedCurve.txt")
DISP_COL_IS_SLOWNESS = True
ELL_FILE = os.path.join(BASE_DIR, SITE, f"ellipticity_median_{SITE}_freq.txt")

# --- bands that were INVERTED (must match the run, for the fitted-point markers)
DISP_FMIN, DISP_FMAX = None, None
RESULT_BEST_N = 100                  # pooled best-N median drawn on RESULT
                                     # (separate from BEST_N, which selects
                                     # the ensemble itself)
ZOOM_DEPTH = 35.0                    # depth of the RESULT near-surface panel
BAND_MODE = "across"                 # "across" or "pooled" -- see the RESULT block
RESULT_FONT_SCALE = 1.35             # RESULT is a main-text figure; QC is SI
ELL_FMIN, ELL_FMAX = 7.0, 16.0
N_DISP_RESAMPLE = 25   # match the inversion
DISP_REL_SIGMA = 1.0 / 20.0

# --- reference profile overlay (optional) ------------------------------------
REF_PROFILE = None            # e.g. "jointinv/MSWL3/MSWL3_velocity_profile.csv"
REF_LABEL = "Reza (dinver)"
REF_VS30 = None               # e.g. 1033

# --- exclusion / ensemble (match the run) ------------------------------------
MISFIT_EXCLUDE = None                # no automatic exclusion: drop
                                     # parameterisations by hand with
                                     # --exclude-params (matches the
                                     # inversion script)
ENSEMBLE_FRACTION = 0.10
EXCLUDE_PARAMS = []
QC_NBEST = 100

# ======== AXIS CONTROLS -- this is what you came here to change ==============
PLOT_FMIN, PLOT_FMAX = 5.0, 21.0     # x-axis of dispersion (Hz)
ELL_FMIN_AX, ELL_FMAX_AX = None, None  # x-axis of ellipticity (Hz); None = same as disp
DISP_VMIN, DISP_VMAX = 600, 2700     # y-axis of dispersion (m/s)
ELL_VMIN, ELL_VMAX = 0.0, 3.0        # y-axis of ellipticity (H/V)
VS_VMIN, VS_VMAX = 0, 4000           # x-axis of Vs profile (m/s)
ZMAX = 80.0                          # depth axis (m)
LEGEND_Y = -0.01                     # legend vertical position (CLI: --legend-y)
LOG_FREQ = False                     # log x-axis on disp/ellip (CLI: --log-freq)
BEST_BAND_C = "0.15"                 # best-100 band: dark grey, so it is not
                                     # confused with the grey resolution shading
RESULT_LAYOUT = "row"                # RESULT layout (CLI: --layout row|grid)
SHADE_RES = False                    # mark resolved depth range (CLI: --shade-resolution)
RES_INFO = None                      # filled by figure_result when SHADE_RES
BEST_N = None                        # if set, use best N models (CLI: --best-n)
# =============================================================================


# ---- data loaders (same logic as the inversion) ----------------------------
def _read(path, ncol):
    rows = []
    for line in open(path):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        p = line.split()
        if len(p) >= ncol:
            rows.append([float(x) for x in p[:ncol]])
    return np.array(rows)


def load_dispersion():
    d = _read(DISP_FILE, 2)
    f, c = d[:, 0], d[:, 1]
    v = 1.0 / c if DISP_COL_IS_SLOWNESS else c
    # full observed curve (all picks), for plotting as a background reference
    of = np.argsort(f)
    disp_full = (f[of], v[of])
    keep = np.ones_like(f, bool)
    if DISP_FMIN:
        keep &= f >= DISP_FMIN
    if DISP_FMAX:
        keep &= f <= DISP_FMAX
    f, v = f[keep], v[keep]
    o = np.argsort(f)
    f, v = f[o], v[o]
    ft = np.exp(np.linspace(np.log(f.min()), np.log(f.max()), N_DISP_RESAMPLE))
    vt = np.interp(ft, f, v) / 1000.0
    per = 1.0 / ft
    j = np.argsort(per)
    return per[j], vt[j], vt[j] * DISP_REL_SIGMA, disp_full


def load_ellipticity():
    d = _read(ELL_FILE, 3)
    f, hv, mad = d[:, 0], d[:, 1], d[:, 2]
    m = (f >= ELL_FMIN) & (f <= ELL_FMAX)
    per = 1.0 / f[m]
    j = np.argsort(per)
    return per[j], hv[m][j], mad[m][j], (f, hv)


ZGRID = np.linspace(0, ZMAX, 401)
# FGRID spans the union of the dispersion and ellipticity x-axis ranges, so both
# forward curves are computed fully even when the two panels are zoomed differently.
_FLO = PLOT_FMIN if ELL_FMIN_AX is None else min(PLOT_FMIN, ELL_FMIN_AX)
_FHI = PLOT_FMAX if ELL_FMAX_AX is None else max(PLOT_FMAX, ELL_FMAX_AX)
FGRID = np.linspace(_FLO, _FHI, 120)
PGRID = np.sort(1.0 / FGRID)


def forward(m):
    try:
        c = PhaseDispersion(*m.T)(PGRID, mode=0, wave="rayleigh")
        fq = 1.0 / c.period
        o = np.argsort(fq)
        d = np.interp(FGRID, fq[o], c.velocity[o] * 1000, left=np.nan, right=np.nan)
    except Exception:
        d = np.full(FGRID.size, np.nan)
    try:
        e = Ellipticity(*m.T)(PGRID, mode=0)
        fq = 1.0 / e.period
        o = np.argsort(fq)
        el = np.interp(FGRID, fq[o], e.ellipticity[o], left=np.nan, right=np.nan)
    except Exception:
        el = np.full(FGRID.size, np.nan)
    return d, el


def to_profile(m):
    th = m[:, 0] * 1000
    vs = m[:, 2] * 1000
    tops, z = [0.0], 0.0
    for i in range(len(th)):
        z += th[i] if i < len(th) - 1 else 10 * ZMAX
        tops.append(z)
    p = np.zeros_like(ZGRID)
    for i in range(len(th)):
        p[(ZGRID >= tops[i]) & (ZGRID < tops[i + 1])] = vs[i]
    p[ZGRID >= tops[-2]] = vs[-1]
    return p


def vs30_of(p):
    dz = ZGRID[1] - ZGRID[0]
    t = ZGRID < 30
    return 30.0 / np.sum(dz / p[t][:-1])


def vs30_exact(m):
    """Grid-free Vs30 from exact layer thicknesses (m in km,km/s). This is the
    reported value; it does not depend on ZGRID/ZMAX so it is identical across
    replot.py, compare_ensemble.py and build_site_table.py."""
    th = m[:, 0] * 1000.0
    vs = m[:, 2] * 1000.0
    rem, slow = 30.0, 0.0
    for i in range(len(th)):
        t = th[i] if i < len(th) - 1 else 1e9
        take = min(t, rem)
        slow += take / vs[i]
        rem -= take
        if rem <= 0:
            break
    if rem > 0:
        slow += rem / vs[-1]
    return 30.0 / slow


def vs30_from_profile(z, vs):
    """Time-averaged Vs over exactly the top 30 m of a gridded step profile.

    The cell straddling 30 m is truncated at 30 m rather than dropped, so the
    result matches site_metrics.py exactly on the same CSV.
    """
    z = np.asarray(z, float); vs = np.asarray(vs, float)
    if z[-1] < 30.0:
        return float("nan")
    t = 0.0
    for i in range(len(z) - 1):
        if z[i] >= 30.0:
            break
        bot = min(z[i + 1], 30.0)
        t += (bot - z[i]) / vs[i]
        if bot >= 30.0:
            break
    return 30.0 / t if t > 0 else float("nan")


def _style(ax, fs=1.0):
    """fs scales every font. RESULT goes in the main text, QC in the
    supplement, so RESULT is drawn larger."""
    LB = 14 * fs
    ax[0].set(xlim=(PLOT_FMIN, PLOT_FMAX), ylim=(DISP_VMIN, DISP_VMAX))
    ax[0].set_xlabel("Frequency (Hz)", fontsize=LB)
    ax[0].set_ylabel("Phase velocity (m/s)", fontsize=LB)
    ax[0].text(0.97, 0.95, SITE, transform=ax[0].transAxes, fontsize=16 * fs,
               fontweight="bold", ha="right", va="top")
    _efmin = PLOT_FMIN if ELL_FMIN_AX is None else ELL_FMIN_AX
    _efmax = PLOT_FMAX if ELL_FMAX_AX is None else ELL_FMAX_AX
    ax[1].set(xlim=(_efmin, _efmax), ylim=(ELL_VMIN, ELL_VMAX))
    ax[1].set_xlabel("Frequency (Hz)", fontsize=LB)
    ax[1].set_ylabel("Ellipticity", fontsize=LB)
    ax[2].set(ylim=(ZMAX, 0), xlim=(VS_VMIN, VS_VMAX))
    ax[2].set_xlabel("Vs (m/s)", fontsize=LB)
    ax[2].set_ylabel("Depth (m)", fontsize=LB)
    if len(ax) > 3:                      # (d) near-surface zoom
        ax[3].set(ylim=(ZOOM_DEPTH, 0), xlim=(VS_VMIN, VS_VMAX))
        ax[3].set_xlabel("Vs (m/s)", fontsize=LB)
        ax[3].set_ylabel("Depth (m)", fontsize=LB)
    if LOG_FREQ:
        ax[0].set_xscale("log")
        ax[1].set_xscale("log")
    for a, lb in zip(ax, "abcd"):
        if lb in "cd":       # profile panels: the curve starts top-left, so
            a.text(0.03, 0.02, f"({lb})", transform=a.transAxes,   # label below
                   fontsize=14 * fs, fontweight="bold", va="bottom", ha="left",
                   zorder=12)
        else:
            a.text(0.02, 0.98, f"({lb})", transform=a.transAxes,
                   fontsize=14 * fs, fontweight="bold", va="top", ha="left")
    for a in ax:
        a.grid(alpha=.3)
        a.tick_params(labelsize=12 * fs)


def _shared_legend(fig, ax0, ncol=6, y=-0.02):
    h, l = ax0.get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, y), ncol=ncol,
               fontsize=12.5, frameon=False)


def _parse_args():
    import argparse
    p = argparse.ArgumentParser(
        description="Re-plot QC and RESULT figures from a saved ensemble "
                    "(no re-inversion). Paths/bands must match the run.")
    p.add_argument("site", nargs="?", default=SITE)
    p.add_argument("--disp", default=None, help="dispersion file")
    p.add_argument("--ell", default=None, help="ellipticity file (the one used)")
    p.add_argument("--ell-band", nargs=2, type=float, metavar=("FMIN", "FMAX"),
                   default=None, help="ellipticity fit window used, e.g. 7 16")
    p.add_argument("--disp-band", nargs=2, type=float, metavar=("FMIN", "FMAX"),
                   default=None, help="dispersion fit window used")
    p.add_argument("--outdir", default=None,
                   help="folder holding <site>_ensemble.pkl (default jointinv/<site>)")
    # --- axis controls ---
    p.add_argument("--freq", nargs=2, type=float, metavar=("FMIN", "FMAX"),
                   default=None, help="x-axis Hz for the dispersion panel "
                   "(and ellipticity too, unless --ell-freq is given)")
    p.add_argument("--ell-freq", nargs=2, type=float, metavar=("FMIN", "FMAX"),
                   default=None, help="separate x-axis Hz for the ellipticity "
                   "panel, to zoom it differently from dispersion "
                   "(e.g. --freq 2 20 --ell-freq 0.5 10)")
    p.add_argument("--vel", nargs=2, type=float, metavar=("VMIN", "VMAX"),
                   default=None, help="dispersion y-axis, m/s")
    p.add_argument("--ell-y", nargs=2, type=float, metavar=("MIN", "MAX"),
                   default=None, help="ellipticity y-axis")
    p.add_argument("--vs", nargs=2, type=float, metavar=("VMIN", "VMAX"),
                   default=None, help="Vs profile x-axis, m/s")
    p.add_argument("--zmax", type=float, default=None, help="depth axis max, m")
    p.add_argument("--result-best-n", type=int, default=None,
                   help="number of lowest-misfit models, pooled across all "
                        "retained parameterisations, whose median is drawn as "
                        "the third curve on RESULT (default 100). Distinct "
                        "from --best-n, which changes the ensemble itself.")
    p.add_argument("--zoom-depth", type=float, default=None,
                   help="depth (m) of the near-surface panel (d) on RESULT "
                        "(default 35; 0 removes the panel)")
    p.add_argument("--band-mode", choices=["across", "pooled"], default=None,
                   help="what the p16-p84 band represents: 'across' (default) "
                        "= spread of the per-parameterisation medians; "
                        "'pooled' = spread of the individual models, equally "
                        "sampled from each parameterisation, which also "
                        "includes the within-parameterisation uncertainty")
    p.add_argument("--shade-resolution", action="store_true",
                   help="mark what the inverted dispersion resolves "
                        "(Foti et al., 2018): grey the profile below "
                        "lambda_max/3 as indicative only, draw lambda_max/2, "
                        "grey the top lambda_min/3 in the zoom panel, and "
                        "grey the dispersion panel below the lowest inverted "
                        "frequency. The values are printed and written to "
                        "the provenance file.")
    p.add_argument("--layout", choices=["row", "grid", "pub"], default="row",
                   help="RESULT figure layout: 'row' (default, 1 x 4 as in "
                        "replot2) or 'grid' (2 x 2: dispersion and "
                        "ellipticity on top, the two Vs panels below). The "
                        "grid figure is narrower, so at page width its text "
                        "is about 1.6 times larger. Needs the zoom panel "
                        "(--zoom-depth > 0).")
    p.add_argument("--result-font-scale", type=float, default=None,
                   help="font multiplier for the RESULT figure only "
                        "(default 1.35; QC is left at 1.0)")
    p.add_argument("--legend-y", type=float, default=None,
                   help="legend vertical position (less negative = higher)")
    p.add_argument("--log-freq", action="store_true",
                   help="use a log frequency axis on the disp/ellipticity panels")
    p.add_argument("--frac", type=float, default=None,
                   help="ensemble fraction for the RESULT band/median "
                        "(default 0.30; try 0.10 for a sharper profile)")
    p.add_argument("--best-n", type=int, default=None,
                   help="use the best N models instead of a fraction "
                        "(e.g. 10 to match a 'best-10' profile)")
    p.add_argument("--exclude-params", nargs="+", default=None,
                   help="parameterisation names to drop from the pooled "
                        "ensemble, e.g. --exclude-params LN3 LR1.2")
    p.add_argument("--n-resample", type=int, default=None,
                   help="number of log-spaced dispersion points the inversion "
                        "used (match the run; default 14). Shown as filled "
                        "black markers; the raw picks are grey open circles.")
    return p.parse_args()


def main():
    global SITE, DISP_FILE, ELL_FILE, OUTDIR, ELL_FMIN, ELL_FMAX, DISP_FMIN, DISP_FMAX
    global PLOT_FMIN, PLOT_FMAX, DISP_VMIN, DISP_VMAX, ELL_VMIN, ELL_VMAX
    global VS_VMIN, VS_VMAX, ZMAX, FGRID, PGRID, ZGRID, LEGEND_Y, LOG_FREQ
    global ENSEMBLE_FRACTION, BEST_N, EXCLUDE_PARAMS
    global ELL_FMIN_AX, ELL_FMAX_AX, RESULT_FONT_SCALE, BAND_MODE
    global RESULT_BEST_N, ZOOM_DEPTH
    a = _parse_args()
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
    # axis overrides
    if a.freq:
        PLOT_FMIN, PLOT_FMAX = a.freq
    if a.ell_freq:
        ELL_FMIN_AX, ELL_FMAX_AX = a.ell_freq
    # rebuild FGRID over the union of the two panel ranges so both forward
    # curves are computed fully even when zoomed differently
    if a.freq or a.ell_freq:
        _flo = PLOT_FMIN if ELL_FMIN_AX is None else min(PLOT_FMIN, ELL_FMIN_AX)
        _fhi = PLOT_FMAX if ELL_FMAX_AX is None else max(PLOT_FMAX, ELL_FMAX_AX)
        FGRID = np.linspace(_flo, _fhi, 120)
        PGRID = np.sort(1.0 / FGRID)
    if a.vel:
        DISP_VMIN, DISP_VMAX = a.vel
    if a.ell_y:
        ELL_VMIN, ELL_VMAX = a.ell_y
    if a.vs:
        VS_VMIN, VS_VMAX = a.vs
    if a.zmax:
        ZMAX = a.zmax
        ZGRID = np.linspace(0, ZMAX, 401)
    LEGEND_Y = a.legend_y if a.legend_y is not None else -0.01
    global RESULT_LAYOUT, SHADE_RES
    RESULT_LAYOUT = a.layout
    SHADE_RES = a.shade_resolution
    if a.log_freq:
        LOG_FREQ = True
    if a.frac is not None:
        ENSEMBLE_FRACTION = a.frac
    BEST_N = a.best_n
    EXCLUDE_PARAMS = a.exclude_params or []
    if a.result_best_n:
        RESULT_BEST_N = a.result_best_n
    if a.zoom_depth is not None:
        ZOOM_DEPTH = a.zoom_depth
    if a.band_mode:
        BAND_MODE = a.band_mode
    if a.result_font_scale:
        RESULT_FONT_SCALE = a.result_font_scale
    if a.n_resample:
        globals()["N_DISP_RESAMPLE"] = a.n_resample

    pkl = os.path.join(OUTDIR, f"{SITE}_ensemble.pkl")
    if not os.path.exists(pkl):
        raise SystemExit(f"\nNo ensemble found: {pkl}\n"
                         f"Check --outdir / site, or run the inversion first.\n")
    results = pickle.load(open(pkl, "rb"))
    per_d, v_d, s_d, disp_full = load_dispersion()
    per_e, hv_e, mad_e, ell_full = load_ellipticity()

    ref = None
    if REF_PROFILE and os.path.exists(REF_PROFILE):
        r = pd.read_csv(REF_PROFILE)
        ref = (r["BestN_Median_Vs_ms"].values, r["Depth_m"].values)

    # ---- QC figure: median of best QC_NBEST per parameterisation ----
    def _score(m):
        # median misfit of the best ENSEMBLE_FRACTION -- identical to
        # _param_score in jointinversion_FSauto.py, so the scores printed
        # here match those on the original QC figure.
        n_frac = max(20, int(ENSEMBLE_FRACTION * len(m)))
        return float(np.median(np.sort(m)[:n_frac]))
    fig, ax = plt.subplots(1, 3, figsize=(16.5, 6))
    colors = cm.tab10(np.linspace(0, 1, len(results)))
    for (name, (models, mis)), col in zip(results.items(), colors):
        idx = np.argsort(mis)[:max(20, int(ENSEMBLE_FRACTION * len(mis)))]
        D, E, V = [], [], []
        for j in idx:
            d, e = forward(models[j])
            D.append(d)
            E.append(e)
            V.append(to_profile(models[j]))
        sc = _score(mis)
        _excl_norm = {p.strip().upper() for p in EXCLUDE_PARAMS}
        _is_manual = name.strip().upper() in _excl_norm
        auto = MISFIT_EXCLUDE is not None and sc > MISFIT_EXCLUDE
        excl = auto or _is_manual
        manual = _is_manual and not auto
        ls = "--" if excl else "-"
        lw = 1.4 if excl else 1.8
        al = 0.55 if excl else 1.0
        if manual:
            lab = f"{name} (φ={sc:.2f}, excluded)"
        elif excl:
            lab = f"{name} (φ={sc:.2f}, excluded)"
        else:
            lab = f"{name} (φ={sc:.2f})"
        ax[0].plot(FGRID, np.nanmedian(D, 0), color=col, lw=lw, ls=ls,
                   alpha=al, label=lab)
        ax[1].plot(FGRID, np.nanmedian(E, 0), color=col, lw=lw, ls=ls, alpha=al)
        ax[2].plot(np.median(V, 0), ZGRID, color=col, lw=lw, ls=ls, alpha=al)
        # faint p16-p84 band of this parameterisation's best-QC_NBEST models
        if not excl:
            d16, d84 = np.nanpercentile(D, [16, 84], 0)
            e16, e84 = np.nanpercentile(E, [16, 84], 0)
            v16, v84 = np.percentile(V, [16, 84], 0)
            ax[0].fill_between(FGRID, d16, d84, color=col, alpha=0.15, lw=0)
            ax[1].fill_between(FGRID, e16, e84, color=col, alpha=0.15, lw=0)
            ax[2].fill_betweenx(ZGRID, v16, v84, color=col, alpha=0.15, lw=0)
    ax[0].plot(disp_full[0], disp_full[1], color="0.55", lw=1.4, alpha=.85,
               zorder=1, label="SWD (full)")
    ax[0].plot(disp_full[0], disp_full[1], "o", mfc="none", mec="0.55",
               mew=1.1, ms=6, zorder=8, label="Original picks")
    ax[0].errorbar(1 / per_d, v_d * 1000, yerr=s_d * 1000, fmt="ko",
                   ms=5, capsize=3, zorder=9)
    ax[1].plot(*ell_full, color="0.55", lw=1.4, alpha=.85, zorder=1)
    ax[0].plot([], [], color="0.55", lw=1.4, label="Ellipticity (full)")
    lo, hi = hv_e / mad_e, hv_e * mad_e
    ax[1].errorbar(1 / per_e, hv_e, yerr=[hv_e - lo, hi - hv_e], fmt="ko",
                   ms=6, capsize=3, zorder=9)
    if ref is not None:
        ax[2].plot(ref[0], ref[1], "k-", lw=2.6, zorder=9)
        ax[0].plot([], [], "k-", lw=2.6, label=REF_LABEL)
    _style(ax, fs=1.15)
    if LOG_FREQ:                     # plain-number frequency ticks (as RESULT)
        from matplotlib.ticker import FuncFormatter, NullFormatter
        for _a in ax[:2]:
            _lo, _hi = _a.get_xlim()
            _tk = [t for t in (0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50)
                   if _lo <= t <= _hi]
            if _hi / _lo > 300:          # wide axis: decades only
                _tk = [t for t in (0.1, 1, 10) if _lo <= t <= _hi]
            _a.set_xticks(_tk)
            _a.xaxis.set_major_formatter(FuncFormatter(lambda x, _p: f"{x:g}"))
            _a.xaxis.set_minor_formatter(NullFormatter())
    _shared_legend(fig, ax[0], ncol=4, y=LEGEND_Y)
    _nrow = int(np.ceil(len(ax[0].get_legend_handles_labels()[0]) / 4.0))
    fig.text(0.5, LEGEND_Y - 0.045 - 0.062 * _nrow,
             rf"Curves are the median of the best {int(ENSEMBLE_FRACTION*100)}% of models of each "
             rf"parameterisation; $\varphi$ = their median misfit",
             ha="center", va="top", fontsize=12.5)
    fig.savefig(os.path.join(OUTDIR, f"{SITE}_QC_parameterisations.png"),
                dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ---- RESULT figure ----
    # auto-exclude by misfit threshold
    excl = ([] if MISFIT_EXCLUDE is None
            else [k for k, (_, m) in results.items() if _score(m) > MISFIT_EXCLUDE])
    # add manual exclusions (case-insensitive, whitespace-tolerant matching)
    if EXCLUDE_PARAMS:
        keymap = {k.strip().upper(): k for k in results}   # normalized -> real key
        for name in EXCLUDE_PARAMS:
            norm = name.strip().upper()
            if norm in keymap:
                real = keymap[norm]
                if real not in excl:
                    excl.append(real)
            else:
                print(f"  WARNING: --exclude-params '{name}' matches no "
                      f"parameterisation (available: {list(results.keys())})")
    ret = [k for k in results if k not in excl]
    print(f"RESULT ensemble: retained {ret}  |  excluded {excl}")
    if not ret:
        raise SystemExit("All parameterisations excluded: nothing to plot.")

    # RESULT = variability ACROSS parameterisations. For each retained
    # parameterisation we take its best-ENSEMBLE_FRACTION median (the curve
    # shown in the
    # QC figure), then summarise the spread of those per-parameterisation
    # medians. The uncertainty therefore reflects parameterisation
    # non-uniqueness (how much the answer depends on the choice of layering),
    # which is the honest dominant source of uncertainty here.
    # BAND_MODE controls what the reported uncertainty represents.
    #   "across" : percentiles over the per-parameterisation medians. Captures
    #              only how much the answer depends on the choice of layering.
    #   "pooled" : percentiles over the individual models themselves, taking an
    #              equal number from each retained parameterisation so none
    #              dominates. Captures the within-parameterisation spread as
    #              well, so the band is wider and the profile smoother.
    # The reported median is the median of the per-parameterisation medians in
    # both cases, so only the band changes.
    Dm, Em, Vm, V30m = [], [], [], []
    Dp, Ep, Vp_, V30p = [], [], [], []
    rng = np.random.default_rng(1)
    per_param = []
    for k in ret:
        mo, mi = results[k]
        idx = np.argsort(mi)[:max(20, int(ENSEMBLE_FRACTION * len(mi)))]
        per_param.append((k, idx, mo))
    n_each = min(len(idx) for _, idx, _ in per_param)
    n_each = min(n_each, 300)                 # cap the forward modelling
    for k, idx, mo in per_param:
        sub = idx if len(idx) <= n_each else rng.choice(idx, n_each, replace=False)
        dd, ee, vv, v30 = [], [], [], []
        for j in sub:
            d, e = forward(mo[j])
            dd.append(d); ee.append(e)
            vv.append(to_profile(mo[j]))
            v30.append(vs30_exact(mo[j]))
        Dm.append(np.nanmedian(dd, 0))       # this parameterisation's median disp
        Em.append(np.nanmedian(ee, 0))       #                     median ellipticity
        Vm.append(np.median(vv, 0))          #                     median Vs profile
        V30m.append(np.median(v30))          #                     median Vs30
        Dp.extend(dd); Ep.extend(ee); Vp_.extend(vv); V30p.extend(v30)

    # Median of the RESULT_BEST_N lowest-misfit models pooled across all retained
    # parameterisations, ranked on misfit alone. Unlike the median-of-medians
    # this is not weighted equally per parameterisation, so it is dominated by
    # whichever converged best -- which is also why its interfaces stay
    # sharper: the contributing models come from a single family and place
    # their boundaries at similar depths.
    _pool = [(results[k][1][j], k, j) for k in ret
             for j in range(len(results[k][1]))]
    _pool.sort(key=lambda t: t[0])
    _sel = _pool[:RESULT_BEST_N]
    _cnt = {}
    for _, k, _j in _sel:
        _cnt[k] = _cnt.get(k, 0) + 1
    dB, eB, vB, v30B = [], [], [], []
    for _, k, j in _sel:
        d, e = forward(results[k][0][j])
        dB.append(d); eB.append(e)
        vB.append(to_profile(results[k][0][j]))
        v30B.append(vs30_exact(results[k][0][j]))
    d_best = np.nanmedian(dB, 0)
    e_best = np.nanmedian(eB, 0)
    v_best = np.median(vB, 0)
    dB16, dB84 = np.nanpercentile(dB, [16, 84], axis=0)
    eB16, eB84 = np.nanpercentile(eB, [16, 84], axis=0)
    vB16, vB84 = np.percentile(vB, [16, 84], axis=0)
    b16, b84 = np.percentile(v30B, 16), np.percentile(v30B, 84)
    print(f"  best-{RESULT_BEST_N} pooled: "
          f"misfit {_sel[0][0]:.3f}-{_sel[-1][0]:.3f}   "
          f"from {', '.join(f'{k}:{n}' for k, n in sorted(_cnt.items()))}")

    D = np.array(Dm); E = np.array(Em); VS = np.array(Vm)
    V30 = np.array(V30m)
    if BAND_MODE == "pooled":
        Db = np.array(Dp); Eb = np.array(Ep); VSb = np.array(Vp_)
        V30b = np.array(V30p)
        print(f"  band from pooled models: {n_each} per parameterisation "
              f"x {len(ret)} = {len(V30b)}")
    else:
        Db, Eb, VSb, V30b = D, E, VS, V30
    # Vs30 is taken from the profiles that are actually drawn, so the number
    # in the legend is the Vs30 of the plotted median line and site_metrics.py
    # reproduces it exactly from the CSV. The band is the Vs30 of the p16 and
    # p84 profiles: those are percentile envelopes rather than models, so the
    # range brackets the profile uncertainty rather than being a percentile of
    # a Vs30 distribution.
    med_models = float(np.median(V30))          # kept for reporting only
    mean = V30.mean()

    d50 = np.nanmedian(D, axis=0)
    e50 = np.nanmedian(E, axis=0)
    v50 = np.median(VS, axis=0)
    dmn = np.nanmean(D, axis=0)
    emn = np.nanmean(E, axis=0)
    vmn = np.mean(VS, axis=0)
    d16, d84 = np.nanpercentile(Db, [16, 84], axis=0)
    e16, e84 = np.nanpercentile(Eb, [16, 84], axis=0)
    v16, v84 = np.percentile(VSb, [16, 84], axis=0)
    # Vs30 is reported from the distribution of per-model values: the median
    # and the 16th-84th percentiles are then the same statistic on the same
    # population, so the central value always lies inside the interval.
    # Taking the central value from the plotted median profile instead does
    # not guarantee that, because Vs30 is a travel-time average and the
    # median of a set of Vs30 values is not the Vs30 of the median profile.
    # The profile-based value is still computed and reported for reference.
    med = float(np.median(V30b))
    p16, p84 = np.percentile(V30b, 16), np.percentile(V30b, 84)
    _prof = vs30_from_profile(ZGRID, v50)
    v30_best = float(np.median(v30B))
    _env16 = vs30_from_profile(ZGRID, v16)
    _env84 = vs30_from_profile(ZGRID, v84)
    print(f"  Vs30 {med:.0f} m/s   p16-p84 {p16:.0f}-{p84:.0f}   "
          f"(per-model distribution, n={len(V30b)})")
    print(f"    for reference: median profile gives {_prof:.0f} m/s; "
          f"percentile-envelope range {min(_env16,_env84):.0f}-"
          f"{max(_env16,_env84):.0f} m/s")
    if not (p16 <= med <= p84):
        print("    ! central value outside the interval -- should not happen")
    band, red = "#3498db", "#c0392b"

    pct = int(ENSEMBLE_FRACTION * 100)
    FS = RESULT_FONT_SCALE
    _npan = 4 if ZOOM_DEPTH and ZOOM_DEPTH > 0 else 3
    _grid = (RESULT_LAYOUT == "grid" and _npan == 4)
    # "pub": publication layout. (a) dispersion and (b) ellipticity stacked in
    # the left column, (c) full profile and (d) near-surface zoom as two tall
    # panels beside them. The best-N band is not filled (it hid the median
    # band); the best-N median stays as the dashed line.
    _pub = (RESULT_LAYOUT == "pub" and _npan == 4)
    # best-N percentile range: thin grey outlines instead of a filled band
    _OUT = dict(color="0.40", lw=0.9, ls="-", zorder=3)
    if _pub:
        from matplotlib.gridspec import GridSpec
        fig = plt.figure(figsize=(15.0, 8.0))
        _gs = GridSpec(2, 3, figure=fig, width_ratios=[1.35, 1, 1],
                       left=0.065, right=0.99, top=0.985, bottom=0.215,
                       wspace=0.27, hspace=0.30)
        ax = [fig.add_subplot(_gs[0, 0]), fig.add_subplot(_gs[1, 0]),
              fig.add_subplot(_gs[:, 1]), fig.add_subplot(_gs[:, 2])]
    elif _grid:
        # 2 x 2: (a) dispersion, (b) ellipticity / (c) Vs profile, (d) zoom
        # top row (data) one third of the height, bottom row (Vs models)
        # two thirds, so the profiles are drawn long
        fig, _axg = plt.subplots(2, 2, figsize=(13.0, 14.5),
                                 gridspec_kw={"height_ratios": [1, 2]})
        ax = _axg.ravel()
    else:
        fig, ax = plt.subplots(1, _npan,
                               figsize=((16.5 if _npan == 3 else 20.5) * 1.06,
                                        6 * 1.06))

    # Show the modelled dispersion only over the band that was actually
    # inverted. Below DISP_FMIN nothing constrains the model, and the
    # fundamental-mode forward calculation degenerates there (wavelength >>
    # model depth), so plotting it would imply a fit that was never sought.
    # The ellipticity panel is left unmasked: its full curve is informative
    # even outside the fitted window.
    _dlo = DISP_FMIN if DISP_FMIN is not None else -np.inf
    _dhi = DISP_FMAX if DISP_FMAX is not None else np.inf
    _dm = (FGRID >= _dlo) & (FGRID <= _dhi)
    _fd = FGRID[_dm]
    ax[0].fill_between(_fd, d16[_dm], d84[_dm], color=band, alpha=.28)
    (ax[0].plot(_fd, dB16[_dm], _fd, dB84[_dm], **_OUT) if _pub else ax[0].fill_between(_fd, dB16[_dm], dB84[_dm], color=BEST_BAND_C, alpha=.45))
    ax[0].plot(_fd, d50[_dm], color=band, lw=2.4)
    ax[0].plot(_fd, d_best[_dm], color="k", lw=1.8, ls="--")
    ax[0].plot(disp_full[0], disp_full[1], color="0.55", lw=1.4, alpha=.85,
               zorder=1, label="SWD (full)")
    ax[0].plot(disp_full[0], disp_full[1], "o", mfc="none", mec="0.55",
               mew=1.1, ms=6, zorder=8, label="Original picks")
    ax[0].errorbar(1 / per_d, v_d * 1000, yerr=s_d * 1000, fmt="ko",
                   ms=5, capsize=3, zorder=9)
    if ref is not None:
        ax[0].plot([], [], color=red, lw=2.4, label=REF_LABEL)
    ax[1].plot(*ell_full, color="0.55", lw=1.4, alpha=.85, zorder=1,
               label="Ellipticity (full)")
    ax[1].fill_between(FGRID, e16, e84, color=band, alpha=.28)
    (ax[1].plot(FGRID, eB16, FGRID, eB84, **_OUT) if _pub else ax[1].fill_between(FGRID, eB16, eB84, color=BEST_BAND_C, alpha=.45))
    ax[1].plot(FGRID, e50, color=band, lw=2.4)
    ax[1].plot(FGRID, e_best, color="k", lw=1.8, ls="--")
    lo, hi = hv_e / mad_e, hv_e * mad_e
    ax[1].errorbar(1 / per_e, hv_e, yerr=[hv_e - lo, hi - hv_e], fmt="ko",
                   ms=6, capsize=3, zorder=9)
    ax[2].fill_betweenx(ZGRID, v16, v84, color=band, alpha=.28)
    (ax[2].plot(vB16, ZGRID, vB84, ZGRID, **_OUT) if _pub else ax[2].fill_betweenx(ZGRID, vB16, vB84, color=BEST_BAND_C, alpha=.45))
    ax[2].plot(v50, ZGRID, color=band, lw=2.4)
    ax[2].plot(v_best, ZGRID, color="k", lw=1.8, ls="--")
    if ref is not None:
        ax[2].plot(ref[0], ref[1], color=red, lw=2.4, label=REF_LABEL)

    if _npan == 4:
        # (d) repeats (c) over the top ZOOM_DEPTH metres, where Vs30 is set and
        # where the 185 m axis compresses all of the structure.
        ax[3].fill_betweenx(ZGRID, v16, v84, color=band, alpha=.28)
        (ax[3].plot(vB16, ZGRID, vB84, ZGRID, **_OUT) if _pub else ax[3].fill_betweenx(ZGRID, vB16, vB84, color=BEST_BAND_C, alpha=.45))
        ax[3].plot(v50, ZGRID, color=band, lw=2.4)
        ax[3].plot(v_best, ZGRID, color="k", lw=1.8, ls="--")
        if ref is not None:
            ax[3].plot(ref[0], ref[1], color=red, lw=2.4)
        ax[3].axhline(30.0, color="0.35", lw=1.1, ls="-.", zorder=6)
        ax[3].text(0.97, 30.0, "30 m", transform=ax[3].get_yaxis_transform(),
                   ha="right", va="bottom", fontsize=10 * FS, color="0.30")

    _style(ax, fs=FS)

    if SHADE_RES:
        # Depth range resolved by the inverted dispersion curve (Foti et al.,
        # 2018): about lambda_min/3 at the top, lambda_max/3 to lambda_max/2
        # at the bottom, with lambda = V/f taken at the highest and lowest
        # INVERTED frequencies.
        global RES_INFO
        _f = 1.0 / np.asarray(per_d)
        _v = np.asarray(v_d) * 1000.0
        _ilo, _ihi = int(np.argmin(_f)), int(np.argmax(_f))
        _lmax, _lmin = _v[_ilo] / _f[_ilo], _v[_ihi] / _f[_ihi]
        RES_INFO = dict(fmin=_f[_ilo], vfmin=_v[_ilo], lmax=_lmax,
                        fmax=_f[_ihi], vfmax=_v[_ihi], lmin=_lmin)
        print(f"  resolution: lambda_max {_lmax:.0f} m "
              f"({_v[_ilo]:.0f} m/s at {_f[_ilo]:.1f} Hz) -> lambda_max/2 "
              f"{_lmax/2:.0f} m, lambda_max/3 {_lmax/3:.0f} m;  lambda_min "
              f"{_lmin:.1f} m ({_v[_ihi]:.0f} m/s at {_f[_ihi]:.1f} Hz) -> "
              f"lambda_min/3 {_lmin/3:.1f} m")
        _g = dict(color="0.45", alpha=0.16, lw=0, zorder=0.6)
        # (a) dispersion: frequencies below the lowest inverted one
        _x0 = ax[0].get_xlim()[0]
        if _f[_ilo] > _x0:
            ax[0].axvspan(_x0, _f[_ilo], **_g)
            ax[0].set_xlim(left=_x0)
        # (c) full profile: below lambda_max/3 is indicative only
        _zb = ax[2].get_ylim()[0]
        if _lmax / 3 < _zb:
            ax[2].axhspan(_lmax / 3, _zb, **_g)
            ax[2].axhline(_lmax / 3, color="0.25", lw=1.1, ls="--", zorder=6)
            ax[2].text(0.97, _lmax / 3, rf"$\lambda_{{max}}/3$ = {_lmax/3:.0f} m",
                       transform=ax[2].get_yaxis_transform(), ha="right",
                       va="bottom", fontsize=10 * FS, color="0.20")
        if _lmax / 2 < _zb:
            ax[2].axhline(_lmax / 2, color="0.25", lw=1.1, ls=":", zorder=6)
            ax[2].text(0.97, _lmax / 2, rf"$\lambda_{{max}}/2$ = {_lmax/2:.0f} m",
                       transform=ax[2].get_yaxis_transform(), ha="right",
                       va="bottom", fontsize=10 * FS, color="0.20")
        # (d) zoom: layering above lambda_min/3 is not resolved
        if _npan == 4 and _lmin / 3 < ax[3].get_ylim()[0]:
            ax[3].axhspan(0.0, _lmin / 3, **_g)
            ax[3].axhline(_lmin / 3, color="0.25", lw=1.1, ls="--", zorder=6)
            ax[3].text(0.97, _lmin / 3, rf"$\lambda_{{min}}/3$ = {_lmin/3:.1f} m",
                       transform=ax[3].get_yaxis_transform(), ha="right",
                       va="top", fontsize=10 * FS, color="0.20")
            if _lmax / 3 < ax[3].get_ylim()[0]:
                ax[3].axhspan(_lmax / 3, ax[3].get_ylim()[0], **_g)

    # Per-panel legends carry only what is unique to that panel; everything
    # common to two or three panels goes in one figure-level legend below.
    ax[0].legend(fontsize=10 * FS, loc="lower left", framealpha=0.9)
    ax[1].legend(fontsize=10 * FS, loc="upper right", framealpha=0.9)

    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    shared = [
        Line2D([], [], color=band, lw=2.4,
               label=rf"Median   $V_{{S30}}$ = {med:.0f} m/s "
                     rf"(p$_{{16}}$–p$_{{84}}$ {p16:.0f}–{p84:.0f})"),
        Patch(facecolor=band, alpha=.28, label="p16\u2013p84, median"),
        Line2D([], [], color="k", lw=1.8, ls="--",
               label=rf"Best-{RESULT_BEST_N} median   $V_{{S30}}$ = "
                     rf"{v30_best:.0f} m/s "
                     rf"(p$_{{16}}$–p$_{{84}}$ {b16:.0f}–{b84:.0f})"),
        Patch(facecolor=BEST_BAND_C, alpha=.45,
              label=f"p16\u2013p84, best-{RESULT_BEST_N}"),
        Line2D([], [], marker="o", color="k", ls="none", ms=5,
               label="Inverted band"),
    ]
    if SHADE_RES:
        shared.append(Patch(facecolor="0.45", alpha=0.16, edgecolor="0.6",
                            label="Not resolved by the dispersion data"))
    if ref is not None:
        shared.append(Line2D([], [], color="k", lw=2.4, label=REF_LABEL))
    _ly = LEGEND_Y if LEGEND_Y is not None else 0.015
    if (_grid or _pub) and LOG_FREQ:
        # plain numbers (2, 5, 10, 20) on the log frequency axes instead of
        # the small "2 x 10^0" minor-tick labels
        from matplotlib.ticker import LogLocator, FuncFormatter, NullFormatter
        for _a in (ax[0], ax[1]):
            _a.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
            _a.xaxis.set_major_formatter(FuncFormatter(lambda x, _p: f"{x:g}"))
            _a.xaxis.set_minor_formatter(NullFormatter())
    if _pub:
        shared = [(Line2D([], [], color="0.40", lw=0.9, label=h.get_label())
                   if h.get_label().startswith("p16\u2013p84, best") else h)
                  for h in shared]
        for _a in ax:
            _a.grid(alpha=.22, lw=0.6)
            for _sp in _a.spines.values():
                _sp.set_linewidth(0.9)
        ax[3].set_ylabel("")
        ax[0].set_xlabel("")
        fig.legend(handles=shared, loc="lower center", ncol=3,
                   fontsize=10 * FS, frameon=False, bbox_to_anchor=(0.5, 0.0),
                   columnspacing=2.2, handlelength=2.4, handletextpad=0.6,
                   labelspacing=0.5)
        fig.savefig(os.path.join(OUTDIR, f"{SITE}_RESULT.pdf"),
                    bbox_inches="tight", pad_inches=0.03)
    elif _grid:
        fig.tight_layout(rect=(0, 0.095, 1, 1), h_pad=2.0, w_pad=2.0)
        fig.legend(handles=shared, loc="lower center", ncol=2,
                   fontsize=10 * FS, frameon=False,
                   bbox_to_anchor=(0.5, 0.0 if LEGEND_Y == -0.01 else _ly),
                   columnspacing=2.4, handlelength=2.6)
    else:
        fig.tight_layout(rect=(0, 0.13, 1, 1))     # reserve the strip first
        fig.legend(handles=shared, loc="lower center", ncol=3,
                   fontsize=10 * FS, frameon=False, bbox_to_anchor=(0.5, _ly),
                   columnspacing=2.4, handlelength=2.6)
    fig.savefig(os.path.join(OUTDIR, f"{SITE}_RESULT.png"),
                dpi=(300 if _pub else 150), bbox_inches="tight",
                pad_inches=(0.03 if _pub else 0.1))
    plt.close(fig)

    # Write the profile that this replot actually used, so downstream scripts
    # (site_metrics.py, vs_lithology_figure.py) read the ensemble after
    # exclusions rather than whatever the original inversion left behind.
    # Column names and order match the file the inversion writes, with the
    # best-N column appended; no comment header, so a plain read_csv works.
    csv_path = os.path.join(OUTDIR, f"{SITE}_profile.csv")
    with open(csv_path, "w") as fh:
        fh.write("Depth_m,Vs_median_ms,Vs_mean_ms,Vs_p16_ms,Vs_p84_ms,"
                 f"Vs_best{RESULT_BEST_N}_ms\n")
        for zz, a_, m_, b_, c_, d_ in zip(ZGRID, v50, vmn, v16, v84, v_best):
            fh.write(f"{zz:.4f},{a_:.6f},{m_:.6f},{b_:.6f},{c_:.6f},"
                     f"{d_:.6f}\n")
    # provenance alongside, since the CSV itself must stay header-free
    with open(os.path.join(OUTDIR, f"{SITE}_profile_provenance.txt"), "w") as fh:
        fh.write(f"site           : {SITE}\n")
        fh.write(f"retained       : {', '.join(ret)}\n")
        fh.write(f"excluded       : "
                 f"{', '.join(EXCLUDE_PARAMS) if EXCLUDE_PARAMS else 'none'}\n")
        fh.write(f"ensemble       : best {pct}% of each parameterisation\n")
        fh.write(f"band mode      : {BAND_MODE}\n")
        fh.write(f"depth grid     : 0-{ZMAX:g} m, {len(ZGRID)} points\n")
        fh.write("Vs30 definition: median and p16-p84 are percentiles of "
                 "Vs30 computed per model,\n")
        fh.write("                 over the best 10% of each retained "
                 "parameterisation\n")
        fh.write(f"Vs30 (profile) : {_prof:.1f} m/s  "
                 f"[reference only: Vs30 of the plotted median profile]\n")
        fh.write(f"Vs30 median    : {med:.1f} m/s\n")
        if RES_INFO:
            _r = RES_INFO
            fh.write(f"lambda_max     : {_r['lmax']:.0f} m "
                     f"({_r['vfmin']:.0f} m/s at {_r['fmin']:.2f} Hz); "
                     f"/2 = {_r['lmax']/2:.0f} m, /3 = {_r['lmax']/3:.0f} m\n")
            fh.write(f"lambda_min     : {_r['lmin']:.1f} m "
                     f"({_r['vfmax']:.0f} m/s at {_r['fmax']:.2f} Hz); "
                     f"/3 = {_r['lmin']/3:.1f} m\n")
        fh.write(f"Vs30 p16-p84   : {p16:.1f}-{p84:.1f} m/s\n")
        fh.write(f"Vs30 best-{RESULT_BEST_N}  : {v30_best:.1f} m/s\n")
    print(f"  wrote {SITE}_profile.csv ({len(ZGRID)} depths, 0-{ZMAX:g} m) "
          f"and {SITE}_profile_provenance.txt")

    print(f"Replotted {SITE}: Vs30 median {med:.0f} "
          f"(p16-p84 {p16:.0f}-{p84:.0f}), excluded={excl or 'none'}")
    print(f"Wrote {SITE}_QC_parameterisations.png and {SITE}_RESULT.png in {OUTDIR}/")


if __name__ == "__main__":
    main()
