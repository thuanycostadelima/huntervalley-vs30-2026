# Hunter Valley VS30: joint inversion of Rayleigh-wave dispersion and ellipticity

Code and input data behind the Geoscience Australia Record

> Costa de Lima, T. P., Allen, T. I., Ebrahimi, R. (2026). *Shear-Wave Velocity
> Measurements from Seismic Nodal Array Analysis in the Hunter Valley, New South
> Wales.* Record 2026/xx. Geoscience Australia, Canberra.
> *(record number and DOI to be added on publication)*

The record reports shear-wave velocity (VS) profiles and VS30 at eight sites in the
Hunter Valley, New South Wales, from ambient-noise recordings of temporary nodal
arrays. This repository holds what is needed to reproduce the inversions:

- the inversion and plotting code,
- for each site, the dispersion curve and the ellipticity curve that were inverted,
- for each site, a text file with the exact commands and settings used.

## What the code does

For each site the fundamental-mode Rayleigh-wave phase-velocity dispersion curve and
the Rayleigh-wave ellipticity curve (RayDec) are inverted together for a layered
VS model. The forward problem is solved with
[disba](https://github.com/keurfonluu/disba) and the search uses competitive particle
swarm optimisation through [evodcinv](https://github.com/keurfonluu/evodcinv).
Several layer parameterisations are run and the acceptable ones are pooled. Two
families are available:

- **LN/LR** - layering by number (3 to 7 layers) and layering by ratio
  (ratios 1.2, 1.5, 2.0, 3.0), run together;
- **FS** - fine-surface: 5 to 9 thin near-surface layers with depth-dependent
  velocity bounds, for sites with a thin soft layer over stiffer material
  (`--fine-surface`).

The method is described in Section 3.3 and Appendix A of the record.

## Layout

```
code/
    jointinversion_FSauto_v4.py   inversion (writes the ensemble and a QC figure)
    replot5.py                    final figure, VS profile and VS30 from the ensemble
sites/
    <SITE>/
        HOW_TO_RUN.txt            exact commands, settings and the reported result
        <SITE>_dispersion.txt     dispersion picks used (frequency in Hz, slowness in s/m)
        <SITE>_ellipticity.txt    array-median ellipticity used (frequency in Hz, median,
                                  geometric standard deviation across nodes)
environment.yml                   Python environment
```

Sites: RDK10, SING1, SING2, SING4, MSWL1, MSWL2, MSWL3, MSWL5.

## Install

```bash
conda env create -f environment.yml
conda activate swinv
```

The results in the record were obtained with Python 3.11, disba 0.7.0,
evodcinv 2.2.2 and stochopy 2.3.0.

## Run one site

All commands are run from the top folder of the repository. Each
`sites/<SITE>/HOW_TO_RUN.txt` gives the commands for that site. For example, SING1:

```bash
# 1. inversion (six optimiser runs for each of five parameterisations)
python code/jointinversion_FSauto_v4.py SING1 \
    --disp sites/SING1/SING1_dispersion.txt \
    --ell sites/SING1/SING1_ellipticity.txt \
    --disp-band 6.8 19.7 --ell-band 4 15 --fine-surface --fs-bridge auto \
    --max-depth 90 --nu-max 0.49 --maxrun 6 \
    --outdir results/SING1_FS

# 2. inspect results/SING1_FS/SING1_QC_parameterisations.png

# 3. final figure, profile and VS30
python code/replot5.py SING1 \
    --disp sites/SING1/SING1_dispersion.txt \
    --ell sites/SING1/SING1_ellipticity.txt \
    --disp-band 6.8 19.7 --ell-band 4 15 \
    --frac 0.1 --band-mode pooled --log-freq --layout pub --shade-resolution \
    --zmax 90 --freq 2 25 --ell-freq 0.1 25 --vel 200 1300 --vs 0 2500 --ell-y 0 2.5 \
    --outdir results/SING1_FS
```

An inversion takes roughly 15 to 30 minutes per site on a laptop. The optimiser is
stochastic, so a repeat run can differ slightly from the values in the record.

## Main options

`jointinversion_FSauto_v4.py`

| Option | Meaning |
|---|---|
| `--disp`, `--ell` | dispersion and ellipticity input files |
| `--disp-band`, `--ell-band` | frequency limits (Hz) of the data to invert |
| `--max-depth` | maximum model depth (m), about half the longest inverted wavelength |
| `--fine-surface` | use the FS family (default is LN/LR) |
| `--fs-bridge auto` | free layers between the fine stack and the maximum depth |
| `--fs-deep-max` | upper VS bound of the deeper fine layers (km/s; default 2.20) |
| `--nu-max` | upper bound of Poisson's ratio (record: 0.49) |
| `--maxrun` | optimiser runs per parameterisation (record: 6) |
| `--outdir` | output folder |

`replot5.py`

| Option | Meaning |
|---|---|
| `--exclude-params` | parameterisations to leave out after inspection |
| `--frac 0.1` | best 10% of models of each kept parameterisation |
| `--band-mode pooled` | percentile band from the pooled models |
| `--layout pub` | figure layout used in the record |
| `--shade-resolution` | shade what the dispersion data do not resolve |

Run either script with `--help` for the full list.

## Results in the record

| Site | Family | VS30 (m/s), median (16th-84th percentile) | Site class |
|---|---|---|---|
| RDK10 | FS | 541 (478-604) | C/CD |
| SING1 | FS | 498 (461-511) | C/CD |
| SING2 | FS | 405 (398-441) | C/CD |
| SING4 | FS | 531 (502-542) | C/CD |
| MSWL1 | FS | 578 (554-596) | C/BC |
| MSWL2 | FS | 427 (405-453) | C/CD |
| MSWL3 | LN/LR | 930 (796-1027) | B/BC |
| MSWL5 | FS | 577 (534-662) | C/BC |

The percentile range describes the spread of the retained models only; the record
adopts an uncertainty of about 10% on VS30 (Section 6.3).

## Data

The dispersion curves were picked in Geopsy from frequency-wavenumber (Capon),
three-component beamforming and MSPAC analyses of the array recordings. The
ellipticity curves are array medians of single-node RayDec estimates. The raw
waveforms are not included here.

## Software and references

This code relies on software written by others. Please cite it as well:

- **Forward modelling** of Rayleigh-wave dispersion and ellipticity: `disba` (Luu, 2024),
  a Python/numba implementation of the surf96 codes of Computer Programs in Seismology
  (Herrmann, 2013).
- **Inversion**: `evodcinv` (Luu, 2023b), with competitive particle swarm optimisation
  (Luu et al., 2018) from `stochopy` (Luu, 2023a).
- **Parameterisations**: layering by number and by ratio follow the ideas of Geopsy/dinver
  (Wathelet et al., 2020), Cox & Teague (2016) and Vantassel & Cox (2020).
- **Input curves**: dispersion picked in Geopsy (Wathelet et al., 2020); ellipticity from
  RayDec (Hobiger et al., 2009).

References

- Cox, B. R., & Teague, D. P. (2016). Layering ratios: a systematic approach to the inversion of surface wave data in the absence of a priori information. *Geophysical Journal International*, 207(1), 422-438. https://doi.org/10.1093/gji/ggw282
- Herrmann, R. B. (2013). Computer Programs in Seismology: an evolving tool for instruction and research. *Seismological Research Letters*, 84(6), 1081-1088. https://doi.org/10.1785/0220110096
- Hobiger, M., Bard, P.-Y., Cornou, C., & Le Bihan, N. (2009). Single station determination of Rayleigh wave ellipticity by using the random decrement technique (RayDec). *Geophysical Research Letters*, 36(14). https://doi.org/10.1029/2009GL038863
- Luu, K. (2023a). stochopy: Python library for stochastic numerical optimization (v2.3.0). Zenodo. https://doi.org/10.5281/zenodo.8007841
- Luu, K. (2023b). evodcinv: Inversion of dispersion curves using Evolutionary Algorithms (v2.2.2). Zenodo. https://doi.org/10.5281/zenodo.10112876
- Luu, K. (2024). disba: Numba-accelerated computation of surface wave dispersion (v0.7.0). Zenodo. https://doi.org/10.5281/zenodo.14534395
- Luu, K., Noble, M., Gesret, A., Belayouni, N., & Roux, P.-F. (2018). A parallel competitive Particle Swarm Optimization for non-linear first arrival traveltime tomography and uncertainty quantification. *Computers & Geosciences*, 113, 81-93. https://doi.org/10.1016/j.cageo.2018.01.016
- Vantassel, J. P., & Cox, B. R. (2020). SWinvert: a workflow for performing rigorous 1-D surface wave inversions. *Geophysical Journal International*, 224(2), 1141-1156. https://doi.org/10.1093/gji/ggaa426
- Wathelet, M., Chatelain, J.-L., Cornou, C., Di Giulio, G., Guillier, B., Ohrnberger, M., & Savvaidis, A. (2020). Geopsy: a user-friendly open-source tool set for ambient vibration processing. *Seismological Research Letters*, 91(3), 1878-1889. https://doi.org/10.1785/0220190360

## Licence and citation

Licence: to be confirmed with Geoscience Australia before public release.
Please cite the record above if you use this code or data.

## Contact

Thuany Costa de Lima, Geoscience Australia (thuany.costadelima@ga.gov.au).
