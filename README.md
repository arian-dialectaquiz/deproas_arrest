# deproas_arrest

Analysis and figure code for the manuscript

> Dialectaquiz, A., Silva, D. A. and Dottori, M. *The bottom boundary layer beneath the Brazil Current turns a passing uplift into a supply of cold water* (in preparation).

The code measures the buoyancy arrest of the bottom boundary layer at the shelf break of the South Brazil Bight and the supply of South Atlantic Central Water (SACW) to the shelf, from the DEPROAS moorings (2001 to 2004) at the 200, 100 and 50 m isobaths off Ubatuba and Cabo Frio.

## What the code computes

- The slope Burger number along the shelf break and at the moorings, with the canonical arrest time and the wedge time
- The attenuation and the veering of the near-bottom flow under upslope and downslope Ekman transport, from a complex regression between current meters
- The stratification of the bottom boundary layer and a layer model of its buoyancy
- The uplift of the thermocline and its relation to a hindcast of wind-forced coastal trapped waves and to the position of the Brazil Current axis
- The dependence of these results on the season and on the eddy kinetic energy, including a wavelet coherence analysis
- The timing of cold events across the shelf and the near-bottom flux of SACW

## Repository layout

```
computes/   analysis scripts, one per figure, plus the shared modules
plots/      figure scripts and the final figures (PNG and PDF)
```

Shared modules in `computes/`

| Module | Role |
|---|---|
| `config_v3.py` | Settings of every figure (moorings, levels, thresholds, paths) |
| `inputs_v3.py` | Readers of the mooring records and of the external products |
| `physics_v3.py` | Shared physical quantities (Coriolis parameter, density, buoyancy frequency, bottom slope, arrest times) |

## Figures

| Figure | Content | Compute | Plot |
|---|---|---|---|
| 1 | Study region and moorings | `fig01_compute.py` | `fig01_plot.py` |
| 2 | Regime of the shelf break | `fig02_compute.py` | `fig02_plot.py` |
| 3 | Response of the near-bottom flow | `fig03_compute.py` | `fig03_plot.py` |
| 4 | Buoyancy of the layer and time of the arrest | `fig04_compute.py` | `fig04_plot.py` |
| 5 | Uplift of the thermocline and its forcing | `fig05_compute.py` | `fig05_plot.py` |
| 6 | Season and mesoscale activity | `fig06r_seasonal_compute.py`, `fig06r_eke_compute.py`, `fig06r_wavelet_compute.py` | `fig06r_plot.py` |
| 7 | Path across the shelf and flux of SACW | `fig07_compute.py` | `fig07_plot.py` |
| 8 | Synthesis | `fig08_compute.py` | `fig08_plot.py` |
| S1 | Near-bottom flux at every mooring | `fig07_compute.py` | `figS1_flux_plot.py` |
| S2 | Wavelet power of the interior velocity | `fig06r_wavelet_compute.py` | `figS2_wavelet_plot.py` |

## Requirements

Python 3 with `numpy`, `pandas`, `xarray` (with a NetCDF backend), `scipy`, `matplotlib` and `gsw`.

The plot scripts also import a shared `style.py` (fonts, colours and a save helper), kept beside them.

## Input data

The mooring records and the external products are not stored in this repository. The scripts look for them in these folders at the root of the repository.

| Folder | Content | File pattern |
|---|---|---|
| `data_products/` | Hourly low-passed mooring series in the frame of the local isobath | `<mooring>_lp.nc` |
| `data_qc/` | Quality controlled mooring records | `*_qc.nc` |
| `altimetry_data/` | DUACS L4 surface geostrophic velocity (Copernicus Marine) | `duacs_l4_sbb_*.nc` |
| `era5_data/` | ERA5 wind (Copernicus Climate Change Service) | `era5_<variable>_*.nc` |
| `glorys_data/` | GLORYS12V1 reanalysis (Copernicus Marine) | `glorys_sbb_*.nc` |
| `sst_data/` | NOAA OISST v2.1 | `oisst_sbb_*.nc` |

The GEBCO grid and the regional climatology of Sasaki et al. (2024) are set through `BATHY_FILE` and `CLIM_DIR` in `config_v3.py`.

## Running

The scripts import the shared modules by name, so both folders go on the Python path.

```bash
export PYTHONPATH="$PWD/computes:$PWD/plots"

python computes/inputs_v3.py        # reports where each input was found
python computes/fig01_compute.py    # tables and fields of Figure 1
python plots/fig01_plot.py          # Figure 1
```

Run the compute scripts in the order of the figures, since later figures read the tables of earlier ones. For Figure 6 the order is `fig06r_seasonal_compute.py`, `fig06r_eke_compute.py` and `fig06r_wavelet_compute.py`. The wavelet script takes the mooring as an optional argument.

```bash
python computes/fig06r_wavelet_compute.py FCF3
```

Each compute script writes its tables (CSV) and fields (NetCDF) to `tables/` and `data/` beside `config_v3.py`, and each plot script writes its figure to `figures/` in the same place.

## Citation

Please cite the manuscript above when using this code. The reference will be updated on publication.

## Contact

Arian Dialectaquiz. Questions and suggestions are welcome through the issues of this repository.
