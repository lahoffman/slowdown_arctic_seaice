"""
configs/paths.py — single source of truth for all data paths.

HOW TO SWITCH ENVIRONMENTS
---------------------------
Set the SLOWDOWN_DATA_ROOT environment variable before running any script:

    # Mac (add to ~/.zshrc so it persists)
    export SLOWDOWN_DATA_ROOT=/Users/lahoffma/data/slowdowns

    # Remote server (add to ~/.bashrc)
    export SLOWDOWN_DATA_ROOT=/cofast/lhoffman/slowdowns

If the variable is not set, the file falls back to checking known local paths.
If neither is found, an error is raised — intentionally, so missing data is
caught early rather than silently writing outputs to the wrong place.

DATA DIRECTORY LAYOUT
----------------------
All inputs and outputs live under DATA_ROOT, organised by dataset:

    DATA_ROOT/
    ├── nsidc/          raw Excel file + processed slowdown/riles outputs
    ├── ersst/          raw sst.mnmean.nc + regridded + climate indices
    ├── cesm2le/        downloaded ensemble files + processed outputs
    └── results/        models, XAI attributions, figures

ADDING A NEW PATH
-----------------
1. Add the variable here, under the appropriate dataset section.
2. Use it anywhere via:  from configs import paths;  paths.MY_NEW_PATH
"""

import os
from pathlib import Path
from typing import Optional

# =============================================================================
# ROOT — only thing that changes between environments
# =============================================================================

_env_root = os.environ.get('SLOWDOWN_DATA_ROOT')

if _env_root:
    DATA_ROOT = Path(_env_root)
elif Path('/Users/lahoffma/data/slowdowns').exists():
    DATA_ROOT = Path('/Users/lahoffma/data/slowdowns')
elif Path('/cofast/lhoffman/slowdowns').exists():
    DATA_ROOT = Path('/cofast/lhoffman/slowdowns')
elif Path('/mnt/tank/Oceanography/data/OGCM/LLC/Fronts/lohoff/arcticWatch').exists():
    DATA_ROOT = Path('/mnt/tank/Oceanography/data/OGCM/LLC/Fronts/lohoff/arcticWatch')
else:
    raise EnvironmentError(
        "\n\nCannot find the data root directory.\n"
        "Set the SLOWDOWN_DATA_ROOT environment variable, e.g.:\n"
        "    export SLOWDOWN_DATA_ROOT=/Users/lahoffma/data/slowdowns\n"
    )

# Repo root (for config/code paths only — never for data)
PROJECT_ROOT = Path(__file__).resolve().parent.parent


# =============================================================================
# NSIDC  —  sea ice extent / area
# =============================================================================

NSIDC_DIR = DATA_ROOT / 'nsidc'
NSIDC_DIR.mkdir(parents=True, exist_ok=True)

# raw
NSIDC_FILE = NSIDC_DIR / 'Sea_Ice_Index_Monthly_Data_with_Statistics_G02135_v3.0.xlsx'

# processed  (outputs of scripts/01_slowdown_nsidc_sie_sia.py)
NSIDC_SIE_SLOWDOWN_THRESHOLDS  = NSIDC_DIR / 'nsidc_sie_slowdown_thresholds.nc'
NSIDC_SIA_SLOWDOWN_THRESHOLDS  = NSIDC_DIR / 'nsidc_sia_slowdown_thresholds.nc'

def nsidc_sie_slowdown_events(month: int) -> Path:
    """Path to SIE slowdown events file for a given month (1-based)."""
    return NSIDC_DIR / f'nsidc_sie_slowdown_events_month{month:02d}.nc'

def nsidc_sia_slowdown_events(month: int) -> Path:
    """Path to SIA slowdown events file for a given month (1-based)."""
    return NSIDC_DIR / f'nsidc_sia_slowdown_events_month{month:02d}.nc'


# =============================================================================
# ERSSTv5  —  observed SST and climate indices
# =============================================================================

ERSST_DIR = DATA_ROOT / 'ersst'
ERSST_DIR.mkdir(parents=True, exist_ok=True)

# raw  (output of src/data/observations/ersst/download.py)
ERSST_FILE = ERSST_DIR / 'sst.mnmean.nc'

# processed  (outputs of scripts that follow download)
ERSST_REGRIDDED    = ERSST_DIR / 'sst_regrid_cesm2le.nc'
ERSST_NINO34       = ERSST_DIR / 'ersstv5_nino34_index.nc'
ERSST_ENSO_CPTP    = ERSST_DIR / 'ersstv5_enso_cptp_indices.nc'
ERSST_IPO          = ERSST_DIR / 'ersstv5_ipo_index.nc'
ERSST_AMO          = ERSST_DIR / 'ersstv5_amo_index.nc'
ERSST_ARCTIC_SST   = ERSST_DIR / 'ersstv5_arctic_sst_index.nc'
ERSST_TESTING      = ERSST_DIR / 'ersstv5_testing_forced_ensmean.nc'


def ersst_testing_file(forced_method: str = 'ensmean') -> Path:
    """Path to the ERSST testing NetCDF for a given forced-removal method."""
    return ERSST_DIR / f'ersstv5_testing_forced_{forced_method}.nc'


# =============================================================================
# OISST v2.1 (AVHRR-only)  —  second observational SST product (revision step 6.2)
# =============================================================================

OISST_DIR = DATA_ROOT / 'oisst'
OISST_RAW_DIR = OISST_DIR / 'raw'            # daily files, deleted after the monthly mean is built
OISST_MONTHLY_DIR = OISST_DIR / 'monthly'    # oisst_v2.1_mon_YYYYMM.nc on the 0.25 deg grid
OISST_REGRIDDED = OISST_DIR / 'sst_regrid_cesm2le.nc'
OISST_ARCTIC_SST = OISST_DIR / 'oisst_arctic_sst_index.nc'
OISST_NINO34 = OISST_DIR / 'oisst_nino34_index.nc'          # 02_ersst_climate_indices.py --product oisst
OISST_IPO = OISST_DIR / 'oisst_ipo_index.nc'
OISST_AMO = OISST_DIR / 'oisst_amo_index.nc'
OBS_INDEX_FILES = {'ersst': (ERSST_IPO, ERSST_NINO34), 'oisst': (OISST_IPO, OISST_NINO34)}


def oisst_testing_file(forced_method: str = 'ensmean') -> Path:
    """Path to the OISST testing NetCDF for a given forced-removal method."""
    return OISST_DIR / f'oisst_testing_forced_{forced_method}.nc'


# Observational inputs / predictions for the retrained (tagged) configurations
OBS_PRODUCTS = {'ersst': ERSST_REGRIDDED, 'oisst': OISST_REGRIDDED}


def obs_input_file(product: str, forced_method: str, tag: Optional[str]) -> Path:
    """Unstandardised observational CNN input for a product / forced method / configuration tag."""
    base = {'ersst': ERSST_DIR, 'oisst': OISST_DIR}[product]
    return base / f'{product}_input_forced_{forced_method}_{tag or "orig"}.nc'


def obs_predictions_dir(product: str, forced_method: str, tag: Optional[str]) -> Path:
    """CNN predictions on observations: results/predictions/<product>/forced_<method>[/<tag>]."""
    return _tagged(RESULTS_DIR / 'predictions' / product / f'forced_{forced_method}', tag)


# =============================================================================
# CESM2-LE  —  model ensemble
# =============================================================================

CESM2LE_DIR = DATA_ROOT / 'cesm2le'
CESM2LE_DIR.mkdir(parents=True, exist_ok=True)

# raw  (downloaded files, organised by variable)
# *** REMOVE THIS
CESM2LE_RAW_DIR  = CESM2LE_DIR / 'raw'
CESM2LE_RAW_DIR.mkdir(parents=True, exist_ok=True)

# processed  (outputs of src/data/cesm2le/combine.py)
CESM2LE_AICE_DIR = CESM2LE_DIR / 'aice'
CESM2LE_SST_DIR  = CESM2LE_DIR / 'sst'
CESM2LE_TREF_DIR = CESM2LE_DIR / 'tref'
CESM2LE_AICE_DIR.mkdir(parents=True, exist_ok=True)
CESM2LE_SST_DIR.mkdir(parents=True, exist_ok=True)
CESM2LE_TREF_DIR.mkdir(parents=True, exist_ok=True) 


# grid / ancillary  (used for regridding)
CESM2LE_GRID_FILE = CESM2LE_SST_DIR / 'raw' /'b.e21.BHISTcmip6.f09_g17.LE2-1001.001.cam.h0.SST.199001-199912.nc'
LANDMASK_FILE     = CESM2LE_DIR / 'sst' / 'grid' / 'cesm2le_landmask.nc'

# processed SST monthly (template — {month} filled at runtime)
CESM2LE_SST_MONTHLY = {
    'first50': str(CESM2LE_SST_DIR / 'mon' / 'sst_cesmle_first50members_mon_{month}_199001-210012.nc'),
    'last50':  str(CESM2LE_SST_DIR / 'mon' / 'sst_cesmle_last50members_mon_{month}_199001-210012.nc'),
}

# Monthly sea-ice concentration on the CICE grid (template — {month} filled at runtime)
CESM2LE_AICE_MONTHLY = {
    'first50': str(CESM2LE_AICE_DIR / 'mon' / 'aice_cesmle_first50members_mon_{month}_199001-210012.nc'),
    'last50':  str(CESM2LE_AICE_DIR / 'mon' / 'aice_cesmle_last50members_mon_{month}_199001-210012.nc'),
}
# Any raw CICE file: carries TLAT / TLONG / tarea for the ice grid
CESM2LE_HI_DIR = CESM2LE_DIR / 'hi'                     # sea-ice thickness (step 8.5): raw/, yearmon/, mon/
CESM2LE_HI_MONTHLY = {
    'first50': str(CESM2LE_HI_DIR / 'mon' / 'hi_cesmle_first50members_mon_{month}_199001-210012.nc'),
    'last50':  str(CESM2LE_HI_DIR / 'mon' / 'hi_cesmle_last50members_mon_{month}_199001-210012.nc'),
}
CESM2LE_CICE_GRID_FILE = CESM2LE_AICE_DIR / 'raw' / 'b.e21.BHISTcmip6.f09_g17.LE2-1001.001.cice.h.aice.199001-199912.nc'
# JJA ice-cover mask on the SST (atmosphere) grid, output of scripts/02_cesm2le_icemask.py (step 1.6)
CESM2LE_ICEMASK_JJA = CESM2LE_AICE_DIR / 'icemask' / 'aice_jja_atmgrid_199001-210012.nc'

# Ensemble-mean JJA SST (the forced response, output of src.data.cesm2le.forced)
CESM2LE_ENSMEAN_JJA = CESM2LE_DIR / 'forced' / 'cesm2le_ensmean_jja_sst.nc'
# Forcing-group-mean JJA SST (cmip6 = members 0-49, smbb = 50-99; revision step 1.3)
CESM2LE_GROUPMEAN_JJA = CESM2LE_DIR / 'forced' / 'cesm2le_groupmean_jja_sst.nc'

# SIE trend data (output of CESM2-LE processing pipeline)
CESM2LE_SIE_TRENDS = CESM2LE_DIR / 'sie_cesmle_linear_decadal_trend_monthly_1990-2100.nc'

# Slowdown / RILES classification (output of scripts/02_cesm2le_slowdowns.py)
CESM2LE_SLOWDOWNS_DIR = CESM2LE_DIR / 'slowdowns'
CESM2LE_SLOWDOWNS_DIR.mkdir(parents=True, exist_ok=True)

# Climate indices (from scripts/02_cesm2le_climate_indices.py)
CESM2LE_CLIMATE_INDICES_DIR = CESM2LE_DIR / 'climate_indices'
CESM2LE_CLIMATE_INDICES_DIR.mkdir(parents=True, exist_ok=True)

def cesm2le_slowdown_file(variable: str = 'sie', month: str = 'SEP',
                           start_year: int = 1990, end_year: int = 2100) -> Path:
    """Path to the slowdown classification NetCDF for one variable and month.

    The file is produced by scripts/02_cesm2le_slowdowns.py and contains the
    binary slowdown mask (nens × nyr) plus ensemble-mean trends and thresholds.

    Parameters
    ----------
    variable : str
        ``'sie'`` (sea ice extent, default) or ``'sia'`` (sea ice area).
    month : str
        Three-letter calendar month, e.g. ``'SEP'``.
    start_year, end_year : int
        Year range encoded in the filename (default: 1990–2100).
    """
    return CESM2LE_SLOWDOWNS_DIR / (
        f'cesm2le_{variable}_slowdown_riles_{month}_{start_year}-{end_year}.nc'
    )


def cesm2le_gmt_slowdown_file(start_year: int = 1990,
                               end_year: int = 2100) -> Path:
    """Path to the GMT slowdown classification NetCDF.

    The file is produced by scripts/02_cesm2le_slowdowns_gmt.py and contains
    the binary slowdown mask (nens × nyr) plus ensemble-mean GMT trends and
    thresholds.

    Parameters
    ----------
    start_year, end_year : int
        Year range encoded in the filename (default: 1990–2100).
    """
    return CESM2LE_SLOWDOWNS_DIR / (
        f'cesm2le_gmt_slowdown_{start_year}-{end_year}.nc'
    )


# =============================================================================
# RESULTS  —  models, XAI, figures
# =============================================================================

RESULTS_DIR = DATA_ROOT / 'results'
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

MODELS_DIR       = RESULTS_DIR / 'models'
ATTRIBUTIONS_DIR = RESULTS_DIR / 'attributions'
FIGURES_DIR      = RESULTS_DIR / 'figures'
LOGS_DIR         = RESULTS_DIR / 'logs'
TVT_SPLITS_DIR   = RESULTS_DIR / 'tvt_splits'

for _d in (MODELS_DIR, ATTRIBUTIONS_DIR, FIGURES_DIR, LOGS_DIR, TVT_SPLITS_DIR):
    _d.mkdir(parents=True, exist_ok=True)


# -----------------------------------------------------------------------------
# Tagged experiment outputs (revision step 1.3)
# -----------------------------------------------------------------------------
# Every CNN configuration (labels, demeaning, lag, auxiliary input) gets a
# ``tag``; its splits, models, metrics, attributions and predictions live in a
# sub-directory of that name so the original (untagged) outputs stay intact.
#   tag=None        → RESULTS_DIR/tvt_splits/…, RESULTS_DIR/models/…   (original)
#   tag='rel_base'  → RESULTS_DIR/tvt_splits/rel_base/…, RESULTS_DIR/models/rel_base/…

def _tagged(base: Path, tag: Optional[str]) -> Path:
    return base / tag if tag else base


def tvt_splits_dir(tag: Optional[str] = None) -> Path:
    return _tagged(TVT_SPLITS_DIR, tag)


def models_dir(tag: Optional[str] = None) -> Path:
    return _tagged(MODELS_DIR, tag)


def attributions_dir(tag: Optional[str] = None) -> Path:
    return _tagged(ATTRIBUTIONS_DIR, tag)


def metrics_dir(tag: Optional[str] = None) -> Path:
    return _tagged(RESULTS_DIR / 'metrics', tag)


def cesm2le_predictions_dir(tag: Optional[str] = None) -> Path:
    """Directory for cached CNN predictions on the CESM2-LE TVT splits."""
    return _tagged(RESULTS_DIR / 'predictions' / 'cesm2le', tag)


def tvt_split_path(split_idx: int, tag: Optional[str] = None) -> Path:
    """Path to the saved TVT split NetCDF for a given split index (0–8).

    The file is produced by scripts/03_cesm2le_tvt_splits.py via
    src.cnn.splits.save_tvt_split and contains standardised JJA SST arrays
    and binary slowdown labels for the train, validation, and test partitions,
    plus the normalisation statistics (mu_train, sigma_train) and, for tagged
    configurations, optional auxiliary scalar inputs (aux_tr / aux_va / aux_te).

    Parameters
    ----------
    split_idx : int
        Zero-based TVT split index (0–8).
    tag : str, optional
        Experiment tag (sub-directory).  None = original configuration.
    """
    return tvt_splits_dir(tag) / f'cesm2le_sst_jja_slowdown_split{split_idx}.nc'


def model_path(split_idx: int, run_idx: int, tag: Optional[str] = None) -> Path:
    """Path to a saved CNN model (HDF5) for a given split and seed index."""
    return models_dir(tag) / f'cnn_jja_split{split_idx}_run{run_idx}.h5'


def attribution_path(split_idx: int, run_idx: int, tag: Optional[str] = None) -> Path:
    """Path to a saved LRP attribution NetCDF for a given split and seed index."""
    return attributions_dir(tag) / f'lrp_jja_split{split_idx}_run{run_idx}.nc'


def metrics_path(split_idx: int, tag: Optional[str] = None) -> Path:
    """Path to a saved metrics Dataset NetCDF for a given split."""
    return metrics_dir(tag) / f'cnn_jja_metrics_split{split_idx}.nc'


def ersst_predictions_dir(forced_method: str = 'ensmean') -> Path:
    """Directory for CNN predictions on ERSSTv5, tagged by forced method."""
    return RESULTS_DIR / 'predictions' / 'ersst' / f'forced_{forced_method}'


def climate_indices_split_path(split_idx: int, tag: Optional[str] = None) -> Path:
    """Path to split-aligned CESM2-LE climate index NetCDF for a given split.

    The file is produced by scripts/03_cesm2le_tvt_splits.py and contains
    JJA-mean Niño3.4, IPO (filtered), and Arctic SST index values aligned
    with the flattened training / validation / test samples in the TVT split.

    Parameters
    ----------
    split_idx : int
        Zero-based TVT split index (0–8).
    tag : str, optional
        Experiment tag (sub-directory); the index files follow the SST splits.
    """
    return tvt_splits_dir(tag) / f'cesm2le_climate_indices_split{split_idx}.nc'
