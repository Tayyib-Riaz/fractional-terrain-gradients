# Muzaffarabad development data

Source: Riaz et al. (2026), *Remote Sensing* 18(23), 4083. Licence: CC BY 4.0.

## `clean_stack_part1.npz` and `clean_stack_part2.npz` (NumPy archives, 12.5 m grid, 1255 rows × 1034 columns)

The data are stored in two files (layers 1–9 with the mask, coordinates and labels; layers 10–18). `code/mzdata.py`
joins them; the keys below are those of the joined data.

| Key | Content |
|---|---|
| `names` | names of the 18 layers in `stack` |
| `stack` | array (18, 1255, 1034), float32: `Geology`, `aspect`, `curvature`, `elevation` (the DEM, m), `fault`, `landcover`, `ndvi`, `pga`, `rainfall`, `regolith`, `roads`, `slope`, `solar`, `spi`, `sti`, `streams`, `tri`, `twi` |
| `mask` | study-area mask (True inside) |
| `X`, `Y` | projected coordinates of the column and row centres (m) |
| `lab_any` | flattened raster, True where a cell lies inside any mapped landslide |

The 16-factor model of the article uses all layers except `landcover` and `ndvi`. The nine terrain factors of the main
analysis are recomputed from `elevation` by `code/rep_build_mz.py`.

## `polys.pkl` (Python pickle)

List of 274 landslides. Each entry is a dictionary with `pid` (identifier), `type` (`RF` rockfall, `Slide`, `DF` debris
flow), `cells` (flattened indices of the grid cells inside the polygon) and `group` (grouping used to keep neighbouring
landslides in the same cross-validation fold).

## Reading the data

    import sys, pickle; sys.path.insert(0, 'code')
    import mzdata
    d = mzdata.load()                                   # run from the repository root
    names = list(d['names'])
    dem = d['stack'][names.index('elevation')]          # 2-D array, metres
    polys = pickle.load(open('v3/polys.pkl', 'rb'))

## `frac/frac_cv_v3dev.csv`

Cross-validation outputs of the 16-factor development experiment.
