# External data

The external inventories and DEMs are not redistributed. To rerun the external regions, obtain them from the sources
below and place them at the paths the scripts expect (paths are relative to the repository root; file names must match).

## Landslide inventories

| Region | Source | Expected path |
|---|---|---|
| Denmark | Luetzenburg et al. (2022), *Earth Syst. Sci. Data* 14, 3157–3165; dataset doi:10.6084/m9.figshare.16965439 | `inv2/dk/Denmark/Inventory/Denmark.shp` (with `.dbf`, `.shx`, `.prj`) |
| Wenchuan | Fan et al. (2019), *Earth Syst. Sci. Data* 11, 35–55; record doi:10.5281/zenodo.1405489, file `wenchuan_2008` | `inv2/wc/Wenchuan, China/wenchuan_2008.shp` (with sidecar files) |
| Mount Rainier and Thurston bluffs | Washington Geological Survey landslide inventory database (Washington State Department of Natural Resources) | `inv3/wa/washington/Washington.shp` (with sidecar files) |
| Neelum Valley | Riaz et al. (2022), *Geocarto International* 37(26), doi:10.1080/10106049.2022.2066202; available from the corresponding author on reasonable request | `inv3/nv/neelum valley/Neelum_landslide_invent.shp` (with sidecar files) |

## DEMs

All rasters are single-band GeoTIFFs in geographic coordinates (WGS84).

| Region | Product | Extent (W, E, S, N; degrees) | Expected path |
|---|---|---|---|
| Mount Rainier | USGS 3DEP, 1/3 arc-second (10 m) | −121.95, −121.42, 46.70, 47.03 | `uploads/8c00055e-WA_Rainier_3DEP10.tif` |
| Mount Rainier | Copernicus GLO-30 | −121.95, −121.42, 46.70, 47.03 | `uploads/04b1d06f-WA_Rainier_GLO30.tif` |
| Thurston bluffs | USGS 3DEP, 1/3 arc-second (10 m) | −123.10, −122.70, 47.03, 47.32 | `uploads/5f3c289f-WA_Thurston_3DEP10.tif` |
| Thurston bluffs | Copernicus GLO-30 | −123.10, −122.70, 47.03, 47.32 | `uploads/786dddad-WA_Thurston_GLO30.tif` |
| Denmark, tile A (West Jutland) | Copernicus GLO-30 | 8.00, 9.60, 56.45, 57.05 | `uploads/e31dc333-DK_A_WestJutland.tif` |
| Denmark, tile B (South Jutland) | Copernicus GLO-30 | 9.40, 10.60, 54.70, 55.80 | `uploads/5923d391-DK_B_SouthJutland.tif` |
| Denmark, tile C (East Jutland) | Copernicus GLO-30 | 9.40, 10.70, 55.80, 56.55 | `uploads/da736566-DK_C_EastJutland.tif` |
| Denmark, tile D (Zealand) | Copernicus GLO-30 | 11.40, 12.70, 54.70, 56.30 | `uploads/aba5bff1-DK_D_Zealand.tif` |
| Wenchuan | DEM distributed with the inventory record | as distributed | `inv2/wc/Wenchuan, China/DEM/DEM_wenchuan_lat_lon.tif` |
| Neelum Valley | ALOS PALSAR RTC 12.5 m (ASF DAAC), clipped to the district boundary; available from the corresponding author on reasonable request | district of Neelum | `inv3/nvdem/dem neelum/dem_neelum.tif` (with `.tfw`) |

## Surrounding terrain for the boundary experiments

Real terrain beyond the Muzaffarabad and Neelum DEMs comes from ALOS PALSAR RTC high-resolution terrain-corrected scenes
(12.5 m `.dem.tif`, ASF DAAC; © JAXA/METI): AP_19104_FBD_F0670_RT1 for Muzaffarabad, and AP_02577_FBS_F0680_RT1,
AP_05859_FBS_F0680_RT1, AP_07449_FBD_F0680_RT1, AP_08295_FBD_F0680_RT1 and AP_27156_FBS_F0680_RT1 for Neelum. Pass their
paths to `run_all.sh` through the environment variables `ALOS_MZ` and `ALOS_NV`.

The Washington and Denmark tiles used in the article were exported from Google Earth Engine at the native resolution of
each product for the extents above. The eight-character prefixes are part of the file names used by the scripts; either
keep them or change the names in `run_all.sh` and `code/rep_build_dk.py`.

Third-party data remain subject to their original licences. Please cite the original sources when using them.
