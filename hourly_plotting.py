import os
import xarray as xr
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.colors import BoundaryNorm
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from datetime import datetime, timedelta
import cmweather 
import cartopy.mpl.ticker as cticker  
import warnings
import matplotlib.gridspec as gridspec

warnings.filterwarnings("ignore")

# Settings
data_folder = '/data/hrrr_smoke_v20250709/2025_07'
start_date = datetime(2025, 7, 27)
end_date   = datetime(2025, 7, 27)
box = [-120, -80, 30, 55]

# Time Range
start_time = datetime(2025, 7, 27, 20)
end_time   = datetime(2025, 7, 28, 12)

# Plot every N hours
plot_interval = 3

plot_spc_reports = True

# Smoke colormap
smoke_levels = [
    1, 10, 20, 30, 40,
    50, 75, 150, 250, 500
]
smoke_cmap   = plt.cm.YlOrBr
smoke_norm   = BoundaryNorm(smoke_levels, smoke_cmap.N)

#Storm Relative Helicity
srh_levels = [
    50, 100, 150, 200,
    250, 300, 400, 500,
    600, 800
]
srh_cmap = plt.cm.BuPu
srh_norm = BoundaryNorm(srh_levels, srh_cmap.N)

plt.rcParams.update({
    "font.size": 14,
    "axes.titlesize": 20,
    "axes.labelsize": 14,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 12,
    "figure.titlesize": 16
})

# Helper functions
def read_csv_safe(path):
    return pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()

def parse_times_from_csv(data, date):
    times = []
    for _, row in data.iterrows():
        try:
            t = str(row['Time']).zfill(4)
            dt = f"{date.strftime('%Y%m%d')} {t[:2]}:{t[2:]}"
            times.append(pd.to_datetime(dt))
        except:
            times.append(np.nan)
    return times

# Load HRRR
smoke_data = []
srh_data = []
timestamps = []

lats = None
lons = None

g = 9.80665

current_time = start_time

while current_time <= end_time:

    date_str = current_time.strftime("%Y%m%d")
    hour = current_time.hour

    file_name = f"hrrr.{date_str}.t{hour:02d}z.wrfnatf00.grib2"
    path = os.path.join(data_folder, file_name)

    if not os.path.exists(path):
        print(f"Missing: {file_name}")
        current_time += timedelta(hours=plot_interval)
        continue

    try:

        ds_smoke = xr.open_dataset(
            path,
            engine="cfgrib",
            backend_kwargs={
                "filter_by_keys": {
                    "shortName": "mdens",
                    "typeOfLevel": "hybrid"
                },
                "indexpath": ""
            }
        )

        ds_pres = xr.open_dataset(
            path,
            engine="cfgrib",
            backend_kwargs={
                "filter_by_keys": {
                    "shortName": "pres",
                    "typeOfLevel": "hybrid"
                },
                "indexpath": ""
            }
        )

        ds_hlcy = xr.open_dataset(
            path,
            engine="cfgrib",
            backend_kwargs={
                "filter_by_keys": {
                    "shortName": "hlcy",
                    "typeOfLevel": "heightAboveGroundLayer"
                },
                "indexpath": ""
            }
        )
        
        mdens_3d = ds_smoke["mdens"].values
        pressure = ds_pres["pres"].values
        srh = ds_hlcy["hlcy"][1].values

        if pressure.ndim == 1:
            pressure = pressure[:, None, None] * np.ones_like(mdens_3d)

        elif pressure.ndim == 2:
            pressure = np.repeat(
                pressure[None, :, :],
                mdens_3d.shape[0],
                axis=0
            )

        mean_p = pressure.mean(axis=(1, 2))
        order = np.argsort(mean_p)[::-1]

        pressure = pressure[order]
        mdens_3d = mdens_3d[order]

        dP = -np.diff(pressure, axis=0)
        dP = np.concatenate(
            [dP, dP[-1:, :, :]],
            axis=0
        )

        integ = np.nansum(
            mdens_3d * (dP / g),
            axis=0
        ) * 1e6

        if lats is None:
            lats = ds_smoke["latitude"].values
            lons = ds_smoke["longitude"].values

        smoke_data.append(integ)
        srh_data.append(srh)
        timestamps.append(current_time)

        print(
            f"Loaded {current_time.strftime('%Y-%m-%d %H:%M UTC')}"
        )

    except Exception as e:
        print(f"Error reading {file_name}: {e}")

    current_time += timedelta(hours=plot_interval)

smoke_stack = np.array(smoke_data)
srh_stack = np.array(srh_data)

print(f"\nLoaded {len(smoke_stack)} smoke fields")

# Load SPC Reports
spc_reports = []

if plot_spc_reports:
    current_date = start_time.date()
    while current_date <= end_time.date():
        date_str = current_date.strftime("%Y%m%d")
        for rtype in ["torn", "hail"]:
            fp = f"/data/spc_tornado_reports/{date_str}_rpts_{rtype}.csv"
            df = read_csv_safe(fp)
            if not df.empty and "Lat" in df.columns:
                times = parse_times_from_csv(
                    df,
                    pd.Timestamp(current_date)
                )
                for lat, lon, t in zip(
                    df["Lat"],
                    df["Lon"],
                    times
                ):
                    spc_reports.append(
                        (lat, lon, rtype, t)
                    )
        current_date += timedelta(days=1)

# Grid Setup
lat_vals = np.array(lats)
lon_vals = np.array(lons)

if lat_vals.ndim == 2:
    Lat2d = lat_vals
    Lon2d = lon_vals
else:
    Lon2d, Lat2d = np.meshgrid(
        lon_vals,
        lat_vals
    )

# Output Directory
output_dir = "hrrr_hourly_plots" #Change this if wanting to separate other variables plotted or change plot names to not overwrite
os.makedirs(output_dir, exist_ok=True)

# Create Figures
for i, frame in enumerate(smoke_stack):

    valid_time = timestamps[i]

    print(
        f"Creating figure {i+1}/{len(smoke_stack)} : "
        f"{valid_time.strftime('%Y-%m-%d %H:%M UTC')}"
    )

    fig = plt.figure(figsize=(12, 10))

    gs = gridspec.GridSpec(
        3,
        1,
        height_ratios=[1, 0.05, 0.05],
        hspace=0.25
    )

    ax = fig.add_subplot(
        gs[0],
        projection=ccrs.PlateCarree()
    )

    cbar_ax_top = fig.add_subplot(gs[1])
    cbar_ax_bottom = fig.add_subplot(gs[2])

    smoke_plot = np.ma.masked_where(
        frame < smoke_levels[0],
        frame
    )


    # Smoke
    cmap = smoke_cmap.copy()
    cmap.set_bad((0, 0, 0, 0))

    pcm = ax.pcolormesh(
        Lon2d,
        Lat2d,
        smoke_plot,
        cmap=cmap,
        norm=smoke_norm,
        shading="auto",
        transform=ccrs.PlateCarree(),
        zorder=2,
        alpha=0.75
    )

    # 0–3 km SRH
    srh_artist = ax.contourf(
        Lon2d,
        Lat2d,
        srh_stack[i],
        levels=srh_levels,
        cmap=srh_cmap,
        norm=srh_norm,
        extend="max",
        transform=ccrs.PlateCarree(),
        zorder=1
    )

    # SPC Reports
    if plot_spc_reports:

        t0 = valid_time - timedelta(minutes=30)
        t1 = valid_time + timedelta(minutes=30)

        for lat, lon, typ, rpt_time in spc_reports:

            if pd.isna(rpt_time):
                continue

            if t0 <= rpt_time <= t1:

                color = "red" if typ == "torn" else "white"

                ax.plot(
                    lon,
                    lat,
                    "o",
                    markersize=8,
                    color=color,
                    markeredgecolor="black",
                    zorder=10
                )

    # Colorbars
    cbar_smoke = fig.colorbar(
        pcm,
        cax=cbar_ax_top,
        orientation="horizontal"
    )

    cbar_smoke.set_label(
        "Vertically Integrated Smoke (mg m$^{-2}$)"
    )

    cbar_smoke.set_ticks(smoke_levels)

    cbar_srh = fig.colorbar(
        srh_artist,
        cax=cbar_ax_bottom,
        orientation="horizontal"
    )

    cbar_srh.set_label(
        "0–3 km Storm Relative Helicity (m$^2$ s$^{-2}$)"
    )

    # Map Features
    ax.set_extent(
        box,
        crs=ccrs.PlateCarree()
    )

    ax.add_feature(
        cfeature.LAND,
        facecolor="0.95"
    )

    ax.add_feature(cfeature.COASTLINE)
    ax.add_feature(cfeature.BORDERS, linestyle=":")
    ax.add_feature(cfeature.STATES, linewidth=0.5)

    gl = ax.gridlines(
        draw_labels=True,
        linewidth=0.5,
        color="gray",
        alpha=0.7,
        linestyle="--"
    )

    gl.top_labels = False
    gl.right_labels = False
    gl.left_labels = True
    gl.bottom_labels = True

    gl.xformatter = cticker.LongitudeFormatter()
    gl.yformatter = cticker.LatitudeFormatter()

    gl.xlabel_style = {"size": 12}
    gl.ylabel_style = {"size": 12}

    ax.set_title(
        valid_time.strftime(
            "HRRR Smoke & 0-3km SRH — %Y-%m-%d %H:%M UTC"
        )
    )

    # Save
    outfile = os.path.join(
        output_dir,
        f"hrrr_smoke_{valid_time.strftime('%Y%m%d_%HZ')}.png"
    )

    plt.savefig(
        outfile,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Saved: {outfile}")

print("\nFinished creating all figures.")