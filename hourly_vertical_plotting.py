import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from datetime import datetime, timedelta
from cfgrib import open_datasets
from scipy.interpolate import griddata
import warnings
import cartopy.crs as ccrs
import cartopy.feature as cfeature

warnings.filterwarnings("ignore")

#Settings
data_folder = "/data/hrrr_smoke_v20250709/2025_07"

start_time = datetime(2025, 7, 16, 23)
end_time   = datetime(2025, 7, 16, 23)

plot_interval = 1  # hours

start_point = (39.15, 253.96)   # lat, lon (0-360 HRRR coords)
end_point   = (38.24, 254.59)

start_level = 0
end_level   = 30
num_xs_points = 200 # Number of points along cross-section

output_dir = "hrrr_smoke_cross_sections"
os.makedirs(output_dir, exist_ok=True)

smoke_levels = [
    .01, 1, 2, 4,
    6, 8, 12,
    16, 20, 25, 30, 40, 60, 100, 200
]

smoke_cmap = plt.cm.YlOrBr
smoke_norm = mcolors.BoundaryNorm(
    smoke_levels,
    smoke_cmap.N
)

# Funtions
def extract_cross_section(field3d, lats, lons,
                          start, end,
                          num_points=200):
    nz = field3d.shape[0]
    transect_lats = np.linspace(
        start[0], end[0], num_points
    )
    transect_lons = np.linspace(
        start[1], end[1], num_points
    )
    latlon_pairs = np.column_stack(
        [transect_lats, transect_lons]
    )
    flat_points = np.column_stack(
        [lats.ravel(), lons.ravel()]
    )
    xs = np.zeros((nz, num_points))

    for k in range(nz):
        xs[k, :] = griddata(
            flat_points,
            field3d[k].ravel(),
            latlon_pairs,
            method="nearest"
        )
    dlat = (end[0] - start[0]) * 111.0
    dlon = (
        (end[1] - start[1])
        * 111.0
        * np.cos(
            np.radians(
                (start[0] + end[0]) / 2
            )
        )
    )
    total_dist = np.sqrt(
        dlat**2 + dlon**2
    )
    return (
        xs,
        np.linspace(
            0,
            total_dist,
            num_points
        ),
        latlon_pairs,
        flat_points,
        total_dist
    )

def compute_hypsometric_heights(
        pres,
        temp):
    Rd = 287.05
    g = 9.80665
    nz, ny, nx = pres.shape
    height = np.zeros_like(
        pres,
        dtype=np.float32
    )

    for k in range(1, nz):

        Tm = 0.5 * (
            temp[k-1] + temp[k]
        )
        dz = (
            Rd * Tm / g
        ) * np.log(
            pres[k-1] / pres[k]
        )
        height[k] = (
            height[k-1] + dz
        )
    return height

# Main Loop
current_time = start_time

while current_time <= end_time:
    date_str = current_time.strftime("%Y%m%d")
    hour = current_time.hour
    file_name = (
        f"hrrr.{date_str}.t{hour:02d}z."
        "wrfnatf00.grib2"
    )
    path = os.path.join(
        data_folder,
        file_name
    )
    print(f"\nProcessing {file_name}")

    if not os.path.exists(path):
        print("Missing file.")
        current_time += timedelta(
            hours=plot_interval
        )
        continue

    try:
        datasets = open_datasets(path)
        ds_smoke = datasets[24]
        ds_surf = datasets[41]
        mdens = ds_smoke["mdens"].values * 1e9
        temp  = ds_smoke["t"].values
        pres  = ds_smoke["pres"].values

        lats = ds_smoke["latitude"].values
        lons = ds_smoke["longitude"].values

        terrain = ds_surf["orog"].values

        mean_p = np.nanmean(
            pres,
            axis=(1, 2)
        )
        order = np.argsort(
            mean_p
        )[::-1]
        mdens = mdens[order]
        temp  = temp[order]
        pres  = pres[order]
        height_3d = (
            compute_hypsometric_heights(
                pres,
                temp
            )
        )
        mean_heights = (
            np.nanmean(
                height_3d,
                axis=(1, 2)
            ) / 1000.0
        )
        mdens_slice = mdens[
            start_level:end_level+1
        ]

        height_slice = mean_heights[
            start_level:end_level+1
        ]

        (
            xsect,
            distances_km,
            latlon_pairs,
            flat_points,
            total_dist
        ) = extract_cross_section(
            mdens_slice,
            lats,
            lons,
            start_point,
            end_point,
            num_xs_points
        )

        terrain_section = (
            griddata(
                flat_points,
                terrain.ravel(),
                latlon_pairs,
                method="nearest"
            ) / 1000.0
        )
        fig, ax = plt.subplots(
            figsize=(12, 6)
        )
        cs = ax.contourf(
            distances_km,
            height_slice,
            xsect,
            levels=smoke_levels,
            cmap=smoke_cmap,
            norm=smoke_norm,
            extend="both"
        )
        ax.fill_between(
            distances_km,
            0,
            terrain_section,
            color="black",
            alpha=1
        )
        ax.set_xlabel(
            "Distance Along Transect (km)"
        )
        ax.set_ylabel(
            "Height (km)"
        )
        ax.set_ylim(
            0,
            np.nanmax(height_slice)
        )
        ax.set_title(
            current_time.strftime(
                "HRRR Smoke Cross Section "
                "%Y-%m-%d %H:%M UTC"
            )
        )
        cb = plt.colorbar(
            cs,
            ax=ax,
            orientation="horizontal",
            pad=0.12,
            fraction=0.12,
            ticks=smoke_levels
        )
        cb.set_ticklabels([
            "0.01", "1", "2", "4", "6", "8",
            "12", "16", "20", "25", "30",
            "40", "60", "100", "200"
        ])
        cb.set_label(
            "Smoke Mass Density "
            "($\mu$g m$^{-3}$)"
        )
        inset_ax = fig.add_axes(
            [0.76, 0.63, 0.16, 0.23],
            projection=ccrs.PlateCarree()
        )
        inset_ax.set_extent(
            [250, 258, 35, 42],
            crs=ccrs.PlateCarree()
        )
        inset_ax.add_feature(
            cfeature.STATES,
            linewidth=0.5
        )
        inset_ax.add_feature(
            cfeature.COASTLINE,
            linewidth=0.5
        )
        inset_ax.plot(
            [start_point[1], end_point[1]],
            [start_point[0], end_point[0]],
            color="red",
            linewidth=2,
            transform=ccrs.PlateCarree()
        )
        inset_ax.scatter(
            [start_point[1], end_point[1]],
            [start_point[0], end_point[0]],
            color="black",
            s=20,
            transform=ccrs.PlateCarree(),
            zorder=5
        )
        outfile = os.path.join(
            output_dir,
            f"hrrr_smoke_cross_section_"
            f"{current_time:%Y%m%d_%HZ}.png"
        )
        plt.savefig(
            outfile,
            dpi=200,
            bbox_inches="tight"
        )
        plt.close()

        print(f"Saved: {outfile}")

    except Exception as e:
        print(f"ERROR: {e}")

    current_time += timedelta(
        hours=plot_interval
    )

print("\\nFinished.")