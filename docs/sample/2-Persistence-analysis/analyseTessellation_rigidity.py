import os
import re
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
from matplotlib.lines import Line2D

from MAPT3.generics import intstringer
from MAPT3.tessellation import PlateGather
from MAPT3.project import Project
from MAPT3.optimize import optimize, resampling_param
from MAPT3.rigidity import plates_rigidity, rigid_plates_mask
from boundaryFields import load_boundary_fields
from frameToTime import get_frame_times  # frame -> model time, read from StagYY output on the hard drives

# Scientific colour map importation
import sys
sys.path.append('/Users/marlametternich/Documents/ScientificColourMaps7/lajolla')
from lajolla import lajolla_map

# Load the project parameters
Project.set('../myparameters.py')

# Define the list of pmin values that will be consider  during the optimization
pthreshold = Project.pmin # here, all the values used for the tessellation

# Models to plot: one column per model (e.g. 1 or 2 models), with the maps stacked in each column
# models = ['fDys30-sc', 'Dys30-sc']
models = ['fDys40-sc']
frames = [1045]
lastframe = True       # True = plot the last optimized frame of each model (frames above is then ignored)
drive = '/Volumes/EarthBook'
size_cutoff = 48400    # km^2: plates smaller than this count as non-rigid (220x220km, as per Janin et al. 2025); None = no size filtering

model_labels = {'fDys30-sc': 'Self-consistent', 'Dys30-sc': 'Plate-driven'}  # display names (fallback: model name)
present_time = 1000     # Myr: model time taken as present day (0 Ma), as in plateSizeDistr.py

model_title_font = dict(fontweight='bold', fontname='Georgia', fontsize=22)
title_font = dict(fontweight='bold', fontname='Georgia', fontsize=19)
label_font = dict(fontname='Georgia', fontsize=12)


def analyse_model(model, frame):
    """Load the optimized tessellation of a model and compute everything needed for the plots."""
    print(f'Analysing tessellation for model {model} at frame {frame}')
    myfile = f'{model}_{frame:05d}'

    # Load the optimized tessellation
    pg_optimized = PlateGather()
    pg_optimized.load_from_h5(f'./OPTIMIZED/{myfile}_optimized.h5')

    # Divergence, vorticity and radial velocity on the plate boundaries
    load_boundary_fields(pg_optimized, model, frame, drive)

    # Classify each plate boundary; boundariesDiagnostic_MM stores the result
    # in pbtype: 1 = subduction, 2 = ridge, 3 = transform, 4 = other.
    # Returns the fraction of each type (internal plate boundaries excluded)
    pb_fractions = pg_optimized.boundariesDiagnostic_MM()

    # Rigidity of each plate (rigidity.rigid), computed once and cached next to the optimized file
    plate_rigidity = plates_rigidity(pg_optimized, f'./OPTIMIZED/{myfile}_optimized_rigidity.h5',
                                     path2h5=f'./OPTIMIZED/{myfile}_optimized.h5')

    # Non-rigid surface: non-rigid plates and (optionally) plates below the size cutoff,
    # same definition as in plateSizeDistr.py
    pg_optimized.compute_dim_perimeter_area()
    rigid_mask = rigid_plates_mask(pg_optimized, plate_rigidity, size_cutoff)
    nonrigid_frac = np.sum(pg_optimized.surfdim[~rigid_mask]) / np.sum(pg_optimized.surfdim)

    # Total plate boundary length [km]: each boundary is shared by two plates, so half the summed perimeters
    pb_length = np.sum(pg_optimized.peridim) / 2

    # Rigidity for all points: 0 = non-rigid, 1 = rigid
    point_rigidity = rigid_mask[np.searchsorted(np.unique(pg_optimized.plateID), pg_optimized.plateID)].astype(int)

    # Random plate colours for the tessellation map
    unique_ids = np.unique(pg_optimized.plateID)
    shuffled_ids = unique_ids.copy()
    np.random.shuffle(shuffled_ids)
    id_map = dict(zip(unique_ids, shuffled_ids))
    plates_randomized = np.array([id_map[i] for i in pg_optimized.plateID])

    return {
        'model': model,
        'frame': frame,
        'lon': pg_optimized.lon,
        'lat': pg_optimized.lat,
        'plates_randomized': plates_randomized,
        'n_rigid_plates': int(np.count_nonzero(rigid_mask)),
        'point_rigidity': point_rigidity,
        'nonrigid_frac': nonrigid_frac,
        'lonb': pg_optimized.lonb,
        'latb': pg_optimized.latb,
        'pbtype': pg_optimized.pbtype,
        'pb_fractions': pb_fractions,
        'pb_length': pb_length,
    }


def plot_column(fig, axes, d, column_title):
    """Plot the tessellation map and the plate boundaries + rigidity map of one model (column_title=None: no title)."""
    ax1, ax2 = axes

    # Model name above the column
    if column_title is not None:
        ax1.text(0.5, 1.2, column_title, transform=ax1.transAxes,
                 ha='center', va='bottom', **model_title_font)

    ax1.set_title('Tessellation', **title_font)
    ax1.set_global()
    cmap1 = ax1.scatter(d['lon'], d['lat'], c=d['plates_randomized'], s=1, cmap=plt.cm.magma, transform=ccrs.PlateCarree())
    cbar1 = fig.colorbar(cmap1, ax=ax1, orientation='horizontal', pad=0.05, shrink=0.8)
    cbar1.set_label(f"Number of rigid plates: {d['n_rigid_plates']}", **label_font)
    for tick in cbar1.ax.get_xticklabels():
        tick.set(**label_font)

    # ax2.set_title('Persistence',fontweight='bold',fontname='Georgia',fontsize=14)
    # ax2.set_global()
    # cmap2 = ax2.scatter(lon,lat,c=persistence,s=1,vmin=pthreshold[0],vmax=5000,cmap=plt.cm.magma,transform=ccrs.PlateCarree())
    # cbar2 = fig.colorbar(cmap2,ax=ax2,orientation='horizontal', pad=0.05, shrink=0.8)

    # Plate boundary types on top of the non-rigid surface (gray)
    ax2.set_title('Plate boundaries', **title_font)
    ax2.set_global()
    nonrigid_color = 'lightgray'
    m = d['point_rigidity'] == 0
    ax2.scatter(d['lon'][m], d['lat'][m], s=1, c=nonrigid_color, transform=ccrs.PlateCarree())
    colors = ['red', 'blue', 'green', 'black']
    labels = ['Subduction', 'Ridge', 'Transform', 'Other']
    for pbtype, color in enumerate(colors, start=1):
        m = d['pbtype'] == pbtype
        ax2.scatter(d['lonb'][m], d['latb'][m], s=3, c=color, alpha=1, transform=ccrs.PlateCarree())
    # Reserve the same colorbar slot as the tessellation map so both maps share the same size;
    # the legend is placed inside it (after tight_layout, see below)
    cbar2 = fig.colorbar(cmap1, ax=ax2, orientation='horizontal', pad=0.05, shrink=0.8)
    cbar2.ax.set_visible(False)
    handles = [
        Line2D([], [], marker='o', linestyle='None', markersize=5,
               color=color, label=f'{label}\n{frac*100:.1f}%')
        for color, label, frac in zip(colors, labels, d['pb_fractions'])
    ]
    handles.append(Line2D([], [], marker='s', linestyle='None', markersize=8,
                          color=nonrigid_color, label=f"Non-rigid\n{d['nonrigid_frac']*100:.1f}%"))
    return cbar2.ax, handles


def last_optimized_frame(model):
    """Return the highest frame with an optimized tessellation in ./OPTIMIZED/ for a model."""
    model_frames = [int(m.group(1)) for m in
                    (re.fullmatch(rf'{re.escape(model)}_(\d+)_optimized\.h5', f) for f in os.listdir('./OPTIMIZED'))
                    if m]
    if not model_frames:
        raise FileNotFoundError(f'No optimized tessellation found for {model} in ./OPTIMIZED/')
    return max(model_frames)


# ---- Analyse all models, then plot them in columns
if lastframe:
    frames = [last_optimized_frame(model) for model in models]
data = [analyse_model(model, frame) for model, frame in zip(models, frames)]

# Column titles: the model name, or the time before present [Ma] when comparing time steps of a single model
if len(set(models)) == 1 and len(models) > 1:
    frame_times = get_frame_times(models[0], frames)
    column_titles = [f'{round(present_time - frame_times[fr]) + 0:.0f} Ma' if fr in frame_times else f'Frame {fr}'
                     for fr in frames]
else:
    column_titles = [model_labels.get(model, model) for model in models]

ncol = len(data)
if ncol == 1:
    # Single model and frame: both maps side by side, without the model title
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), subplot_kw={'projection': ccrs.Robinson()})
    legends = [plot_column(fig, axes, data[0], None)]
else:
    fig, axes = plt.subplots(2, ncol, figsize=(6*ncol, 9), squeeze=False,
                             subplot_kw={'projection': ccrs.Robinson()})
    legends = [plot_column(fig, axes[:, j], d, title) for j, (d, title) in enumerate(zip(data, column_titles))]
plt.tight_layout()
for (legend_ax, handles), d in zip(legends, data):
    leg = fig.legend(handles=handles, loc='center', ncol=5,
                     bbox_to_anchor=(0.5, 0.5), bbox_transform=legend_ax.transAxes,
                     frameon=False, handletextpad=0.1, columnspacing=0.6,
                     prop={'family': 'Georgia', 'size': 12})
    # Total plate boundary length just beneath the legend
    fig.canvas.draw()
    bbox = leg.get_window_extent().transformed(fig.transFigure.inverted())
    fig.text((bbox.x0 + bbox.x1) / 2, bbox.y0 - 0.015,f"Total plate boundary length: {d['pb_length']:,.0f} km",
             ha='center', va='top', **label_font)

# Save the figure: in the model folder for one model, in Figures/PlateTessellation for a comparison
names = '_vs_'.join(f"{d['model']}_{d['frame']:05d}" for d in data)
savefigpath = f"../../figs/{data[0]['model']}/" if ncol == 1 else os.path.expanduser('~/Documents/Earth/Figures/PlateTessellation/')
os.makedirs(savefigpath, exist_ok=True)
fig_filename = f'{savefigpath}{names}_rigidity_map.png'
fig.savefig(fig_filename, dpi=200, bbox_inches='tight')
print(f'  Rigidity map saved to: {fig_filename}')
plt.show()
plt.close()
