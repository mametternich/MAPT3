import os
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
from matplotlib.lines import Line2D

from MAPT3.generics import intstringer
from MAPT3.tessellation import PlateGather
from MAPT3.project import Project
from MAPT3.optimize import optimize, resampling_param
from scipy.interpolate import griddata
from vtkmodules.util.numpy_support import vtk_to_numpy
from paraview.simple import XMLUnstructuredGridReader, servermanager
from MAPT3.rigidity import plates_rigidity

# Scientific colour map importation
import sys
sys.path.append('/Users/marlametternich/Documents/ScientificColourMaps7/lajolla')
from lajolla import lajolla_map

# Load the project parameters
Project.set('../myparameters.py')

# Define the list of pmin values that will be consider  during the optimization
pthreshold = Project.pmin # here, all the values used for the tessellation

# Models to plot
models = ['fDys30-sc']
drive = '/Volumes/MarsBook'
frames = [1045]

for model,frame in zip(models,frames):
    print(f'Optimizing tessellation for model {model} at frame {frame}')

    # Tessellation that will be optimized
    myfile = f'{model}_{frame:05d}'

    # Here, we can define a function to help locate the tessellation file
    def path2h5file(pmin,file=myfile):
        path  = os.path.abspath('../1-Tessellation/TTK_outputs/'+'p'+intstringer(round(pmin),5))
        file  = myfile+'.h5'
        return path+'/'+file

    # Output file name
    myfile  = myfile
    savefigpath= '../../figs/'+model+'/'
    if not os.path.exists(savefigpath):
        os.makedirs(savefigpath)
    
    # Test rigidity for the optimized tessellation (optional, added by Marla)
    # Load the optimized tessellation
    pg_optimized = PlateGather()
    pg_optimized.load_from_h5(f'./OPTIMIZED/{myfile}_optimized.h5')

    # Fetch the VTK dataset from the stagpyviz pipeline
    divvor_file = f'{drive}/Earth/Models/{model}/+op/earthDmods_div_vor_{frame:05d}.vtu'

    input_data = XMLUnstructuredGridReader(FileName=[divvor_file])
    pointArray = ['div_v','vor_v']
    input_data.PointArrayStatus = pointArray
    input_data.UpdatePipeline()
    vtk_data = servermanager.Fetch(input_data)
    coords = vtk_to_numpy(vtk_data.GetPoints().GetData())
    div_v = vtk_to_numpy(vtk_data.GetPointData().GetArray('div_v'))
    vor_v = vtk_to_numpy(vtk_data.GetPointData().GetArray('vor_v'))
    # pg.T = vtk_to_numpy(vtk_data.GetPointData().GetArray('temperature'))

    # Calculate divergence & vorticity on the plate boundary points (interpolate in Cartesian coordinates)
    pg_optimized.hdivb = griddata(coords, div_v, (pg_optimized.xb,pg_optimized.yb,pg_optimized.zb), method='nearest')
    pg_optimized.hvorb  = griddata(coords, vor_v, (pg_optimized.xb,pg_optimized.yb,pg_optimized.zb), method='nearest')

    # Optimized H5 files can contain an empty radial boundary velocity field.
    # Reconstruct it from the surface radial velocity in that case.
    if len(pg_optimized.vrb) == len(pg_optimized.lonb) and np.count_nonzero(pg_optimized.vrb) == 0:
        points = np.column_stack((pg_optimized.lon, pg_optimized.lat))
        pg_optimized.vrb = griddata(
            points, pg_optimized.vr,
            (pg_optimized.lonb, pg_optimized.latb),
            method='nearest')

    # Classify each plate boundary; boundariesDiagnostic_MM stores the result
    # in pbtype: 1 = subduction, 2 = MOR, 3 = transform, 4 = other.
    pg_optimized.boundariesDiagnostic_MM()
    mSub = pg_optimized.pbtype == 1
    mRid = pg_optimized.pbtype == 2
    mTra = pg_optimized.pbtype == 3
    mOth = pg_optimized.pbtype == 4
    
    # Initialize rigidity array for all points
    real_rigidity = np.zeros(len(pg_optimized.x), dtype=int)  # 0 = non-rigid, 1 = rigid (or make it bool?)
    
    # Unique plateIDs from optimized.plateID
    unique_plateIDs = np.unique(pg_optimized.plateID)

    # Rigidity of each plate as decided during the optimization
    plate_rigidity = plates_rigidity(pg_optimized, f'./OPTIMIZED/{myfile}_optimized_param.h5')

    # Loop through each plate
    for pID in unique_plateIDs:
        is_rigid = plate_rigidity[pID]
        print(f'  Plate {pID}: {"Rigid" if is_rigid else "Non-rigid"}')
        
        # Fill the rigidity array for all points belonging to this plate
        plate_mask = pg_optimized.plateID == pID
        real_rigidity[plate_mask] = 1 if is_rigid else 0

    # Prepare data for plotting
    lon = pg_optimized.lon
    lat = pg_optimized.lat
    persistence = pg_optimized.pmin

    plates = pg_optimized.plateID
    unique_ids = np.unique(plates)
    shuffled_ids = unique_ids.copy()
    np.random.shuffle(shuffled_ids)
    id_map = dict(zip(unique_ids, shuffled_ids))
    plates_randomized = np.array([id_map[i] for i in plates])

    # Plot the overview map with rigidity based on rigid.rigidity()
    fig = plt.figure(figsize=(15,5))
    ax1 = fig.add_subplot(1,3,1, projection=ccrs.Robinson())
    ax2 = fig.add_subplot(1,3,2, projection=ccrs.Robinson())
    ax3 = fig.add_subplot(1,3,3, projection=ccrs.Robinson())
    
    ax1.set_title('Tessellation',fontweight='bold',fontname='Georgia',fontsize=14)
    ax1.set_global()
    cmap1  = ax1.scatter(lon,lat,c=plates_randomized,s=1,cmap=plt.cm.magma,transform=ccrs.PlateCarree())
    cbar1 = fig.colorbar(cmap1,ax=ax1,orientation='horizontal', pad=0.05, shrink=0.8)

    # ---
    # ax2.set_title('Persistence',fontweight='bold',fontname='Georgia',fontsize=14)
    # ax2.set_global()
    # cmap2 = ax2.scatter(lon,lat,c=persistence,s=1,vmin=pthreshold[0],vmax=5000,cmap=plt.cm.magma,transform=ccrs.PlateCarree())
    # cbar2 = fig.colorbar(cmap2,ax=ax2,orientation='horizontal', pad=0.05, shrink=0.8)

    ax2.set_title('Rigidity',fontweight='bold',fontname='Georgia',fontsize=14)
    ax2.set_global()
    cmap2 = ax2.scatter(lon,lat,c=real_rigidity,s=1,cmap='gray',vmin=0,vmax=1,transform=ccrs.PlateCarree())
    
    cbar2 = plt.colorbar(cmap2, ax=ax2, orientation='horizontal', pad=0.05, shrink=0.8)
    cbar2.set_ticks([0, 1])
    cbar2.set_ticklabels(['Non-rigid', 'Rigid'])
    # ---
    # ax3.set_title('Rigidity',fontweight='bold',fontname='Georgia',fontsize=14)
    # ax3.set_global()
    # cmap3 = ax3.scatter(lon,lat,c=real_rigidity,s=1,cmap=plt.cm.magma,vmin=0,vmax=1,transform=ccrs.PlateCarree())
    
    # cbar3 = plt.colorbar(cmap3, ax=ax3, orientation='horizontal', pad=0.05, shrink=0.8)
    # cbar3.set_ticks([0, 1])
    # cbar3.set_ticklabels(['Non-rigid', 'Rigid'])
    
    ax3.set_title('Plate boundary type',fontweight='bold', fontname='Georgia', fontsize=14)
    ax3.set_global()
    #ax3.scatter(self.lon,self.lat,s=1,c=self.plateID,cmap='jet',transform=ccrs.PlateCarree())
    ax3.scatter(pg_optimized.lonb[mSub], pg_optimized.latb[mSub],
                s=3, c='red', alpha=1, transform=ccrs.PlateCarree())
    # ax3.scatter(self.lonb[mSub],self.latb[mSub],s=3,c=subDir[mSub],cmap='jet',alpha=1,transform=ccrs.PlateCarree())
    ax3.scatter(pg_optimized.lonb[mRid], pg_optimized.latb[mRid],
                s=3, c='blue', alpha=1, transform=ccrs.PlateCarree())
    ax3.scatter(pg_optimized.lonb[mTra], pg_optimized.latb[mTra],
                s=3, c='green', alpha=1, transform=ccrs.PlateCarree())
    ax3.scatter(pg_optimized.lonb[mOth], pg_optimized.latb[mOth],
                s=3, c='k', alpha=1, transform=ccrs.PlateCarree())
    plt.tight_layout()
    boundary_handles = [
        Line2D([], [], marker='o', linestyle='None', markersize=3,
               color=color, label=label)
        for color, label in [
            ('red', 'Subduction'),
            ('blue', 'MOR'),
            ('green', 'Transform'),
            ('black', 'Other'),
        ]
    ]
    fig.legend(handles=boundary_handles, loc='lower center',
               bbox_to_anchor=(0.75, 0.01), ncol=4)
    # Save the figure
    fig_filename = f'{savefigpath}{myfile}_rigidity_map.png'
    fig.savefig(fig_filename, dpi=200, bbox_inches='tight')
    print(f'  Rigidity map saved to: {fig_filename}')
    plt.show()
    plt.close()