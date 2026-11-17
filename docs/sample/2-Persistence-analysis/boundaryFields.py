# -*- coding: utf-8 -*-
"""
@summary: load the fields needed by PlateGather.boundariesDiagnostic_MM
          (divergence, vorticity and radial velocity on the plate boundaries)
@author:  Marla Metternich
"""

import numpy as np
from scipy.interpolate import griddata
from vtkmodules.util.numpy_support import vtk_to_numpy
from paraview.simple import XMLUnstructuredGridReader, servermanager


def load_boundary_fields(pg, model, frame, drive):
    """
    Fill pg.hdivb, pg.hvorb and pg.vrb on the plate boundary points of pg.
    """
    # Fetch the VTK dataset from the stagpyviz pipeline
    divvor_file = f'{drive}/Earth/Models/{model}/+op/earthDmods_div_vor_{frame:05d}.vtu'

    input_data = XMLUnstructuredGridReader(FileName=[divvor_file])
    input_data.PointArrayStatus = ['div_v','vor_v']
    input_data.UpdatePipeline()
    vtk_data = servermanager.Fetch(input_data)
    coords = vtk_to_numpy(vtk_data.GetPoints().GetData())
    div_v = vtk_to_numpy(vtk_data.GetPointData().GetArray('div_v'))
    vor_v = vtk_to_numpy(vtk_data.GetPointData().GetArray('vor_v'))
    pg.rsurf_dim = np.mean(np.linalg.norm(coords, axis=1))   # dimensional radius of the surface (m)

    # Calculate divergence & vorticity on the plate boundary points (interpolate in Cartesian coordinates)
    pg.hdivb = griddata(coords, div_v, (pg.xb,pg.yb,pg.zb), method='nearest')
    pg.hvorb = griddata(coords, vor_v, (pg.xb,pg.yb,pg.zb), method='nearest')

    # Optimized H5 files can contain an empty radial boundary velocity field.
    # Reconstruct it from the surface radial velocity in that case.
    if len(pg.vrb) == len(pg.lonb) and np.count_nonzero(pg.vrb) == 0:
        points = np.column_stack((pg.lon, pg.lat))
        pg.vrb = griddata(points, pg.vr, (pg.lonb, pg.latb), method='nearest')
