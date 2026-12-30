# -*- coding: utf-8 -*-
"""
@author: Alexandre JANIN
@aim:    Tools for Plate Processing and Analysis

"""

# External dependencies:
import numpy as np
import matplotlib.pyplot as plt


# ----------------- FUNCTIONS -----------------


def clustering(threshold,x,y,z):
    """Function returning a spatial clustering of scattered data according
    to a given critial distance threshold. Function processing ndarray data
    and a cascading (top-down) algorithm to remain efficient even on a large
    set of input data.

    Args:
        threshold (int/float): Critical distance threshold. If the L2 distance between
                               two points is above this value, the two points are considered
                               as from a different cluster.
        x (ndarray): x coordinates (flatten) of points
        y (ndarray): y coordinates (flatten) of points
        z (ndarray): z coordinates (flatten) of points

    Returns:
        list: list of list representing the ID of input points and the resulting clustering
    """
    
    nod  = len(x)
    myPID   = np.arange(nod)
    todo    = np.ones(nod,dtype=bool)
    cluster = np.zeros(nod,dtype=np.int32)

    ccid   = 1 # current cluster ID : start at 1, very important, 0 means that not yet in a cluster
    while np.count_nonzero(todo) != 0:

        m_cluster = cluster > 0
        mask = m_cluster * todo
        if np.count_nonzero(mask) == 0: # pas de cluster en cours
            ptID = 0  # takes the first point of the todo list
            cid = myPID[todo][ptID]
        else:
            ptID = 0  # takes the first point of the todo list
            cid = myPID[mask][ptID]
        
        if cluster[cid] > 0:
            ccid = cluster[cid]
        else:
            ccid = np.amax(cluster)+1
        
        xref = x[cid]
        yref = y[cid]
        zref = z[cid]
        
        cluster[cid] = ccid
        todo[cid]    = False
        
        dist = np.sqrt((xref-x[todo])**2+(yref-y[todo])**2+(zref-z[todo])**2)
        
        m = dist <= threshold
        
        if np.count_nonzero(m) != 0:
            cluster[myPID[todo][m]] = ccid

    uc = np.unique(cluster)
    temp = np.arange(len(x))
    output = []
    for i in range(len(uc)):
        output += [list(temp[cluster == uc[i]])]
    
    return cluster, output


def distribution(data,binning='log',nbins=10,step=5,small='auto',earthSizeDistriFile='./Bird_2003_Table1_SurfaceSteradian.npy',binningEarth='log',plot=False,verbose=False):
    """
    Function computing and returning the cumulative, inverse
    cumulative and PDF representing the distribution of an
    input dataset.
    The distributions are computing according to three choices
    of binning: linear, log space and step.

    Args:
        data (numpy.ndarray, shape (N,)): input dataset
        binning (str, optional): binning method:
                    "lin", linear binning with 'nbins' bins
                    "log", bin in log space with 'nbins' bins
                    "step", bin every 'step' samples
                    (Default, binning = "log").
        nbins (int, optional): number of bins if binning in
                    ['lin','log']. (Default, nbins=10)
        step (int, optional): binning every 'step' samples when
                    binning == 'step'. (Default, step=5)
        small (float, optional): relative padding of the last bin
                    edge, max*(1+small), so that the largest sample
                    falls inside the binned range. "auto" is 1e-3.
                    (Default, small = "auto")
        plot (bool, optional): If True then, produce a figure
                    displaying the resulting PDF.
                    (Default, plot = False)
        verbose (bool, optional): Verbose output option.
                    (Default, verbose = False)
    
    Returns:
        bins (numpy.ndarray): used binning
        ccumul (numpy.ndarray): resulting complementary cumulative
        pdf (numpy.ndarray): resulting PDF (derived from ccumul)
        binsBird (numpy.ndarray): Bird 2003 Earth plate size binning (if earthSizeDistriFile is provided)
        pdfBird (numpy.ndarray): Bird 2003 Earth plate size PDF (if earthSizeDistriFile is provided)
    """
    # sort the data
    sorted_data = np.sort(data)

    # small: relative padding of the last bin edge
    if small == "auto":
        small = 1e-3
    elif np.isscalar(small):
        pass
    else:
        raise ValueError('Unknown value for "small". "small" must be either an integer, a float number of "auto".')
    
    # def the binning that will be used
    if isinstance(binning,str):
        if binning == 'lin':
            datamin = np.amin(data)
            datamax = np.amax(data)
            minbin  = datamin
            maxbin  = datamax*(1+small) # make sure to keep the last one
            bins  = np.linspace(minbin,maxbin,nbins)
        elif binning == 'log':
            datamin = np.amin(data)
            datamax = np.amax(data)
            minbin  = np.log10(datamin)
            maxbin  = np.log10(datamax*(1+small)) # make sure to keep the last one
            bins  = np.logspace(minbin,maxbin,nbins)
            bins[0] = datamin # 10**log10(datamin) can round above datamin and drop the smallest sample
        elif binning == 'step':
            bins = list(sorted_data[::step])
            j = range(0,len(data),step)
            if j[-1] != len(data)-1:
                bins.append(sorted_data[-1])
            bins = np.array(bins)
            bins[-1] = sorted_data[-1]*(1+small) # make sure to keep the last one
            nbins = len(bins)
        else:
            print('ERROR: Unrecognized binning method')
            raise ValueError()
    elif isinstance(binning, np.ndarray):
        bins  = binning
        nbins = binning.shape[0]
    else:
        print('ERROR: Unrecognized binning method')
        raise ValueError()

    # compute the complementary cumulative distribution
    ccumul = np.zeros(nbins, dtype=np.float64)
    for i in range(nbins):
        ccumul[i] = len(np.where(data >= bins[i])[0])

    # compute the pdf by derivation of the complementary cumulative
    pdf   = np.zeros(nbins-1,dtype=np.float64)
    norm = 0.
    for i in range(nbins-1):
        dN = ccumul[i] - ccumul[i+1]
        dS = bins[i+1] - bins[i]
        pdf[i] = dN / dS
        norm += dN
    pdf /= norm # normalize the pdf to have: \int_-inf^+inf pdf(s) ds = 1

    # --- Bird 2003
    # binningEarth = 'log'  # choose binningEarth 'raw', 'log' or 'normal'
    #     The argument binningEarth is a string that command the different type of possible
    # plate size binningEarths:
    #         - binningEarth = 'raw'    -> the list of plate size is just np.unique(self.surfdim)
    #         - binningEarth = 'normal' -> generated in the normal space and cover the range of plate size
    #         - binningEarth = 'log'    -> [Default] generated in the log space and cover the range of plate size
    if isinstance(earthSizeDistriFile, np.ndarray):
        earthPlateSurf = np.asarray(earthSizeDistriFile, dtype=float).copy()
    else:
        earthPlateSurf = np.load(earthSizeDistriFile)
        earthPlateSurf = earthPlateSurf * 6371**2  # conversion to km^2

    if binningEarth == 'normal':
        bins_Bird = np.linspace(100, int(np.amax(earthPlateSurf)+10), 1000)
    elif binningEarth == 'log':
        bins_Bird = np.logspace(np.log10(100), np.log10(int(np.amax(earthPlateSurf)+10)), nbins) 
    elif binningEarth == 'raw':
        bins_Bird = np.unique(earthPlateSurf)

    nodBird = len(bins_Bird)
    ccumulcountEP = np.zeros(nodBird)
    for i in range(nodBird):
        ccumulcountEP[i] = len(np.where(earthPlateSurf >= bins_Bird[i])[0])

    # also complementary cumulative Bird data
    if binningEarth != 'raw':
        ind = np.arange(nodBird)
        mloc = ccumulcountEP == ccumulcountEP[0]
        cumul_Bird = ccumulcountEP[ind[mloc][-1]:nodBird]
        cumul_bins_Bird = bins_Bird[ind[mloc][-1]:nodBird]
    else:
        cumul_Bird = ccumulcountEP
        cumul_bins_Bird = bins_Bird

    pdfBird = np.zeros(nodBird-1, dtype=np.float64)
    normBird = 0.
    for i in range(nodBird-1):
        dN = ccumulcountEP[i] - ccumulcountEP[i+1]
        dS = bins_Bird[i+1] - bins_Bird[i]
        pdfBird[i] = dN / dS
        normBird += dN
    pdfBird /= normBird  # normalize

    # Plot the PDF
    if plot:
        # For plotting, we use the midpoints between successive sorted data values
        midpoints = (bins[:-1] + bins[1:]) / 2

        # Figure
        fig = plt.figure(figsize=(8, 6))
        ax  = fig.add_subplot(111)
        # plot model pdf (density per unit of data)
        ax.plot(midpoints, pdf, marker='o', linestyle='-', color='k', label='Model PDF')

        # Plot Bird 2003 as a PDF (normalized) using midpoints of bins_Bird
        # Note: pdfBird is computed on binningEarths defined by bins_Bird (length nodBird-1)
        if earthSizeDistriFile is not None and 'pdfBird' in locals() and pdfBird is not None:
            if len(bins_Bird) >= 2:
                bins_Bird_mid = (bins_Bird[:-1] + bins_Bird[1:]) / 2.0

                # avoid plotting zeros on log scale
                # mask = ~np.isnan(pdfBird) & (pdfBird > 0)
                # if np.any(mask):
                    # ax.plot(bins_Bird_mid[mask], pdfBird[mask], marker='o', linestyle='-', c='r', linewidth=2, label='Bird 2003 PDF')
                ax.plot(bins_Bird_mid, pdfBird, marker='o', linestyle='-', c='r', linewidth=2, label='Bird 2003 PDF')

        ax.set_title('Probability Density Function')
        ax.set_xlabel('Data Value')
        ax.set_ylabel('Probability Density')
        ax.grid(True)
        if binning == 'log':
            ax.set_xscale('log')
            # PDF values often span many orders of magnitude; enable log on y if it makes sense
            ax.set_yscale('log')
        ax.legend(loc='best')
        plt.show()

    # verify the intergal of the pdf
    integral_pdf = 0
    for i in range(len(pdf)):
        integral_pdf += pdf[i] * abs(bins[i+1] - bins[i])

    if verbose:
        print('Check: intergral PDF = ',integral_pdf)
    
    # return bins, complementary cumulative, PDF
    if earthSizeDistriFile is not None and 'pdfBird' in locals() and pdfBird is not None:
        return bins, ccumul, pdf, bins_Bird, pdfBird, cumul_bins_Bird, cumul_Bird
    else:
        return bins, ccumul, pdf, None, None, None, None