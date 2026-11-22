# *********************************************************************************
# * Copyright (C) 2019 Alexey V. Akimov
# *
# * This file is distributed under the terms of the GNU General Public License
# * as published by the Free Software Foundation, either version 2 of
# * the License, or (at your option) any later version.
# * See the file LICENSE in the root directory of this distribution
# * or <http://www.gnu.org/licenses/>.
# ***********************************************************************************
"""
.. module:: data_read
   :platform: Unix, Windows
   :synopsis:
       This module implements various functions for getting data from files

.. moduleauthor:: Alexey V. Akimov

"""

import functools
import os
import sys
import math
import copy
import numpy as np
import scipy.sparse as sp

if sys.platform == "cygwin":
    from cyglibra_core import *
elif sys.platform == "linux" or sys.platform == "linux2":
    from liblibra_core import *

# import common_utils as comn
from libra_py import data_conv
import util.libutil as comn
from libra_py.params_check import refuse_unknown_keys


# every key get_data and get_data_sets read from the one dict (their defaults and critical keys included) - refused at both,
# step 3 hands them a copy restricted to this set
DATA_READ_KEYS = frozenset((
    "active_space", "data_dim", "data_im_prefix", "data_im_suffix", "data_re_prefix", "data_re_suffix", "data_set_paths",
    "fsnap", "get_imag", "get_real", "isnap"
))


def clip_step_range(start, finish, files_of, where):
    """The end of the contiguous run of steps from `start` whose files all exist, `finish` at most - files_of(step) lists the
    paths a step needs. A step 2 or 3 cut short leaves fewer files than the runner asked for: the caller goes on with the
    steps present and the WARNING names the requested range, the range found and the first file missing (the frames must be
    consecutive, so a gap ends the range as well) - the first step's files missing raise, there is nothing to go on with"""
    for step in range(start, finish):
        missing = [f for f in files_of(step) if not os.path.isfile(f)]
        if missing:
            if step == start:
                raise FileNotFoundError(F"{where}: the files of the first step {start} are missing ({missing[0]}) - nothing to continue with")
            print(F"WARNING in {where}: steps {start} to {finish - 1} were requested but the files end at step {step - 1} "
                  F"({missing[0]} is missing) - continuing with steps {start} to {step - 1}")
            return step
    return finish


def clip_frame_range(start, finish, filename, where):
    """The end of the frames [start, finish) that the xyz trajectory `filename` holds, `finish` at most - the twin of
    clip_step_range for the frames of one file. A trajectory shorter than the range asked ends it at its last frame and
    the WARNING names the range asked and the range found - a start outside the trajectory raises, there is nothing to
    go on with"""
    lines = read_lines_cached(filename)
    nframes = len(lines) // (int(lines[0].split()[0]) + 2)
    if not 0 <= start < nframes:
        raise IndexError(F"{where}: frame {start} was asked of {filename}, which holds the frames 0 to "
                         F"{nframes - 1} - nothing to continue with")
    if finish > nframes:
        print(F"WARNING in {where}: frames {start} to {finish - 1} were requested but {filename} ends at frame "
              F"{nframes - 1} - continuing with frames {start} to {nframes - 1}")
        return nframes
    return finish


# the keys get_all_data reads from its params dict - refused at the entry
GET_ALL_DATA_KEYS = frozenset((
    "Hvib_im_prefix", "Hvib_im_suffix", "Hvib_re_prefix", "Hvib_re_suffix", "St_re_prefix", "St_re_suffix", "is_sparse",
    "istep", "nsteps", "path_to_res_files"
))


def warn_legacy_hvib_dir(path):
    """Warn once per call when a Hvib npz directory carries no
    hvib_convention.json: markerless (legacy) dirs store +d (the NAC) in the
    _im files, so a CMATRIX(re, im) reconstruction yields the complex
    CONJUGATE of the vibronic Hamiltonian - harmless for real-valued data,
    wrong for signed NAC consumers - regenerate with the current step 3.
    """
    if not os.path.exists(os.path.join(path, 'hvib_convention.json')):
        print(F"WARNING: {path} carries no hvib_convention.json - legacy files "
              F"store +d, so the reconstructed Hvib is the complex conjugate "
              F"(harmless for real-valued data); regenerate with the current "
              F"step 3")


def get_matrix(nrows, ncols, filename_re, filename_im, act_sp, get_real=1, get_imag=1):
    """

    This file reads the real and imaginary components of a matrix of given original size,
    takes its sub-matrix (as defined by the act_sp function) and returns the resulting
    complex matrix

    Args:
        nrows ( int ): the number of rows in the original matrix (read from the files)
        ncols ( int ): the number of columns in the original matrix (read from the files)
        filename_re ( string ): the name of the file containing the real part of the matrix
        filename_im ( string ): the name of the file containing the imaginary part of the matrix
        act_sp ( list of N ints ): the indices of the columns and rows to be taken to construct the
            resulting matrices. The indexing starts from 0. These numbers shold not be larger than
            `nrows` or `ncols`
        get_real ( int ): whether we want to read the real component [ default: 1 - Yes ]
        get_imag ( int ): whether we want to read the imaginary component [ default: 1 - Yes ]

    Returns:
        CMATRIX(N, N): where N is the number of actively included rows/columns


    Example:

        The following snippet will create a 4 x 4 matrix from the files "Ham_0_re"
        and "Ham_0_im" from the "res" directory. Each of the files is expected to be
        a matrix of 10 x 10 in size. The rezulting 4 x 4 matrix will contain entries on
        the intersection of columns and rows with indices 0, 1, 3, and 4.

        >>> X = get_matrix(10, 10, "res/Ham_0_re", "res/Ham_0_im", [0,1,3,4])


    """

    X_re = MATRIX(nrows, ncols)
    if get_real == 1:
        if os.path.exists(filename_re):
            X_re.Load_Matrix_From_File(filename_re)
        else:
            raise FileNotFoundError(F"File {filename_re} does not exist")

    X_im = MATRIX(nrows, ncols)
    if get_imag == 1:
        if os.path.exists(filename_im):
            X_im.Load_Matrix_From_File(filename_im)
        else:
            raise FileNotFoundError(F"File {filename_im} does not exist")

    nstates = len(act_sp)
    x_re = MATRIX(nstates, nstates)
    x_im = MATRIX(nstates, nstates)

    pop_submatrix(X_re, x_re, list(act_sp), list(act_sp))
    pop_submatrix(X_im, x_im, list(act_sp), list(act_sp))

    return CMATRIX(x_re, x_im)


def get_data(params):
    """Read a single set of data files

    Args:
        params ( dictionary ): parameters controlling the function execution

            Required parameter keys:

            * **params["data_dim"]** ( int ): matrix dimension how many lines/columns in the file [Required!]
            * **params["active_space"]** ( list of ints ): the indices of the states we care
                about. These indices will be used to determine the size of the created CMATRIX objects
                and only these states will be extracted from the original files [ default: range(data_dim) ]
            * **params["isnap"]** ( int ): index of the first file to read [Required!]
            * **params["fsnap"]** ( int ): one past the index of the last file to read [Required!] - a folder holding fewer
                files ends the range at the last file present, with a WARNING naming the first missing file
            * **params["data_re_prefix"]** ( string ): prefixes of the files with real part of the data [Required!]
            * **params["data_im_prefix"]** ( string ): prefixes of the files with imaginary part of the data [Required!]
            * **params["data_re_suffix"]** ( string ): suffixes of the files with real part of the Hvib(t) [default: "_re"]
            * **params["data_im_suffix"]** ( string ): suffixes of the files with imaginary part of the Hvib(t) [default: "_im"]
              (the _im files/values follow the canonical convention Im(Hvib) = -d = -(St - St^T)/(2 dt) - directories
              written by the current step 3 carry hvib_convention.json, markerless directories are legacy and hold +d
              (the NAC itself))
            * **params["get_real"]** ( int ): whether we want to read the real component [ default: 1 - Yes ]
            * **params["get_imag"]** ( int ): whether we want to read the imaginary component [ default: 1 - Yes ]


    Returns:
        list of CMATRIX objects: data:
            a time series of data matrices, such that data[time] is a data at time step `time`

    Example:
        This example will read 10 pairs of files: "Hvib_0_re", "Hvib_0_im", "Hvib_1_re", "Hvib_1_im", ...
        "Hvib_9_re", "Hvib_9_im". Each file should contain a 4 x 4 matrix of numbers. It will generate a
        list of 4 x 4 complex-valued matrices.

        >>> hvib = get_data({"data_dim":4, "isnap":0, "fsnap":10, "data_re_prefix":"Hvib", "data_im_prefix":"Hvib"})

        The following example will do the same as the example above, however the intially-read 4 x 4 matrices will
        be partially discarded. Out of 16 values only 4 (the upper left block of 4 numbers)  will be stored in
        the resulting list of 2 x 2 complex-valued matrices.

        >>> hvib = get_data({"data_dim":4, "isnap":0, "fsnap":10, "data_re_prefix":"Hvib", "data_im_prefix":"Hvib", "active_space":[0,1]})


    """

    refuse_unknown_keys(params, DATA_READ_KEYS, "data_read.get_data", "params", "neither get_data nor get_data_sets reads")
    critical_params = ["data_dim", "isnap", "fsnap", "data_re_prefix", "data_im_prefix"]
    default_params = {
        "data_re_suffix": "_re",
        "data_im_suffix": "_im",
        "active_space": range(
            params["data_dim"]),
        "get_real": 1,
        "get_imag": 1}
    comn.check_input(params, default_params, critical_params)

    ndim = params["data_dim"]  # the number of cols/row in the input files

    def files_of(i):
        names = []
        if params["get_real"] == 1:
            names.append(params["data_re_prefix"] + str(i) + params["data_re_suffix"])
        if params["get_imag"] == 1:
            names.append(params["data_im_prefix"] + str(i) + params["data_im_suffix"])
        return names
    fsnap = clip_step_range(params["isnap"], params["fsnap"], files_of, "data_read.get_data")
    data = []
    for i in range(params["isnap"], fsnap):

        filename_re = params["data_re_prefix"] + str(i) + params["data_re_suffix"]
        filename_im = params["data_im_prefix"] + str(i) + params["data_im_suffix"]
        data_i = get_matrix(
            ndim,
            ndim,
            filename_re,
            filename_im,
            params["active_space"],
            params["get_real"],
            params["get_imag"])
        data.append(data_i)

    return data


def get_data_sets(params):
    """Reads several sets of data files

    Args:
        params ( dictionary ): parameters controlling the function execution [Required!]

            Required parameter keys:

            * **params["data_set_paths"]** ( list of strings ):
                define the paths of the directories where the data files for
                different data sets (e.g. independent MD trajectories) are located.
            .. note::
                In addition, requires parameters described in :func:`get_data`

    Returns:
        list of lists of CMATRIX: data:
            the time series of Hvib matrices for several data sets, such that
            data[idata][time] is a CMATRIX for the data set indexed by `idata`
            at time `time`


    Example:
        The full name of the vibronic Hamiltonian files read by this module should be:

        params["data_set_paths"][idata]+params["data_re_prefix"]+integer(time step)+params["data_re_suffix"] - for real part

        params["data_set_paths"][idata]+params["data_im_prefix"]+integer(time step)+params["data_im_suffix"] - for imaginary part

        Say, the directory "/home/alexeyak/test/step3/res0" contains files:
        Hvib_0_re, Hvib_1_re, .... ,    Hvib_999_re
        Hvib_0_im, Hvib_1_im, .... ,    Hvib_999_im

        Then set:

        >>> params["data_set_paths"] = ["/home/alexeyak/test/step3/res0/"]
        >>> params["data_re_prefix"] = "Hvib_"
        >>> params["data_re_suffix"] = "_re"
        >>> params["data_im_prefix"] = "Hvib_"
        >>> params["data_im_suffix"] = "_im"

    """

    critical_params = ["data_set_paths"]
    default_params = {}
    refuse_unknown_keys(params, DATA_READ_KEYS, "data_read.get_data_sets", "params", "neither get_data nor get_data_sets reads")
    comn.check_input(params, default_params, critical_params)

    data = []

    for idata in params["data_set_paths"]:   # over all MD trajectories (data sets)
        prms = dict(params)
        prms.update({"data_re_prefix": idata + params["data_re_prefix"]})
        prms.update({"data_im_prefix": idata + params["data_im_prefix"]})

        data_i = get_data(prms)
        data.append(data_i)

    return data


def get_data_from_file(filename, xindx, yindx, xminval=None, xmaxval=None, yminval=None, ymaxval=None):
    """Read in the numeric data stored in a file as columns into Python lists

    Args:
        filename ( string ): The name of the data file
        xindx ( int ): the index of the column read as X
        yindx ( int ): the index of the column read as Y
        xminval ( double ): the minimal X value allowed in the read data set,
            the points with X values below it will not be included [ default: None ]
        xmaxval ( double ): the maximal X value allowed in the read data set,
            the points with X values above it will not be included [ default: None ]
        yminval ( double ): the minimal Y value allowed in the read data set,
            the points with Y values below it will not be included [ default: None ]
        ymaxval ( double ): the maximal Y value allowed in the read data set,
            the points with Y values above it will not be included [ default: None ]

    Returns:
        (list, list): (X, Y), where:

            * X ( list of doubles ): x values read from the file, cropped according the conditions
            * Y ( list of doubles ): y values read from the file, cropped according the conditions

    """

    f = open(filename, "r")
    A = f.readlines()
    f.close()

    X, Y = [], []

    for a in A:
        tmp = a.split()

        x = float(tmp[xindx])
        y = float(tmp[yindx])

        is_add = 1
        if xminval is not None:
            if x < xminval:
                is_add = 0
        if xmaxval is not None:
            if x > xmaxval:
                is_add = 0
        if yminval is not None:
            if y < yminval:
                is_add = 0
        if ymaxval is not None:
            if y > ymaxval:
                is_add = 0

        if is_add:
            X.append(x)
            Y.append(y)

    return X, Y


def get_data_from_file2(filename, cols):
    """Read in the numeric data stored in a file as columns into Python lists

    Args:
        filename ( string ): The name of the data file
        cols ( list of ints ): the indices of the columns to read

    Returns:
        (list of lists): data

    """

    f = open(filename, "r")
    A = f.readlines()
    f.close()

    sz = len(cols)
    res = []
    for i in range(0, sz):
        res.append([])

    for a in A:
        tmp = a.split()

        for i in range(0, sz):

            x = float(tmp[cols[i]])
            res[i].append(x)

    return res


def read_2D_grid(filename):
    """
    This function reads the 2D map pyplot formatted data from a file.

    Args:
        filename (sting) : name of the file to read

    Returns:
        double list, double list, list of lists of doubles:
            X grid, Y grid, and the Z values of the grid points

    """
    x, y, z = [], [], []

    f = open(filename, "r")
    A = f.readlines()
    f.close()

    # ========== Determine the numbers =====
    nlines = len(A)
    ny = 0
    line_size = len(A[ny].split())
    while line_size > 0:
        ny += 1
        line_size = len(A[ny].split())

    nx = int((nlines + 1) / (ny + 1))

    # ========== Get the grids =====
    for ix in range(nx):
        x.append(float(A[ix * (ny + 1)].split()[0]))

    for iy in range(ny):
        y.append(float(A[iy].split()[1]))

    for ix in range(nx):
        z_x = []
        for iy in range(ny):
            z_xy = float(A[ix * (ny + 1) + iy].split()[2])
            z_x.append(z_xy)
        z.append(z_x)

    return x, y, z


def get_all_data(params):
    """
    This function reads all the data needed for running the nonadiabatic dynamics.
    Args:
        params (dictionary):
            * **params['istep']*: The initial step
            * **params['nsteps']*: Number of steps to be read from the inital step - a folder holding fewer steps ends the
                range at the last step present, with a WARNING naming the first missing file
            * **params['path_to_res_files']*: The full path to where the data are stored
            * **params['Hvib_re_prefix']*: The prefix of the real part of the Hamiltonian file
            * **params['Hvib_im_prefix']*: The prefix of the imaginary part of the Hamiltonian file
            * **params['Hvib_re_suffix']*: The suffix of the real part of the Hamiltonian file
            * **params['Hvib_im_suffix']*: The suffix of the imaginary part of the Hamiltonian file
            * **params['St_re_prefix']*: The prefix of the real part of the time-overlap file
            * **params['St_re_suffix']*: The suffix of the real part of the time-overlap file
            * **params['is_sparse']**: whether the files are stored as sparse (`npz`) or readable text files
    Returns:
        Hadi (list of CMATRIX): A list of real part of the Hamiltonian
        Hvib (list of CMATRIX): A list of the full Hamiltonian
        nac (list of CMATRIX): A list of the nonadiabatic couplings
        St (list of CMATRIX): A list of the time-overlap matrices
        nstates (integer): The number of states which is equivalent to the number of rows of one of the files.
    """
    Hadi, Hvib, nac, St = [], [], [], []
    refuse_unknown_keys(params, GET_ALL_DATA_KEYS, "data_read.get_all_data", "params", "get_all_data does not read")
    istep = params['istep']
    fstep = istep + params['nsteps']
    path_to_res_files = params['path_to_res_files']
    hvib_re_prefix = params['Hvib_re_prefix']
    hvib_im_prefix = params['Hvib_im_prefix']
    st_re_prefix = params['St_re_prefix']
    hvib_re_suffix = params['Hvib_re_suffix']
    hvib_im_suffix = params['Hvib_im_suffix']
    st_re_suffix = params['St_re_suffix']
    # find nstates
    if params['is_sparse']:
        tmp_mat = sp.load_npz(F'{path_to_res_files}/{hvib_re_prefix}{istep}{hvib_re_suffix}.npz')
        nstates = tmp_mat.shape[0]
    else:
        tmp_mat = np.loadtxt(F'{path_to_res_files}/{hvib_re_prefix}{istep}{hvib_re_suffix}')
        nstates = tmp_mat.shape[0]
    dummy = MATRIX(nstates, nstates)
    # the CMATRIX(re, im) reconstructions and the signed nac below assume the
    # canonical convention (_im = Im(Hvib) = -d)
    warn_legacy_hvib_dir(path_to_res_files)
    ext = ".npz" if params['is_sparse'] else ""
    fstep = clip_step_range(istep, fstep, lambda step: [F'{path_to_res_files}/{hvib_re_prefix}{step}{hvib_re_suffix}{ext}',
                                                        F'{path_to_res_files}/{hvib_im_prefix}{step}{hvib_im_suffix}{ext}',
                                                        F'{path_to_res_files}/{st_re_prefix}{step}{st_re_suffix}{ext}'],
                            "data_read.get_all_data")
    if params['is_sparse']:
        for step in range(istep, fstep):
            print('Reading the data of step', step)
            filename = F'{path_to_res_files}/{hvib_re_prefix}{step}{hvib_re_suffix}.npz'
            hvib_re = np.array(sp.load_npz(filename).todense().real)
            hvib_re = data_conv.nparray2MATRIX(hvib_re)
            filename = F'{path_to_res_files}/{hvib_im_prefix}{step}{hvib_im_suffix}.npz'
            hvib_im = np.array(sp.load_npz(filename).todense().real)
            hvib_im = data_conv.nparray2MATRIX(hvib_im)
            filename = F'{path_to_res_files}/{st_re_prefix}{step}{st_re_suffix}.npz'
            st_re = np.array(sp.load_npz(filename).todense().real)
            st_re = data_conv.nparray2MATRIX(st_re)
            Hvib.append(CMATRIX(hvib_re, hvib_im))
            Hadi.append(CMATRIX(hvib_re, dummy))
            nac.append(CMATRIX(-1.0 * hvib_im, dummy))
            St.append(CMATRIX(st_re, dummy))
    else:
        for step in range(istep, fstep):
            # Hvib
            print('Reading the data of step', step)
            filename_re = F'{path_to_res_files}/{hvib_re_prefix}{step}{hvib_re_suffix}'
            filename_im = F'{path_to_res_files}/{hvib_im_prefix}{step}{hvib_im_suffix}'
            hvib = get_matrix(nstates, nstates, filename_re, filename_im, list(range(nstates)), 1, 1)
            Hvib.append(hvib)

            # Hadi
            Hadi.append(CMATRIX(hvib.real(), dummy))

            # NAC
            nac.append(CMATRIX(-1.0 * hvib.imag(), dummy))

            # St
            filename_re = F'{path_to_res_files}/{st_re_prefix}{step}{st_re_suffix}'
            # St is stored real-only in this layout (the sparse branch reads
            # CMATRIX(st_re, 0) too) - the old line referenced never-assigned
            # st_im_prefix/st_im_suffix and raised NameError
            st = get_matrix(nstates, nstates, filename_re, filename_re, list(range(nstates)), 1, 0)
            St.append(st)

    return Hadi, Hvib, nac, St, nstates


def read_lines_cached(filename):
    """Stat-keyed cached line list: a finished file is read once across
    the per-step parsers, a changed file is re-read."""
    st = os.stat(filename)
    return _lines_cached(filename, (st.st_mtime_ns, st.st_size))


@functools.lru_cache(maxsize=4)
def _lines_cached(filename, _stamp):
    """Whole-file line list, cached per (path, mtime, size) - the per-step
    frame readers otherwise re-read the entire trajectory every call."""
    with open(filename) as f:
        return f.readlines()


def read_atom_coords(filename, step):
    """
    This function reads the trajectory xyz file and returns the atoms and coordinates of step^th geometry.
    Args:
        filename (string): The path to the trajectory xyz file.
        step (integer): The step to be extracted, counted from 0 - a step outside the frames of the file is refused.
    Returns:
        atoms (list): A list that contains the atoms names.
        coords (nparray): A numpy array that contains the X,Y, and Z coordinates of each atom.
    """
    lines = read_lines_cached(filename)
    natoms = int(lines[0].split()[0])
    nframes = len(lines) // (natoms + 2)
    if not 0 <= step < nframes:
        raise IndexError(F"read_atom_coords: frame {step} was asked of {filename}, which holds the frames 0 to "
                         F"{nframes - 1}")
    coords = []
    start = step * (natoms + 2) + 2
    end = start + natoms
    atoms = []
    for i in range(start, end):
        tmp = lines[i].split()
        # print(lines[i])
        atoms.append(tmp[0])
        x = float(tmp[1])
        y = float(tmp[2])
        z = float(tmp[3])
        coords.append([x, y, z])
    return atoms, np.array(coords)


def load_numpy_scipy_data(filename):
    """
    This function loads the data in npy and npz format
    """
    if ".npy" in filename:
        data = np.load(filename)
    elif ".npz" in filename:
        data = np.array(sp.load_npz(filename).todense().real)
    return data
