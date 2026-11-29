# *********************************************************************************
# * Copyright (C) 2017-2019 Brendan A. Smith, Wei Li, Alexey V. Akimov
# *
# * This file is distributed under the terms of the GNU General Public License
# * as published by the Free Software Foundation, either version 2 of
# * the License, or (at your option) any later version.
# * See the file LICENSE in the root directory of this distribution
# * or <http://www.gnu.org/licenses/>.
# *
# *********************************************************************************/

"""
.. module:: decoherence_times
   :platform: Unix, Windows
   :synopsis:
       This module implements functions to compute decoherence times and relevant quantities

.. moduleauthor:: Alexey V. Akimov

"""


import sys
import cmath
import math
import os

if sys.platform == "cygwin":
    from cyglibra_core import *
elif sys.platform == "linux" or sys.platform == "linux2":
    from liblibra_core import *

import numpy as np
from libra_py import units
from libra_py import data_stat
from libra_py import data_conv


def _diagonal_energies(Hvib):
    """The diagonal (state energies) of every Hamiltonian of a series as an (nsteps, nstates) array - one
    bulk copy per matrix instead of nstates element reads."""
    return np.array([np.diagonal(data_conv.MATRIX2nparray(H)).real for H in Hvib])


def _gap_stack(E):
    """E_i - E_j for every step of an (nsteps, nstates) energy array: an (nsteps, nstates, nstates) stack,
    antisymmetric with a zero diagonal."""
    return E[:, :, None] - E[:, None, :]


def _window(E, it, nsteps, idata):
    """The nsteps energies from step it of data set idata - a window past the end of the series is refused (the
    slice would truncate silently while the averages still divide by nsteps)."""
    if it < 0 or it + nsteps > len(E):
        raise ValueError(F"the window [{it}, {it + nsteps}) runs past the {len(E)} steps of data set {idata}")
    return E[it:it + nsteps]


def _mean_gaps(Hvib, itimes, nsteps, absolute):
    """The gaps of every step averaged over the data sets and initial times, an (nsteps, nstates, nstates) stack:
    <|E_i - E_j|> with absolute, <E_i - E_j> without."""
    ndata = len(Hvib)
    nitimes = len(itimes)
    nstates = Hvib[0][0].num_of_cols

    # the windows accumulate in the order (data set, initial time)
    acc = np.zeros((nsteps, nstates, nstates))
    for idata in range(0, ndata):
        E = _diagonal_energies(Hvib[idata])
        for it_indx in range(0, nitimes):
            it = itimes[it_indx]
            gaps = _gap_stack(_window(E, it, nsteps, idata))
            acc = acc + (np.abs(gaps) if absolute else gaps)
    return acc / float(nitimes * ndata)


NO_DECOHERENCE_TIME = 1.0e+10   # a state with itself, and a pair whose gap does not fluctuate


def _times_from_std(dE_std, nstates):
    """The decoherence-time matrix of a gap-fluctuation standard deviation (a.u.): sqrt(12/5) / std, a state
    with itself and a pair whose gap does not fluctuate NO_DECOHERENCE_TIME."""
    decoh_times = MATRIX(nstates, nstates)
    for a in range(0, nstates):
        for b in range(0, nstates):
            de = float(dE_std[a, b]) if a != b else 0.0
            decoh_times.set(a, b, math.sqrt(12.0 / 5.0) / de if de > 0.0 else NO_DECOHERENCE_TIME)
    return decoh_times


def _times_from_dephasing(Hvib, itimes, nsteps, dt, tmax, dephasing_left_max, dE_std):
    """The decoherence-time matrix (a.u.) of every gap's own dephasing function D(t) = exp(-g(t)): 2 g(t) is the
    variance of the phase that the centred gap accumulates over the time t, over the time origins of the windows
    (the second cumulant), and the time is the integral of D from 0 to tmax. A state with itself and a pair whose
    gap does not fluctuate get NO_DECOHERENCE_TIME, a pair whose D is above dephasing_left_max at tmax is refused."""
    if dt is None or tmax is None or not dt > 0.0 or not tmax >= dt:
        raise ValueError(F"method 1 needs the time step dt and an upper time tmax of a step at least: {dt}, {tmax}")
    nlags = int(round(tmax / dt))
    if nlags > nsteps - 1:
        raise ValueError(F"the upper time of {nlags} steps runs past the window of {nsteps} steps")
    nstates = Hvib[0][0].num_of_cols
    g = np.zeros((nlags + 1, nstates, nstates))
    for idata in range(0, len(Hvib)):
        E = _diagonal_energies(Hvib[idata])
        for it in itimes:
            e = _window(E, it, nsteps, idata)
            # the phase of every state's centred energy at the window's steps - a gap's phase is the difference of two
            phase = np.cumsum(e - np.add.reduce(e, axis=0) / float(nsteps), axis=0) * dt
            phase = np.concatenate([np.zeros((1, nstates)), phase])
            for k in range(1, nlags + 1):
                d = phase[k:] - phase[:-k]
                m = d.T @ d / float(len(d))
                v = np.diagonal(m)
                g[k] += 0.5 * (v[:, None] + v[None, :] - 2.0 * m)
    D = np.exp(-g / float(len(Hvib) * len(itimes)))
    times = dt * (np.add.reduce(D, axis=0) - 0.5 * (D[0] + D[-1]))
    pairs = [(a, b) for a in range(0, nstates) for b in range(0, nstates) if a != b and float(dE_std[a, b]) > 0.0]
    left = [(float(D[-1, a, b]), a, b) for a, b in pairs if a < b and float(D[-1, a, b]) > dephasing_left_max]
    if len(left) > 0:
        worst = max(left)
        raise ValueError(F"the dephasing function of {len(left)} pairs is above dephasing_left_max = "
                         F"{dephasing_left_max} at tmax (the largest {worst[0]:.3g}, the pair {worst[1]}, {worst[2]})")
    decoh_times = MATRIX(nstates, nstates)
    for a in range(0, nstates):
        for b in range(0, nstates):
            decoh_times.set(a, b, float(times[a, b]) if (a, b) in pairs else NO_DECOHERENCE_TIME)
    return decoh_times

__all__ = ["decoherence_times2rates",
           "energy_gaps",
           "energy_gaps_ave",
           "decoherence_times",
           "decoherence_times_ave"
           ]


def decoherence_times2rates(tau):
    """

    An auxiliary function to convert the decoherence times matrix into the
    decoherence rates matrix

    Args:
        tau ( MATRIX(N,N) ): the matrix of decoherence times, diagonal elements are
                set to very large number which corresponds to no decoherence of a state with itself [ units: a.u. ]

    Returns:
        MATRIX(N,N): decoh_rates:  the matrix of decoherence rates, diagonal elements are
            set to zero which corresponds to no decoherence of a state with itself, the off-diagonal
             elements are equal to inverse of the off-diagonal matrix elements of ```tau``` [ units: a.u.^-1 ]
    """

    nstates = tau.num_of_cols
    decoh_rates = MATRIX(nstates, nstates)

    for i in range(0, nstates):
        for j in range(0, nstates):
            if i == j:
                decoh_rates.set(i, i, 0.0)
            else:
                tau_ij = tau.get(i, j)
                if tau_ij > 0.0:
                    decoh_rates.set(i, j, 1.0 / tau_ij)

    return decoh_rates


def energy_gaps(Hvib):
    """Pre-compute the energy gaps along the trajectory

    Args:
        Hvib ( list of MATRIX objects ): Vibronic Hamiltonians along the trajectory

    Returns:
        ( list of MATRIX(nstates, nstates) ): dE, where:
            dE[t].get(i,j) is the absolute value of the energy gap between states i and j at time t:
            |E_i(t) - E_j(t)|

    """

    return [data_conv.nparray2MATRIX(g) for g in np.abs(_gap_stack(_diagonal_energies(Hvib)))]


def energy_gaps_ave(Hvib, itimes, nsteps):
    """Pre-compute the energy gaps along the trajectory

    Args:
        Hvib ( list of lists of CMATRIX objects ):
            Vibronic Hamiltonians along the trajectory for different data sets (adiabatic MDs),
            and potential different sections of the time-range
            where Hvib[idata][istep] is a CMATRIX object that represents a vibronic Hamiltonian
            from the data set ```idata``` at the time step ```istep```.

        itimes ( list if ints ): initial times for averaging. The number ```itimes[idata]``` tells
            which datapoint (timestep) of the time-series Hvib[idata] consider the beginning of
            the range that will be used to compute gap fluctuations

        nsteps ( int ): the length of the time-steps to consider in the calculations for each data set

    Returns:
        ( list of MATRIX(nstates, nstates) ): dE, where:
            dE[t].get(i,j) is the absolute value of energy gap between states i and j at time t, but also averaged
            over several data sets:      < |E_i(t) - E_j(t)| >

    """

    return [data_conv.nparray2MATRIX(g) for g in _mean_gaps(Hvib, itimes, nsteps, True)]


def decoherence_times(Hvib, verbosity=0):
    """Compute the matrix of decoherence times from the time-series data

    Ref: Akimov, A. V; Prezhdo O. V. J. Phys. Chem. Lett. 2013, 4, 3857

    The gap of a pair is E_i - E_j with its sign.


    Args:
        Hvib ( list of CMATRIX objects ): timeseries of the vibronic Hamiltonian
        verbosity ( int ): the flag controlling the amount of extra output
            Value of 0 [ default ] prints no additional output

    Returns:
        tuple:  ( decoh_times, decoh_rates ), where

            * decoh_times ( MATRIX(N,N) ): the matrix of decoherence times, diagonal elements are
                set to very large number which corresponds to no decoherence of a state with itself [ units: a.u. ]

            * decoh_rates ( MATRIX(N,N) ): the matrix of decoherence rates, diagonal elements are
                set to zero which corresponds to no decoherence of a state with itself, the off-diagonal
                elements are equal to inverse of the off-diagonal matrix elements of ```decoh_times``` [ units: a.u.^-1 ]

    """

    # a standard deviation needs two steps
    if len(Hvib) < 2:
        raise ValueError(F"the gap fluctuation needs two steps at least, got {len(Hvib)}")
    dE = _gap_stack(_diagonal_energies(Hvib))
    dE_ave, dE_std, dE_dw_bound, dE_up_bound = data_stat.stat_arrays(dE)

    nstates = Hvib[0].num_of_cols
    decoh_times = _times_from_std(dE_std, nstates)
    decoh_rates = decoherence_times2rates(decoh_times)

    if verbosity > 0:
        print("Decoherence times matrix (a.u. of time):")
        decoh_times.show_matrix()

        print("Decoherence times matrix (fs):")
        tmp = decoh_times * units.au2fs
        tmp.show_matrix()

        print("Decoherence rates matrix (a.u.^-1):")
        decoh_rates.show_matrix()

    return decoh_times, decoh_rates


def decoherence_times_ave_old(Hvib, itimes, nsteps, verbosity=0):
    """

    Compute the matrix of decoherence times from the time-series data
    that consists of vereral data sets

    Ref: Akimov, A. V; Prezhdo O. V. J. Phys. Chem. Lett. 2013, 4, 3857

    The gap of a pair is E_i - E_j with its sign.


    Args:
        Hvib ( list of lists of CMATRIX objects ):
            Vibronic Hamiltonians along the trajectory for different data sets (adiabatic MDs),
            and potential different sections of the time-range
            where Hvib[idata][istep] is a CMATRIX object that represents a vibronic Hamiltonian
            from the data set ```idata``` at the time step ```istep```.

        itimes ( list if ints ): initial times for averaging. The number ```itimes[idata]``` tells
            which datapoint (timestep) of the time-series Hvib[idata] consider the beginning of
            the range that will be used to compute gap fluctuations

        nsteps ( int ): the length of the time-steps to consider in the calculations for each data set

    Returns:
        tuple:  ( decoh_times, decoh_rates ), where

            * decoh_times ( MATRIX(N,N) ): the matrix of decoherence times, diagonal elements are
                set to very large number which corresponds to no decoherence of a state with itself.
                This value is computed based on gaps averaged over several data sets. [ units: a.u. ]

            * decoh_rates ( MATRIX(N,N) ): the matrix of decoherence rates, diagonal elements are
                set to zero which corresponds to no decoherence of a state with itself, the off-diagonal
                elements are equal to inverse of the off-diagonal matrix elements of ```decoh_times```.
                This value is computed based on gaps averaged over several data sets. [ units: a.u.^-1 ]

    """

    # Compute energy gaps
    dE = _mean_gaps(Hvib, itimes, nsteps, False)
    dE_ave, dE_std, dE_dw_bound, dE_up_bound = data_stat.stat_arrays(dE)

    nstates = Hvib[0][0].num_of_cols
    decoh_times = _times_from_std(dE_std, nstates)
    decoh_rates = decoherence_times2rates(decoh_times)

    if verbosity > 0:
        print("Decoherence times matrix (a.u. of time):")
        decoh_times.show_matrix()

        print("Decoherence times matrix (fs):")
        tmp = decoh_times * units.au2fs
        tmp.show_matrix()

        print("Decoherence rates matrix (a.u.^-1):")
        decoh_rates.show_matrix()

    return decoh_times, decoh_rates


def decoherence_times_ave(Hvib, itimes, nsteps, verbosity=0, method=0, dt=None, tmax=None, dephasing_left_max=0.01):
    """

    Compute the matrix of decoherence times from the time-series data
    that consists of vereral data sets

    Ref: Akimov, A. V; Prezhdo O. V. J. Phys. Chem. Lett. 2013, 4, 3857

    The gap of a pair is E_i - E_j with its sign.


    Args:
        Hvib ( list of lists of CMATRIX objects ):
            Vibronic Hamiltonians along the trajectory for different data sets (adiabatic MDs),
            and potential different sections of the time-range
            where Hvib[idata][istep] is a CMATRIX object that represents a vibronic Hamiltonian
            from the data set ```idata``` at the time step ```istep```.

        itimes ( list if ints ): initial times for averaging. The number ```itimes[idata]``` tells
            which datapoint (timestep) of the time-series Hvib[idata] consider the beginning of
            the range that will be used to compute gap fluctuations

        nsteps ( int ): the length of the time-steps to consider in the calculations for each data set

        method ( int ): how the time of a pair follows from its gap

            - 0: sqrt(12/5) / the standard deviation of the gap - the size of the fluctuation alone, as for a
              gap that keeps its value over that time [ default ]
            - 1: the integral from 0 to ```tmax``` of the gap's dephasing function D(t) = exp(-g(t)), where
              2 g(t) is the variance of the phase that the centred gap accumulates over the time t, taken over
              the time origins of the windows (the second cumulant)

        dt ( double ): the time step of the series, read by the method 1 alone [ units: a.u. ]

        tmax ( double ): the upper time of the integral, read by the method 1 alone [ units: a.u. ]

        dephasing_left_max ( double ): the largest D at ```tmax``` the method 1 accepts - a pair above it has
            not decayed and is refused [ default: 0.01 ]

    Returns:
        tuple:  ( decoh_times, decoh_rates ), where

            * decoh_times ( MATRIX(N,N) ): the matrix of decoherence times, diagonal elements are
                set to very large number which corresponds to no decoherence of a state with itself.
                This value is computed based on gaps averaged over several data sets. [ units: a.u. ]

            * decoh_rates ( MATRIX(N,N) ): the matrix of decoherence rates, diagonal elements are
                set to zero which corresponds to no decoherence of a state with itself, the off-diagonal
                elements are equal to inverse of the off-diagonal matrix elements of ```decoh_times```.
                This value is computed based on gaps averaged over several data sets. [ units: a.u.^-1 ]

    """

    # Compute energy gaps
    ndata = len(Hvib)
    nitimes = len(itimes)
    nstates = Hvib[0][0].num_of_cols
    # every window is centred by its own mean - a window of one step has no fluctuation
    if nsteps < 2:
        raise ValueError(F"the gap fluctuation needs a window of two steps at least, got {nsteps}")

    # Compute a concatenated stack of gaps for all sub-trajectories
    # the centred gaps of every window, row by row and window after window - the statistics over them without a
    # concatenated stack (one window held at a time, two passes)
    def centred_rows():
        for idata in range(0, ndata):
            E = _diagonal_energies(Hvib[idata])
            for it_indx in range(0, nitimes):
                it = itimes[it_indx]
                de = _gap_stack(_window(E, it, nsteps, idata))
                dE_ave = np.add.reduce(de, axis=0) / float(nsteps)
                for row in de - dE_ave:
                    yield row
    dE_ave, dE_std, dE_dw_bound, dE_up_bound = data_stat.stat_members(centred_rows)

    if method == 0:
        decoh_times = _times_from_std(dE_std, nstates)
    elif method == 1:
        decoh_times = _times_from_dephasing(Hvib, itimes, nsteps, dt, tmax, dephasing_left_max, dE_std)
    else:
        raise ValueError(F"method = {method} has no branch here (implemented: 0, 1)")
    decoh_rates = decoherence_times2rates(decoh_times)

    if verbosity > 0:
        print("Decoherence times matrix (a.u. of time):")
        decoh_times.show_matrix()

        print("Decoherence times matrix (fs):")
        tmp = decoh_times * units.au2fs
        tmp.show_matrix()

        print("Decoherence rates matrix (a.u.^-1):")
        decoh_rates.show_matrix()

    return decoh_times, decoh_rates
