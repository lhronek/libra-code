# *********************************************************************************
# * Copyright (C) 2026  Alexey V. Akimov, Brendan Smith, Thomas A. Niehaus
# * Copyright (C) 2019-2025  Alexey V. Akimov, Brendan Smith
# *
# * This file is distributed under the terms of the GNU General Public License
# * as published by the Free Software Foundation, either version 3 of
# * the License, or (at your option) any later version.
# * See the file LICENSE in the root directory of this distribution
# * or <http://www.gnu.org/licenses/>.
# *
# *********************************************************************************/
"""
.. module:: DFTB_methods
   :platform: Unix, Windows
   :synopsis: This module implements functions for dealing with the outputs from DFTB+ package

.. moduleauthor::
       Alexey V. Akimov, Brendan Smith, Thomas A. Niehaus

"""


import os, sys, math, re, glob, shutil, struct, copy, subprocess
import numpy as np

from liblibra_core import *
import util.libutil as comn

from libra_py import units
from libra_py.params_check import refuse_unknown_keys, MODEL_CALL_KEYS
from libra_py import scan
from libra_py import data_conv
from libra_py.citools.sd_basis import (make_sd_basis, sd2ci_matrix, check_read_capture,
                                       refuse_tolerance_key,
                                       align_ci_state_signs, check_sd_capture)
from libra_py import regexlib as rgl
import libra_py.citools.ci as ci
from libra_py import data_conv
import libra_py.packages.cp2k.methods as CP2K_methods
from libra_py.packages.driver_forces import (check_adiabatic_departures, check_excitation_energies,
                                             fill_diagonal_forces, force_diagonals, refreshed_rows)
import libra_py.orthogonalizations as ortho

# import numpy as np


def get_energy_forces(filename, nat):
    """Get forces from the input file

    Args:
        filename ( string ): the name of the file to read, usually
            this is a the file "detailed.out" produced with the input
            containing option "CalculateForces = Yes "

        nat ( int ): the number of atoms in the system

    Returns:
        tuple: ( E_ex, F, Flst ), where:

            * E_ex ( double ): excitation energy for the given state [ units: a.u. ]
            * F ( MATRIX(ndof, 1) ): the forces acting on all atoms [ units: a.u. of force ]
            * Flst ( list of [x, y, z] ): the forces acting on all atoms [ units: a.u. of force ]

    Warning:
        it is likely not gonna work for files other than "detailed.out"

    """

    # Read the file
    f = open(filename, "r")
    A = f.readlines()
    f.close()

    # Returned properties initialized
    E_ex = 0.0
    F = MATRIX(3 * nat, 1)
    Flst = []

    # Lets look for what we need
    sz = len(A)
    for i in range(0, sz):
        tmp = A[i].split()

        # =========== Look for forces =============
        if len(tmp) == 2:
            if tmp[0] == "Total" and tmp[1] == "Forces":
                for j in range(i + 1, i + 1 + nat):
                    ind = j - i - 1
                    tmp1 = A[j].split()
                    x = float(tmp1[0])
                    y = float(tmp1[1])
                    z = float(tmp1[2])
                    F.set(3 * ind + 0, 0, x)
                    F.set(3 * ind + 1, 0, y)
                    F.set(3 * ind + 2, 0, z)
                    Flst.append([x, y, z])

        # =========== Excitation energy =============
        if len(tmp) > 3:
            if tmp[0] == "Excitation" and tmp[1] == "Energy:":
                E_ex = float(tmp[2])

    return E_ex, F, Flst


def get_dftb_matrices(filename, act_sp1=None, act_sp2=None, correction=0, tol=0.5):
    """Get the matrices printed out by the DFTB+

    Args:
        filename ( string ): the name of the file to read, usually
            these are any of the files: "hamsqr1.dat", "hamsqr2.dat", etc. or
            "oversqrt.dat". Produced with the input containing option "WriteHS = Yes"
        act_sp1 ( list of ints or None): the row active space to extract from the original files
            Indices here start from 0. If set to None - the number of AOs will be
            determined automatically from the file. [default: None]
        act_sp2 ( list of ints or None): the cols active space to extract from the original files
            Indices here start from 0. If set to None - the number of AOs will be
            determined automatically from the file. [default: None]
        correction (int): 0 - don't do a correction, 1 - do it; this correction is useful for
            reading the time-overlap files from the super-molecule calculations. Because of the how
            integrals are evaluated in DFTB+, sometimes the overlaps for the same orbitals on the same
            position would not be the same as expected from the corresponding calculations using
            orbitals of only one atom. As a result, NaNs or incorrect values are observed in the off-diagonal
            blocks. When the correction is turned on, we'll first check for NaNs in the off-diagonal blocks. If
            NaNs are observed, the value is temporarily set to 1000. Then, the magnitudes of the elements in the
            off-diagonal blocks are compared to the the corresponding elements of the diagonal blocks. If the
            aboslute value of the difference is larger than the `tol` value, the elements in the off-diagonal
            blocks are reset to the values of either 0 or the corresponding value of the in-diagonal blocs. The
            latter is the case for the diagonal elements of the blocks, and zero is for the off-diagonal elements
            of the block. [default: 0]
        tol (float ): the threshold for fixing the elements of the off-diagonal blocks. The off-diagonal block elements
            are only reset to the corresponding values of the on-diagonal blocks (or to zeros) if they exceed them by this
            amount. The larger values of this parameter will favor keeping the off-diagonal block matrix elements to
            what they are in the direct calculations, which may be problematic for very close distances (e.g. identical geometries).
            On the contrary, the smaller values of this parameter will favor replacing the off-diagonal block matrix elements
            with the corresponding on-diagonal block matrix elements or zeroes. This may artificially decrease the NACs and may
            slow down the nonadiabatic transitions. E.g. in the extreme case of `tol = 0.0`, all NACs would be zero, so there will
            be no dynamics. [ default: 0.5 ]

    Returns:
        list of CMATRIX(N, M): X: where N = len(act_sp1) and M = len(act_sp2)
            These are the corresponding property matrices (converted to the complex type)
            for each k-point, such that X[ikpt] is a CMATRIX(N, M) containing the
            overlaps/Hamiltonians for the k-point ```ikpt```.

    Warning:
        So far tested only for a single k-point!

    """

    # Copy the content of the file to a temporary location
    print(F"Reading file {filename}")
    f = open(filename, "r")
    A = f.readlines()
    f.close()
    norbs = int(float(A[1].split()[1]))
    nkpts = int(float(A[1].split()[2]))

    # Determine the dimensions of the output matrices
    if act_sp1 is None:
        nstates1 = norbs
        act_sp1 = list(range(0, nstates1))
    else:
        nstates1 = len(act_sp1)

    if act_sp2 is None:
        nstates2 = norbs
        act_sp2 = list(range(0, nstates2))
    else:
        nstates2 = len(act_sp2)

    # Output variables
    X = []
    norbs2 = int(norbs / 2)

    print(F"norbs = {norbs}, norbs2 = {norbs2}, act_sp1 = {act_sp1}, act_sp2 = {act_sp2}")

    # For each k-point
    for ikpt in range(0, nkpts):

        # Write just the matrix data into a temporary files
        # This procedure is made fault-resistant, to avoid wrong working
        # when some of the matrix elements printed out are nonsense.
        B = A[5 + ikpt * norbs: 5 + (1 + ikpt) * norbs]

        # lines are built first - the scratch file opens only for the
        # final write, so the parse raises leak no open handle
        out_lines = []
        x = MATRIX(norbs, norbs)

        for i in range(0, norbs):

            tmp = B[i].split()
            line = ""
            for j in range(0, norbs):

                z = 0.0
                if tmp[j] == "NaN" or tmp[j] == "NAN":
                    z = 1000.0
                    # z = float(tmp[int(j%norbs2)]) #-1000.0
                    raise RuntimeError(F"NaN encountered in {filename} at row {i}, col {j}")
                else:
                    try:
                        z = float(tmp[j])
                        x.set(i,j, z)
                    except ValueError:
                        raise RuntimeError(F"cannot convert '{tmp[j]}' to float in {filename} "
                                           F"at row {i}, col {j}")
                        #z = 1000.0
                        # z = float(tmp[int(j%norbs2)]) #-1000.0
                        #pass
                    except TypeError:
                        raise RuntimeError(F"cannot convert '{tmp[j]}' to float in {filename} "
                                           F"at row {i}, col {j}")
                        #z = 1000.0
                        # z = float(tmp[int(j%norbs2)]) #-1000.0
                        #pass

                """
                if correction == 1:  # if we want to enforce correction of the matrix elements in blocks 01 and 10
                    #           norbs2    norbs
                    #       ______________
                    #       |__00__|__01__|    norbs2
                    #       |__10__|__11__|    norbs
                    #

                    if i < norbs2 and j >= norbs2:  # block 01
                        z_diag = float(tmp[j - norbs2])
                        if abs(z - z_diag) > tol:
                            if j - norbs2 == i:
                                z = z_diag
                            else:
                                z = 0.0
                        else:
                            pass  # keep z to what it is

                    if i >= norbs2 and j < norbs2:  # block 10
                        z_diag = float(tmp[j + norbs2])

                        if abs(z - z_diag) > tol:
                            if i - norbs2 == j:
                                z = z_diag
                            else:
                                z = 0.0
                        else:
                            pass
                """
                #line = line + "%10.8f  " % (z)
                line = F"{line} {z}" 
            line = line + "\n"

            out_lines.append(line)
        with open(filename + "_tmp", "w") as f1:
            f1.writelines(out_lines)

        # Read in the temporary file - get the entire matrix
        #x = MATRIX(norbs, norbs)
        #x.Load_Matrix_From_File(filename + "_tmp")
      

        # Extract the sub-matrix of interest
        x_sub = MATRIX(nstates1, nstates2)
        pop_submatrix(x, x_sub, act_sp1, act_sp2)

        # Add the resulting matrices to the returned result
        X.append(CMATRIX(x_sub))

    return X


def xyz_traj2gen_sp(infile, outfile, md_iter, sys_type):
    """

    This file converts the xyz trajectory file in the format produced
    by DFTB+ to a gen file containing the `md_iter`-th step geometry


    Args:
        infile ( string ): the name of the input xyz trajectory file
        outfile ( string ): the name of a output gen single point file
        md_iter ( int ): index of the timeframe to extract
        sys_type ( string ): "C" or "P" - the system type - cluster or periodic

    Returns:
        none: but creates a file

    """

    f = open(infile, "r")
    A = f.readlines()
    f.close()
    sz = len(A)

    # Determine the key info
    nat = int(float(A[0].split()[0]))
    at_types = []

    for i in range(0, nat):
        at_typ = A[i + 2].split()[0]   # atom type
        if at_typ not in at_types:
            at_types.append(at_typ)

    # Make up the output file
    line = "%5i  %s \n" % (nat, sys_type)

    for typ in at_types:
        line = line + " %s " % (typ)
    line = line + "\n"

    for i in range(0, nat):
        ln_indx = (nat + 2) * md_iter + (i + 2)
        tmp = A[ln_indx].split()

        at_indx = i + 1
        at = tmp[0]
        typ_indx = at_types.index(at) + 1
        x = float(tmp[1])
        y = float(tmp[2])
        z = float(tmp[3])
        line = line + " %5i %3i  %15.8f  %15.8f  %15.8f\n" % (at_indx, typ_indx, x, y, z)

    # Write the file
    f1 = open(outfile, "w")
    f1.write(line)
    f1.close()


def xyz_traj2gen_ovlp(infile, outfile, md_iter1, md_iter2, sys_type):
    """

    This file converts the xyz trajectory file in the format produced
    by DFTB+ to a gen file containing the superimposed `md_iter1`-th
    and `md_iter2`-th steps geometries

    Args:
        infile ( string ): the name of the input xyz trajectory file
        outfile ( string ): the name of a output gen single point file
        md_iter1 ( int ): index of the first timeframe to extract
        md_iter2 ( int ): index of the second timeframe to extract
        sys_type ( string ): "C" or "P" - the system type - cluster or periodic

    Returns:
        none: but creates a file

    """

    f = open(infile, "r")
    A = f.readlines()
    f.close()
    sz = len(A)

    # Determine the key info
    nat = int(float(A[0].split()[0]))
    at_types = []

    for i in range(0, nat):
        at_typ = A[i + 2].split()[0]   # atom type
        if at_typ not in at_types:
            at_types.append(at_typ)

    # Make up the output file
    line = "%5i  %s \n" % (2 * nat, sys_type)

    for typ in at_types:
        line = line + " %s " % (typ)
    line = line + "\n"

    for i in range(0, nat):
        ln_indx = (nat + 2) * md_iter1 + (i + 2)
        tmp = A[ln_indx].split()

        at_indx = i + 1
        at = tmp[0]
        typ_indx = at_types.index(at) + 1
        x = float(tmp[1])
        y = float(tmp[2])
        z = float(tmp[3])
        line = line + " %5i %3i  %15.8f  %15.8f  %15.8f\n" % (at_indx, typ_indx, x, y, z)

    for i in range(0, nat):
        ln_indx = (nat + 2) * md_iter2 + (i + 2)
        tmp = A[ln_indx].split()

        at_indx = nat + i + 1
        at = tmp[0]
        typ_indx = at_types.index(at) + 1
        x = float(tmp[1])
        y = float(tmp[2])
        z = float(tmp[3])
        line = line + " %5i %3i  %15.8f  %15.8f  %15.8f\n" % (at_indx, typ_indx, x, y, z)

    # Write the file
    f1 = open(outfile, "w")
    f1.write(line)
    f1.close()


def make_dftb_input_obsolete(dftb_input_template_filename, istate, timestep=-1):
    """
    This function creates an input file for DFTB+ package from a template file,
    it changes several placeholder lines to ensure the calculations are done
    for required electronic states

    Args:
        dftb_input_template_filename ( strings ): the name of the generic input file (template)
            for DFTB+ calculations

        istate ( int ): the index of the state, for which the calculations will be carried out

        timestep ( int ): the index of a given timestep along a MD trajectory. If not provided (-1),
                          then the defaul name of "tmp.gen" will be used as the coordinate file name.
                          If a time index is given, the name will be "coord-<timestep>.gen".

    Returns:
        None :  just creates the files

    """

    # Read in the template file
    f = open(dftb_input_template_filename, 'r')
    dftb_input_template = f.readlines()
    f.close()

    nlines = len(dftb_input_template)

    # Create the actual output file - just replace few parameters in the template file
    dftb_input = open("dftb_in.hsd", "w")

    for i in range(nlines):

        dftb_input_template_line = dftb_input_template[i].split()

        if len(dftb_input_template_line) > 0:

            if dftb_input_template_line[0] == "<<<" and timestep == -1:
                dftb_input.write('    <<< "tmp.gen"\n ')

            elif dftb_input_template_line[0] == "<<<" and timestep != -1:
                dftb_input.write('    <<< "coord-' + str(timestep) + '.gen"\n ')

            elif dftb_input_template_line[0] == "StateOfInterest":
                dftb_input.write(F"    StateOfInterest    = {istate}\n")

            elif istate == 0 and dftb_input_template_line[0] == "ExcitedStateForces":
                dftb_input.write("    ExcitedStateForces = no\n")

            else:
                dftb_input.write(dftb_input_template[i])

        else:
            dftb_input.write(dftb_input_template[i])

    dftb_input.close()


def read_dftb_output(natoms, istate):
    """
    This file reads in the total energy (essentially the reference, ground state energy),
    the excitation energies, and the corresponding forces on all atoms and return them in
    a digital format for further processing.

    Args:

        natoms ( int ): the number of atoms in the systemm
        istate ( int ): the index of the calculation - just for archiving purposes

    Returns:
        double, MATRIX(ndof, 1): the total energy of a given electronic state,
            and the corresponding gradients
    """

    # Check the successful completion of the calculations like this:
    if os.path.isfile('detailed.out'):
        # print("Found detailed.out")
        shutil.copy("detailed.out", F"detailed_{istate}.out")
    else:
        raise RuntimeError(F"Cannot find the file detailed.out. Hint: Current working directory "
                           F"is: {os.getcwd()}. Is this where you expect the file detailed.out "
                           F"to be found?")

    ndof = 3 * natoms
    grad = MATRIX(ndof, 1)

    f = open("detailed.out")
    output = f.readlines()
    f.close()

    E = 0.0
    nlines = len(output)

    for i in range(nlines):

        output_line = output[i].split()

        if len(output_line) >= 2:

            if output_line[0] == "Total" and output_line[1] == "Forces":

                for j in range(natoms):

                    next_lines = output[i + j + 1].split()

                    grad.set(3 * j + 0, 0, -float(next_lines[1]))
                    grad.set(3 * j + 1, 0, -float(next_lines[2]))
                    grad.set(3 * j + 2, 0, -float(next_lines[3]))

            if output_line[0] == "Excitation" and output_line[1] == "Energy:":

                E += float(output_line[2])  # energy in a.u.
                # print(output_line[2])

            if output_line[0] == "Total" and output_line[1] == "energy:":

                E += float(output_line[2])  # energy in a.u.
                # print(output_line[2])

    # print(F"Final energy = {E}")
    return E, grad



def dftb_distribute(istep, fstep, nsteps_this_job, trajectory_xyz_file, dftb_input, waveplot_input, curr_job_number):
    """
    Distributes dftb jobs for trivial parallelization

    Make sure that your dftb input file has absolute paths to the following input parameters:

        SlaterKosterFiles = Type2FileNames {
          Prefix = "/panasas/scratch/grp-alexeyak/brendan/dftbp_development/"
          Separator = "-"
          Suffix = ".skf"
        }

    Args:

        istep (integer): The initial time step in the trajectory xyz file.

        fstep (integer): The final time step in the trajectory xyz file, included.

        nsteps_this_job (integer): The number of steps for this job.

        trajectory_xyz_file (string): The full path to trajectory xyz file.

        dftb_input (string): the dftb_input_template.hsd file

        waveplot_input (string): the input file for the waveplot subpackage of dftbplus for generating cubefiles

        curr_job_number (integer): The current job number.

    Returns:

        None

    """

    # Now we need to distribute the jobs into job batches
    # First, make a working directory where the calculations will take place
    os.chdir("wd")

    nsteps = fstep - istep + 1
    njobs = int(nsteps / nsteps_this_job)

    # Initialize the curr_step to istep
    curr_step = istep

    # Make the job directory folders
    os.makedirs("job" + str(curr_job_number), exist_ok=True)
    os.chdir("job" + str(curr_job_number) + "")
    # Copy the trajectory file and input template there
    shutil.copy("../../" + trajectory_xyz_file, ".")
    shutil.copy("../../" + dftb_input, ".")
    shutil.copy("../../" + waveplot_input, ".")

    # Now, we need to edit the submit file
    # Now, in jobs folder njob, we should do only a certain number of steps
    for step in range(nsteps_this_job):

        # extract the curr_step xyz coordianates from the trajectory file and write it to another xyz file
        _, _ = CP2K_methods.read_trajectory_xyz_file(trajectory_xyz_file, curr_step)
        curr_step += 1

    # Go back to the main directory
    os.chdir("../../")


KS_ENERGIES_KEYS = frozenset(("logfile_name", "max_band", "min_band", "time"))


def get_dftb_ks_energies(_params):
    """
    This function reads the band.out file generated from a dftb+ computations. The band.out file
    stores the ks energies and their occupation.

    Args:
        params (dict): parameters controlling this calculation. Can contain:

        * **_params["logfile_name"]** (string): the file containing the output of the MD simulations [ default: "band.out"]
        * **_params["min_band"]** (int): index of the minimal orbital/band to include in the analysis, starting from 1 [ default: 1 ]
        * **_params["max_band"]** (int): index of the maximal orbital/band to include in the analysis, starting from 1 [ default: 2 ]
        * **_params["time"]** (int): Time step at which the properties will be read, for molecular dynamics it will read the energies
                 of time step 'time', but for static calculations the time is set to 0 [ default: 0]

    Returns:

        E (1D numpy array): The vector consisting of the KS energies from min_band to max_band.

    """

    refuse_unknown_keys(_params, KS_ENERGIES_KEYS, "dftbplus.methods.get_dftb_ks_energies", "_params", "get_dftb_ks_energies does not read")
    params = dict(_params)

    # Critical parameters
    critical_params = []
    # Default parameters
    default_params = {"logfile_name": "band.out", "min_band": 1, "max_band": 2, "time": 0}
    # Check input
    comn.check_input(params, default_params, critical_params)

    dftb_outfile_name = params["logfile_name"]

    # Time step, for molecular dynamics it will read the energies
    # of time step 'time', but for static calculations the time is set to 0
    time = params["time"]

    # The minimum state number
    min_band = params["min_band"]  # ks_orbital_indicies[0]
    # The maximum state number
    max_band = params["max_band"]  # ks_orbital_indicies[-1]

    # First openning the file and reading its lines
    f = open(dftb_outfile_name, 'r')
    lines = f.readlines()
    f.close()

    # The lines containing the energies of the occupied states
    occ_energies = []
    # The lines containing the energies of the unoccupied states
    unocc_energies = []

    # For the dftb output file band.out, start from line 1
    for i in range(1, len(lines)):

        if i >= min_band and i <= max_band:

            b = lines[i].strip().split()
            if float(b[2]) > 0.0:
                occ_energies.append(float(b[1]) * units.ev2Ha)
            else:
                unocc_energies.append(float(b[1]) * units.ev2Ha)

    # Turn them into numpy arrays
    occ_energies = np.array(occ_energies)
    unocc_energies = np.array(unocc_energies)

    # Concatenate the occupied and unoccpied energies so we can choose from min_band to max_band
    ks_energies = np.concatenate((occ_energies, unocc_energies))

    # print("ks_energies", ks_energies)

    return ks_energies


def cube_generator_dftbplus(project_name, time_step, min_band, max_band, waveplot_exe, isUKS):
    """
    This function generates the cube files by first forming the 'fchk' file from 'chk' file.
    Then it will generate the cube files from min_band to max_band the same as CP2K naming.
    This will helps us to use the read_cube and integrate_cube functions easier.

    Args:

        project_name (string): The project_name.

        time_step (integer): The time step.

        min_band (integer): The minimum state number.

        max_band (integer): The maximum state number.

        waveplot_exe (str): Location of the executable for the waveplot program of the dftb+ software package

        isUKS (integer): The unrestricted spin calculation flag. 1 is for spin unrestricted calculations.
                         Other numbers are for spin restricted calculations

    Returns:

        None

    """

    # Make the cubefiles. For dftb+, this simply means executing the waveplot program
    # The min and max band are already defind in the waveplot template. So, we just use
    # them here for renaming the cubefiles
    os.system(waveplot_exe)

    # For now, only spin-restricted
    for state in range(min_band, max_band + 1):
        # Use cp2k names because the rest of the code expects this format
        state_name = CP2K_methods.state_num_cp2k(state)
        cube_name = '%s-%d-WFN_%s_1-1_0.cube' % (project_name, time_step, state_name)
        print('Renaming cube for state %d' % state)
        # Now, rename the cubefile from what waveplots calls it to the standard format
        cubes = sorted(glob.glob("*-" + str(state) + "-real.cube"))
        if len(cubes) != 1:
            raise RuntimeError(F"{len(cubes)} files match *-{state}-real.cube ({cubes}) - one cube is renamed to {cube_name}")
        shutil.move(cubes[0], cube_name)


# the keys read_dftbplus_TRA_file reads - the many-body workflow hands over restrict(params, READ_TRA_FILE_KEYS)
READ_TRA_FILE_KEYS = frozenset(("ci_threshold", "isUKS", "logfile_name", "number_of_states"))


def read_dftbplus_TRA_file(params):
    """
    This function reads TRA.dat files generated from TD-DFTB calculations using DFTB+ and returns
    the TD-DFTB excitation energies and CI-like coefficients

    Args:
        params ( dictionary ): parameters dictionary

            logfile_name ( string ): this is actualyl the TRA.dat file, but we keep it as logfile_name for ease, as many other similar
                                     type functions (for cp2k, gaussian) rely on this format internally.
            number_of_states ( int ): how many ci states to consider
            ci_threshold ( float ): the |C|^2 cut for accepting SDs as members of the CI wavefunctions
            isUKS ( Boolean ): flag for whether or not a spin-polarized Kohn-Sham basis is being used. TRUE means
                               that a spin-polarized Kohn-Sham basis is being used.
    Returns:
        excitation_energies ( list ): The excitation energies in the log file.
        ci_basis ( list ): The CI-basis configuration.
        ci_coefficients ( list ): The coefficients of the CI-states.
        spin_components (list): The spin component of the excited states.

    """

    # Critical parameters
    critical_params = ["logfile_name", "number_of_states"]
    # Default parameters
    default_params = {"ci_threshold": 0.001, "isUKS": 0}
    # Check input
    refuse_unknown_keys(params, READ_TRA_FILE_KEYS, "dftbplus.read_dftbplus_TRA_file", "params", "the reader does not read")
    comn.check_input(params, default_params, critical_params)

    logfile_name = params["logfile_name"]
    number_of_states = int(params["number_of_states"])
    refuse_tolerance_key(params)
    tolerance = float(params["ci_threshold"])
    isUKS = int(params["isUKS"])

    f = open(logfile_name, 'r')
    lines = f.readlines()
    f.close()

    # Make lists for excitation energies and the lines where the keyword "Energy" is
    excitation_energies = []
    energy_lines = []

    for i in range(0, len(lines)):
        tmp_line = lines[i].split()
        if 'Energy' in tmp_line:
            # print("Energy")
            # When found the line in which contains 'Energy'
            excitation_energies.append(float(tmp_line[2]))
            energy_lines.append(i)
        elif len(energy_lines) == number_of_states:
            break

    # print( energy_lines )
    # sys.exit(0)

    # Obtain CI-like coefficients
    # Spin-unpolarized only as of 11/6/2020
    # Start from 4 lines after finding the line contaning 'Energy'. This is how it is in DFTB v. 19.1
    nlines_to_skip = 4

    ci_basis = []
    ci_coefficients = []
    spin_components = []
    for i in energy_lines:

        tmp_spin = []
        tmp_state = []
        tmp_state_coefficients = []
        for j in range(i + nlines_to_skip, len(lines)):
            tmp_line = lines[j].split()
            if len(tmp_line) == 0:
                break
            else:
                ci_coefficient = float(tmp_line[3])
                if ci_coefficient**2 > tolerance:
                    tmp_spin.append("alp")
                    tmp_state.append([int(tmp_line[0]), int(tmp_line[2])])
                    tmp_state_coefficients.append(ci_coefficient)

        # Append the CI-basis and and their coefficients for
        # this state into the ci_basis and ci_coefficients lists
        ci_basis.append(tmp_state)
        ci_coefficients.append(tmp_state_coefficients)
        spin_components.append(tmp_spin)

    return excitation_energies[0:number_of_states], ci_basis, ci_coefficients, spin_components


def dftb_traj2xyz_traj(in_filename, out_filename):
    """
    This is an auxiliary function to convert the DFTB+-generated extended xyz trajectory file
    to a more common xyz trajectory file format

    Args:
        in_filename ( string ):  the name of the input file
        out_filename ( string ):  the name of the output file

    Example:
        dftb_traj2xyz_traj("md.xyz", "md_reduced.xyz")

    """

    f = open(in_filename, "r")
    A = f.readlines()
    f.close()

    f = open(out_filename, "w")
    for line in A:
        tmp = line.split()
        res = line

        if len(tmp) == 8:
            res = F"  {tmp[0]}  {tmp[1]}  {tmp[2]}  {tmp[3]}\n"

        f.write(res)
    f.close()

def read_dftb_md_xyz_file(file_name, step):
    """
    Extracts one frame of a DFTB+ MD trajectory (geo_end.xyz): each atom
    line carries "label x y z charge vx vy vz" with positions in Angstrom
    and velocities in Angstrom/ps. Returns positions in Bohr and
    velocities in atomic units. The file velocities are the ones to use
    with a stochastic thermostat (Andersen re-selections make finite
    differences of the positions inconsistent at collision frames).

    Args:

        file_name (string): The DFTB+ MD trajectory file name.
        step (integer): The desired frame, starting from zero.

    Returns:

        (list, MATRIX(ndof, 1), MATRIX(ndof, 1)): labels of all atoms,
            their positions (Bohr) and velocities (atomic units),
            ndof = 3 * natoms

    """

    f = open(file_name, 'r')
    lines = f.readlines()
    f.close()

    number_of_atoms = int(lines[0].split()[0])
    q = MATRIX(3 * number_of_atoms, 1)
    v = MATRIX(3 * number_of_atoms, 1)
    n = number_of_atoms + 2
    vel2au = units.Angst / (1000.0 * units.fs2au)  # Angstrom/ps -> a.u.

    labels = []
    for i in range(number_of_atoms):
        tmp = lines[n * step + 2 + i].split()
        labels.append(tmp[0])
        for a in range(3):
            q.set(3 * i + a, 0, float(tmp[1 + a]) * units.Angst)
            v.set(3 * i + a, 0, float(tmp[5 + a]) * vel2au)

    return labels, q, v


def read_spx_mappings(filename):
    """
    Parse an SPX.DAT file and construct forward and reverse mappings
    between orbital transitions and RPA indices.

    This function reads an SPX.DAT file (as produced e.g. by TDDFT/RPA
    implementations) and builds:

    1. rpa_map[ini, fin, spin] -> rpa_idx
       A forward lookup table mapping a transition from orbital `ini`
       to orbital `fin` with a given spin to its corresponding RPA index.

    2. transition_lookup[rpa_idx] -> (ini, fin, spin)
       A reverse lookup table mapping an RPA index back to the
       corresponding transition.

    3. actual_max_spin
       Indicates whether spin-down transitions are present:
           - 0 : restricted / unpolarized (only spin-up or no spin label)
           - 1 : unrestricted (both U and D spins present)

    All indices returned by this function are **0-based**, following
    standard Python conventions, even if the SPX.DAT file uses 1-based
    indexing.

    Parameters
    ----------
    filename : str
        Path to the SPX.DAT file to be parsed.

    Returns
    -------
    rpa_map : ndarray of shape (n_orb, n_orb, n_spin)
        Integer array mapping (ini, fin, spin) -> rpa_idx.
        Entries without a corresponding transition are set to -1.

    transition_lookup : ndarray of shape (n_rpa, 3)
        Integer array where each row is (ini, fin, spin) corresponding
        to a given rpa_idx.

    actual_max_spin : int
        Maximum spin index encountered:
            0 for restricted / spin-unpolarized calculations
            1 if spin-down ('D') transitions exist

    Notes
    -----
    Expected SPX.DAT format (simplified):

        idx  ...  ini  ...  fin  [spin]

    where:
        - idx  : RPA transition index (1-based)
        - ini  : initial orbital index (1-based)
        - fin  : final orbital index (1-based)
        - spin : optional spin label ('U' or 'D')

    Lines that are empty, contain '#', or contain '===' are ignored.
    Malformed lines are skipped silently.

    Spin mapping used internally:
        'U' -> 0
        'D' -> 1

    If no spin label is present, spin is assumed to be 0.

    Examples
    --------
    **Restricted / spin-unpolarized calculation**

    >>> rpa_map, trans_lookup, max_spin = read_spx_mappings("SPX.DAT")
    >>> print(max_spin)
    0

    Look up the RPA index for a transition from orbital 2 to 5:
    >>> idx = rpa_map[2, 5, 0]
    >>> print(idx)
    17

    Reverse lookup (from RPA index to transition):
    >>> ini, fin, spin = trans_lookup[17]
    >>> print(ini, fin, spin)
    2 5 0

    **Unrestricted / spin-polarized calculation**

    >>> rpa_map, trans_lookup, max_spin = read_spx_mappings("SPX.DAT")
    >>> print(max_spin)
    1

    Spin-up transition (U):
    >>> idx_u = rpa_map[1, 4, 0]

    Spin-down transition (D):
    >>> idx_d = rpa_map[1, 4, 1]

    Reverse lookup:
    >>> trans_lookup[idx_d]
    array([1, 4, 1])

    **Iterating over all RPA transitions**

    >>> for idx, (ini, fin, spin) in enumerate(trans_lookup):
    ...     print(idx, ini, fin, spin)

    See Also
    --------
    TDDFT, RPA, Casida equations, transition-density analysis
    """

    temp_data = []
    max_orb = 0
    max_rpa_idx = 0
    actual_max_spin = 0
    
    # Mapping for spin characters
    spin_map = {'U': 0, 'D': 1}

    with open(filename, 'r') as f:
        for line in f:
            if not line.strip() or '#' in line or '===' in line:
                continue
            
            parts = line.split()
            if len(parts) < 6:
                continue

            try:
                idx = int(parts[0]) - 1  # 0-indexed rpa_idx
                m = int(parts[3]) - 1    # 0-indexed ini
                n = int(parts[5]) - 1    # 0-indexed fin
                
                # Check for spin character
                s_val = 0
                if len(parts) > 6:
                    s_char = parts[6].upper()
                    s_val = spin_map.get(s_char, 0)
                    if s_val > actual_max_spin:
                        actual_max_spin = s_val
                
                temp_data.append((m, n, s_val, idx))
                
                # Track max values for array sizing
                max_orb = max(max_orb, m, n)
                max_rpa_idx = max(max_rpa_idx, idx)
                
            except (ValueError, IndexError):
                continue

    # 1. Forward Map: [ini, fin, spin] -> rpa_idx
    # Use actual_max_spin + 1 to determine depth (1 or 2)
    rpa_map = np.full((max_orb + 1, max_orb + 1, actual_max_spin + 1), -1, dtype=int)

    # 2. Reverse Map: [rpa_idx] -> [ini, fin, spin]
    transition_lookup = np.zeros((max_rpa_idx + 1, 3), dtype=int)

    # Fill both structures
    for m, n, s, idx in temp_data:
        rpa_map[m, n, s] = idx
        transition_lookup[idx] = [m, n, s]
        
    return rpa_map, transition_lookup, actual_max_spin


def parse_tagged_file(file_path):
    """
    Parse a tagged ASCII data file and return its contents as a dictionary.

    The file is assumed to consist of *tagged data blocks*, where each block
    starts with a header line describing the data, followed by one or more
    lines containing the numerical values.

    File format
    -----------
    Each data block has the form:

        <tag> : <dtype> : <dim> : <shape>
        <data values ...>

    where:

    * ``tag``   : string identifier used as the dictionary key
    * ``dtype`` : data type specifier (e.g. ``integer`` or ``real``)
    * ``dim``   : dimensionality of the data
                  - 0 → scalar
                  - 1 → vector
                  - 2 → matrix (or higher-rank array if supported)
    * ``shape`` : comma-separated list of dimensions
                  (ignored for ``dim = 0``)

    Example
    -------
    Scalar value:
        mermin_energy : real : 0 :
        -123.456D+00

    2D array:
        end_coords : real : 2 : 3,23
        1.0D+00  2.0D+00  ...
        ...

    Parameters
    ----------
    file_path : str
        Path to the tagged ASCII file to be parsed.

    Returns
    -------
    data_dict : dict
        Dictionary mapping tag names to parsed data.

        * Scalars (``dim = 0``) are returned as Python ``int`` or ``float``.
        * Arrays (``dim ≥ 1``) are returned as ``numpy.ndarray`` objects,
          reshaped according to the specified shape.

    Usage
    -----
    >>> results = parse_tagged_file("autotes.tag")
    >>> energy = results["mermin_energy"]      # float or int
    >>> coords = results["end_coords"]         # NumPy array

    Notes
    -----
    * Empty lines are ignored.
    * Numerical values written using Fortran ``D`` exponents (e.g. ``1.0D+03``)
      are automatically converted to standard ``E`` notation.
    * Array data are reshaped using **Fortran (column-major) ordering**
      (``order='F'``), which matches how Fortran writes multi-dimensional arrays.
    * If fewer data values than expected are encountered, parsing stops at the
      next header line as a safety measure.
    """
    data_dict = {}
    
    with open(file_path, 'r') as f:
        content = f.read()

    # Split by lines and filter empty ones
    lines = [line.strip() for line in content.split('\n') if line.strip()]
    
    i = 0
    while i < len(lines):
        line = lines[i]
        
        # Identify header: contains tag and exactly 3 colons
        if line.count(':') >= 3:
            parts = [p.strip() for p in line.split(':')]
            tag = parts[0]
            dtype_str = parts[1]
            dim = int(parts[2])
            shape_str = parts[3]
            
            # 1. Determine Shape and Total Elements
            if dim == 0:
                shape = (1,)
                total_elements = 1
            else:
                # Convert "3,23" -> (3, 23)
                shape = tuple(int(s) for s in shape_str.split(',') if s)
                total_elements = np.prod(shape)
            
            # 2. Collect data values
            data_values = []
            i += 1
            while len(data_values) < total_elements and i < len(lines):
                if lines[i].count(':') >= 3: # Safety break if header is missing data
                    break
                # Replace Fortran 'D' with 'E' for float conversion
                clean_line = lines[i].replace('D', 'E')
                data_values.extend(clean_line.split())
                i += 1
            
            # 3. Convert and Return as Scalar or Array
            if dim == 0:
                # Return as a simple Python number
                val = float(data_values[0])
                data_dict[tag] = int(val) if dtype_str == 'integer' else val
            else:
                # Create NumPy array
                array = np.array(data_values, dtype=float)
                # Use Fortran order 'F' because Fortran fills columns first
                data_dict[tag] = array.reshape(shape, order='F')
        else:
            i += 1
            
    return data_dict


def read_mo_matrix(filename, ndim, spin_polarized=False):
    """
    Read molecular orbital (MO) eigenvector matrices from a binary file
    written in Fortran unformatted (stream) style.

    The function always returns a 3D NumPy array with shape
    ``(nspin, ndim, ndim)``, where ``nspin`` is 1 for non–spin-polarized
    calculations and 2 for spin-polarized ones.

    Binary layout
    -------------
    The file is assumed to contain MO coefficient matrices written in
    **column-major (Fortran) order** with the following layout:

    * Record 1 (spin-up or total):
        - 4-byte integer header (typically a Fortran record marker or
          auxiliary integer; its value is not used)
        - ``ndim × ndim`` double-precision floating-point numbers (float64)

    * Record 2 (spin-down, only if ``spin_polarized=True``):
        - ``ndim × ndim`` double-precision floating-point numbers (float64)
        - No leading integer header is assumed for this record

    Parameters
    ----------
    filename : str
        Path to the binary file containing the MO eigenvector matrices.
    ndim : int
        Dimension of the MO matrix (number of basis functions or orbitals).
        Each MO matrix has shape ``(ndim, ndim)``.
    spin_polarized : bool, optional
        If ``True``, the file is assumed to contain separate spin-up and
        spin-down MO matrices. If ``False`` (default), only a single
        matrix (spin-up or total) is read.

    Returns
    -------
    mo_matrices : numpy.ndarray, shape (nspin, ndim, ndim)
        Molecular orbital coefficient matrices.
        * ``nspin = 1`` for non–spin-polarized calculations
        * ``nspin = 2`` for spin-polarized calculations

    Notes
    -----
    * The reshape uses ``order='F'`` because the matrices are written
      column-by-column by Fortran. Using NumPy's default row-major order
      would produce an incorrect matrix.
    * No validation is performed on the integer header; it is read and
      discarded.
    * The function assumes the file uses native endianness and 8-byte
      floating-point values (``float64``).
    """
    mo_data = []

    with open(filename, 'rb') as f:
        # --- RECORD 1 (Spin Up / Total) ---
        
        # 1. Read the extra integer header (4 bytes)
        header_int = np.fromfile(f, dtype='i4', count=1)[0]
        
        # 2. Read the matrix
        matrix_up = np.fromfile(f, dtype='f8', count=ndim*ndim)
        mo_data.append(matrix_up.reshape((ndim, ndim), order='F'))
        
        # --- RECORD 2 (Spin Down) ---
        if spin_polarized:
            
            # 2. Read the matrix directly (no header integer here as specified)
            matrix_down = np.fromfile(f, dtype='f8', count=ndim*ndim)
            mo_data.append(matrix_down.reshape((ndim, ndim), order='F'))
            
    # Returns a 3D array: (1, ndim, ndim) or (2, ndim, ndim)
    return np.array(mo_data)

def read_xplusy_binary(filename):
    """
    Reads XplusY.BIN (Stream Unformatted)
    Matches: dp = real64 (8 bytes), ii = int32 (4 bytes), sign = char (1 byte)
    """
    results = []
    
    with open(filename, 'rb') as f:
        # Step 1: Read Header
        # nmat (i4), nExc (i4)
        header_data = f.read(8)
        if len(header_data) < 8: return None
        nmat, nexc = struct.unpack('ii', header_data)
        
        for _ in range(nexc):
            # Step 3: Root Header
            # ii (i4), sign (c1)
            ii = struct.unpack('i', f.read(4))[0]
            sign = f.read(1).decode('ascii')
            
            # Handling the Energy Slot
            # The Fortran code writes sqrt(eval) [8 bytes] OR '-' [1 byte]
            # This is tricky for stream binary. We check the next byte.
            peek = f.read(1)
            if peek == b'-':
                ene = None
                # No 8-byte float followed, move on
            else:
                # Put the peeked byte back and read as float64
                f.seek(-1, os.SEEK_CUR) 
                ene = struct.unpack('d', f.read(8))[0]
            
            # Step 4: Read xpy vector (nmat * 8 bytes)
            # Only read vector if energy was positive (based on your snippet logic)
            if ene is not None:
                vector = np.fromfile(f, dtype='f8', count=nmat)
            else:
                vector = np.array([])

            results.append({
                'root': ii,
                'sign': sign,
                'energy': ene,
                'vector': vector
            })
            
    return nmat, nexc, results

def read_xplusy_ascii(filename):
    """
    Read XplusY.BIN written in Fortran *stream unformatted* mode and
    extract excitation vectors and energies.

    This routine parses the XplusY.BIN file typically produced by
    TDDFT / RPA / Casida solvers, where the file contains a header
    followed by per-root data blocks with optional energies and
    X+Y vectors.

    The binary layout is assumed to be **Fortran stream unformatted**
    (i.e., no record markers).

    Data type conventions (matching Fortran code):
        - dp   : REAL*8   (float64, 8 bytes)
        - ii   : INTEGER*4 (int32, 4 bytes)
        - sign : CHARACTER*1 (1 byte)

    Parameters
    ----------
    filename : str
        Path to the `XplusY.BIN` file.

    Returns
    -------
    nmat : int
        Length of each X+Y vector (number of matrix elements).

    nexc : int
        Number of excitation roots stored in the file.

    results : list of dict
        One dictionary per excitation root with keys:

        - 'root'   : int
            Root index (as stored in the file; typically 1-based).
        - 'sign'   : str
            Sign character associated with the root (usually '+' or '-').
        - 'energy' : float or None
            Excitation energy. If the Fortran code wrote a '-' instead
            of a floating-point value, this is set to None.
        - 'vector' : ndarray, shape (nmat,)
            X+Y vector for this root. Empty if `energy is None`.

    Notes
    -----
    File structure (byte-level, sequential):

    1. Global header
       - nmat : int32 (4 bytes)
       - nexc : int32 (4 bytes)

    2. For each excitation root:
       - root index (ii) : int32 (4 bytes)
       - sign            : char*1 (1 byte)

       - energy field:
           * Either a single '-' character (1 byte), indicating
             an invalid or skipped root
           * OR sqrt(eigenvalue) written as float64 (8 bytes)

       - X+Y vector:
           * Present only if energy is written
           * nmat × float64 (8 × nmat bytes)

    Because this is a *stream* binary file, detecting whether an
    energy is present requires peeking at the next byte and
    conditionally rewinding the file pointer.

    Examples
    --------
    **Basic usage**

    >>> nmat, nexc, results = read_xplusy_binary("XplusY.BIN")
    >>> print(nmat, nexc)
    120 10

    **Access energy and vector of the first root**

    >>> root0 = results[0]
    >>> print(root0['root'], root0['sign'], root0['energy'])
    1 + 3.457812

    >>> xpy = root0['vector']
    >>> print(xpy.shape)
    (120,)

    **Handling missing energies**

    >>> for r in results:
    ...     if r['energy'] is None:
    ...         print(f"Root {r['root']} has no energy")

    **Iterating over all valid roots**

    >>> for r in results:
    ...     if r['energy'] is not None:
    ...         norm = np.linalg.norm(r['vector'])
    ...         print(r['root'], r['energy'], norm)

    **Typical TDDFT / RPA workflow**

    >>> nmat, nexc, roots = read_xplusy_binary("XplusY.BIN")
    >>> energies = np.array([r['energy'] for r in roots if r['energy'] is not None])
    >>> vectors  = np.array([r['vector'] for r in roots if r['energy'] is not None])

    See Also
    --------
    read_spx_mappings : Mapping between orbital transitions and RPA indices
    Casida equation, TDDFT, RPA, excitation vectors
    """

    results = []
    with open(filename, 'r') as f:
        lines = [line.strip() for line in f if line.strip()]
        
        # Header
        nmat, nexc = map(int, lines[0].split())
        
        idx = 1
        while idx < len(lines):
            # Root Header: ii, sign, sqrt(eval)
            parts = lines[idx].split()
            ii = int(parts[0])
            sign = parts[1]
            
            val_str = parts[2]
            if val_str == '-':
                ene = None
                vector = np.array([])
                idx += 1
            else:
                ene = float(val_str)
                # Vector follows on subsequent lines, 6 elements per line
                num_vec_lines = (nmat + 5) // 6
                vec_raw = " ".join(lines[idx+1 : idx+1+num_vec_lines])
                vector = np.fromstring(vec_raw, sep=' ')
                idx += 1 + num_vec_lines
            
            results.append({
                'root': ii,
                'sign': sign,
                'energy': ene,
                'vector': vector
            })
            
    return nmat, nexc, results

def read_overlap_matrix(filename, n_orb):
    """
    Read an ASCII overlap matrix written in Fortran format and return it as
    a NumPy array.

    The file is assumed to contain a square overlap matrix stored as a
    flat list of numbers in **column-major (Fortran) order**, preceded by
    a fixed-length header.

    Parameters
    ----------
    filename : str
        Path to the ASCII file containing the overlap matrix.
        The numerical values are assumed to be written in a format such as
        ES24.15 (or similar), which `numpy.loadtxt` can parse automatically.
    n_orb : int
        Number of orbitals. The overlap matrix dimension is
        (n_orb, n_orb).

    Returns
    -------
    matrix : numpy.ndarray, shape (n_orb, n_orb)
        Overlap matrix reconstructed in the correct two-dimensional form.

    Notes
    -----
    * The first 5 lines of the file are treated as a header and skipped.
    * The remaining data are read as a one-dimensional array.
    * The reshape uses `order='F'` because Fortran writes matrices
      column-by-column, whereas NumPy defaults to row-major (C) order.
      Using the wrong order would result in a transposed or scrambled matrix.
    """
    # np.loadtxt handles the ES24.15 format automatically.
    # We skip 6 lines and read the entire flat block.
    flat_data = np.loadtxt(filename, skiprows=5)
    
    # Reshape: 'F' order is mandatory because Fortran flattens matrices column-first.
    # Shape becomes (n_orb, n_orb)
    matrix = flat_data.reshape((n_orb, n_orb), order='F')
    
    return matrix

def check_unity_deviation(A):
    """
    Calculates the deviation of matrix A from the Identity matrix.
    """
    n = A.shape[0]
    identity = np.eye(n)
    
    # Calculate the residual matrix
    residual = A - identity
    
    # Maximum absolute deviation
    max_dev = np.max(np.abs(residual))
    
    print(f"--- Matrix Deviation Analysis ({n}x{n}) ---")
    print(f"Max Absolute Deviation: {max_dev:.2e}")


def read_all_forces(filename):
    """
    Read state-resolved force vectors from a text file and assemble them into
    a NumPy array indexed by electronic state.

    The input file is expected to contain blocks of force data in the form:

        State <state_index>
        Fx Fy Fz
        Fx Fy Fz
        ...
        State <next_state_index>
        ...

    Each ``State`` header starts a new block corresponding to one electronic
    state. The following lines contain Cartesian force components (X, Y, Z)
    for each atom until the next ``State`` header or end of file.

    Parameters
    ----------
    filename : str
        Path to the input file containing force data.

    Returns
    -------
    numpy.ndarray
        Array of force vectors with shape::

            (nstates, 3, natoms)

        where:

        - ``nstates = max_state + 1`` so that array index ``i`` corresponds
          directly to electronic state ``i``.
        - axis 0: electronic state index
        - axis 1: Cartesian component
          (0 = X, 1 = Y, 2 = Z)
        - axis 2: atom index

        Force values are stored such that::

            frcs[state, component, atom]

        gives the selected Cartesian force component for a given atom and
        electronic state.

    Notes
    -----
    - States are assumed to be numbered with integer indices.
    - Missing state indices (if any) remain initialized to zero.
    - All states are assumed to contain the same number of atoms.
    """

    frcs_dict = {}
    max_state = 0
    num_atoms = 0

    with open(filename, 'r') as f:
        lines = f.readlines()

    line_idx = 0
    while line_idx < len(lines):
        line = lines[line_idx].strip()
        if not line:
            line_idx += 1
            continue

        parts = line.split()
        # Header line: state_i state_j
        if len(parts) == 2:
            if parts[0] == "State":
                si = int(parts[1])
                max_state = max(max_state, si)
                
                coord_block = []
                line_idx += 1

                # Read vector components
                while line_idx < len(lines):
                    sub_parts = lines[line_idx].split()
                    if len(sub_parts) == 2: # Next state pair reached
                        break
                    if len(sub_parts) == 3: # X, Y, Z
                        coord_block.append([float(x) for x in sub_parts])
                    line_idx += 1

                frcs_dict[(si)] = np.array(coord_block)
                num_atoms = len(coord_block)
                
            else:
                line_idx += 1
        else:
            line_idx += 1
            
    # Array shape: [state_i, dim, atomindex]
    # We use max_state + 1 so that index 'n' corresponds to state 'n'
    shape = (max_state + 1, 3, num_atoms)
    frcs = np.zeros(shape)

    for (si), vectors in frcs_dict.items():
        # vectors.T converts (Atoms, 3) -> (3, Atoms)
        # This makes Dim 0-indexed (0=X, 1=Y, 2=Z)
        # and AtomIndex 0-indexed (0 to N-1)
        frcs[si, :, :] = vectors.T

    return frcs

def read_nacv(filename):
    """
    Parse a NACV.DAT file and return nonadiabatic coupling vectors (NACVs)
    as a 4D NumPy array.

    The returned array has the shape:

        nacv[state_i, state_j, dim, atom_index]

    where:
        * state_i, state_j : electronic state indices as they appear in
          the file (typically 1-based if the file is 1-based)
        * dim              : Cartesian component (0 = X, 1 = Y, 2 = Z)
        * atom_index       : atom index (0-based)

    File format
    -----------
    The file is assumed to consist of repeated blocks of the form:

        state_i  state_j
        x_1  y_1  z_1
        x_2  y_2  z_2
        ...
        x_N  y_N  z_N

    where N is the number of atoms. Each block gives the NACV
    ⟨ψ_i | ∇_R | ψ_j⟩ for all atoms.

    Parameters
    ----------
    filename : str
        Path to the NACV.DAT file.

    Returns
    -------
    nacv : numpy.ndarray, shape (nstate+1, nstate+1, 3, natoms)
        Nonadiabatic coupling vectors.

        The array is sized as ``(max_state + 1, max_state + 1, 3, natoms)``
        so that index ``n`` corresponds directly to electronic state ``n``
        without shifting (i.e., state indices are *not* converted to 0-based).

    Usage example
    -------------
    >>> nacv = read_nacv("NACV.DAT")
    >>> x_comp_atom_0 = nacv[1, 2, 0, 0]  # State 1 → 2, X component, atom 1

    Notes
    -----
    * The number of atoms is inferred from the length of the coordinate block.
    * Cartesian components are stored as:
        - 0 → X
        - 1 → Y
        - 2 → Z
    * Atom indices are 0-based.
    * The function enforces the standard NACV antisymmetry:
        ⟨ψ_i | ∇ | ψ_j⟩ = −⟨ψ_j | ∇ | ψ_i⟩
    * All unassigned state pairs are initialized to zero.
    * No unit conversion is performed; values are returned in the units
      used in the input file (typically Bohr⁻¹ or a.u.).
    """
    couplings_dict = {}
    max_state = 0
    num_atoms = 0

    with open(filename, 'r') as f:
        lines = f.readlines()

    line_idx = 0
    while line_idx < len(lines):
        line = lines[line_idx].strip()
        if not line:
            line_idx += 1
            continue
        
        parts = line.split()
        # Header line: state_i state_j
        if len(parts) == 2:
            si, sj = int(parts[0]), int(parts[1])
            max_state = max(max_state, si, sj)
            
            coord_block = []
            line_idx += 1
            
            # Read vector components
            while line_idx < len(lines):
                sub_parts = lines[line_idx].split()
                if len(sub_parts) == 2: # Next state pair reached
                    break
                if len(sub_parts) == 3: # X, Y, Z
                    coord_block.append([float(x) for x in sub_parts])
                line_idx += 1
            
            couplings_dict[(si, sj)] = np.array(coord_block)
            num_atoms = len(coord_block)
        else:
            line_idx += 1

    # Array shape: [state_i, state_j, dim, atomindex]
    # We use max_state + 1 so that index 'n' corresponds to state 'n'
    shape = (max_state + 1, max_state + 1, 3, num_atoms)
    nacv = np.zeros(shape)

    for (si, sj), vectors in couplings_dict.items():
        # vectors.T converts (Atoms, 3) -> (3, Atoms)
        # This makes Dim 0-indexed (0=X, 1=Y, 2=Z) 
        # and AtomIndex 0-indexed (0 to N-1)
        nacv[si, sj, :, :] = vectors.T
        
        # Standard anti-symmetry for NACVs
        nacv[sj, si, :, :] = -vectors.T

    return nacv



ODIN_KEYS = frozenset(("ODIN_EXE", "filename", "max_ang_mom", "slakos_prefix", "working_directory"))


def create_odin_inp(params):
    """
    Generate the input string for the ODIN overlap program in a thread-safe manner.

    This function constructs the text input required by the ODIN code
    (https://github.com/thomas-niehaus/odin) for computing atomic orbital
    overlap matrices from a GEN-format geometry file and Slater–Koster data.

    The function is designed to be safe for parallel execution by avoiding
    any dependence on the global working directory. It explicitly accesses
    files using a provided working directory while keeping file paths
    relative within the ODIN input itself.

    The function performs the following steps:

        1. Resolves the full path to the GEN geometry file using the provided
           working directory.
        2. Reads the GEN file and extracts the list of atomic element symbols
           from the second line.
        3. Maps each element to its maximum angular momentum (ℓ_max) using
           the provided dictionary.
        4. Constructs and returns the ODIN input string.

    Parameters
    ----------
    params : dict
        Dictionary containing ODIN input parameters.

        Optional keys
        -------------
        filename : str, optional
            Name of the GEN-format geometry file (relative to the working
            directory). This name is also written into the ODIN input file.
            Default: "x1.gen"

        slakos_prefix : str, optional
            Directory prefix containing Slater–Koster (.skf) files.
            This path is written directly into the ODIN input.
            Default: "./"

        max_ang_mom : dict[str, int], optional
            Dictionary mapping element symbols to their maximum angular
            momentum quantum number ℓ_max.
            Example: {"H": 1, "C": 2}
            Default: {"H": 1, "C": 2}

        working_directory : str, optional
            Directory where the GEN file is located. This is used only for
            reading the file safely in parallel environments.
            Default: "."

    Returns
    -------
    str
        A formatted string containing the ODIN input. This string is intended
        to be written to a file (e.g., "odin.inp") and passed as standard input
        to the ODIN executable.

    Raises
    ------
    FileNotFoundError
        If the specified GEN file does not exist in the working directory.

    ValueError
        If the GEN file is malformed (e.g., too short) or if it contains
        elements that are not present in the ``max_ang_mom`` dictionary.

    Notes
    -----
    - The GEN file must follow the standard DFTB+ GEN format, where the
      second line contains the list of element symbols.
    - The filename written into the ODIN input remains relative, as ODIN
      resolves it with respect to its working directory.
    - This function does not modify any files or execute external programs.
    - Designed for use in parallel workflows (e.g., multi-trajectory dynamics),
      where each trajectory operates in its own working directory.

    Side Effects
    ------------
    None. This function only reads a file and returns a string.

    Example
    -------
    >>> params = {
    >>>     "filename": "geom.gen",
    >>>     "working_directory": "wd_itraj0",
    >>>     "slakos_prefix": "../mio/FinalSK/",
    >>>     "max_ang_mom": {"H": 1, "O": 2}
    >>> }
    >>> inp_str = create_odin_inp(params)
    >>> print(inp_str)

    """

    refuse_unknown_keys(params, ODIN_KEYS, "dftbplus.methods.create_odin_inp", "params", "the odin runs do not read")
    filename = params.get("filename", "x1.gen")   # keep relative for ODIN
    slakos_prefix = params.get("slakos_prefix", "./")
    max_l = params.get("max_ang_mom", {"H": 1, "C": 2})
    wd = params.get("working_directory", ".")

    # -------- Full path for reading --------
    gen_path = os.path.join(wd, filename)

    if not os.path.exists(gen_path):
        raise FileNotFoundError(f"GEN file not found: {gen_path}")

    # -------- Read GEN file safely --------
    with open(gen_path, "r") as f:
        lines = f.readlines()

    if len(lines) < 2:
        raise ValueError(f"Invalid GEN file (too short): {gen_path}")

    elts = lines[1].split()

    # -------- Build ODIN input --------
    res = f"'{filename}'\n'{slakos_prefix}'\n'-'\n'.skf'\n"

    for elt in elts:
        if elt in max_l:
            res += f" {max_l[elt]} "
        else:
            raise ValueError(
                f"Element '{elt}' not found in max_ang_mom: {max_l}"
            )

    return res




def run_odin(params):
    """
    Execute the ODIN program in a thread-safe manner within a specified working directory.

    This function prepares the ODIN input file, executes the ODIN binary,
    and produces atomic orbital overlap data (e.g., "oversqr.dat") required
    for nonadiabatic dynamics and electronic structure post-processing.

    The function is designed for parallel workflows (e.g., multi-trajectory
    simulations) by avoiding any dependence on the global working directory.
    All file operations and execution occur inside a user-specified directory.

    The function performs the following steps:

        1. Ensures the working directory exists (creates it if necessary).
        2. Generates the ODIN input string using ``create_odin_inp``.
        3. Writes the input to "odin.inp" inside the working directory.
        4. Executes the ODIN program using the input file via standard input.
        5. Captures standard output and error streams for diagnostics.

    Parameters
    ----------
    params : dict
        Dictionary containing ODIN execution parameters.

        Optional keys
        -------------
        ODIN_EXE : str, optional
            Name or path of the ODIN executable.
            Must be accessible via the system PATH or specified explicitly.
            Default: "odin"

        working_directory : str, optional
            Directory in which the ODIN calculation will be executed.
            All input and output files are created in this directory.
            Default: "."

        filename : str, optional
            Name of the GEN-format geometry file used for overlap calculations.
            This file must exist in the working directory.
            Default: "x1.gen"

        slakos_prefix : str, optional
            Directory prefix containing Slater–Koster (.skf) files.
            Passed to ODIN via the input file.
            Default: "./"

        max_ang_mom : dict[str, int], optional
            Dictionary mapping element symbols to their maximum angular
            momentum quantum number ℓ_max.
            Example: {"H": 1, "C": 2}
            Default: {"H": 1, "C": 2}

    Returns
    -------
    None
        The function executes ODIN and produces output files in the working
        directory. No value is returned.

    Raises
    ------
    FileNotFoundError
        If the required GEN file is not found (raised by ``create_odin_inp``).

    ValueError
        If the GEN file is malformed or contains unknown elements
        (raised by ``create_odin_inp``).

    subprocess.CalledProcessError
        If the ODIN executable fails. In this case, the function prints
        captured stdout and stderr before re-raising the exception.

    Side Effects
    ------------
    - Creates or overwrites the file "odin.inp" in the working directory.
    - Executes the ODIN binary.
    - Generates ODIN output files, typically including:
        oversqr.dat : atomic orbital overlap matrix (square format)
    - Captures and buffers stdout/stderr from the ODIN process.

    Notes
    -----
    - The ODIN executable must be installed and accessible.
    - The GEN file and Slater–Koster files must be present and consistent.
    - File paths inside the ODIN input are kept relative to the working
      directory to ensure compatibility with ODIN.
    - This function avoids ``os.chdir`` and is safe for concurrent execution
      across multiple trajectories.

    Example
    -------
    >>> params = {
    >>>     "ODIN_EXE": "odin",
    >>>     "working_directory": "wd_itraj0",
    >>>     "filename": "doubled_geometry.gen",
    >>>     "slakos_prefix": "../mio/FinalSK/",
    >>>     "max_ang_mom": {"H": 1, "O": 2}
    >>> }
    >>> run_odin(params)

    """

    refuse_unknown_keys(params, ODIN_KEYS, "dftbplus.methods.run_odin", "params", "the odin runs do not read")
    exe = params.get("ODIN_EXE", "odin")
    wd = params.get("working_directory", ".")
    gen_file = params.get("filename", "x1.gen")

    # Ensure working directory exists
    os.makedirs(wd, exist_ok=True)

    # odin-01 reads the SK prefix into a fixed-length buffer (~120 chars) and
    # then fails opening the truncated .skf names - long prefixes are linked
    # into the working directory and passed as a short relative path (ODIN
    # runs with cwd = wd)
    slakos = params.get("slakos_prefix", "./")
    if len(slakos) > 80:
        if slakos.endswith("/"):
            target, tail = slakos, ""
        else:
            target, tail = os.path.dirname(slakos) + "/", os.path.basename(slakos)
        link = os.path.join(wd, "skdir")
        if os.path.islink(link):
            os.remove(link)
        elif os.path.exists(link):
            raise RuntimeError(F"{link} exists and is not a symlink - remove "
                               F"it (the driver links the SK prefix there)")
        # the short branch passes the prefix verbatim and ODIN resolves it
        # against wd - resolve the link target the same way
        target_abs = (target if os.path.isabs(target)
                      else os.path.normpath(os.path.join(wd, target)))
        os.symlink(target_abs, link)
        params = dict(params)
        params["slakos_prefix"] = F"skdir/{tail}"

    # -------- Create input content --------
    inp = create_odin_inp(params)

    # -------- Write input file --------
    inp_path = os.path.join(wd, "odin.inp")

    with open(inp_path, "w") as f:
        f.write(inp)

    # -------- Run ODIN safely --------
    try:
        with open(inp_path, "r") as fin:
            result = subprocess.run(
                [exe],
                stdin=fin,
                cwd=wd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=True,
            )

    except subprocess.CalledProcessError as e:
        print("ODIN execution failed")
        print("STDOUT:\n", e.stdout.decode())
        print("STDERR:\n", e.stderr.decode())
        raise


def write_dftb_gen(filename, atom_labels, coordinates, periodic=False):
    """
    Write a DFTB+ .gen file.

    Parameters
    ----------
    filename : str
        Output file name.
    atom_labels : list of str
        Atomic symbols, length N.
    coordinates : array-like, shape (3N, 1)
        Flattened Cartesian coordinates:
        [x1,y1,z1,x2,y2,z2,...]^T  (Angstrom)
    periodic : bool
        True -> periodic system (S)
        False -> cluster (C)

    Example
    -------
    > atom_labels = ["O", "H", "H"]
    > 
    > coordinates = np.array([
    > 0.000000, 0.000000, 0.000000,
    > 0.758602, 0.000000, 0.504284,
    > -0.758602, 0.000000, 0.504284
    > ]).reshape(-1, 1)
    >
    > write_dftb_gen("water.gen", atom_labels, coordinates)
    """

    coords = np.asarray(coordinates)

    if coords.ndim != 2 or coords.shape[1] != 1:
        raise ValueError("Coordinates must have shape (3N, 1)")

    n_atoms = len(atom_labels)

    if coords.shape[0] != 3 * n_atoms:
        raise ValueError("Coordinate length must be 3 * number of atoms")

    # Reshape to (N, 3)
    coords = coords.reshape(n_atoms, 3)

    # Unique species in order of appearance
    species = []
    for label in atom_labels:
        if label not in species:
            species.append(label)

    species_index = {s: i + 1 for i, s in enumerate(species)}
    system_type = "S" if periodic else "C"

    with open(filename, "w") as f:

        # Header
        f.write(f"{n_atoms} {system_type}\n")
        f.write(" ".join(species) + "\n\n")

        # Atom lines
        for i, (label, coord) in enumerate(zip(atom_labels, coords)):
            idx = i + 1
            sp_idx = species_index[label]
            x, y, z = coord
            f.write(f"{idx:5d} {sp_idx:3d} {x:15.8f} {y:15.8f} {z:15.8f}\n")

    print(f"DFTB+ GEN file written to {filename}")




def _with_newline(text):
    """the text terminated by a newline when it has content - an appended line or the closing brace must not land on
    its last line"""
    return text + "\n" if text and not text.endswith("\n") else text


MAKE_DFTB_INPUT_KEYS = frozenset(("Driver", "EigenvectorsAsText", "Filling", "HamiltonianExtras",
                                  "MaxAngularMomentum", "NrOfExcitations", "PrintForces", "StateCouplings",
                                  "StateOfInterest", "Symmetry", "WriteAutotestTag", "WriteEigenvectors",
                                  "WriteHS", "WriteSPTransitions", "WriteXplusY", "WriteXplusYAscii", "gen_file",
                                  "sk_prefix"))


def make_dftb_input(params, ground_state=True, working_directory="."):
    """
    Generate a DFTB+ input file ("dftb_in.hsd") in a thread-safe manner.

    This function constructs a complete DFTB+ input file for either
    ground-state SCC-DFTB or excited-state TD-DFTB (Casida formalism)
    calculations and writes it to a specified working directory.

    Unlike earlier implementations, this version avoids reliance on the
    global working directory and is safe for parallel execution (e.g.,
    multi-trajectory dynamics), where each calculation runs in its own
    directory.

    The generated input file includes the following sections:

        - Geometry (GenFormat)
        - Driver
        - Hamiltonian (SCC-DFTB)
        - ExcitedState (Casida TD-DFTB, if requested)
        - Options
        - Analysis

    Parameters
    ----------
    params : dict
        Dictionary containing DFTB+ input parameters. All keys are optional.

        Geometry and general:
        ---------------------
        gen_file : str, optional
            Name of the GEN-format geometry file (relative to the working
            directory).
            Default: "x1.gen"

        Driver : str, optional
            Driver block specifying calculation type (e.g., geometry
            optimization, MD, or single-point). Must be valid HSD syntax.
            Default: "{}"

        Hamiltonian parameters:
        -----------------------
        sk_prefix : str, optional
            Path prefix for Slater–Koster files.
            Default: "mio/FinalSK/"

        MaxAngularMomentum : str, optional
            HSD block specifying maximum angular momentum per element.
            Default:
                {
                    O = "p"
                    H = "s"
                }

        Filling : str, optional
            Electron filling specification block.
            Default:
                Fermi {
                    Temperature [K] = 40
                }

        Excited state (Casida TD-DFTB):
        -------------------------------
        Symmetry : str, optional
            Spin symmetry of excitations ("Singlet" or "Triplet").
            Default: "Singlet"

        NrOfExcitations : int, optional
            Number of excited states to compute.
            Default: 5

        StateOfInterest : int, optional
            Index of the excited state of interest.
            Default: 1

        WriteSPTransitions : str, optional
            Whether to write single-particle transitions ("Yes"/"No").
            Default: "Yes"

        WriteXplusY : str, optional
            Whether to write X+Y excitation vectors ("Yes"/"No").
            Default: "Yes"

        WriteXplusYAscii : str, optional
            Whether to write ASCII excitation vectors ("Yes"/"No").
            Default: "Yes"

        StateCouplings : str, optional
            State coupling specification in HSD format.
            Default: "{0 2}"

        Output and analysis:
        --------------------
        WriteAutotestTag : str, optional
            Enable autotest tag output ("Yes"/"No").
            Default: "Yes"

        WriteHS : str, optional
            Write Hamiltonian and overlap matrices ("Yes"/"No").
            Default: "No"

        WriteEigenvectors : str, optional
            Write eigenvectors ("Yes"/"No").
            Default: "Yes"

        EigenvectorsAsText : str, optional
            Write eigenvectors in ASCII format ("Yes"/"No").
            Default: "Yes"

        PrintForces : str, optional
            Print atomic forces ("Yes"/"No").
            Default: "Yes"

    ground_state : bool, optional
        If True, generate input for ground-state SCC-DFTB.
        If False, generate input for excited-state TD-DFTB (Casida).

        Note:
        ``StateOfInterest`` is written only when supplied in the params -
        DFTB+ requires it nonzero for excited-state forces (both 24.1
        and 25.1), and the driver threads the active state into it.

        Default: True

    working_directory : str, optional
        Directory where the input file will be written. The directory is
        created if it does not exist.

        Default: "."

    Returns
    -------
    None
        The function writes "dftb_in.hsd" to the specified directory.

    Side Effects
    ------------
    - Creates or overwrites "dftb_in.hsd" in the working directory.
    - Creates the working directory if it does not exist.

    Notes
    -----
    - The function assumes all string parameters are valid DFTB+ HSD syntax.
    - No validation of physical correctness is performed.
    - File paths inside the input file (e.g., GEN file) are kept relative
      to the working directory, as expected by DFTB+.
    - This function does not execute DFTB+; it only prepares the input file.

    Examples
    --------
    Minimal usage:

    >>> params = {
    >>>     "gen_file": "geom.gen",
    >>>     "NrOfExcitations": 10,
    >>>     "StateOfInterest": 2
    >>> }
    >>> make_dftb_input(params, ground_state=False, working_directory="wd_itraj0")

    Custom angular momentum:

    >>> params = {
    >>>     "MaxAngularMomentum": '''
    >>>     {
    >>>         C = "p"
    >>>         O = "p"
    >>>         H = "s"
    >>>     }
    >>>     '''
    >>> }
    >>> make_dftb_input(params, working_directory="wd_test")

    """

    refuse_unknown_keys(params, MAKE_DFTB_INPUT_KEYS, "dftbplus.methods.make_dftb_input", "params", "make_dftb_input writes no such HSD keyword")
    # -------- Parameters --------
    gen_file = params.get("gen_file", "x1.gen")
    sk_prefix = params.get("sk_prefix", "mio/FinalSK/")
    Driver = params.get("Driver", "{}")

    MaxAngularMomentum = params.get("MaxAngularMomentum",
                      """{ O = "p" 
                          H = "s" 
                     }
                     """)

    # spin-polarized Casida REJECTS the Symmetry keyword (hard input error) -
    # passing Symmetry = None omits the line
    Symmetry = params.get("Symmetry", "Singlet")
    sym_line = "" if Symmetry is None else F"       Symmetry = {Symmetry}\n"
    NrOfExcitations = params.get("NrOfExcitations", 5)
    # StateOfInterest is optional in DFTB+ (default 0) and REQUIRED nonzero
    # for excited-state forces ("Excited forces only available for
    # StateOfInterest non zero" - both 24.1 and 25.1) - the line is written
    # only when the caller carries it in dftb_run_params, so forces-free
    # templates stay free of it
    soi_line = ""
    if "StateOfInterest" in params:
        soi_line = F"       StateOfInterest = {params['StateOfInterest']}\n"

    WriteSPTransitions = params.get("WriteSPTransitions", "Yes")
    WriteXplusY = params.get("WriteXplusY", "Yes")
    WriteXplusYAscii = params.get("WriteXplusYAscii", "Yes")
    # None omits the line (the per-state force reruns of force_source
    # "all_states" have no couplings to recompute)
    StateCouplings = params.get("StateCouplings", "{0 2}")
    coupl_line = "" if StateCouplings is None else F"       StateCouplings = {StateCouplings}\n"

    WriteAutotestTag = params.get("WriteAutotestTag", "Yes")
    WriteHS = params.get("WriteHS", "No")
    WriteEigenvectors = params.get("WriteEigenvectors", "Yes")
    # EigenvectorsAsText is legal only under WriteEigenvectors = Yes -
    # DFTB+ rejects the input otherwise, so the line is omitted
    EigenvectorsAsText = params.get("EigenvectorsAsText", "Yes")
    eigtext_line = ("" if str(WriteEigenvectors).strip().lower() == "no"
                    else F"  EigenvectorsAsText = {EigenvectorsAsText}\n")
    PrintForces = params.get("PrintForces", "Yes")

    # verbatim extra lines for the Hamiltonian block (e.g. SpinPolarisation
    # and SpinConstants for open-shell runs) - a missing final newline is
    # appended - without it the closing brace or an appended line lands on
    # the last extras line and DFTB+ rejects the input
    HamiltonianExtras = _with_newline(params.get("HamiltonianExtras", ""))

    Filling = params.get("Filling",
                         """Fermi {
                         Temperature [K] = 40    
                         }
                         """)

    # -------- Templates --------
    scf_template_excited = f"""Geometry = GenFormat {{  
  <<< "{gen_file}"
}}
Driver = {Driver}

Hamiltonian = DFTB {{
    SCC = Yes
    SCCTolerance = 1.0E-10
    MaxAngularMomentum = {MaxAngularMomentum}
    SlaterKosterFiles = Type2FileNames {{
        Prefix = "{sk_prefix}"
        Separator = "-"
        Suffix = ".skf"
    }}
    Filling = {Filling}
{HamiltonianExtras}}}

ExcitedState {{
    Casida {{
{sym_line}       NrOfExcitations = {NrOfExcitations}
{soi_line}       WriteSPTransitions = {WriteSPTransitions}
       WriteXplusY = {WriteXplusY}
       #WriteXplusYAscii = {WriteXplusYAscii}
{coupl_line}       Diagonaliser = Stratmann{{}}
    }}
}}
Options {{
  WriteAutotestTag = {WriteAutotestTag}
  WriteHS = {WriteHS}
}}
Analysis {{
  WriteEigenvectors = {WriteEigenvectors}
{eigtext_line}  PrintForces = {PrintForces}
}}
"""

    scf_template_ground = f"""Geometry = GenFormat {{
  <<< "{gen_file}"
}}
Driver = {Driver}

Hamiltonian = DFTB {{
    SCC = Yes
    SCCTolerance = 1.0E-10
    MaxAngularMomentum = {MaxAngularMomentum}
    SlaterKosterFiles = Type2FileNames {{
        Prefix = "{sk_prefix}"
        Separator = "-"
        Suffix = ".skf"
    }}
    Filling = {Filling}
{HamiltonianExtras}}}

Options {{
  WriteAutotestTag = {WriteAutotestTag}
  WriteHS = {WriteHS}
}}
Analysis {{
  WriteEigenvectors = {WriteEigenvectors}
{eigtext_line}  PrintForces = {PrintForces}
}}
"""

    # -------- Ensure directory exists --------
    os.makedirs(working_directory, exist_ok=True)

    # -------- Write file safely --------
    input_path = os.path.join(working_directory, "dftb_in.hsd")

    with open(input_path, "w") as f:
        if ground_state:
            f.write(scf_template_ground)
        else:
            f.write(scf_template_excited)


RUN_DFTB_KEYS = frozenset(("dftb_run_params", "exe", "gen_file", "labels", "what_calculation", "working_directory"))


def run_dftb(coords, params):
    """
    Execute a DFTB+ calculation in a thread-safe manner within a specified working directory.

    This function prepares input files, runs ground-state and excited-state
    DFTB+ calculations, and stores all outputs in a dedicated working directory.
    It is designed for parallel workflows (e.g., multi-trajectory simulations),
    where each trajectory runs independently without interfering with others.

    The function performs the following steps:

        1. Ensures the working directory exists.
        2. Writes a GEN-format geometry file using the provided coordinates.
        3. Generates a ground-state DFTB+ input file and executes DFTB+.
        4. Renames the ground-state output file ("autotest.tag") to
           "autotest_ground_state.tag".
        5. Generates an excited-state (TD-DFTB) input file and executes DFTB+.
        6. Captures standard output and error streams for diagnostics.

    Parameters
    ----------
    coords : ndarray
        Cartesian atomic coordinates. Expected shape is (3*N,) or (3*N, 1),
        where N is the number of atoms. Coordinates are assumed to be in
        atomic units (Bohr) and are internally converted to Angstroms
        when writing the GEN file.

    params : dict
        Dictionary containing DFTB+ execution parameters.

        Required keys:
        --------------
        labels : list of str
            Atomic symbols (length N), e.g., ["O", "H", "H"].

        Optional keys:
        --------------
        exe : str, optional
            Name or path of the DFTB+ executable.
            Must be accessible via the system PATH or specified explicitly.
            Default: "dftb+"

        dftb_run_params : dict, optional
            Dictionary of parameters passed to ``make_dftb_input`` for
            constructing the "dftb_in.hsd" file.
            Default: {}

        working_directory : str, optional
            Directory where the calculation will be executed.
            All input and output files are created in this directory.
            Default: "wd"

        gen_file : str, optional
            Name of the GEN-format geometry file (relative to the working
            directory).
            Default: "x1.gen"
 
        what_calculation : either "gs", "ex", "both"
            What kind of calculations to conduct:
            "gs" - ground state 
            "ex" - excited state
            "both" - ex after gs
            Default: "both"

    Returns
    -------
    None
        The function executes DFTB+ and produces output files in the working
        directory. No value is returned.

    Raises
    ------
    subprocess.CalledProcessError
        If the DFTB+ executable fails. In this case, stdout and stderr are
        captured and can be inspected from the exception object.

    Side Effects
    ------------
    - Creates or modifies files in the working directory, including:
        - GEN geometry file (e.g., "x1.gen")
        - DFTB+ input file ("dftb_in.hsd")
        - Output files such as:
            autotest.tag
            autotest_ground_state.tag
            detailed.out, band.out, etc. (depending on DFTB+ settings)
    - Executes the DFTB+ binary twice (ground-state and excited-state runs).

    Notes
    -----
    - The function avoids the use of ``os.chdir`` and instead uses the
      ``cwd`` argument of ``subprocess.run`` to ensure thread safety.
    - File paths inside the DFTB+ input file are kept relative to the
      working directory, as expected by DFTB+.
    - The ground-state calculation is always executed first, followed by
      the excited-state calculation.
    - If the file "autotest.tag" is produced by the ground-state run, it is
      renamed to "autotest_ground_state.tag" to preserve both results.

    Examples
    --------
    >>> coords = np.array([
    >>>     0.0, 0.0, 0.0,
    >>>     0.0, 0.0, 1.0,
    >>>     1.0, 0.0, 0.0
    >>> ])
    >>> params = {
    >>>     "labels": ["O", "H", "H"],
    >>>     "working_directory": "wd_itraj0",
    >>>     "dftb_run_params": {
    >>>         "NrOfExcitations": 5,
    >>>         "StateOfInterest": 1
    >>>     }
    >>> }
    >>> run_dftb(coords, params)

    """

    refuse_unknown_keys(params, RUN_DFTB_KEYS, "dftbplus.methods.run_dftb", "params", "run_dftb does not read")
    labels = params["labels"]
    exe = params.get("exe", "dftb+")
    dftb_run_params = params.get("dftb_run_params", {})
    wd = params.get("working_directory", "wd")
    gen_file = params.get("gen_file", "x1.gen")
    what_calculation = params.get("what_calculation", "both")

    # Ensure directory exists
    os.makedirs(wd, exist_ok=True)

    # -------- File paths --------
    gen_path = os.path.join(wd, gen_file)
    gs_tag = os.path.join(wd, "autotest_ground_state.tag")
    tag = os.path.join(wd, "autotest.tag")

    # -------- Write GEN file --------
    write_dftb_gen(gen_path, labels, coords / units.Angst, periodic=False)


    # -------- Ground state --------
    if what_calculation in ["gs", "both"]:
        make_dftb_input(dftb_run_params, ground_state=True, working_directory=wd)

        subprocess.run(
            [exe],
            cwd=wd,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

        # Rename file safely
        if os.path.exists(tag):
            os.replace(tag, gs_tag)

    # -------- Excited state --------
    if what_calculation in ["ex", "both"]:
        make_dftb_input(dftb_run_params, ground_state=False, working_directory=wd)

        subprocess.run(
            [exe],
            cwd=wd,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

def read_band_occupations(filename):
    """Occupied-orbital count per spin section of a DFTB+ band.out
    (occupation > 0.5 counts as occupied - integer-occupation fillings)."""
    counts = []
    with open(filename) as f:
        for line in f:
            t = line.split()
            if not t:
                continue
            if t[0] == "KPT":
                counts.append(0)
            elif counts and len(t) >= 3:
                try:
                    if float(t[2]) > 0.5:
                        counts[-1] += 1
                except ValueError:
                    pass
    return counts


READ_DFTB_ORBITAL_INFO_KEYS = frozenset(("ci_threshold", "nstates", "orbital_space", "source_directory"))


def read_dftb_orbital_info(params_):
    """
    Read molecular orbital (MO) information, configurations, and CI amplitudes
    from DFTB+ excited-state output files.

    This function extracts the active-space MO coefficients and excited-state
    configuration interaction (CI) information from DFTB+ linear-response
    (Casida/RPA) output files.

    Parameters
    ----------
    params_ : dict
        Dictionary of input parameters. Recognized keys:

        source_directory : str, optional, default="calc"
            Directory containing the DFTB+ output files:
                - SPX.DAT      : orbital excitation mappings
                - eigenvec.bin : MO coefficient matrix
                - XplusY.DAT   : excitation energies and CI vectors

        orbital_space : list of int, optional, default=None
            List of molecular orbital indices (1-based indexing) defining
            the active orbital space. If None, all orbitals are used.

        nstates : int, optional, default=2
            Total number of electronic states to extract, including the ground
            state. Since DFTB+ Casida output contains only excited states,
            this function reads at most (nstates - 1) excited states.

        ci_threshold : float, optional, default=0.0
            Only configurations with |C|^2 > ci_threshold enter the
            TD-DFT excited states

    Returns
    -------
    info : dict
        Dictionary containing system and active-space metadata:

        nocc : int
            Number of occupied orbitals.

        nelec : int
            Number of electrons (closed-shell: 2 nocc - spin-polarized:
            nocc_alpha + nocc_beta).

        nao : int
            Number of atomic orbitals.

        nmo : int
            Total number of molecular orbitals.

        nci : int
            Number of excited states actually read.

        nact : int
            Number of active orbitals.

        actual_orbital_space : list of int
            List of active orbital indices (1-based).

        min_occ, max_occ : int
            Minimum and maximum occupied orbital indices involved in excitations.

        min_vir, max_vir : int
            Minimum and maximum virtual orbital indices involved in excitations.

        window_drops : np.ndarray, shape (nci,)
            The fraction of every state's X+Y weight below ci_threshold (the
            amplitudes themselves stay unnormalized).

    MOs : np.ndarray, shape (nao, nact)
        Active-space MO coefficient matrix:

            MOs[μ, i] = coefficient of atomic orbital μ in molecular orbital i

        Only active orbitals defined by `orbital_space` are included.

    data : list
        Container with CI information:

        data[0] : np.ndarray, shape (nci,)
            Excited-state energies in atomic units (Hartree).

        data[1] : np.ndarray, shape (nci, nconf, 2)
            Configuration list for each excited state.

            Each configuration is a pair:
                [i, j] = excitation from occupied orbital i → virtual orbital j

            Orbital indices use 1-based indexing.

        data[2] : np.ndarray, shape (nci, nconf)
            CI amplitudes corresponding to each configuration.

    Notes
    -----
    File dependencies (in source_directory)
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    SPX.DAT
        Contains excitation mappings between occupied and virtual orbitals.

    eigenvec.bin
        Binary file containing MO coefficients.

    XplusY.DAT
        ASCII file containing excitation energies and CI eigenvectors.

    Indexing conventions
    ~~~~~~~~~~~~~~~~~~~~
    - Orbital indices returned in `info` and `data` use 1-based indexing.
    - Internally, Python 0-based indexing is used for array access.

    Assumptions
    ~~~~~~~~~~~
    - Closed-shell OR colinear spin-polarized outputs (auto-detected
      from the SPX spin markers).
    - Spin-restricted DFTB calculation.
    - Single excitations only (Casida formalism).

    """

    refuse_unknown_keys(params_, READ_DFTB_ORBITAL_INFO_KEYS, "dftbplus.methods.read_dftb_orbital_info", "params_", "read_dftb_orbital_info does not read")
    # Copy parameters to avoid modifying input dictionary
    params = dict(params_)

    nstates = params.get("nstates", 2)
    orbital_space = params.get("orbital_space", None)
    wd = params.get("source_directory", "calc")
    refuse_tolerance_key(params)
    ci_threshold = params.get("ci_threshold", 0.0)

    # ================= SPX: excitation mappings =================

    rpa_map, rpa_lookup, max_spin = read_spx_mappings(
        f"{wd}/SPX.DAT"
    )

    # spin-polarized outputs (SPX carries U/D markers) switch the reader to
    # the per-spin mode: MOs become an (up, down) pair over the same window
    # and every config carries its spin channel
    spin_polarized = int(max_spin > 0)

    ndim = rpa_map.shape[1]
    nmo = ndim
    nao = nmo 

    # Define active orbital space (1-based indexing)
    if orbital_space is None:
        actual_orbital_space = list(range(1, nmo + 1))
    else:
        actual_orbital_space = list(orbital_space)

    nact = len(actual_orbital_space)

    # ================= Read MO coefficients =====================

    mo = read_mo_matrix(
        f"{wd}/eigenvec.bin",
        ndim,
        spin_polarized=bool(spin_polarized)
    )
    # mo shape: (spin, AO, MO)

    active_space_indx = [i - 1 for i in actual_orbital_space]

    # Extract active-space MOs - np.take avoids axis reordering due to
    # advanced indexing. Spin-polarized: an (up, down) pair over the SAME
    # orbital window
    if spin_polarized:
        MOs = (np.take(mo[0], active_space_indx, axis=1),
               np.take(mo[1], active_space_indx, axis=1))
    else:
        MOs = np.take(mo[0], active_space_indx, axis=1)

    # ================= Read CI amplitudes =======================

    nmat, nexc, results = read_xplusy_ascii(
        f"{wd}/XplusY.DAT"
    )

    # Number of excited states to include
    nci = min(nexc, nstates - 1)

    # Configuration list from SPX lookup (convert to 1-based indexing)
    if spin_polarized:
        # keep the spin channel (0 = up, 1 = down, per-spin orbital indices)
        all_confs = [[v[0] + 1, v[1] + 1, v[2]] for v in rpa_lookup]
    else:
        all_confs = [[v[0] + 1, v[1] + 1] for v in rpa_lookup]
    nconf = len(all_confs)

    # Orbital ranges
    occ_indices = [v[0] + 1 for v in rpa_lookup]
    vir_indices = [v[1] + 1 for v in rpa_lookup]

    min_occ = min(occ_indices)
    max_occ = max(occ_indices)
    min_vir = min(vir_indices)
    max_vir = max(vir_indices)


    E_CI = []
    CI = []
    confs = []

    min_occ, max_occ = 10000000, 0
    min_vir, max_vir = 10000000, 0
    drops = []
    for i in range(nci):

        vec = np.array(results[i]["vector"], dtype=float)   # shape (nconf,)
        conf_arr = np.array(all_confs, dtype=int)           # shape (nconf, 2)

        # Find important configurations
        mask = vec ** 2 > ci_threshold

        filtered_vec = vec[mask]
        filtered_confs = conf_arr[mask]
        # the fraction of the vector's weight the threshold cut - the amplitudes
        # stay unnormalized (the sd2ci drops count it), the fraction feeds the
        # driver's capture check on every path
        total = float(np.dot(vec, vec))
        drops.append(1.0 - float(np.dot(filtered_vec, filtered_vec)) / total if total > 0.0 else 0.0)

        for iconf in filtered_confs:
            if iconf[0]<min_occ:
                min_occ = iconf[0] 
            if iconf[0]>max_occ:
                max_occ = iconf[0]
            if iconf[1]<min_vir:
                min_vir = iconf[1]
            if iconf[1]>max_vir:
                max_vir = iconf[1]

        E_CI.append(results[i]["energy"])
        CI.append(filtered_vec)
        confs.append(filtered_confs)

    E_CI = np.array(E_CI, dtype=float)

    # Do NOT convert CI and confs to regular numpy arrays,
    # because each state may have different number of configurations
    data = [E_CI, confs, CI]

    # ================= Build info dictionary ====================

    if spin_polarized:
        # per-spin occupied counts from band.out - the CI configs cannot
        # recover both channels robustly
        occ_counts = read_band_occupations(f"{wd}/band.out")
        if len(occ_counts) < 2:
            raise RuntimeError(F"{wd}/band.out holds {len(occ_counts)} spin "
                               F"section(s) - a spin-polarized run needs 2 "
                               F"(truncated or non-UKS output)")
        nocc_up, nocc_dn = int(occ_counts[0]), int(occ_counts[1])
        nocc = nocc_up
        nelec = nocc_up + nocc_dn
    else:
        # the HOMO from band.out (the SCF occupation), not from the thresholded
        # CI configurations: a state set whose surviving configs all start
        # below the HOMO would shrink nocc - and with it nelec and the
        # dia_basis SD window - silently, and even to 0 at high thresholds
        occ_counts = read_band_occupations(f"{wd}/band.out")
        if len(occ_counts) != 1:
            raise RuntimeError(F"{wd}/band.out holds {len(occ_counts)} spin "
                               F"section(s) - a closed-shell run needs 1")
        nocc = int(occ_counts[0])
        if max_occ > nocc:
            raise RuntimeError(F"CI configurations excite from orbital {max_occ} "
                               F"above the band.out HOMO {nocc} in {wd}")
        nelec = 2 * nocc
        nocc_up = nocc_dn = nocc

    info = {
        "nocc": nocc,
        "nelec": nelec,
        "nao": nao,
        "nmo": nmo,
        "nci": nci,
        "nact": nact,
        "actual_orbital_space": actual_orbital_space,
        "min_occ": min_occ,
        "max_occ": max_occ,
        "min_vir": min_vir,
        "max_vir": max_vir,
        "isUKS": spin_polarized,
        "nocc_alpha": nocc_up,
        "nocc_beta": nocc_dn,
        "window_drops": np.array(drops),
    }

    return info, MOs, data


class tmp:
    pass


def _uks_sd_expansion(data, info, lo):
    """Union SD basis (ground determinant first) and the state-amplitude
    matrix for a spin-polarized Casida spectrum: each (occ, vir, spin)
    transition is a single spin-orbital excitation of the UKS reference -
    no spin adaptation is involved. Determinants are window-relative signed
    spin-orbitals (+alpha / -beta), the mapping/slatdet convention."""
    homo_u = info["nocc_alpha"] - lo + 1
    homo_d = info["nocc_beta"] - lo + 1
    gs = [i for i in range(1, homo_u + 1)] + [-i for i in range(1, homo_d + 1)]
    sd_list = [tuple(gs)]
    index = {tuple(gs): 0}
    rows = []
    for confs, amps in zip(data[1], data[2]):
        row = []
        for c, a in zip(confs, amps):
            occ_w, vir_w, sp = int(c[0]) - lo + 1, int(c[1]) - lo + 1, int(c[2])
            src = occ_w if sp == 0 else -occ_w
            dst = vir_w if sp == 0 else -vir_w
            det = list(gs)
            try:
                det[det.index(src)] = dst
            except ValueError:
                raise ValueError(F"UKS config ({int(c[0])} -> {int(c[1])}, spin {sp}) "
                                 F"excites from outside the reference/orbital window")
            key = tuple(det)
            if key not in index:
                index[key] = len(sd_list)
                sd_list.append(key)
            row.append((index[key], float(a)))
        rows.append(row)
    C = np.zeros((len(rows) + 1, len(sd_list)))
    C[0, 0] = 1.0
    for k, row in enumerate(rows):
        for j, a in row:
            C[k + 1, j] += a
    return sd_list, C


def _uks_ci_overlap(S2, data_bra, data_ket, info, lo):
    """CI-state overlaps for the spin-polarized branch: states expanded over
    their union SD bases, SD overlaps through the series kernels."""
    from libra_py.workflows.nbra import mapping
    sd_b, C_b = _uks_sd_expansion(data_bra, info, lo)
    sd_k, C_k = _uks_sd_expansion(data_ket, info, lo)
    S_sd = mapping.ovlp_mat_arb_auto(list(sd_b), list(sd_k), np.asarray(S2))
    # listed-order kernel convention matches the listed-order expansion
    return C_b @ S_sd @ C_k.T


_warned_partial_forces = False


def _dftb_state_forces(coordinates, dftb_params, prms1, wd, s):
    """The excited-state forces of root s at the geometry of the regular run in wd (Fortran-shaped (3, natoms)):
    the excited calculation rerun in wd/fstates with StateOfInterest s, the SCC restarted from the converged
    charges, the couplings and spectroscopy outputs off - root s is the same variational solution whether or not
    the roots above it are converged, so solving only s roots trims the dominant Casida cost of the rerun."""
    fs_wd = os.path.join(wd, "fstates")
    os.makedirs(fs_wd, exist_ok=True)
    shutil.copy(os.path.join(wd, "charges.bin"), fs_wd)
    fs_params = dict(dftb_params)
    # DFTB+ resolves a relative Prefix against its working directory - one level deeper here than the regular run,
    # which runs in wd (make_dftb_input's default included)
    sk = fs_params.get("sk_prefix", "mio/FinalSK/")
    if not os.path.isabs(sk):
        fs_params["sk_prefix"] = os.path.abspath(os.path.join(wd, sk)) + ("/" if sk.endswith("/") else "")
    fs_params.update({
        "StateCouplings": None,
        "WriteSPTransitions": "No",
        "WriteXplusY": "No",
        "WriteEigenvectors": "No",
        "EigenvectorsAsText": "No",
        "HamiltonianExtras": _with_newline(dftb_params.get("HamiltonianExtras", "")) + "    ReadInitialCharges = Yes\n",
        "StateOfInterest": s,
        "NrOfExcitations": s,
    })
    prms_s = dict(prms1)
    prms_s.update({"dftb_run_params": fs_params, "working_directory": fs_wd, "what_calculation": "ex"})
    run_dftb(coordinates, prms_s)
    return np.asarray(parse_tagged_file(F"{fs_wd}/autotest.tag")["forces"])


def _dftb_force_refresh(params, itraj, coordinates, nat, ndof, dftb_params, prms1, wd):
    """The hand-over of the engine's call-back after a change of the active state (hop_force_refresh): the rows of
    the regular call of this step with the new state's row - the rerun of the all_states route for that state
    (_dftb_state_forces) - where it is NaN (driver_forces.refreshed_rows), nothing else: a hop to the ground state
    (row 0 is always filled), force_source all_states and a Niehaus FRC.DAT (every row filled) hand the rows back
    as they are."""
    def force_of(new_state):
        return np.asarray(_dftb_state_forces(coordinates, dftb_params, prms1, wd, new_state)).T    # (nat, 3)

    return refreshed_rows(params, itraj, nat, force_of)


DFTB_COMPUTE_ADI_KEYS = frozenset(("MO_prev", "_soi_excluded_by_couplings", "act_state", "allow_edge_departures",
                                   "allow_negative_excitation_energy", "atom_labels", "ci_threshold",
                                   "continuity_lost_pop_max", "coordinates_prev", "data_prev", "dftb_exe",
                                   "dftb_run_params", "dia_basis", "dia_basis_hvib", "dia_basis_max_drop",
                                   "energy_zero", "force_refresh", "force_rows", "force_source", "is_first_time",
                                   "num_occ_alpha", "num_occ_beta", "num_occ_states", "num_unocc_alpha",
                                   "num_unocc_beta", "num_unocc_states", "odin_exe", "odin_max_ang_mom",
                                   "orbital_space", "read_forces", "s_ci_inv_prev", "sd_capture_max_drop",
                                   "se_pop_adi", "state_reordering_min_overlap", "timestep",
                                   "working_directory_prefix"))
def dftb_compute_adi(q, params, full_id):
    """
    Compute adiabatic electronic properties and derivative couplings for one trajectory
    using DFTB+ electronic structure and ODIN orbital overlap calculations.

    This function performs a single-time-step electronic structure evaluation
    for a trajectory in nonadiabatic dynamics. It computes molecular orbitals (MOs),
    CI states, and their overlaps between consecutive time steps, constructing
    the adiabatic Hamiltonian, vibronic Hamiltonian, and derivative couplings.

    The function is designed for trajectory-based nonadiabatic methods, such as:
        - FSSH (Fewest Switches Surface Hopping)
        - Ehrenfest dynamics
        - Mapping-based methods
        - Exact factorization / quantum trajectory approaches

    Workflow
    --------
    1. Extract nuclear coordinates for the trajectory.
    2. Run ground-state and excited-state DFTB+ calculations in a trajectory-specific directory.
    3. Generate a "doubled" geometry file to compute AO overlaps with ODIN.
    4. Read molecular orbitals, CI coefficients, and excitation energies.
    5. Compute:
        - Time-overlap matrices between consecutive CI states
        - Adiabatic Hamiltonian
        - Vibronic Hamiltonian
        - Forces from DFTB+ outputs
        - Derivative couplings (from NACVs and time-overlap)
    6. Update trajectory-specific previous-state data in `params`.

    Parameters
    ----------
    q : MATRIX
        Nuclear coordinates for all trajectories.
        Shape: (3*N_atoms, N_trajectories)
        Units: Bohr
        Column `itraj` corresponds to trajectory `itraj`.

    params : dict
        Dictionary of simulation parameters and trajectory state information.
        Keys used include:

        Required:
        ---------
        atom_labels : list of str
            Atomic symbols, e.g., ["O", "H", "H"].
        orbital_space : dict
            Active-space molecular orbitals indices.

        Optional / Internal (updated in-place):
        --------------------------------------
        dftb_run_params : dict
            Parameters for DFTB+ calculations, e.g. NrOfExcitations, sk_prefix.
        dftb_exe : str, default="dftb+"
            Path to DFTB+ executable.
        odin_exe : str, default="odin"
            Path to ODIN executable.
        working_directory_prefix : str, default="wd"
            Prefix for trajectory-specific directories.
        state_reordering_min_overlap : float, default=1/sqrt(2)
            The continuity floor of the adiabatic states (0 - no check): a state of the previous step of which this
            step's states carry less left the computed states. The active state among them refuses the step, the
            inactive ones refuse above continuity_lost_pop_max, a departure that passes is a line of adi-record.txt
            in the trajectory's working directory.
        continuity_lost_pop_max : float, default=0.001
            The population (se_pop_adi) the inactive states that left may carry for the step to pass with a WARNING.
        allow_edge_departures : bool, default=False
            True lets every departure through, recorded - use it only if you are aware of the implications.
        allow_negative_excitation_energy : int, default=0
            An excitation energy at or below zero is refused (the reference breaks down at that geometry), 1 warns
            at every such step and hands the energies over as they are.
        is_first_time : dict
            Dictionary keyed by trajectory index (`itraj`) with boolean values.
            True indicates that the current step is the first step of this trajectory.
        act_state : dict
            Dictionary keyed by trajectory index (`itraj`) with integer values
            indicating the active electronic state for this trajectory.
        force_refresh : dict
            Set by the engine's call-back after a hop (hop_force_refresh), keyed by
            trajectory index with the new active state: the call hands back the new
            state's force at the same geometry and nothing else (_dftb_force_refresh).
        MO_prev : dict
            Previous molecular orbitals per trajectory (updated in-place).
        data_prev : dict
            Previous CI data per trajectory (updated in-place).
        coordinates_prev : dict
            Previous nuclear coordinates per trajectory (updated in-place).
        ci_threshold : float, default=1e-6
            CI truncation, |C|^2 > ci_threshold (the drivers share the
            keyword and its meaning).
        dia_basis : str, default="none"
            "none" or "sd". With "sd" the fixed single-particle SD basis of
            the FULL active orbital window (o-major enumeration - requires a
            contiguous orbital_space) is declared as the DIABATIC basis:
            basis_transform becomes the (1 + n_SD, nstates) transition-vector
            matrix and ovlp_dia the identity, enabling engine-side diabatic
            initialization (elec_params rep: 0 with istate = an SD index:
            0 = the reference determinant, k = the k-th window transition)
            and per-step SD populations (Cdia, se_pop_dia). Optional
            num_occ_states / num_unocc_states (counted from the HOMO, the
            CP2K-driver vocabulary) narrow the SD window - the engine
            allocates dense diabatic arrays scaling as ndof x ndia^2, so
            frontier windows keep rep:0 dynamics affordable.
        dia_basis_max_drop : float, default=0.5
            With dia_basis="sd", the largest CI weight a propagated state may
            carry outside the SD window before the driver raises - the sd2ci
            dropped weight, which on this driver includes the ci_threshold
            loss (the reader keeps the truncated amplitudes unnormalized),
            checked at every step.
        sd_capture_max_drop : float, default=0.5
            The largest CI weight a propagated state may lose to the
            ci_threshold truncation at the read, on every path (the CI
            overlaps are built from the retained remnant and
            Lowdin-renormalized) - checked at every step.
        odin_max_ang_mom : dict, optional
            Maximum angular momentum per element for ODIN.
        force_source : str, optional
            "active_state" [default]: d1ham_adi diagonals carry gradients for
            the ground and active states only (one excited-forces run).
            "all_states": the excited calculation is rerun per remaining
            state (SCC restarted from the converged charges, couplings and
            spectroscopy outputs off) so EVERY diagonal carries its gradient
            - required by the default Jasper-Truhlar reversal criterion and
            the force-difference hop machinery (hop_acceptance_algo 21,
            momenta_rescaling_algo 210/211), which read the proposed state's
            force. Needs read_forces.

    full_id : int or object
        Encoded trajectory identifier (decoded to extract `itraj`).

    Returns
    -------
    obj : tmp
        Object containing adiabatic electronic properties for this trajectory.
        Attributes include:

        ham_adi : CMATRIX (nstates, nstates)
            Adiabatic Hamiltonian matrix.

        time_overlap_adi : CMATRIX (nstates, nstates)
            Time-overlap matrix S_ij(t, t+dt) = <Ψ_i(t)|Ψ_j(t+dt)>.

        basis_transform : CMATRIX
            Basis transformation matrix: identity (nstates, nstates) by
            default - with dia_basis="sd" the (1 + n_SD, nstates) SD -> CI
            transition matrix (plus obj.ovlp_dia = identity).

        d1ham_adi : CMATRIXList
            List of derivative Hamiltonians with respect to nuclear coordinates.

        dc1_adi : CMATRIXList
            List of derivative couplings for each nuclear degree of freedom.

    Notes
    -----
    - All computations are performed in trajectory-specific directories to
      ensure thread safety.
    - Ground-state (state 0) and excited-state (states 1..nstates-1) calculations
      are run sequentially using DFTB+.
    - Overlap matrices are computed by doubling the geometry (previous + current step)
      and running ODIN.
    - Forces are extracted from `autotest.tag` for the active state.
    - No coupling is handed over - the engine derives the couplings of the followed
      states from the time overlap (nac_update_method 2) and builds
      Hvib_ij = E_i δ_ij - i d_ij (hvib_update_method 1).
    - Energies are in Hartree, time in atomic units, coordinates in Bohr,
      and overlaps are dimensionless.
    - `is_first_time` and `act_state` are dictionaries keyed by trajectory index,
      allowing simultaneous tracking of multiple trajectories in parallel computations.

    Example
    -------
    >>> obj = dftb_compute_adi_new(q, params, full_id)
    >>> print(obj.ham_adi)
    >>> print(obj.dc1_adi[0])
    """
    refuse_tolerance_key(params)
    refuse_unknown_keys(params, DFTB_COMPUTE_ADI_KEYS, "dftbplus.methods.dftb_compute_adi", "params", "the DFTB+ driver does not read",
                        skip=MODEL_CALL_KEYS)
    # ================= Decode trajectory index =================
    Id = Cpp2Py(full_id)
    itraj = Id[-1]

    # ================= Extract coordinates =================
    coords = q.col(itraj)
    coordinates = data_conv.MATRIX2nparray(coords, float)

    ndof = coords.num_of_rows
    nat = ndof // 3

    # ================= Safe param access =================
    params.setdefault("MO_prev", {})
    params.setdefault("data_prev", {})
    params.setdefault("coordinates_prev", {})
    params.setdefault("s_ci_inv_prev", {})
    params.setdefault("is_first_time", {})
    params.setdefault("act_state", {})

    is_first_time = params["is_first_time"].get(itraj, True)
    act_state = params["act_state"].get(itraj, 0)

    if not is_first_time:
        missing = [key for key in ("MO_prev", "data_prev", "coordinates_prev", "s_ci_inv_prev")
                   if itraj not in params[key]]
        if missing:
            raise RuntimeError(F"in dftb_compute_adi - trajectory {itraj} is past its first step but the "
                               F"carried state {missing} is gone: the same params dict must persist across all "
                               F"calls of a trajectory")

    # ================= Read parameters =================
    #dt = float(params.get("dt", 41.0)) # no coupling is derived here, the time step is the engine's
    dftb_run_params = params.get("dftb_run_params", {})
    atom_labels = params["atom_labels"]
    energy_zero = params.get("energy_zero", 0.0 )

    wd_prefix = params.get("working_directory_prefix", "wd")
    wd = f"{wd_prefix}_itraj{itraj}"

    dia_basis = params.get("dia_basis", "none")
    if dia_basis not in ("none", "sd"):
        raise ValueError(F"dia_basis must be 'none' or 'sd', got {dia_basis!r}")
    dia_max_drop = float(params.get("dia_basis_max_drop", 0.5))
    dia_hvib = params.get("dia_basis_hvib", "none")
    if dia_hvib not in ("none", "corrected"):
        raise ValueError(F"dia_basis_hvib must be 'none' or 'corrected', got {dia_hvib!r}")
    if dia_hvib == "corrected":
        raise ValueError('dia_basis_hvib="corrected" is not implemented for the '
                         'DFTB+ driver - st_ci comes from the CI kernels with no '
                         'materialized SD time-overlap; use the uncorrected engine '
                         'route (ham_transform_method = 3, hvib_update_method = 0)')
    if not 0.0 <= dia_max_drop <= 1.0:
        raise ValueError(F"dia_basis_max_drop must be in [0, 1], got {dia_max_drop}")
    cap_max_drop = float(params.get("sd_capture_max_drop", 0.5))
    if not 0.0 <= cap_max_drop <= 1.0:
        raise ValueError(F"sd_capture_max_drop must be in [0, 1], got {cap_max_drop}")

    # ================= Run DFTB+ =================
    dftb_params = copy.deepcopy(dftb_run_params)
    # excited-state forces must follow the trajectory's active state - the
    # excited run needs a nonzero state (DFTB+ aborts on 0 - both 24.1 and
    # 25.1), and the keyword is threaded only when the caller opted in by
    # supplying it
    if "StateOfInterest" in dftb_params:
        dftb_params["StateOfInterest"] = max(int(act_state), 1)
    else:
        # the excited input always carries StateCouplings (generator
        # default {0 2}), and DFTB+ 24.1/25.1 abort without a nonzero
        # StateOfInterest - fail here with the reason instead
        raise ValueError("dftb_compute_adi: dftb_run_params needs "
                         "StateOfInterest (the excited input always "
                         "carries StateCouplings, which DFTB+ rejects "
                         "without a nonzero StateOfInterest)")

    # the Niehaus writeAllExcitedForces parser rejects StateOfInterest
    # together with StateCouplings (FRC.DAT replaces the single-state force
    # channel) - once detected, the exclusion is remembered in the carried
    # params so later steps skip the failing input outright
    if params.get("_soi_excluded_by_couplings", False):
        dftb_params.pop("StateOfInterest", None)

    #make_dftb_input(dftb_params)
    prms1 = {
        "labels": atom_labels,
        "exe": params.get("dftb_exe", "dftb+"),
        "dftb_run_params": dftb_params,
        "working_directory": wd,
        "gen_file": dftb_run_params.get("gen_file", "x1.gen"),
    }
    force_source = params.get("force_source", "active_state")
    if force_source not in ("active_state", "all_states"):
        raise ValueError(F"dftb_compute_adi: unknown force_source "
                         F"'{force_source}' - use 'active_state' or "
                         F"'all_states'")
    if "force_refresh" in params:
        # the engine's call-back after a hop (hop_force_refresh): the new state's force, nothing else
        return _dftb_force_refresh(params, itraj, coordinates, nat, ndof, dftb_params, prms1, wd)
    try:
        run_dftb(coordinates, prms1)
    except subprocess.CalledProcessError as e:
        err = ((e.stderr or b"") + (e.output or b"")).decode(errors="replace")
        if "StateOfInterest must not be set with StateCouplings" not in err:
            raise
        params["_soi_excluded_by_couplings"] = True
        dftb_params.pop("StateOfInterest", None)
        prms_retry = dict(prms1)
        prms_retry["what_calculation"] = "ex"
        run_dftb(coordinates, prms_retry)

    # ================= All-state forces =================
    # stock DFTB+ computes excited forces for ONE StateOfInterest per run -
    # "all_states" reruns the excited calculation per remaining state in a
    # subdirectory (SCC restarted from the converged charges, couplings and
    # spectroscopy outputs off) so every d1ham_adi diagonal gets its gradient
    forces_all = {}
    if (params.get("read_forces", False) and force_source == "all_states"
            and not os.path.exists(F"{wd}/FRC.DAT")):
        # a Niehaus-branch DFTB+ (writeAllExcitedForces) already wrote every
        # StateCouplings state's forces to FRC.DAT - the reruns would be
        # redundant, the fill below consumes the file directly
        for s in range(1, dftb_run_params.get("NrOfExcitations", 1) + 1):
            # with the keyword excluded (the Niehaus parser) the regular run
            # computed no single-state excited force - every state is rerun
            if s == dftb_params.get("StateOfInterest"):
                continue
            forces_all[s] = _dftb_state_forces(coordinates, dftb_params, prms1, wd, s)

    # ================= Previous coordinates =================
    if is_first_time:
        coordinates_prev = coordinates.copy()
    else:
        coordinates_prev = params["coordinates_prev"][itraj].copy()

    # ================= ODIN =================
    double_labels = atom_labels * 2
    double_coords = np.concatenate((coordinates_prev, coordinates), axis=0)

    gen_path = os.path.join(wd, "doubled_geometry.gen")

    write_dftb_gen(
        gen_path,
        double_labels,
        double_coords / units.Angst
    )
    
    odin_params = {
        "ODIN_EXE": params.get("odin_exe", "odin"),
        "filename": "doubled_geometry.gen",
        "working_directory": wd,
        "slakos_prefix": dftb_run_params.get("sk_prefix", "../mio/FinalSK/"),
        "max_ang_mom": params.get("odin_max_ang_mom", {"H": 1, "O": 2}),
    }

    #create_odin_inp(odin_params)
    run_odin(odin_params)

    # ================= Read electronic structure =================
    nstates = dftb_run_params.get("NrOfExcitations", 1) + 1

    read_params = {
        "nstates": nstates,
        "orbital_space": params["orbital_space"],
        "source_directory": wd,
        "ci_threshold": params.get("ci_threshold", 1e-6),
    }

    info, MO_curr, data_curr = read_dftb_orbital_info(read_params)
    # every propagated state's overlaps are built from its retained remnant and
    # Lowdin-renormalized - a mostly-dropped state yields well-formed but
    # meaningless couplings, so fail here (the CP2K driver's contract)
    check_read_capture(info["window_drops"], nstates, cap_max_drop)

    #print(info)

    # ================= Overlap =================
    ndim = info["nmo"]
    S = read_overlap_matrix(f"{wd}/oversqr.dat", 2 * ndim)

    st_ao = S[:ndim, ndim:]
    s_ao = S[ndim:, ndim:]

    # ================= Previous electronic data =================
    if is_first_time:
        MO_prev = copy.deepcopy(MO_curr)
        data_prev = copy.deepcopy(data_curr)
    else:
        MO_prev = copy.deepcopy(params["MO_prev"][itraj])
        data_prev = params["data_prev"][itraj]

    # ================= Build object =================
    obj = tmp()

    obj.ham_adi = CMATRIX(nstates, nstates)
    obj.basis_transform = CMATRIX(nstates, nstates)
    obj.time_overlap_adi = CMATRIX(nstates, nstates)
    obj.overlap_adi = CMATRIX(nstates, nstates)

    # ================= Compute overlaps =================
    if info.get("isUKS", 0):
        # per-spin blocks - the channels differ, kron duplication would be wrong
        MOa_c, MOb_c = MO_curr
        MOa_p, MOb_p = MO_prev
        zero_w = np.zeros((MOa_c.shape[1], MOb_c.shape[1]))
        s_mo = data_conv.form_block_matrix(MOa_c.T @ s_ao @ MOa_c, zero_w,
                                           zero_w.T, MOb_c.T @ s_ao @ MOb_c)
        st_mo = data_conv.form_block_matrix(MOa_p.T @ st_ao @ MOa_c, zero_w,
                                            zero_w.T, MOb_p.T @ st_ao @ MOb_c)
    else:
        s_mo_orb = MO_curr.T @ s_ao @ MO_curr
        s_mo = np.kron(np.eye(2), s_mo_orb)

        st_mo_orb = MO_prev.T @ st_ao @ MO_curr
        st_mo = np.kron(np.eye(2), st_mo_orb)

    # the MO matrices above are windowed to actual_orbital_space, so the
    # CI-overlap range parameters must describe the SAME window - full-space
    # counts fail the st_mo shape validation for any non-full orbital_space -
    # a window starting above orbital 1 freezes the core out of ci.overlap
    ci_space = info["actual_orbital_space"]
    if list(ci_space) != list(range(ci_space[0], ci_space[0] + len(ci_space))):
        raise ValueError("the CI-overlap path needs a contiguous orbital_space "
                         "(ci.overlap rebuilds a contiguous range internally) - "
                         F"got {list(ci_space)[:6]}...")
    lo_w, hi_w = int(ci_space[0]), int(ci_space[-1])
    if info.get("isUKS", 0):
        # spin-polarized CIS states are direct SD combinations - expand over
        # the union SD bases and take the overlaps through the SD kernels
        # (the closed-shell CSF machinery does not apply)
        st_ci = _uks_ci_overlap(st_mo, data_prev, data_curr, info, lo_w)
        s_ci = _uks_ci_overlap(s_mo, data_curr, data_curr, info, lo_w)
    else:
        ovlp_params = {
            "homo_indx": info["nocc"],
            "nocc": info["nocc"] - lo_w,
            "nvirt": hi_w - info["nocc"],
            "nelec": (info["nocc"] - lo_w + 1) * 2,
            "nstates": nstates,
            "active_space": ci_space,
        }

        st_ci = ci.overlap(st_mo, data_prev, data_curr, ovlp_params)
        s_ci = ci.overlap(s_mo, data_curr, data_curr, ovlp_params)
    
    s_ci_inv_curr = ortho.lowdin_inverse_sqrt(s_ci)
    s_ci_inv_prev = None
    if is_first_time:
        s_ci_inv_prev = copy.deepcopy(s_ci_inv_curr)
    else:
        stored = params["s_ci_inv_prev"][itraj]
        if stored["digest"] != ortho.carried_state_digest((MO_prev, data_prev)):
            raise RuntimeError(F"in dftb_compute_adi - the stored Lowdin factor for trajectory {itraj} was "
                               F"not built alongside this call's previous-step MOs and data: the carried "
                               F"params state is out of sync between calls")
        s_ci_inv_prev = stored["s_ci_inv"]

    s_ci = s_ci_inv_curr @ s_ci @ s_ci_inv_curr
    st_ci = s_ci_inv_prev @ st_ci @ s_ci_inv_curr
    check_adiabatic_departures(st_ci[:nstates, :nstates], params, itraj, int(act_state), wd, "dftb_compute_adi")

    # chain a smooth state gauge on the emitted data: raw Davidson signs are
    # step-arbitrary, and the in-place amps flips propagate into the cached
    # data_prev, carrying the alignment forward - with the diabatic transform
    # requested, its columns follow through the T argument
    ci_adapter = {"configs": [np.asarray(c).tolist() for c in data_curr[1]],
                  "amps": data_curr[2]}
    if info.get("isUKS", 0):
        ci_adapter["spins"] = [["alp" if int(c[2]) == 0 else "bet" for c in confs]
                               for confs in data_curr[1]]
    T_dia = None
    if dia_basis == "sd":
        # the fixed diabatic basis is the FULL active window in the canonical
        # o-major enumeration - never the SPX (rpa) order, which is
        # energy-sorted and reshuffles with geometry
        space = info["actual_orbital_space"]
        if list(space) != list(range(space[0], space[0] + len(space))):
            raise ValueError('dia_basis="sd" needs a contiguous orbital_space '
                             F"(the SD index arithmetic assumes it) - got {list(space)[:6]}...")
        lowest = int(space[0])
        homo_w = info["nocc"] - lowest + 1
        # window defaults to the FULL active space - the optional narrowing
        # matters for the ENGINE side - it allocates dense diabatic arrays
        # scaling as ndof x ndia^2, so a frontier window keeps rep:0 dynamics
        # affordable on larger molecules
        num_occ = int(params.get("num_occ_states", homo_w))
        num_unocc = int(params.get("num_unocc_states", len(space) - homo_w))
        if info.get("isUKS", 0):
            # per-channel windows around each HOMO (the UKS basis of
            # make_sd_basis), taking the same per-channel keywords as the
            # CP2K driver (num_occ_alpha/... default through the shared
            # counts - unspecified betas span their full window)
            homo_b_w = info["nocc_beta"] - lowest + 1
            noa = int(params.get("num_occ_alpha", num_occ))
            nua = int(params.get("num_unocc_alpha", num_unocc))
            nob_def = int(params.get("num_occ_states", homo_b_w))
            nub_def = int(params.get("num_unocc_states", len(space) - homo_b_w))
            sd_unique, _ = make_sd_basis(
                homo_w, noa, nua, len(space), homo_beta_w=homo_b_w,
                num_occ_beta=int(params.get("num_occ_beta", nob_def)),
                num_unocc_beta=int(params.get("num_unocc_beta", nub_def)))
        else:
            sd_unique, _ = make_sd_basis(homo_w, num_occ, num_unocc, len(space))
        T_full, ci_drops = sd2ci_matrix(ci_adapter, sd_unique, lowest)
        check_sd_capture(ci_drops, nstates, dia_max_drop)
        T_dia = T_full[:, :nstates]
        align_ci_state_signs(st_ci, ci_adapter, T_dia)
    else:
        align_ci_state_signs(st_ci, ci_adapter)

    im_max = max(np.abs(np.imag(st_ci)).max(), np.abs(np.imag(s_ci)).max())
    if im_max > 1e-8:
        raise RuntimeError(F"dftb_compute_adi: complex CI overlaps (max |Im| = {im_max:.2e}) - "
                           "the real-part ingestion below would discard them")

    # ================= Populate Hamiltonian =================
    check_excitation_energies(data_curr[0][:nstates - 1], F"{wd} step {params.get('timestep', '?')}",
                              params.get("allow_negative_excitation_energy", 0))
    for i in range(nstates):
        #energy = 0.0 if i == 0 else 0.5 * (
        #    data_prev[0][i - 1] + data_curr[0][i - 1]
        #)
        energy = 0.0 if i == 0 else data_curr[0][i-1]

        obj.ham_adi.set(i, i, energy)
        obj.basis_transform.set(i, i, 1.0)

        for j in range(nstates):
            obj.time_overlap_adi.set(i, j, float(st_ci[i, j].real))
            obj.overlap_adi.set(i,  j, float(s_ci[i,j].real) )

    if dia_basis == "sd":
        # the SD basis is the DIABATIC basis: U[dia, adi] = <SD_i|state_j>,
        # rows in the fixed window enumeration (0 = the reference determinant,
        # k = sd_unique[k-1], o-major) - identity metric for the orthonormal
        # determinants. The engine's elec_params must carry ndia = 1 + n_SD
        # and nadi = nstates. Full-RPA X+Y columns are orthonormal only up to
        # the Y-component (near-TDA for gapped systems) - the engine prints
        # max|U^H S U - 1| at a rep:0 initialization
        obj.basis_transform = data_conv.nparray2CMATRIX(np.asarray(T_dia, dtype=complex))
        ndia_sd = T_dia.shape[0]
        obj.ovlp_dia = CMATRIX(ndia_sd, ndia_sd)
        for i in range(ndia_sd):
            obj.ovlp_dia.set(i, i, 1.0 + 0.0j)

    # ================== Forces ===============================
    ## autotest.tag
    results_gs, results_es = None, None
    results_gs = parse_tagged_file(f"{wd}/autotest_ground_state.tag")
    results_ex = parse_tagged_file(f"{wd}/autotest.tag")

    #print(F"results_gs = {results_gs}")
    #print(F"results_ex = {results_ex}")

    #forces = None
    #if act_state == 0:
    #    forces = results_gs['forces']
    #else:
    #    forces = results_ex['forces']

    e0 = results_gs['mermin_energy'] - energy_zero
    print(F"GS energy = {e0}")
    for i in range(nstates):
        obj.ham_adi.add(i, i, e0)      # a uniform shift is a global phase of the electronic propagation

    if os.path.exists(f"{wd}/FRC.DAT"):
        # read_all_forces gives (nstates, 3, nat) - the helper takes (nstates, nat, 3) and refuses a file short
        # of the propagated states
        forces = np.transpose(read_all_forces(f"{wd}/FRC.DAT"), (0, 2, 1))
        fill_diagonal_forces(obj, force_diagonals(nstates, ndof, nat, None, forces_all=forces))
    else:
        # no StateCouplings-driven FRC.DAT (e.g. spin-polarized runs - NACVs
        # are closed-shell upstream): the tag files carry the ground-state
        # forces and the SOI-state forces, so only those two diagonals are
        # known - the tag arrays are Fortran-shaped (3, natoms)
        f_gs = np.asarray(results_gs["forces"]) if "forces" in results_gs else None
        # the excited run's 'forces' tag already carries the SOI-state TOTAL
        # forces ('exc_forces' holds only the excitation contribution) -
        # FD-verified on the allyl doublet
        f_ex = np.asarray(results_ex["forces"]) if "forces" in results_ex else None
        soi_row = max(int(act_state), 1)
        global _warned_partial_forces
        if (not _warned_partial_forces and force_source != "all_states"
                and params.get("read_forces", False)):
            _warned_partial_forces = True
            print(F"WARNING in dftb_compute_adi: no FRC.DAT - d1ham_adi "
                  F"carries gradients on rows 0 and {soi_row} only, the other rows are NaN (not handed over) - "
                  F"the engine refuses every option that reads them")
        # the rows not computed are NaN - the sentinel the engine's checks read (a zero force is a force) -
        # the tag arrays are (3, nat), row 3 iat + k of the diagonals is -force[k, iat]
        rows = np.full((ndof, nstates), np.nan)
        if f_gs is not None:
            rows[:3 * nat, 0] = -np.asarray(f_gs, dtype=float).T.reshape(3 * nat)
        if f_ex is not None:
            rows[:3 * nat, soi_row] = -np.asarray(f_ex, dtype=float).T.reshape(3 * nat)
        for s_, f_s in forces_all.items():
            rows[:3 * nat, s_] = -np.asarray(f_s, dtype=float).T.reshape(3 * nat)
        fill_diagonal_forces(obj, rows)
    # the rows handed over, for the engine's call-back after a hop
    params.setdefault("force_rows", {})[itraj] = np.array([[obj.d1ham_adi[idof].get(i, i).real for i in range(nstates)]
                                                            for idof in range(ndof)])

    # ================= Derivative couplings ====================
    if os.path.exists(f"{wd}/NACV.DAT"):
        # read_nacv gives (nstates, nstates, 3, nat) - one matrix per degree of freedom 3 iat + k
        nacv = np.asarray(read_nacv(f"{wd}/NACV.DAT"))
        obj.dc1_adi = CMATRIXList()
        for iatom in range(nat):
            for k in range(3):
                obj.dc1_adi.append(data_conv.nparray2CMATRIX(nacv[:, :, k, iatom].astype(np.complex128)))
        for idof in range(3 * nat, ndof):
            obj.dc1_adi.append(CMATRIX(nstates, nstates))
    # no coupling is handed over: the engine derives the couplings of the followed states from time_overlap_adi
    # with its own projector (nac_update_method 2) and builds hvib_adi = H - i D (hvib_update_method 1) - a
    # driver's own follower could disagree with the engine's at an ambiguous crossing
            
    # ================= Store state =================
    params["MO_prev"][itraj] = copy.deepcopy(MO_curr)
    params["data_prev"][itraj] = copy.deepcopy(data_curr)
    params["coordinates_prev"][itraj] = coordinates.copy()
    params["s_ci_inv_prev"][itraj] = {"digest": ortho.carried_state_digest((MO_curr, data_curr)),
                                      "s_ci_inv": copy.deepcopy(s_ci_inv_curr)}
    params["is_first_time"][itraj] = False

    return obj

