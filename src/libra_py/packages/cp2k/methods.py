# *********************************************************************************
# * Copyright (C) 2026 Mohammad Shakiba, Brendan Smith, Alexey V. Akimov
# * This file is distributed under the terms of the GNU General Public License
# * as published by the Free Software Foundation, either version 3 of
# * the License, or (at your option) any later version.
# * See the file LICENSE in the root directory of this distribution
# * or <http://www.gnu.org/licenses/>.
# *
# *********************************************************************************/
"""
.. module:: CP2K_methods
   :platform: Unix, Windows
   :synopsis: This module implements functions for processing the CP2K inputs and outputs.
.. moduleauthors::
       Mohammad Shakiba, Brendan Smith, Alexey V. Akimov

"""


import os, sys, math, re, copy, time, glob, shlex, shutil, subprocess, threading, itertools
import json
import multiprocessing
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import numpy as np
import scipy.sparse as sp
import scipy.linalg
from libra_py.workflows.nbra import mapping, step2_many_body
import scipy.io as io
import libra_py.citools.ci as ci
from libra_py.citools.sd_basis import (make_sd_basis, sd2ci_matrix, compose_drops, check_read_capture,
                                       refuse_tolerance_key,
                                       align_ci_state_signs, check_sd_capture)

if sys.platform == "cygwin":
    from cyglibra_core import *
elif sys.platform == "linux" or sys.platform == "linux2":
    from liblibra_core import *
import util.libutil as comn
from libra_py.params_check import refuse_unknown_keys, restrict, MODEL_CALL_KEYS
from libra_py.packages.driver_forces import (CONTINUITY_LOST_POP_MAX, ForceHandover, carried_by_states,
                                             check_adiabatic_departures, check_excitation_energies,
                                             fill_diagonal_forces, force_diagonals, refreshed_rows)
from libra_py.packages.cp2k.spin_flip import (read_tdwfn, check_restart_orbitals, spin_flip_amplitudes, s2_spin_flip, classify_spin,
                                              spin_flip_sd_basis, spin_flip_sd2ci, spin_flip_densities,
                                              spin_flip_carrier_operators, spin_flip_carrier_operators_high_spin,
                                              s_reference, s2_total, spin_name, s2_spin_flip_matrix, purify_spin_mixtures)

from libra_py import data_outs, data_read, data_stat, data_conv, data_io
from libra_py import units, molden_methods
import libra_py.orthogonalizations as ortho


def ndigits(integer_number: int):
    """
    This function calculates the number of digits for an integer number.

    Args:

        integer_number ( integer ): An integer number.

    Returns:

        digit_num ( integer ): The number of digits for 'num'.
    """

    # Setting up the digit number counter
    digit_num = 0

    while (integer_number > 0):

        digit_num = digit_num + 1
        integer_number = integer_number // 10

    return digit_num


def state_num_cp2k(state_num: int):
    """
    This function turns an integer number to a string. This string
    has the format in five digits and if the number of digits is less than
    five it will append zeros before the number. This is necessary to read
    the .cube files produced by CP2K.

    Args:

        state_num (integer): Integer number which is in fact the energy level.

    Returns:

        state_num_str (string): The number in five digits (or more) in string format.

    """
    # Setting up an initial string
    state_num_str = ''

    # Now count the number of digits for the state sumber
    # and then add 0 before the number in the string

    if ndigits(state_num) == 1:

        state_num_str = '0000%d' % state_num

    elif ndigits(state_num) == 2:

        state_num_str = '000%d' % state_num

    elif ndigits(state_num) == 3:

        state_num_str = '00%d' % state_num

    elif ndigits(state_num) == 4:

        state_num_str = '0%d' % state_num

    else:
        state_num_str = '%d' % state_num

    return state_num_str


CUBE_FILE_NAMES_KEYS = frozenset(("curr_step", "es_software", "isUKS", "max_band", "min_band", "project_name"))


def cube_file_names_cp2k(params):
    """
    This function will produce the cube file names produced by CP2K both for energy calculations
    and molecular dynamics.

    Args:

        params( dictionary ): contains dynamical paramters

            project_name ( string ): The project name used in CP2K input file.

            min_band ( integer ): The minimum state number to be considered.

            max_band ( integer ): The maximum state number to be considered.

            curr_step ( integer ): The time current step in CP2K calculations.

            isUKS ( int ): 1 if spin-polarized calculations used

    Returns:

        names ( list ): The list of cube file names.

    """
    refuse_unknown_keys(params, CUBE_FILE_NAMES_KEYS, "cp2k.methods.cube_file_names_cp2k", "params", "cube_file_names_cp2k does not read")
    # Critical parameters
    critical_params = ["project_name", "min_band", "max_band", "curr_step"]
    # Default parameters
    default_params = {"isUKS": 0}
    # Check input
    comn.check_input(params, default_params, critical_params)

    project_name = params["project_name"]
    min_band = params["min_band"]
    max_band = params["max_band"]
    curr_step = params["curr_step"]
    isUKS = params["isUKS"]
    es_software = params["es_software"]

    # isUKS needs to be epressed as a string, even though it is used as a Boolean in other parts of the workflows
    spin = []
    if isUKS == 1:
        spin = [1, 2]
    else:
        spin = [1]

    # Define the names of the cube files for time t.
    cube_file_names = []

    for i in range(min_band, max_band + 1):

        # Using the function state_num_cp2k to obtain the names of the .cube files for state 'i'.
        state_num = state_num_cp2k(i)

        # For the current time step "curr_step"
        if isUKS == 1:

            if es_software == "cp2k" or es_software == "gaussian":

                cube_file_name_of_band_i = str(
                    'cubefiles/%s-%d-WFN_%s_%d-1_0.cube' %
                    (project_name, curr_step, state_num, spin[0]))
                cube_file_name_of_band_j = str(
                    'cubefiles/%s-%d-WFN_%s_%d-1_0.cube' %
                    (project_name, curr_step, state_num, spin[1]))
                cube_file_names.append(cube_file_name_of_band_i)
                cube_file_names.append(cube_file_name_of_band_j)

            elif es_software == "dftb+":
                raise ValueError("reading cubefiles from spin-polarized dftb+ "
                                 "calculations is not currently available")

        else:

            # Using the function state_num_cp2k to obtain the names of the .cube files for state 'i'.
            state_num = state_num_cp2k(i)
            cube_file_name_of_band_i = str(
                'cubefiles/%s-%d-WFN_%s_%d-1_0.cube' %
                (project_name, curr_step, state_num, spin[0]))
            cube_file_names.append(cube_file_name_of_band_i)

    return cube_file_names



# the per-state dropped-weight reports of the CI readers, once per reader, state and process - the loss itself is
# data (window_drops) and the capture check refuses it when large
_DROP_REPORTED = set()


def _report_drop(reader, state, text):
    """print the reader's dropped-weight line for a state the first time this process meets it"""
    if (reader, state) in _DROP_REPORTED:
        return
    _DROP_REPORTED.add((reader, state))
    print(F"{reader}: state {state}: {text} (reported once per state and process)")


# the keys read_cp2k_tddfpt_log_file reads (ci_read_drops is the drop record it writes back, tolerance reaches its own refusal) -
# refused at the entry, an in-library caller hands it a copy restricted to this set
READ_TDDFPT_LOG_KEYS = frozenset((
    "ci_read_drops", "ci_threshold", "isUKS", "logfile_name", "number_of_states", "orbital_space", "tolerance"
))


def read_cp2k_tddfpt_log_file(params):
    """
    Parse a CP2K TD-DFPT log file and extract excitation energies and CI expansion data.

    This function reads the output of a CP2K Time-Dependent Density Functional
    Perturbation Theory (TD-DFPT) calculation and reconstructs the excited-state
    wavefunctions in terms of single-particle (Kohn–Sham) excitations.

    In CP2K TD-DFPT, each excited state is represented as a linear combination of
    single excitations (Slater determinants) of the form:

        |Ψ_I⟩ = Σ_{i→a} C_{i→a}^{(I)} |Φ_i^a⟩

    where:
        - i denotes an occupied orbital
        - a denotes a virtual (unoccupied) orbital
        - C_{i→a}^{(I)} are CI-like expansion coefficients
        - |Φ_i^a⟩ is a singly-excited Slater determinant

    The function extracts:
        1. Excitation energies for each TD-DFPT state
        2. CI basis configurations (orbital transitions i → a)
        3. Corresponding expansion coefficients
        4. Spin labels (for UKS calculations)

    Only configurations with coefficient magnitude satisfying:

        |C_{i→a}|^2 > ci_threshold

    are retained.

    ------------------------------------------------------------------------
    Args:
        params (dict): Dictionary of input parameters.

            logfile_name (str, optional):
                Path to the CP2K log file.
                Default: "output.log"

            number_of_states (int, optional):
                Maximum number of excited states to extract.
                If larger than the number available in the file,
                it will be truncated automatically.

            ci_threshold (float, optional):
                Threshold for filtering CI coefficients.
                Only configurations with |C|^2 > ci_threshold are kept.
                Default: 1e-6

            isUKS (bool or int, optional):
                Flag indicating whether the calculation is spin-polarized.
                - True / 1  → UKS (spin-polarized)
                - False / 0 → RKS (spin-restricted)

                Affects how the CI lines are parsed and whether spin labels
                are explicitly read from the log file.

            orbital_space (iterable of int, optional):
                Subset of orbital indices to define an "active space".
                If None, all orbitals [1, ..., nmo] are used.

    ------------------------------------------------------------------------
    Returns:

        info (dict):
            Dictionary containing system and excitation metadata:

                nocc (int):
                    Number of occupied orbitals.

                nelec (int):
                    Total number of electrons.

                nao (int):
                    Number of atomic orbitals (approximate; set equal to nmo).

                nmo (int):
                    Total number of molecular orbitals.

                nci (int):
                    Number of excited states actually returned.

                min_occ, max_occ (int):
                    Minimum and maximum occupied orbital indices involved
                    in the CI expansions.

                min_vir, max_vir (int):
                    Minimum and maximum virtual orbital indices involved
                    in the CI expansions.

                nact (int):
                    Size of the active orbital space.

                actual_orbital_space (list of int):
                    List of orbital indices used in the active space.

        data (list):
            A list containing:

                excitation_energies (list of float):
                    Excitation energies (in CP2K units, typically eV).

                ci_basis (list of list of [int, int]):
                    CI configurations for each state.
                    Each configuration is represented as:
                        [i, a]
                    where i = occupied orbital index,
                          a = virtual orbital index.

                ci_coefficients (list of list of float):
                    Corresponding CI coefficients for each configuration.

                spin_components (list of list of string):
                    Describe spins for the single-particle excitations (no spin-flips)

    ------------------------------------------------------------------------
    Notes:

        • The parser relies on specific formatting of CP2K output, particularly:
              - "TDDFPT|" lines for excitation energies
              - "Excitation analysis" section for CI expansions

        • The function assumes single excitations only (as provided by TD-DFPT).

        • For UKS calculations, spin labels (alpha/beta) are extracted explicitly.
          For RKS calculations, all excitations are labeled as "alpha".

        • The mapping:
              occupied orbitals → [1, ..., nocc]
              virtual orbitals → [nocc+1, ..., nmo]
          is assumed but not strictly enforced.

        • nao is set equal to nmo, which may not strictly hold in CP2K.

        • The ci_threshold parameter is important for reducing the size of the CI
          expansion and focusing on dominant configurations.

    ------------------------------------------------------------------------
    Potential Improvements:

        - Add unit conversion for excitation energies
        - Support parsing oscillator strengths
        - Improve robustness against CP2K format changes
        - Return spin_components explicitly in the output

    """

    # ===================== Parameters =====================
    refuse_unknown_keys(params, READ_TDDFPT_LOG_KEYS, "cp2k.methods.read_cp2k_tddfpt_log_file", "params", "read_cp2k_tddfpt_log_file does not read")
    logfile_name = params.get("logfile_name", "output.log")
    nstates_req = params.get("number_of_states", 1)
    refuse_tolerance_key(params)
    tol = params.get("ci_threshold", 1e-6)
    isUKS = bool(params.get("isUKS", False))
    orbital_space = params.get("orbital_space", None)

    # ===================== Read file ======================
    # the driver parses one step's log several times (CI data, info,
    # homo) - the stat-keyed cache reads it once
    lines = data_read.read_lines_cached(logfile_name)

    nlines = len(lines)

    # ===================== General info ===================
    nelec = nocc = nmo = nexcitations = 0

    for line in lines:
        if "Number of electrons:" in line:
            nelec = int(float(line.split()[3]))
        elif "Number of occupied orbitals:" in line:
            nocc = int(float(line.split()[4]))
        elif "Number of molecular orbitals:" in line:
            nmo = int(float(line.split()[4]))
        elif "TDDFPT| Number of states calculated" in line:
            nexcitations = int(float(line.split()[5]))

    nao = nmo  # NOTE: may differ in CP2K
    nci = min(nstates_req, nexcitations)
    # the reference occupation is the electron count - the printed "occupied"
    # count is CP2K's smeared HOMO under &SMEAR (cross-checked, warned once)
    nocc_printed = nocc
    ref = reference_occupation(logfile_name, isUKS=isUKS)
    nref_of = {"alp": ref[0], "bet": ref[1]} if isUKS else {"alp": ref, "bet": ref}
    nocc = ref[0] if isUKS else ref

    # Orbital space
    if orbital_space is None:
        actual_orbital_space = list(range(1, nmo + 1))
    else:
        actual_orbital_space = list(orbital_space)

    nact = len(actual_orbital_space)

    # ===================== Locate sections =================
    exc_anal_line = None
    for i, line in enumerate(lines):
        l = line.lower()
        if "excitation analysis" in l:
            exc_anal_line = i
            break

    if exc_anal_line is None:
        raise RuntimeError("Could not find 'Excitation analysis' section in log file.")

    # ===================== Excitation energies =============
    excitation_energies = []

    for i, line in enumerate(lines):
        if "TDDFPT|" in line and "Molecular" not in lines[i - 1]:
            parts = line.split()
            try:
                excitation_energies.append(float(parts[2]) * units.ev2Ha )
            except (IndexError, ValueError):
                continue

    # ===================== State block indices ============
    state_num_lines = []

    for i in range(exc_anal_line + 5, nlines):
        tokens = lines[i].split()

        if len(tokens) == 0 or "----" in lines[i]:
            state_num_lines.append(i)
            break

        if isUKS:
            if len(tokens) in (1, 3):
                state_num_lines.append(i)
        else:
            if len(tokens) == 1:
                state_num_lines.append(i)
            elif len(tokens) > 1 and tokens[0].isdigit() and not tokens[1].isdigit():
                state_num_lines.append(i)

    # ===================== CI data ========================
    ci_basis = []
    ci_coefficients = []
    spin_components = []
    read_drops = np.zeros(nci)

    for i in range(nci):
        tmp_basis = []
        tmp_coeffs = []
        tmp_spin = []
        kept2 = 0.0
        foreign = []

        for j in range(state_num_lines[i] + 1, state_num_lines[i + 1]):
            tokens = lines[j].split()

            if not tokens:
                continue

            try:
                if isUKS:
                    coeff = float(tokens[4])
                    if coeff**2 > tol:
                        spin = tokens[1].replace("(", "").replace(")", "")
                        occ = int(tokens[0])
                        vir = int(tokens[2])

                else:
                    coeff = float(tokens[2])
                    if coeff**2 > tol:
                        spin = "alp"
                        occ = int(tokens[0])
                        vir = int(tokens[1])

                if coeff**2 > tol:
                    nref = nref_of.get(spin, nref_of["alp"])
                    if vir <= nref:
                        raise ValueError(
                            F"{logfile_name}: state {i + 1} excites {occ}->{vir} into an "
                            F"orbital the electron-count reference ({nref}) occupies - the "
                            F"vectors do not belong to this reference")
                    if occ > nref:
                        # an excitation FROM an orbital above the reference: CP2K's
                        # smeared partition counted it as occupied. No integer-
                        # occupation basis holds it - counted as dropped weight
                        foreign.append((occ, vir, spin, coeff ** 2))
                        continue
                    tmp_basis.append([occ, vir])
                    tmp_coeffs.append(coeff)
                    tmp_spin.append(spin)
                    kept2 += coeff ** 2

            except (IndexError, ValueError) as err:
                if isinstance(err, ValueError) and "electron-count reference" in str(err):
                    raise
                continue

        # TDA/sTDA vectors are unit-norm, so 1 - kept2 is the exact CI weight
        # this state loses to the log's 5e-2 print floor plus the tolerance
        # cut - downstream normalization hides it from every later norm
        read_drops[i] = max(0.0, 1.0 - kept2)
        if foreign:
            foreign.sort(key=lambda x: -x[3])
            _report_drop("read_cp2k_tddfpt_log_file (above the reference)", i + 1,
                         F"{sum(w for *_, w in foreign):.1%} of the vector excites FROM orbital(s) above the "
                         F"electron-count reference ({nref_of['alp']}{'/' + str(nref_of['bet']) if isUKS else ''}) "
                         F"- counted as dropped weight: "
                         + ", ".join(F"{o}->{v}{'' if sp == 'alp' else ' ' + sp} ({w:.1%})"
                                     for o, v, sp, w in foreign[:4]))
        if read_drops[i] > 1e-6:
            _report_drop("read_cp2k_tddfpt_log_file", i + 1,
                         F"dropped CI weight {read_drops[i]:.2e} to the print floor + ci_threshold cut"
                         F"{' + excitations from above the reference' if foreign else ''} (vs the TDA unit norm)")

        ci_basis.append(tmp_basis)
        ci_coefficients.append(tmp_coeffs)
        spin_components.append(tmp_spin)

    # ===================== Orbital bounds =================
    min_occ, max_occ = nocc, 1
    min_vir, max_vir = nmo, nocc + 1

    for state in ci_basis:
        for occ, vir in state:
            min_occ = min(min_occ, occ)
            max_occ = max(max_occ, occ)
            min_vir = min(min_vir, vir)
            max_vir = max(max_vir, vir)

    # ===================== Output =========================
    info = {
        "nocc": nocc,
        "nocc_printed": nocc_printed,
        "nelec": nelec,
        "nao": nao,
        "nmo": nmo,
        "nci": nci,
        "min_occ": min_occ,
        "max_occ": max_occ,
        "min_vir": min_vir,
        "max_vir": max_vir,
        "nact": nact,
        "actual_orbital_space": actual_orbital_space,
    }

    data = [excitation_energies[:nci], ci_basis, ci_coefficients, spin_components]

    # capture metric for the callers - the returned coefficients are raw, but
    # every consumer normalizes them, so the loss is only knowable here
    params["ci_read_drops"] = read_drops

    return info, data


# the keys read_cp2k_tddfpt_log_file_old reads from its params dict (its defaults and critical keys included) - refused at the entry
READ_TDDFPT_LOG_OLD_KEYS = frozenset((
    "ci_threshold", "highest_orbital", "isUKS", "logfile_name", "lowest_orbital", "number_of_states"
))


def read_cp2k_tddfpt_log_file_old(params):
    """
    A new version is added on 3/22/2026, this one is to be DEPRECATED
    However, let's keep it for a while to make sure we are backward-compatible, if we need to
    
    This function reads log files generated from TD-DFPT calculations using CP2K and returns the TD-DFPT
    excitation energies, Slater determinent states in terms of the Kohn-Sham orbital indicies,
    and the Slater determinent coefficients that comprise the multi-configurational electronic states

    Args:
        params ( dictionary ): parameters dictionary

            logfile_name ( string ): name of the log file for this particular timestep

            number_of_states ( int ): how many ci states to consider

            tolerance ( float ): the tolerance for accepting SDs are members of the CI wavefunctions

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
    default_params = {"ci_threshold": 0.05, "isUKS": 0, "lowest_orbital": 1, "highest_orbital": int(1e10)}
    # Check input
    refuse_unknown_keys(params, READ_TDDFPT_LOG_OLD_KEYS, "cp2k.methods.read_cp2k_tddfpt_log_file_old", "params", "read_cp2k_tddfpt_log_file_old does not read")
    comn.check_input(params, default_params, critical_params)

    logfile_name = params["logfile_name"]
    number_of_states = int(params["number_of_states"])
    refuse_tolerance_key(params)
    tolerance = float(params["ci_threshold"])
    isUKS = int(params["isUKS"])

    f = open(logfile_name, 'r')
    lines = f.readlines()
    f.close()

    for i in range(0, len(lines)):
        tmp_line = lines[i].lower().split()
        if 'excitation' in tmp_line:
            if 'analysis' in tmp_line:

                # When found the line in which contains 'Excitation analysis' in
                # the log file, append it in the variable exc_anal_line
                exc_anal_line = i

        if 'states' in tmp_line:
            if 'multiplicity' in tmp_line:

                # Here we search for the line that contains 'R-TDDFPT states of multiplicity 1'
                # or 'U-TDDFPT states of multiplicity 1' in the log file
                r_tddfpt_line = i

    excitation_energies = []
    # Old version
    # Start from 5 lines after finding the line contaning 'R-TDDFPT states of multiplicity 1'
    # This is because they contain the energies from that line.
    # for i in range( r_tddfpt_line+5, len( lines ) ):
    # tmp_line = lines[i].split()
    # if len( tmp_line ) == 0:
    # break
    # excitation_energies.append( float( tmp_line[2] ) )

    for i in range(len(lines)):
        if 'TDDFPT|' in lines[i]:
            if 'Molecular' not in lines[i - 1]:
                try:
                    tmp = lines[i].split()
                    exc_ener = float(tmp[2])
                    excitation_energies.append(exc_ener)
                except BaseException:
                    pass

    # Start from 5 lines after finding the line contaning 'Excitation analysis'
    # From that point we have the state numbers with their configurations.
    # So, we append the lines which contain only 'State number' and stop
    # whenever we reach to a blank line.
    state_num_lines = []
    for i in range(exc_anal_line + 5, len(lines)):
        tmp_line = lines[i].split()
        if isUKS == 1:

            if len(tmp_line) == 0 or '----' in lines[i]:
                state_num_lines.append(i)
                break
            if len(tmp_line) == 1 or len(tmp_line) == 3:
                state_num_lines.append(i)

        else:

            if len(tmp_line) == 0 or '----' in lines[i]:
                state_num_lines.append(i)
                break
            if len(lines[i].split()) == 1:
                state_num_lines.append(i)
            elif len(tmp_line) > 1:
                if tmp_line[0].isdigit() and not (tmp_line[1].isdigit()):
                    state_num_lines.append(i)

    # Setting up the CI-basis list and their coefficients list
    ci_basis = []
    ci_coefficients = []
    spin_components = []
    for i in range(number_of_states):

        # states and their coefficients for each excited state
        tmp_state = []
        tmp_state_coefficients = []
        tmp_spin = []
        for j in range(state_num_lines[i] + 1, state_num_lines[i + 1]):

            # Splitting lines[j] into tmp_splitted_line
            tmp_splitted_line = lines[j].split()

            # If we are using the spin-polarized Kohn-Sham basis, then the size of the split line is different
            # from the size of the split line when using the spin-unpolarized Kohn-Sham basis
            if isUKS == 1:

                ci_coefficient = float(tmp_splitted_line[4])
                if ci_coefficient**2 > tolerance:
                    if int(tmp_splitted_line[0]) >= params["lowest_orbital"] and int(
                            tmp_splitted_line[1]) <= params["highest_orbital"]:
                        # We need to remove the paranthesis from the 2nd element of the temporary splitted line
                        tmp_spin.append(tmp_splitted_line[1].replace('(', '').replace(')', ''))
                        tmp_state.append([int(tmp_splitted_line[0]), int(tmp_splitted_line[2])])
                        tmp_state_coefficients.append(ci_coefficient)

            # Here, we have the spin-unpolarize Kohn-Sham basis
            # For this case, spin-components will just return all alpha
            else:
                ci_coefficient = float(tmp_splitted_line[2])
                if ci_coefficient**2 > tolerance:
                    if int(tmp_splitted_line[0]) >= params["lowest_orbital"] and int(
                            tmp_splitted_line[1]) <= params["highest_orbital"]:
                        tmp_spin.append("alp")
                        tmp_state.append([int(tmp_splitted_line[0]), int(tmp_splitted_line[1])])
                        tmp_state_coefficients.append(ci_coefficient)

        # Append the CI-basis and and their coefficients for
        # this state into the ci_basis and ci_coefficients lists
        ci_basis.append(tmp_state)
        ci_coefficients.append(tmp_state_coefficients)
        spin_components.append(tmp_spin)

    return excitation_energies[0:number_of_states], ci_basis, ci_coefficients, spin_components


def cp2k_distribute(istep, fstep, nsteps_this_job, cp2k_positions, cp2k_input, curr_job_number):
    """
    Distributes cp2k jobs for trivial parallelization
    *** Make sure that your cp2k input file has absolute paths to the following input parameters:
        BASIS
        POTENTIAL
        < any other file dependent parameter (dftd3, etc) >
    Args:

        istep (int): The initial time step for molecular dynamics trajectory which
                     the user wants to start the calculations with. This paramter
                     is set in the input file for submitting the jobs.

        fstep (int): The final time step for molecular dynamics trajectory which
                     the user wants to start the calculations with. This paramter
                     is set in the input file for submitting the jobs. The step is included.

        nsteps_this_job (int): The number of step for the job to be distributed.

        cp2k_positions (str): The full path to the molecular dynamics trajectory xyz file.

        curr_job_number (int): The current job number.

    Returns:

        None

    """

    # Now we need to distribute the jobs into job batches
    # First, make a working directory where the calculations will take place
    os.chdir("wd")

    # total number of steps
    nsteps = fstep - istep + 1

    # number of jobs obtained from nsteps/nsteps_this_job
    njobs = int(nsteps / nsteps_this_job)

    # The current step is set to istep
    curr_step = istep

    # Making the job directories in the wd folder like job0, job1, ...
    os.makedirs("job" + str(curr_job_number), exist_ok=True)

    # Change directory to job folder
    os.chdir("job" + str(curr_job_number) + "")

    # Copy the trajectory xyz file
    shutil.copy("../../" + cp2k_positions, ".")

    # Copy the CP2K sample input
    shutil.copy("../../" + cp2k_input, ".")

    # Go back to the main directory
    os.chdir("../../")


def read_trajectory_xyz_file(file_name: str, step: int):
    """
    This function reads the trajectory of a molecular dynamics .xyz file and
    extract the 'step' th step then writes it to coord-step.xyz file. This function
    is used in single point calculations for calculations of the NACs where one has
    previously obtained the trajectory via any molecular dynamics packages.

    Args:

        file_name (string): The trajectory .xyz file name.
            step (integer): The desired time to extract its .xyz
                            coordinates which starts from zero.

    Returns:

        (list, MATRIX(ndof, 1)): labels of all atoms, and their coordinates, ndof = 3 * natoms

    """

    # the frame through the shared reader (Angstrom, cached lines), converted to Bohr
    labels, xyz = data_read.read_atom_coords(file_name, step)
    q = data_conv.nparray2MATRIX(np.asarray(xyz, dtype=float).reshape(-1, 1) * units.Angst)

    # Write the coordinates of the 'step'th time step into the file coord-step.xyz
    lines = data_read.read_lines_cached(file_name)
    n = len(labels) + 2
    with open('coord-%d' % step + '.xyz', 'w') as f:
        f.writelines(lines[n * step:n * (step + 1)])

    return labels, q


def read_velocity_xyz_file(file_name: str, step: int):
    """
    The velocity counterpart of read_trajectory_xyz_file: extracts the
    'step' th frame of a CP2K velocity trajectory (*-vel-1.xyz). CP2K
    writes velocities in ATOMIC UNITS, so no unit conversion is applied
    (the position reader converts Angstrom to Bohr), and no side file is
    written.

    Args:

        file_name (string): The velocity trajectory .xyz file name.
            step (integer): The desired frame, starting from zero.

    Returns:

        (list, MATRIX(ndof, 1)): labels of all atoms, and their
            velocities in atomic units, ndof = 3 * natoms

    """

    # the frame through the shared reader (cached lines) - the file's velocities are atomic units already
    labels, vel = data_read.read_atom_coords(file_name, step)
    return labels, data_conv.nparray2MATRIX(np.asarray(vel, dtype=float).reshape(-1, 1))


def cp2k_keyword(line):
    """The keyword a CP2K input line sets and the line's uncommented text: the upper-case first token once the # or !
    comment is stripped - ("", "") for a blank or comment line."""
    code = line.split("#")[0].split("!")[0]
    tokens = code.split()
    return (tokens[0].upper() if tokens else ""), code


def CP2K_input_static(cp2k_sample_energy_input: str, project_name: str,
                      trajectory_file: str, time_step: int):
    """
    This function provides the inputs required for single point calculations used for
    calculation of NACs and overlap matrix. This function requires a sample CP2K input
    used for ENERGY calculations and the project name which will used to identify the
    produced cube files.
    Args:
        cp2k_sample_energy_input (string): The CP2K sample input file for energy calculations.

        project_name (string): The poject name of the CP2K sample input (in &GLOBAL-> PROJECT)
                               This is required for identifying the cube files.

        trajectory_file (string): The .xyz trajectory file obtained from previous
                                  molecular dynamics calculations

        time_step (integer): The time step of the single point calculation. It starts from 0.

    Returns:

        None

    """

    # Reading the .xyz trajectory file and extract the coordinates at time 'time_step'.
    read_trajectory_xyz_file(trajectory_file, time_step)

    # The new project name for each time_step.
    f_new = project_name + '-%d' % time_step + '.inp'

    f = open(cp2k_sample_energy_input, 'r')
    lines = f.readlines()
    f.close()

    # wfn_restart_file name
    c = 0

    f = open(f_new, 'w')
    for i in range(0, len(lines)):
        keyword, code = cp2k_keyword(lines[i])
        # Writing the COORD_FILE_NAME in the input
        if keyword == 'COORD_FILE_NAME':
            f.write('      COORD_FILE_NAME')
            f.write(' coord-%d' % time_step + '.xyz')
            f.write('\n')
        # Writing the project name
        elif keyword in ('PROJECT', 'PROJECT_NAME'):
            f.write('  PROJECT')
            f.write(' %s' % project_name + '-%d' % time_step)
            f.write('\n')
        # Writing the WFN_RESTART_FILE_NAME of the previous time step
        elif keyword == 'WFN_RESTART_FILE_NAME' and ".wfn" in code.lower():
            f.write('    WFN_RESTART_FILE_NAME')
            f.write(' %s' % project_name + '-%d' % (time_step - 1) + '-RESTART.wfn')
            f.write('\n')
        # Writing the WFN_RESTART_FILE_NAME of the previous time step for the tddft calculation
        elif keyword == 'WFN_RESTART_FILE_NAME' and ".tdwfn" in code.lower():
            f.write('    WFN_RESTART_FILE_NAME')
            f.write(' %s' % project_name + '-%d' % (time_step - 1) + '-RESTART.tdwfn')
            f.write('\n')
        # Setting the scf guess to restart, CP2K will automatically switch to atomic if the wfn file does not exist
        elif keyword == 'SCF_GUESS':
            f.write('    SCF_GUESS RESTART')
            f.write('\n')
        else:
            f.write(lines[i])
    f.close()


READ_ENERGIES_LOG_KEYS = frozenset(("logfile_name", "max_band", "min_band", "spin", "time"))


def read_energies_from_cp2k_log_file(params):
    """
    This function reads the energies from CP2K log file for a specific spin.

    Args:

        params (dictionary):

            logfile_name (str): The output file produced by CP2K

            time (int): The time step of the molecular dynamics. For single point calculations
                        it should be set to 0.

            min_band (int): The minimum state number.

            max_band (int): The maximum state number.

            spin (int): This number can only accept two values: 1 for alpha and 2 for beta spin.

    Returns:

        E (1D numpy array): The vector consisting of the KS energies from min_band to max_band.

        total_energy (float): The total energy obtained from the log file.

    """

    refuse_unknown_keys(params, READ_ENERGIES_LOG_KEYS, "cp2k.methods.read_energies_from_cp2k_log_file", "params", "read_energies_from_cp2k_log_file does not read")
    # Critical parameters
    critical_params = ["logfile_name", "min_band", "max_band"]
    # Default parameters
    default_params = {"time": 0, "spin": 1}
    # Check input
    comn.check_input(params, default_params, critical_params)

    cp2k_log_file_name = params["logfile_name"]
    # Time step, for molecular dynamics it will read the energies
    # of time step 'time', but for static calculations the time is set to 0
    time = params["time"]

    # Koh-Sham orbital indicies
    # ks_orbital_indicies = params["ks_orbital_indicies"]

    # The minimum state number
    min_band = params["min_band"]  # ks_orbital_indicies[0]
    # The maximum state number
    max_band = params["max_band"]  # ks_orbital_indicies[-1]

    spin = params["spin"]

    # First openning the file and reading its lines
    f = open(cp2k_log_file_name, 'r')
    lines = f.readlines()
    f.close()

    # The lines containing 'Eigenvalues of the occupied subspace'
    lines_with_occupied = []
    # The lines containing 'Eigenvalues of the unoccupied subspace'
    lines_with_unoccupied = []

    # The lines containing the energies of the occupied states
    occ_energies_last_line = []
    # The lines containing the energies of the unoccupied states
    unocc_energies_last_line = []
    # Set the total energy to zero
    total_energy = 0.0

    for i in range(0, len(lines)):
        # Find the occupied states lines
        if 'Eigenvalues of the occupied subspace'.lower() in lines[i].lower():

            if str(spin) in lines[i].lower().split():
                lines_with_occupied.append(i)
                for j in range(i, len(lines)):
                    # Find the last line number containing the energies for occupied states
                    if len(lines[j].split()) == 0:
                        occ_energies_last_line.append(j)
                        break
        # Find the unoccupied states lines
        if 'Eigenvalues of the unoccupied subspace'.lower() in lines[i].lower():
            if str(spin) in lines[i].lower().split():
                lines_with_unoccupied.append(i)
                for j in range(i, len(lines)):
                    # Find the last line number containing the energies for unoccupied states
                    if len(lines[j].split()) == 0:
                        unocc_energies_last_line.append(j)
                        break

        if "Total energy:" in lines[i]:
            total_energy = float(lines[i].split()[2])

    # The Kohn-Sham energies
    ks_energies = []
    # Start after two lines of the 'Eigenvalues of the occupied subspace'
    for i in range(lines_with_occupied[time] + 2, occ_energies_last_line[time] - 1):
        for j in range(0, len(lines[i].split())):
            ks_energies.append(float(lines[i].split()[j]))

    # Start after two lines of the 'Eigenvalues of the unoccupied subspace'
    for i in range(lines_with_unoccupied[time] + 2, unocc_energies_last_line[time]):
        if not 'Reached'.lower() in lines[i].lower().split():
            for j in range(0, len(lines[i].split())):
                ks_energies.append(float(lines[i].split()[j]))

    # Now appending all the energies into a numpy array
    ks_energies = np.array(ks_energies)

    # Returning the energeis from min_band to max_band
    return ks_energies[min_band - 1:max_band], total_energy


# the keys read_energies_from_cp2k_md_log_file reads from its params dict (its defaults and critical keys included) - refused at the entry
READ_ENERGIES_MD_LOG_KEYS = frozenset((
    "final_time", "init_time", "logfile_name", "max_band", "min_band", "spin"
))


def read_energies_from_cp2k_md_log_file(params):
    """
    This function reads the energies from CP2K molecular dynamics log file for a specific spin. The difference between this function
    and the function `read_energies_from_cp2k_log_file` is that it is more efficient and faster for molecular dynamics energy levels.

    Args:

        params (dictionary):

            logfile_name (str): The output file produced by CP2K

            init_time (int): The initial time step of the molecular dynamics.

            final_time (int): The final time step of the molecular dynamics.

            min_band (int): The minimum state number.

            max_band (int): The maximum state number.

            spin (int): This number can only accept two values: 1 for alpha and 2 for beta spin.

    Returns:

        E (1D numpy array): The vector consisting of the KS energies from min_band to max_band.

        total_energy (float): The total energy obtained from the log file.

    """

    # Critical parameters
    critical_params = ["logfile_name", "min_band", "max_band"]
    # Default parameters
    default_params = {"spin": 1, "init_time": 0, "final_time": 1}
    # Check input
    refuse_unknown_keys(params, READ_ENERGIES_MD_LOG_KEYS, "cp2k.methods.read_energies_from_cp2k_md_log_file", "params", "read_energies_from_cp2k_md_log_file does not read")
    comn.check_input(params, default_params, critical_params)

    cp2k_log_file_name = params["logfile_name"]
    # Time step, for molecular dynamics it will read the energies
    # of time step 'time', but for static calculations the time is set to 0
    init_time = params["init_time"]
    final_time = params["final_time"]

    # Koh-Sham orbital indicies
    # ks_orbital_indicies = params["ks_orbital_indicies"]

    # The minimum state number
    min_band = params["min_band"]  # ks_orbital_indicies[0]
    # The maximum state number
    max_band = params["max_band"]  # ks_orbital_indicies[-1]

    spin = params["spin"]

    # First openning the file and reading its lines
    f = open(cp2k_log_file_name, 'r')
    lines = f.readlines()
    f.close()

    # The lines containing 'Eigenvalues of the occupied subspace'
    lines_with_occupied = []
    # The lines containing 'Eigenvalues of the unoccupied subspace'
    lines_with_unoccupied = []

    # The lines containing the energies of the occupied states
    occ_energies_last_line = []
    # The lines containing the energies of the unoccupied states
    unocc_energies_last_line = []
    # Set the total energy to zero
    total_energy = 0.0

    for i in range(0, len(lines)):
        # Find the occupied states lines
        if 'Eigenvalues of the occupied subspace'.lower() in lines[i].lower():

            if str(spin) in lines[i].lower().split():
                lines_with_occupied.append(i)
                for j in range(i, len(lines)):
                    # Find the last line number containing the energies for occupied states
                    if len(lines[j].split()) == 0:
                        occ_energies_last_line.append(j)
                        break
        # Find the unoccupied states lines
        if 'Eigenvalues of the unoccupied subspace'.lower() in lines[i].lower():
            if str(spin) in lines[i].lower().split():
                lines_with_unoccupied.append(i)
                for j in range(i, len(lines)):
                    # Find the last line number containing the energies for unoccupied states
                    if len(lines[j].split()) == 0:
                        unocc_energies_last_line.append(j)
                        break

        if "Total energy:" in lines[i]:
            total_energy = float(lines[i].split()[2])

    # All KS energies
    KS_energies = []
    for time in range(init_time, final_time):
        # The Kohn-Sham energies
        ks_energies = []
        # Start after two lines of the 'Eigenvalues of the occupied subspace'
        for i in range(lines_with_occupied[time] + 2, occ_energies_last_line[time] - 1):
            for j in range(0, len(lines[i].split())):
                ks_energies.append(float(lines[i].split()[j]))

        # Start after two lines of the 'Eigenvalues of the unoccupied subspace'
        for i in range(lines_with_unoccupied[time] + 2, unocc_energies_last_line[time]):
            if not 'Reached'.lower() in lines[i].lower().split():
                for j in range(0, len(lines[i].split())):
                    ks_energies.append(float(lines[i].split()[j]))

        # Now appending all the energies into a numpy array
        ks_energies = np.array(ks_energies)
        KS_energies.append(ks_energies[min_band - 1:max_band])

    # Returning the energeis from min_band to max_band
    return KS_energies, total_energy


_warned_smeared_partition = set()


def read_cp2k_electron_count(filename):
    """Electron-count bookkeeping of a CP2K log.

    Returns dict(nelec_printed, nocc_printed, nmo): the "Number of electrons"
    values (one for RKS - the total, two for UKS - alpha then beta), the "Number
    of occupied orbitals" values in the same order, and the number of MOs. Under
    &SMEAR the printed occupied count is CP2K's smeared HOMO - every orbital
    populated beyond EPS_FERMI_DIRAC - while the electron count is exact, so the
    two disagree exactly when a fractionally populated orbital sits above the
    aufbau reference.
    """
    nelec, nocc, nmo = [], [], None
    with open(filename, errors="ignore") as f:
        for line in f:
            if "Number of electrons:" in line:
                nelec.append(int(float(line.split()[3])))
            elif "Number of occupied orbitals:" in line:
                nocc.append(int(float(line.split()[4])))
            elif "Number of molecular orbitals:" in line and nmo is None:
                nmo = int(float(line.split()[4]))
    if not nelec:
        raise ValueError(F"no 'Number of electrons' line in {filename} - not a CP2K log "
                         F"or its SCF section is missing")
    return {"nelec_printed": nelec, "nocc_printed": nocc, "nmo": nmo}


def reference_occupation(filename, isUKS=False):
    """The reference occupation of a CP2K run FROM ITS ELECTRON COUNT.

    RKS: nelec/2 (an odd count raises - no closed-shell reference exists). UKS:
    [n_alpha, n_beta], the per-spin electron counts CP2K prints. The printed
    "Number of occupied orbitals" is cross-checked: a disagreement means a
    fractionally populated orbital above the reference is being counted as
    occupied (&SMEAR with a population above EPS_FERMI_DIRAC) - it is reported
    once per process and the electron-count value is returned, because a fixed
    SD basis and MO window are only ever defined for the aufbau reference.
    """
    ec = read_cp2k_electron_count(filename)
    nelec, nocc_p = ec["nelec_printed"], ec["nocc_printed"]
    if isUKS:
        if len(nelec) < 2:
            raise ValueError(F"{filename}: a UKS reference needs the per-spin electron "
                             F"counts but the log prints {len(nelec)} 'Number of electrons' "
                             F"line(s) - is the run really unrestricted?")
        ref = [nelec[0], nelec[1]]
    else:
        if nelec[0] % 2:
            raise ValueError(F"{filename}: {nelec[0]} electrons cannot form a closed-shell "
                             F"reference - the run is not RKS or the charge is wrong")
        ref = nelec[0] // 2
    for ch, (r, printed) in enumerate(zip(ref if isUKS else [ref], nocc_p)):
        if printed != r and ("partition", ch) not in _warned_smeared_partition:
            _warned_smeared_partition.add(("partition", ch))
            print(F"WARNING in reference_occupation: {filename} counts {printed} occupied "
                  F"orbitals{' (spin ' + 'ab'[ch] + ')' if isUKS else ''} but its electron "
                  F"count gives {r} - an orbital above the reference carries a population "
                  F"beyond EPS_FERMI_DIRAC (&SMEAR). The electron-count reference {r} is "
                  F"used and the printed partition is re-mapped onto it (once per process)")
    return ref


def read_cp2k_mo_occupations(filename):
    """MO occupation numbers from the last 'MO| EIGENVALUES AND OCCUPATION NUMBERS'
    or 'MO| EIGENVALUES, OCCUPATION NUMBERS, AND ... EIGENVECTORS' table(s) of a CP2K
    log (&DFT &PRINT &MO with OCCUPATION_NUMBERS T - qs_mo_io.F writes one row per MO
    without the eigenvectors and blocks of columns with them - an index row, the
    eigenvalue row, the occupation row, then the coefficient rows). Returns a list of
    np.ndarray - one for RKS, [alpha, beta] for UKS - or None when the log carries no
    such table. Under &SMEAR these are the fractional populations (2 = full for RKS,
    1 for UKS) - the wfn restart and NAMD_PRINT never show them.
    """
    row_form = re.compile(r"\s*MO\|\s+(\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s*$")
    integers = re.compile(r"-?\d+$")
    floats = re.compile(r"-?\d*\.\d+(?:[eE][-+]?\d+)?$")
    tables, cur, alpha_seen = [], None, False
    blocks, pending = False, 0  # the column-block layout, the rows of a block still to come
    with open(filename, errors="ignore") as f:
        for line in f:
            if "EIGENVALUES AND OCCUPATION NUMBERS" in line or "EIGENVALUES, OCCUPATION NUMBERS, AND" in line:
                cur = []
                tables.append(cur)
                alpha_seen = alpha_seen or ("ALPHA" in line)
                blocks, pending = "EIGENVALUES, OCCUPATION NUMBERS, AND" in line, 0
                continue
            if cur is None:
                continue
            toks = line.split()
            if not toks or toks[0] != "MO|":
                if cur:
                    cur = None
                continue
            if not blocks:
                m = row_form.match(line)
                if m:
                    cur.append(float(m.group(4)))
                continue
            vals = toks[1:]
            if not vals:
                continue
            if all(integers.match(v) for v in vals):
                pending = 2  # an index row opens a block: the eigenvalue row, then the occupation row
            elif pending and all(floats.match(v) for v in vals):
                pending -= 1
                if pending == 0:
                    cur.extend(float(v) for v in vals)
    tables = [np.asarray(x) for x in tables if x]
    if not tables:
        return None
    return tables[-2:] if alpha_seen and len(tables) >= 2 else tables[-1:]


def repartition_newtonx(nx, nocc_ref, theta=0.01, occupations=None, nelec=None):
    """Bring NAMD_PRINT data onto the electron-count reference occupation.

    CP2K prints its occupied/virtual partition from the smeared HOMO. When that
    is wider than the reference (orbitals above it populated beyond
    EPS_FERMI_DIRAC), the extra orbitals are moved to the virtual block (energy
    order kept) and the excitation vectors are re-mapped: excitations FROM the
    moved orbitals have no place in an integer-occupation basis - their weight
    is returned per state as dropped weight (to be combined into the capture
    metric) - and excitations INTO them are absent from the smeared vectors
    (zero rows). A partition narrower than the reference raises: an orbital the
    reference occupies is missing, the charge or multiplicity changed.
    With occupation numbers given, populations are checked against theta (as a
    fraction of the full occupation): the total must equal the electron count,
    and any orbital above the reference populated beyond theta, or below it
    depleted beyond theta, is a fractional reference - it raises, because no
    integer-occupation SD basis represents it.
    Args:
        nx (dict): read_cp2k_newtonx_output result (a modified copy is returned)
        nocc_ref (int or [int, int]): the electron-count reference - one count for RKS data,
            [alpha, beta] for UKS data (the spin treatment of nx decides, a mismatch raises)
        theta (float): population tolerance, fraction of the full occupation
        occupations (list of np.ndarray or None): read_cp2k_mo_occupations
        nelec (list of int or None): per-channel electron counts for the sum check
    Returns:
        (nx_new, drops, moved): drops (np.ndarray, per state) the weight lost to
        excitations from moved orbitals, moved a list of (channel, [orbitals])
    """
    nx = dict(nx)
    is_uks = nx.get("nspin", 1) == 2 and nx.get("X_b") is not None
    pair = isinstance(nocc_ref, (list, tuple, np.ndarray))
    if pair != is_uks or (pair and len(nocc_ref) != 2):
        raise ValueError(
            F"repartition_newtonx: the NAMD_PRINT data are {'spin-polarized' if is_uks else 'spin-restricted'} but "
            F"nocc_ref = {nocc_ref!r} is {'a sequence' if pair else 'one count'} - the electron-count reference is "
            F"[alpha, beta] for UKS data and one integer for RKS data")
    refs = [int(x) for x in nocc_ref] if is_uks else [int(nocc_ref)]
    channels = [("", refs[0])] + ([("_b", refs[1])] if is_uks else [])
    maxocc = 1.0 if is_uks else 2.0
    # an excitation vector is normalized over both spin channels together - the weight lost to the
    # excitations from the moved orbitals is a fraction of that joint norm, summed over the channels
    nstates = len(nx["X"])
    tot2 = np.array([sum(float(np.sum(np.asarray(nx["X" + s][ist]) ** 2)) for s, _ in channels)
                     for ist in range(nstates)])
    lost2 = np.zeros(nstates)
    moved = []
    for ic, (s, nref) in enumerate(channels):
        Xs = nx["X" + s]
        Co, Cv = nx.get("C_occ" + s), nx.get("C_virt" + s)
        nocc_p = Co.shape[1] if Co is not None else np.asarray(Xs[0]).shape[1]
        tag = " (spin " + "ab"[ic] + ")" if is_uks else ""
        if nocc_p < nref:
            raise ValueError(
                F"NAMD_PRINT lists {nocc_p} occupied orbitals{tag} but the electron count "
                F"requires {nref}: an orbital the reference occupies is missing - the charge "
                F"or multiplicity changed, nothing downstream is valid")
        if occupations is not None:
            occ = np.asarray(occupations[ic] if ic < len(occupations) else occupations[0])
            if nelec is not None:
                ne = nelec[ic] if ic < len(nelec) else nelec[0]
                # an electron count is an integer - half an electron separates any two
                if abs(float(occ.sum()) - float(ne)) > 0.5:
                    raise ValueError(
                        F"the MO occupation numbers sum to {occ.sum():.4f} electrons{tag} but "
                        F"the log counts {ne} - the printed occupations do not describe this "
                        F"electron count")
            above = [(i + 1, float(occ[i])) for i in range(nref, len(occ)) if occ[i] > theta * maxocc]
            below = [(i + 1, float(occ[i])) for i in range(nref) if occ[i] < (1.0 - theta) * maxocc]
            if above or below:
                raise ValueError(
                    F"fractional reference{tag}: orbital(s) {[i for i, _ in above]} above the "
                    F"electron-count reference {nref} carry populations "
                    F"{[round(v, 3) for _, v in above]} and/or occupied orbital(s) "
                    F"{[i for i, _ in below]} are depleted to {[round(v, 3) for _, v in below]} "
                    F"(full = {maxocc:g}, occupation_threshold = {theta}). No integer-"
                    F"occupation SD basis represents this - the frontier orbitals share the "
                    F"electron pair (&SMEAR at a near-degeneracy). Raise occupation_threshold "
                    F"only if that population is genuinely negligible for the dynamics")
        if nocc_p == nref:
            continue
        k = nocc_p - nref
        moved.append((("alp", "bet")[ic] if is_uks else "alp", list(range(nref + 1, nocc_p + 1))))
        if Co is not None:
            nx["C_occ" + s] = Co[:, :nref]
            nx["C_virt" + s] = np.hstack([Co[:, nref:], Cv]) if Cv is not None else Co[:, nref:]
        for key in ("E_occ", "phases_occ"):
            v = nx.get(key + s)
            if v is not None:
                v = np.asarray(v)
                vk = key.replace("occ", "virt") + s
                nx[vk] = np.concatenate([v[nref:], np.asarray(nx[vk])]) if nx.get(vk) is not None else v[nref:]
                nx[key + s] = v[:nref]
        new = []
        for ist, M in enumerate(Xs):
            M = np.asarray(M)
            lost2[ist] += float(np.sum(M[:, nref:] ** 2))
            R = np.zeros((M.shape[0] + k, nref))
            R[k:, :] = M[:, :nref]
            new.append(R)
        nx["X" + s] = new
    drops = np.divide(lost2, tot2, out=np.zeros(nstates), where=tot2 > 0)
    return nx, drops, moved


def read_homo_index(filename: str, isUKS: bool = False):
    """
    This function extract the HOMO index from CP2K log file. This index starts from 1.
    Args:

        filename (string): The full path to the log file.

        isUKS (bool): Return 2 indexes for alpha and beta.

    Returns:

        homos (list): The HOMO indexes (the number of occupied orbitals) in the form of [alpha_homo, beta_homo]
        or
        homo (int) The HOMO index (in the case of spin-restricted calculations)
    """
    # the value is the ELECTRON-COUNT reference - the printed 'occupied' count is
    # only cross-checked (under &SMEAR it is the smeared HOMO, see
    # reference_occupation)
    return reference_occupation(filename, isUKS=isUKS)


def read_pod_block_electrons(filename: str):
    """The electron counts of the POD blocks of a CP2K log in the &BLOCK order - the 'Number of block electrons' lines
    of the Projection-operator section (the NELECTRON of every block, 0 where it is not set). Empty without the section.
    """
    counts, inside = [], False
    with open(filename, errors="ignore") as f:
        for line in f:
            if "Projection-operator method" in line:
                inside = True
            elif inside and "Number of block electrons" in line:
                counts.append(int(float(line.split("=")[1])))
            elif inside and "Coupling elements" in line:
                break
    return counts


def read_molog_file(filename: str):
    """
    This function reads the coefficiets of the molecular orbitals printed out
    during the MD or a single-point calculation for a structure using CP2K.
    The format of the MO coefficients in CP2K is in column format so the coeffiecients
    are written in a column. You can check this for an MOLog file printed out by CP2K.
    The number of columns in MOLog file is based on the DFT%PRINT%MO%NDIGITS. The larger the
    number of digits (NDIGITS), the lower number of columns. This function is written in a way
    that will automatically extract all the coefficients for all the eigenvectors and returns them
    and their energies. It will also designed for reading the coefficients for MOs in different
    K-points if used by user in the CP2K input (DFT%KPOINT).

    Args:

        filename (string): The name of the MOLog ile.

    Returns:

        mo_coeffs (list): The list containing the MO coefficients for each K-point.

        mo_energies (liest): The list containing the energies of MOs for each K-point.

    """
    # first is there any k-point or not??
    file = open(filename, 'r')
    lines = file.readlines()
    file.close()

    is_kpoint = False
    # The K-point will show itself at the beginning
    # so since the files are large we only search the first
    # couple of lines, say first 10
    for i in range(len(lines)):
        if 'K-POINT' in lines[i]:
            is_kpoint = True
            break

    # set a timer
    timer = time.time()
    if is_kpoint:
        # If K-point
        print('Found K-point, will proceed reading the coefficients',
              'for each K-POINT...')
        # Lines with K-POINT
        kpoint_lines = []
        # Lines with Fermi energy
        fermi_lines = []
        for i in range(len(lines)):
            if 'K-POINT'.lower() in lines[i].lower():
                kpoint_lines.append(i)
            if 'Fermi'.lower() in lines[i].lower():
                fermi_lines.append(i)
        # All the coefficients
        mo_coeffs = []
        # All the energies
        mo_energies = []
        # Loop over all the K-points
        for i in range(len(kpoint_lines)):
            # start lines
            startl = kpoint_lines[i]
            if i == len(kpoint_lines) - 1:
                # end line
                endl = len(lines)
            else:
                endl = kpoint_lines[i + 1]
            # All the eigenvectors for each K-point
            eigenvectors = []
            # Lines with length less than or equal to 4
            leq_4_lines = []
            # Energies for a K-point
            energies = []
            # Find the leq_4_lines indicies
            for j in range(startl, endl):
                # lines with less than or equal to 4
                tmp = lines[j].split()
                if 0 < len(tmp) <= 4:
                    if 'Fermi' not in tmp and 'gap' not in tmp:
                        leq_4_lines.append(j)
            # The lines with MO number
            mo_num_lines = leq_4_lines[0::3]
            # The lines wit energies
            energy_lines = leq_4_lines[1::3]
            # Find the energies for a K-point
            for j in energy_lines:
                tmp = lines[j].split()
                for k1 in range(4):
                    try:
                        energy = float(tmp[k1])
                        energies.append(energy)
                    except BaseException:
                        pass
            # Append the energies for this K-point
            mo_energies.append(np.array(energies))
            # Occupation lines, Needed to define the start and end
            # lines to find the coefficients
            occ_lines = leq_4_lines[2::3]
            # Now reading the coefficients
            for j in range(len(mo_num_lines)):
                start_l = occ_lines[j] + 1
                if j == len(mo_num_lines) - 1:
                    end_l = fermi_lines[i]
                else:
                    end_l = mo_num_lines[j + 1]
                # This part with try and except make the code
                # to consider for different number of columns
                # So the user does not need to specify the number
                # of columns or the number of atomic orbitals etc...
                for k1 in range(4, 8):
                    # Each eigenvector for this K-point
                    eigenvector = []
                    for k2 in range(start_l, end_l):
                        tmp = lines[k2].split()
                        try:
                            eig_val = float(tmp[k1])
                            eigenvector.append(eig_val)
                        except BaseException:
                            pass
                    if len(eigenvector) != 0:
                        # Now this variable contains all the eigenvectors
                        # for this K-point
                        eigenvectors.append(np.array(eigenvector))

            print('Done reading coefficients for K-point %d' % (i + 1))
            # The mo_coeffs contains the eigenvectors. After this
            # we start for another K-point.
            mo_coeffs.append(eigenvectors)

    else:
        # The same procedure as above for K-point with this
        # difference that there is no K-point
        fermi_lines = []
        for i in range(len(lines)):
            if 'Fermi'.lower() in lines[i].lower():
                fermi_lines.append(i)

        mo_coeffs = []
        mo_energies = []
        # start lines
        startl = 3
        endl = fermi_lines[0]
        eigenvectors = []
        leq_4_lines = []
        energies = []
        for j in range(startl, endl):
            # lines with less than or equal to 4
            tmp = lines[j].split()
            if 0 < len(tmp) <= 4:
                if 'Fermi' not in tmp and 'gap' not in tmp:
                    leq_4_lines.append(j)

        mo_num_lines = leq_4_lines[0::3]
        energy_lines = leq_4_lines[1::3]
        for j in energy_lines:
            tmp = lines[j].split()
            for k1 in range(4):
                try:
                    energy = float(tmp[k1])
                    energies.append(energy)
                except BaseException:
                    pass
        mo_energies.append(np.array(energies))
        occ_lines = leq_4_lines[2::3]
        for j in range(len(mo_num_lines)):
            start_l = occ_lines[j] + 1
            if j == len(mo_num_lines) - 1:
                end_l = fermi_lines[0]
            else:
                end_l = mo_num_lines[j + 1]
            for k1 in range(4, 8):
                eigenvector = []
                for k2 in range(start_l, end_l):
                    tmp = lines[k2].split()
                    try:
                        eig_val = float(tmp[k1])
                        eigenvector.append(eig_val)
                    except BaseException:
                        pass
                if len(eigenvector) != 0:
                    eigenvectors.append(np.array(eigenvector))

        print('Done reading coefficients for the MOLog file')
        mo_coeffs.append(eigenvectors)
    print('Elapsed time:', time.time() - timer)

    return mo_energies, mo_coeffs


def read_ao_matrices(filename):
    """
    This function reads the files printed by CP2K for atomic orbital matrices data.
    If the AO_MATRICES keyword is activated in CP2K input, then all the specified
    matrices in that section will be appened in one file. This function reads all the
    matrices and data.
    Args:
        filename (string): The name of the file that contains AO matrices data.
    Returs:
        data (list): A list that contains the AO matrices with the same order as in the file.
    """

    file = open(filename, 'r')
    lines = file.readlines()
    file.close()

    mat_lines = []
    data_lines = []
    for i in range(len(lines)):
        tmp = lines[i].split()
        if 'MATRIX' in lines[i]:
            mat_lines.append(i)
            # print(lines[i])
        if 0 < len(tmp) <= 4 and 'MATRIX' not in lines[i]:
            data_lines.append(i)
    data_lines = np.array(data_lines)
    properties = []
    data = []
    for i in range(len(mat_lines)):
        print(lines[mat_lines[i]])
        properties.append(lines[mat_lines[i]].split()[0])
        data_0 = []
        start_line = mat_lines[i]
        if i == len(mat_lines) - 1:
            end_line = len(lines) - 1
        else:
            end_line = mat_lines[i + 1]
        # print(start_line, end_line)
        # and data_lines.all()<end_line)
        ind = np.where(np.logical_and(start_line < data_lines, data_lines < end_line))
        # print(ind[0])
        # print(data_lines[ind])
        for j in range(len(ind[0])):
            start_line_1 = int(data_lines[int(ind[0][j])])
            if j == len(ind[0]) - 1:
                end_line_1 = int(end_line)
            else:
                end_line_1 = int(data_lines[int(ind[0][j + 1])])
            # print(lines[start_line_1])
            # print(lines[end_line_1])
            for k1 in range(4):
                tmp = []
                try:
                    for k2 in range(start_line_1 + 1, end_line_1):
                        # print(lines[k2])
                        if len(lines[k2].split()) > 0:
                            # print(lines[k2])
                            tmp.append(float(lines[k2].split()[4 + k1]))

                    data_0.append(tmp)
                except BaseException:
                    pass
        data.append(np.array(data_0))

    return properties, data


def extract_coordinates(trajectory_xyz_file_name: str, time_step: int):
    """
    This function reads the trajectory xyz file and extract the coordinates of a
    time step.

    Args:

        trajectory_xyz_file_name (string): The trajectory xyz file name.

        time_step (integer): The time step.

    Returns:

        coordinates (list): The list of the x, y, and z coordinates.
    """
    # the frame through the shared reader (Angstrom, cached lines), each row [label, x, y, z] in Bohr
    labels, xyz = data_read.read_atom_coords(trajectory_xyz_file_name, time_step)
    return [[name] + [float(v) * units.Angst for v in row] for name, row in zip(labels, xyz)]


def find_basis_set(basis_set_files_path: list, unique_atoms: list, basis_set_names: list):
    """
    This function searches the atoms basis sets for a set of unique atoms in
    a set of basis sets files and reads them in a form so that we can create
    a shell for atomic orbital overlap computation using libint.

    Args:

        basis_set_files_path (list): A list containing the full path to the
                                     basis sets files (like BASIS_MOLOPT).
        unique_atoms (list): The list of unique atoms.

        basis_set_names (list): A list containing the name of the basis sets used
                                for each of the unique atoms. The length of this
                                list should be the same as unique_atoms list.

    Returns:

        basis_set_data (list): This lists contains the information of all the basis
                               sets. They include, the angular momentum values,
                               the exponents, and the contraction coefficients.
    """
    # The variables for appending the l_values,
    # exponents, and contraction coefficients
    l_vals = []
    exponents = []
    coeffs = []
    basis_set_data = []
    # loop over all the basis set files
    for i in range(len(basis_set_files_path)):
        file = open(basis_set_files_path[i], 'r')
        lines = file.readlines()
        file.close()
        # find the basis set for each atom in unique_atoms
        for j in range(len(unique_atoms)):
            # initializing the empty lists for each atom
            exp_atom = []
            coeff_atom = []
            l_vals_atom = []
            data_atom = []
            for k in range(len(lines)):
                tmp = lines[k].lower().split()
                # we use a try and except so that if it couldn't find the name it doesn't crash
                try:
                    if (unique_atoms[j].lower()) == tmp[0] and basis_set_names[j].lower() == tmp[1]:
                        print('Found basis set %s for atom %s in %s' % (basis_set_names[j],
                                                                        unique_atoms[j], basis_set_files_path[i]))
                        print('Reading the data for atom %s in the basis file' % unique_atoms[j])
                        # start reading the basis set
                        # number of basis set
                        num_basis = int(lines[k + 1])
                        # Lines with information about the basis set
                        # These lines are like this
                        # 3 0 1 5 2 2
                        # their order is like this:
                        # principal quantum number, minimum angular momentum value
                        # maximum angular momentum value, number of exponents
                        # the number of contractions for each of the angular momentum values
                        info_lines = []
                        info_lines.append(k + 2)
                        if num_basis > 1:
                            c = 0
                            while len(info_lines) < num_basis:
                                tmp_1 = lines[k + 2 + c].split()
                                n_exponent = int(tmp_1[3])
                                c += n_exponent + 1
                                info_lines.append(k + 2 + c)
                        for p in info_lines:
                            exp = []
                            coeffs = []
                            l_min = int(lines[p].split()[1])
                            l_max = int(lines[p].split()[2])
                            n_l = l_max - l_min + 1
                            l_vals = []
                            c = 1
                            l_start = l_min
                            if l_min == l_max:
                                l_end = l_min + 1
                            else:
                                l_end = l_max + 1
                            for l_val in range(l_start, l_end):
                                l_val_rep = int(lines[p].split()[3 + c])
                                c += 1
                                for pp in range(l_val_rep):
                                    l_vals.append(l_val)
                            n_exponent = int(lines[p].split()[3])
                            start_l = p + 1
                            end_l = p + n_exponent + 1
                            for p1 in range(start_l, end_l):
                                exp.append(float(lines[p1].split()[0]))
                            c = 0
                            for p2 in range(len(l_vals)):
                                c += 1
                                coeffs = []
                                for p1 in range(start_l, end_l):
                                    coeffs.append(float(lines[p1].split()[c]))
                                data_atom.append([l_vals[p2], exp, coeffs])

                except BaseException:
                    pass
            if len(data_atom) != 0:
                # The basis_set data appends all the data for this atom
                basis_set_data.append([unique_atoms[j], data_atom])

    return basis_set_data


def make_shell(coordinates: list, basis_set_data: list, is_spherical: bool):
    """
    This function makes a libint shell from the coordinates, basis_set_data from
    the find_basis_set function. The sphecrical or cartesian coordinates flags define
    the basis it needs to work in.
    """
    # setting up a counter for initializing the shell using
    # liblibra_core.initialize_shell function
    c = 0
    # for each of the atoms
    for i in range(len(coordinates)):
        atom_name = coordinates[i][0]
        # making the coordinates into a VECTOR type to be able to use in C++
        coords_init = [coordinates[i][1], coordinates[i][2], coordinates[i][3]]
        a = VECTOR(coords_init[0], coords_init[1], coords_init[2])
        # for each of the atoms types basis set data
        for j in range(len(basis_set_data)):
            # check if the atom type is for that
            # specific atom in the coordinates
            if atom_name == basis_set_data[j][0]:
                for k in range(len(basis_set_data[j][1])):
                    # l_value
                    l_val = basis_set_data[j][1][k][0]
                    # exponents
                    exp = Py2Cpp_double(list(basis_set_data[j][1][k][1]))
                    # contraction coefficients
                    coeff = Py2Cpp_double(list(basis_set_data[j][1][k][2]))
                    if c == 0:
                        # if it is the first atom and
                        # the first basis set initialize the libint shell
                        shell = initialize_shell(l_val, is_spherical, exp, coeff, a)
                    else:
                        # for all other atoms
                        # add to the created shell
                        add_to_shell(shell, l_val, is_spherical, exp, coeff, a)
                    # add 1 to the counter
                    c += 1

    return shell


def resort_molog_eigenvectors(l_vals, purity=None):
    """
    This function returns the resotring indices for resoting the MOLog
    eigenvectors according to this order:

    MOLog order (example for Cd atom):
    2s, 3s | 3py, 3pz, 3px | 4py, 4pz, 4px | 4d-2, 4d-1, 4d0, 4d+1, 4d+2 | 5d-2, 5d-1, 5d0, 5d+1, 5d+2 | ...
    However, the atomic orbital overla computed from the libint version of Psi4 is not ordered
    as above. The ordering is like this:
    2s, 3s | 3pz, 3px, 3py | 4pz, 4px, 4py | 4d0, 4d+1, 4d-1, 4d+2, 4d-2 | 5d0, 5d+1, 5d-1, 5d+2, 5d-2 | ...
    Therefore, we need to resort the eigenvectors to be able to use the code properly.

    Args:

        l_vals (list): A list containing the angular momentum values for atoms
                       in the order of the MOLog files.

    Returns:

        new_indices (numpy array): The new indices that needs to be used for reordering.

    """
    # new indices
    new_indices = []
    # setting up the counter
    c = 0
    # loop over all the angular momentum values
    for i in range(len(l_vals)):
        l_val = l_vals[i]
        # find the reorder indices needed for this l_val
        if purity is not None and l_val >= 1 and not purity.get(l_val, True):
            # cartesian shells arrive already in the lexicographic canonical
            # order (molden_methods resorts them in one stage) - identity
            reordered_indices = np.arange((l_val + 1) * (l_val + 2) // 2)
        else:
            reordered_indices = index_reorder(l_val)
        for j in range(len(reordered_indices)):
            # now append it by plus the counter since
            # we aim to do it for all the eigenvectors
            # and l values
            new_indices.append(c + reordered_indices[j])
        # increase the counter with t
        c += len(reordered_indices)
    # Return the new indices
    return new_indices


def index_reorder(l_val):
    """
    This function returns the new ordering of the angular momentum value based on the
    order used in Psi4. Detailed explanation was given for the resort_molog_eigenvectors function.

    Args:

        l_val (integer): The angular momentum value.

    Returns:

        new_order (numpy array): The new order of the indices for the l_val.

    """

    # for s orbital
    if l_val == 0:
        new_order = [1]
    # for p orbital
    elif l_val == 1:
        new_order = [2, 3, 1]
    # for d orbital
    elif l_val == 2:
        new_order = [3, 4, 2, 5, 1]
    # for f orbital
    elif l_val == 3:
        new_order = [4, 5, 3, 6, 2, 7, 1]
    # for g orbital
    elif l_val == 4:
        new_order = [5, 6, 4, 7, 3, 8, 2, 9, 1]

    # The indeices
    return np.array(new_order) - 1


def generate_translational_vectors(origin, N, periodicity_type):
    """
    This function generates the translational vectors for periodic systems.
    For monolayers the generated vectors does not add the orthogonal axis but
    for bulk all directions are added.

    Args:
        origin (list): The translational vectors are obtained with respect to this origin.
        N (list): An array that contains the number of cells to be considered in
                     each of the X, Y, and Z directions.
        periodicity_type (string): The periodicity type. It can only get these values:
                                   'XY', 'XZ', and 'YZ' for monolayers and 'XYZ' for bulk systems.

    Returns:
        translational_vectors (numpy array): The translational vectors for that system.

    """
    # Basis vectors
    i_vec = np.array([1, 0, 0])
    j_vec = np.array([0, 1, 0])
    k_vec = np.array([0, 0, 1])
    # origin
    origin = np.array(origin)
    translational_vectors = []
    x_range = [0]
    y_range = [0]
    z_range = [0]
    Nx = N[0]
    Ny = N[1]
    Nz = N[2]
    if 'x' in periodicity_type.lower():
        x_range = range(-Nx, Nx + 1)
    if 'y' in periodicity_type.lower():
        y_range = range(-Ny, Ny + 1)
    if 'z' in periodicity_type.lower():
        z_range = range(-Nz, Nz + 1)

    for n_i in x_range:
        for n_j in y_range:
            for n_k in z_range:
                vec = origin + n_i * i_vec + n_j * j_vec + n_k * k_vec
                if not np.array_equal(vec, origin):
                    translational_vectors.append(vec)

    return np.array(translational_vectors)


def molog_lvals(filename: str):
    """
    This function returns all the angular momentum values in the order
    the eigenvectors are written. Unlike the molden files we need to extract
    this from the molog files.

    Args:

        filename (string): The MOLog file name.

    Returns:

        l_vals_all (list): The list for all angular momentum values.
    """
    # Opening the file and reading all the lines
    file = open(filename, 'r')
    lines = file.readlines()
    file.close()
    # all l_values including the
    # ones which are repeated as well.
    l_vals = []
    # principal quantum number
    # this will be used to distinguish
    # between the l_values we want to read.
    p_nums = []
    # Lines with length less than or equal
    # to one which are the molecular orbital
    # number, their energies, and their occupation numbers
    leq_4_lines = []
    for i in range(3, len(lines)):
        tmp = lines[i].split()
        if len(tmp) < 4 and len(tmp) != 0 and 'Fermi' not in lines[i] and 'MO' not in lines[i]:
            leq_4_lines.append(i)
    # We only need for one part in the MOLog file
    start_l = leq_4_lines[2]
    end_l = leq_4_lines[3]
    for i in range(start_l, end_l):
        tmp = lines[i].split()
        try:
            if 's' in tmp[3]:
                # n is the principal quantum number
                n = int(tmp[3][0])
                p_nums.append(n)
                l_vals.append(0)
            if 'p' in tmp[3]:
                n = int(tmp[3][0])
                p_nums.append(n)
                l_vals.append(1)
            if 'd' in tmp[3]:
                n = int(tmp[3][0])
                p_nums.append(n)
                l_vals.append(2)
            if 'f' in tmp[3]:
                n = int(tmp[3][0])
                p_nums.append(n)
                l_vals.append(3)
            if 'g' in tmp[3]:
                n = int(tmp[3][0])
                p_nums.append(n)
                l_vals.append(4)
        except BaseException:
            pass
    # initializing the l_vals_all
    l_vals_all = []
    # Now we need to get rid of the repeated l_values
    # Below will do it all!
    for i in range(len(l_vals)):
        if i == 1:
            l_vals_all.append(l_vals[0])
        if i != 1 and i != (len(l_vals) - 1):
            if p_nums[i] != p_nums[i - 1]:
                l_vals_all.append(l_vals[i])
            if p_nums[i] == p_nums[i - 1] and l_vals[i] != l_vals[i - 1]:
                l_vals_all.append(l_vals[i])

    return l_vals_all


def cp2k_xtb_ot_inp(ot_inp_temp: str, traj_xyz_filename: str, step: int):
    """
    This function gets the xTB orbital transformation (OT) input template and the trajectrory xyz file name
    and makes a new input based on the time step. The aim of this input is to obtain a converged
    wfn RESTART file and use it for diagonalization so that we can print out the MOLog or molden files.

    Args:

        ot_inp_temp (string): The name of the OT input template.

        traj_xyz_filename (string): The name of the trajectory xyz file name.

        step (integer): The time step.

    Returns:

        None
    """

    file = open(ot_inp_temp)
    lines = file.readlines()
    file.close()

    read_trajectory_xyz_file(traj_xyz_filename, step)

    file = open('xtb_ot_step_%d.inp' % step, 'w')

    for i in range(len(lines)):
        keyword, _ = cp2k_keyword(lines[i])
        if keyword == 'PROJECT_NAME':
            file.write('PROJECT_NAME OT_%d\n' % step)
        elif keyword == 'COORD_FILE_NAME':
            file.write('COORD_FILE_NAME coord-%d.xyz\n' % step)
        elif keyword == 'WFN_RESTART_FILE_NAME':
            file.write('WFN_RESTART_FILE_NAME OT_%d-RESTART.wfn\n' % (step - 1))
        elif keyword == 'SCF_GUESS':
            file.write('SCF_GUESS RESTART\n')
        else:
            file.write(lines[i])

    file.close()


def cp2k_xtb_diag_inp(diag_inp_temp: str, step: int, wfn_restart_file=None, traj_xyz_filename=None):
    """
    This function gets the xTB diagonalization input template
    and makes a new input based on the time step. By default this input will
    use the wfn RESTART file name obtained from the OT calclulations.

    Args:

        diag_inp_temp (string): The name of the diagonalization input template.

        step (integer): The time step.

        wfn_restart_file (string): The wfn file the diagonalization restarts
                                   from. None keeps the OT-chain default,
                                   'OT_{step}-RESTART.wfn' (the same-step OT
                                   run's output) - OT-free workflows pass e.g.
                                   'Diag_{step-1}-RESTART.wfn' to chain the
                                   diagonalization runs directly (SCF_GUESS
                                   RESTART falls back to the atomic guess
                                   while the file does not exist yet - that
                                   is how the first step boots).

        traj_xyz_filename (string): When given, extract coord-{step}.xyz from
                                    this trajectory here. The two-stage flow
                                    leaves this None because cp2k_xtb_ot_inp
                                    already wrote the coord file - without the
                                    OT stage the diag generator must extract
                                    it itself.

    Returns:

        None
    """

    file = open(diag_inp_temp)
    lines = file.readlines()
    file.close()

    if wfn_restart_file is None:
        wfn_restart_file = 'OT_%d-RESTART.wfn' % step
    if traj_xyz_filename is not None:
        read_trajectory_xyz_file(traj_xyz_filename, step)

    file = open('xtb_diag_step_%d.inp' % step, 'w')

    stack = []      # the CP2K sections open at the line
    for i in range(len(lines)):
        keyword, _ = cp2k_keyword(lines[i])
        if keyword.startswith('&END'):
            if stack:
                stack.pop()
        elif keyword.startswith('&'):
            stack.append(keyword[1:])
        if keyword == 'PROJECT_NAME':
            file.write('PROJECT_NAME Diag_%d\n' % step)
        elif keyword == 'COORD_FILE_NAME':
            file.write('COORD_FILE_NAME coord-%d.xyz\n' % step)
        elif keyword == 'WFN_RESTART_FILE_NAME':
            file.write('WFN_RESTART_FILE_NAME %s\n' % wfn_restart_file)
        elif keyword == 'SCF_GUESS':
            file.write('SCF_GUESS RESTART\n')
        elif keyword == 'FILENAME' and stack and stack[-1] == 'MO_MOLDEN':
            file.write('FILENAME libra\n')      # step 2 reads Diag_{step}-libra-1_0.molden
        else:
            file.write(lines[i])

    file.close()


def run_cp2k_xtb(params):
    """
    This function is for running the CP2K for xTB inputs.

    Args:

        params (dictionary): A dictionary containing the following parameters

          * **cp2k_ot_input_template** (string): The CP2K OT input template file name.
            None (or absent) skips the OT stage entirely: the diagonalization run
            then restarts from the previous step's 'Diag_{step-1}-RESTART.wfn'
            (falling back to the atomic guess while that file does not exist yet,
            i.e. at the first step) and extracts the coordinates itself. The
            two-stage OT+diag flow is a density warm start the minimal-basis xTB
            SCF does not need - dropping it halves the CP2K launches per step.
            The diag template must then carry full standalone SCF settings
            (EPS_SCF, MAX_SCF, mixing if needed) rather than assume a converged
            restart.

          * **ot_first_call_only** (bool): with an OT template given, run the
            OT stage only where the diagonalization chain starts cold (the
            previous step's 'Diag_{step-1}-RESTART.wfn' does not exist - the
            first frame of a job slice) - warm frames skip straight to the
            chained diagonalization [default: False]

          * **cp2k_diag_input_template** (string): The CP2K diagonalization input template file name.

          * **trajectory_xyz_filename** (string): The trajectory xyz file name.

          * **step** (integer): The time step.

          * **cp2k_exe** (string): The full path to CP2K executable.

          * **nprocs** (integer): Number of processors (MPI ranks).
          * **omp_num_threads** (integer): OMP threads per rank [default: 1].
            nprocs=1 skips the MPI launcher - for hybrid runs (nprocs > 1 with
            omp_num_threads > 1) add binding flags to mpi_executable
            ("--map-by slot:PE=N" or "--bind-to none") - Open MPI's default
            bind-to-core pins each rank's OMP threads onto a single core.

    """

    print('**************** Running CP2K ****************')
    ot_input_template = params.get('cp2k_ot_input_template', None)
    # OT only where the SCF starts cold: with a warm diagonalization chain
    # (the previous step's restart exists) the OT warm start adds nothing
    if (ot_input_template is not None
            and params.get('ot_first_call_only', False)
            and os.path.exists('Diag_%d-RESTART.wfn' % (params['step'] - 1))):
        ot_input_template = None
    diag_input_template = params['cp2k_diag_input_template']
    trajectory_xyz_filename = params['trajectory_xyz_filename']
    step = params['step']
    cp2k_exe = params['cp2k_exe']
    mpi_executable = params['mpi_executable']
    nprocs = params['nprocs']
    # threads per MPI rank - without an explicit value many psmp builds default
    # to ALL cores per rank, oversubscribing the node for nprocs > 1
    omp = int(params.get('omp_num_threads', 1))

    if ot_input_template is not None:
        # Run OT - the diag run restarts from the same-step OT wfn (the
        # generator's default) and cp2k_xtb_ot_inp extracts coord-{step}.xyz
        print('Step', step, 'Computing the OT method wfn file...')
        cp2k_xtb_ot_inp(ot_input_template, trajectory_xyz_filename, step)
        t1 = time.time()
        before = wfn_restart_stamp(F'OT_{step}-RESTART.wfn', set_back=True)
        execute_cp2k(cp2k_exe, F'xtb_ot_step_{step}.inp', F'OUT-ot_{step}.log',
                     omp_num_threads=omp, mpi_executable=mpi_executable,
                     nprocs=nprocs)
        print('Done with OT wfn. Elapsed time:', time.time() - t1)
        if template_runs_scf(diag_input_template):
            refuse_stale_wfn_restart(F'OT_{step}-RESTART.wfn', before, ot_input_template,
                                     "the diagonalization of the same step restarts from it", "run_cp2k_xtb")
        diag_wfn_restart, diag_traj = None, None
    else:
        # OT-free: chain the diagonalization runs directly - SCF_GUESS RESTART
        # falls back to the atomic guess while the file does not exist yet
        # (the first step) - the same way the OT chain itself boots
        print('Step', step, 'No OT template - chaining diagonalization restarts')
        diag_wfn_restart = 'Diag_%d-RESTART.wfn' % (step - 1)
        diag_traj = trajectory_xyz_filename

    # Run diagonalization
    t1 = time.time()
    print('Computing the wfn file using diagonalization method...')
    cp2k_xtb_diag_inp(diag_input_template, step, diag_wfn_restart, diag_traj)
    before = wfn_restart_stamp(F'Diag_{step}-RESTART.wfn', set_back=True)
    execute_cp2k(cp2k_exe, F'xtb_diag_step_{step}.inp', F'OUT-diag_{step}.log',
                 omp_num_threads=omp, mpi_executable=mpi_executable,
                 nprocs=nprocs)
    print('Done with diagonalization. Elapsed time:', time.time() - t1)
    if template_writes_wfn_restart(diag_input_template):
        refuse_stale_wfn_restart(F'Diag_{step}-RESTART.wfn', before, diag_input_template,
                                 "the orbitals' read or the next step's diagonalization takes it", "run_cp2k_xtb")


def distribute_cp2k_libint_jobs(
        submit_template: str,
        run_python_file: str,
        istep: int,
        fstep: int,
        njobs: int,
        run_slurm: bool,
        submission_exe='sbatch'):
    """
    This function distributes the jobs to perform CP2K calculations and computing and saving the MO overlaps.

    Args:

        submit_template (string): The name of the submit template to submit a job.

        run_python_file (string): The name of the python file for running the run_cp2k_xtb_step2 function which
                                  contains the parameters.

        istep (integer): The initial step of the MD trajectory.

        fstep (integer): The final step of the MD trajectory, included.

        njobs (integer): The number of jobs.

        run_slurm (bool): The flag for running the computations either as bash or submitting through sbatch.

        submission_exe (string): The submission executable. For slurm envs, it is 'sbatch' and for pbs envs, it is 'qsub'.

    Return:
        None: but performs the action
    """

    file = open(run_python_file, 'r')
    lines = file.readlines()
    file.close()

    # nsteps_job = int((fstep-istep)/njobs)
    nsteps_job = np.linspace(istep, fstep, njobs + 1, endpoint=True, dtype=int).tolist()
    for njob in range(njobs):
        # istep_job = njob*nsteps_job+istep
        # fstep_job = (njob+1)*nsteps_job+istep+1
        istep_job = nsteps_job[njob]
        fstep_job = nsteps_job[njob + 1] + 1
        # if njob==(njobs-1):
        #    fstep_job = fstep

        print('Submitting job', njob + 1)
        print('Job', njob, 'istep', istep_job, 'fstep', fstep_job, 'nsteps', fstep_job - istep_job)

        if os.path.exists('job%d' % (njob + 1)):
            data_io.remove_trees('job%d' % (njob + 1))
        os.makedirs('job%d' % (njob + 1), exist_ok=True)
        os.chdir('job%d' % (njob + 1))
        shutil.copy('../%s' % submit_template, submit_template)
        file = open('run.py', 'w')

        for i in range(len(lines)):
            if 'istep' in lines[i]:
                file.write("params['istep'] = %d\n" % istep_job)
            elif 'fstep' in lines[i]:
                file.write("params['fstep'] = %d\n" % fstep_job)
            else:
                file.write(lines[i])
        file.close()
        if run_slurm:
            os.system('%s %s' % (submission_exe, submit_template))
        else:
            # Just in case you want to use a bash file and not submitting
            os.system('sh %s' % submit_template)
        print('Submitted job', njob)
        os.chdir('../')
        # run_cp2k_xtb_step2(params)


def cp2k_find_excitation_energies(filename):
    """
    This function finds and extracts excitation energies and oscillator strengths
    from the .log files of the TD-DFPT calculations in CP2k

    Args:
        file ( string ): name of the file to read

    Returns:
        (list, list):

           * the first list contains the energies of excited states
           * the second list contains the oscillator strengths

    """

    f = open(filename, "r")
    A = f.readlines()
    f.close()

    E, F = [], []
    for a in A:
        tmp = a.split()

        if len(tmp) == 7:
            if tmp[0] == "TDDFPT|":
                istate = int(float(tmp[1]))
                e = float(tmp[2])
                f = float(tmp[6])

                E.append(e)
                F.append(f)

    return E, F
    
    
def parse_spectrum_data_from_log(file_path):
    """Parse energy levels and intensities from a CP2K log file.

    Args:
        file_path (str): Path to the log file.

    Returns:
        tuple: Arrays of energy levels and intensities.
    """
    energy_levels, intensities = [], []
    with open(file_path, 'r') as file:
        for line in file:
            if line.startswith(' TDDFPT|') and len(line.split()) >= 7:
                parts = line.split()
                try:
                    energy_levels.append(float(parts[2]))
                    intensities.append(float(parts[-1]))
                except ValueError:
                    continue
    return np.array(energy_levels), np.array(intensities)



def gaussian_function(a, mu, sigma, num_points, x_min, x_max):
    """
    This function computes the value of a Gaussian function for a set of points.
    Args:
        a (float): The prefactor
        mu (float): The average value, \\mu
        sigma (float): The standard deviation, \\sigma
        num_points (integer): The number of points in the grid
        x_min (float): The minimum value of x in the grid
        x_max (float): The maximum value of x in the grid
    Returns:
        x (nparray): The grid
        gaussian_fun (nparray): The computed values of Gaussian function in the grid points, x.
    """
    pre_fact = (a / sigma) / (np.sqrt(2 * np.pi))
    x = np.linspace(x_min, x_max, num_points)
    x_input = np.array((-1 / 2) / (np.square(sigma)) * np.square(x - mu))
    gaussian_fun = pre_fact * np.exp(x_input)

    return x, gaussian_fun


def gaussian_function_vector(a_vec, mu_vec, sigma, num_points, x_min, x_max):
    """
    This function computes the Gaussian function for a set of grid sets using `gaussian_function` and sums them together.
    Args:
        a_vec (list): A list containing the values of prefactors
        mu_vec (list): A list containing the values of averages
        sigma (float): The standard deviation
        num_points (integer): The number of points in the grid
        x_min (float): The minimum value of x in the grid
        x_max (float): The maximum value of x in the grid
    Returns:
        x (nparray): The grid
        sum_vec (nparray): The summed values of the Gaussian functions for grids.
    """
    for i in range(len(a_vec)):
        if i == 0:
            sum_vec = np.zeros(num_points)
        x, conv_vec = gaussian_function(a_vec[i], mu_vec[i], sigma, num_points, x_min, x_max)
        sum_vec += conv_vec
    return x, sum_vec


def _cp2k_pdos_block(filename, header, data):
    """One projected-DOS table (a header and its rows) in the canonical form of read_cp2k_pdos_blocks."""
    first = header[0]
    m = re.search(r"Projected DOS for (.*?),?\s+at iteration step i\s*=\s*(\d+)", first)
    label = m.group(1).strip().rstrip(",") if m else first.lstrip("# ").strip()
    step = int(m.group(2)) if m else 0
    columns = header[-1].replace("#", " ").split()
    if not columns or columns[0] != "MO":
        raise ValueError(F"{filename}: not a per-MO projected-DOS table (the broadened DOS curves of CP2K 2026 "
                         F"have no MO column) - read the .pdos_raw file")
    e_fermi, e_homo, zero = None, None, "ABSOLUTE"
    for h in header[:-1]:
        m = re.search(r"E\(Fermi\)\s*=\s*(\S+)\s*a\.u\.", h)
        if m:
            e_fermi = float(m.group(1))
        m = re.search(r"E\(HOCO\)\s*=\s*(\S+)\s*a\.u\.", h)
        if m:
            e_homo = float(m.group(1))
        m = re.search(r"Energy zero:\s*(.*)$", h)
        if m:
            zero = m.group(1).strip()
    occ = columns.index("Occupation")
    unit = 1.0
    layout = "cp2k_2025"
    if columns[1].startswith("Energy["):
        layout = "cp2k_2026_raw"
        if "eV" in columns[1]:
            unit = 1.0 / units.au2ev
    components = columns[occ + 1:]
    has_total = bool(components) and components[0] == "Total"
    if has_total:
        components = components[1:]
    data = np.atleast_2d(np.asarray(data, dtype=float))
    energies = data[:, 1] * unit
    shift = 0.0
    if "HOCO" in zero:
        if e_homo is None:
            raise ValueError(F"{filename}: the energy zero is the HOCO but the header has no E(HOCO)")
        shift = e_homo
    elif "FERMI" in zero:
        if e_fermi is None:
            raise ValueError(F"{filename}: the energy zero is the Fermi level but the header has no E(Fermi)")
        shift = e_fermi
    first_comp = 3 + (1 if has_total else 0)
    projections = data[:, first_comp:]
    if components == ["LDOS"] and projections.shape[1] == 2:
        # the real-space LDOS table of CP2K 2026 (qs_pdos.F): four labels over five columns, the fifth the LDOS
        # scaled by the number of grid points - a duplicate the header does not label
        projections = projections[:, :1]
    if projections.shape[1] != len(components):
        raise ValueError(F"{filename}: {projections.shape[1]} projection columns under {len(components)} labels "
                         F"{components}")
    total = data[:, 3] if has_total else projections.sum(axis=1)
    return {"step": step, "label": label, "e_fermi": e_fermi, "e_homo": e_homo, "energy_zero": zero,
            "energies": energies + shift, "occupations": data[:, 2], "total": total,
            "projections": projections, "components": components, "layout": layout}


def read_cp2k_pdos_blocks(filename):
    """
    The per-MO projected-DOS tables of one CP2K PDOS file, one block per iteration stored in the file, in
    either layout:

      * CP2K <= 2025 (.pdos): "# Projected DOS for ... at iteration step i = N, E(Fermi) = x a.u." then
        "# MO Eigenvalue [a.u.] Occupation <components>", absolute eigenvalues, several blocks with APPEND
      * CP2K 2026 (.pdos_raw): "# Projected DOS for ... at iteration step i = N", "# E(Fermi) = x a.u. = y eV",
        "# E(HOCO) = x a.u. = y eV", "# Energy zero: ABSOLUTE | FERMI | HOCO | AUTO -> ...", then
        "# MO Energy[a.u.|eV] Occupation Total <components>" with the energies relative to that zero

    The broadened .pdos and .dos curves of CP2K 2026 carry no MO column and are refused.

    Args:
        filename (str): the .pdos or .pdos_raw file

    Returns:
        list of dicts, one per block: step (int), label (str, "atomic kind C" or "list 1 of 6 atoms"),
        e_fermi (a.u. or None), e_homo (a.u. or None), energy_zero (str), energies (absolute, a.u.),
        occupations, total (the sum of the components), projections (nmo x ncomp), components (the labels,
        "s", "py", ... or "s", "p", ... without COMPONENTS), layout ("cp2k_2025" or "cp2k_2026_raw")
    """
    with open(filename) as f:
        lines = f.read().splitlines()
    blocks = []
    i, n = 0, len(lines)
    while i < n:
        stripped = lines[i].strip()
        if not stripped.startswith("#"):
            i += 1
            continue
        header = []
        while i < n and lines[i].strip().startswith("#"):
            header.append(lines[i].strip())
            i += 1
        rows = []
        first_row = i
        # the rows run to the next header or the end of the file - a blank line inside the table ends nothing
        while i < n and not lines[i].strip().startswith("#"):
            if lines[i].strip():
                rows.append([float(x) for x in lines[i].split()])
            i += 1
        if not rows:
            raise ValueError(F"{filename}: the header block ending at line {first_row} has no data rows")
        blocks.append(_cp2k_pdos_block(filename, header, rows))
    if not blocks:
        raise ValueError(F"{filename}: no projected-DOS table found")
    return blocks


def read_cp2k_pdos(filename, block=-1):
    """One block of read_cp2k_pdos_blocks: the last table stored in the file by default (block -1), or the table of
    that index (IndexError past the end). One pass over the file that keeps the lines of one table at a time and
    parses the wanted one - an appended .pdos of a long run holds hundreds of tables and the caller wants one
    (the tables before it are dropped as they close). Another negative index goes through
    read_cp2k_pdos_blocks."""
    if block < -1:
        return read_cp2k_pdos_blocks(filename)[block]
    header, rows, kept, nblocks, in_header, first_row = [], [], None, 0, False, 0

    def close_block():
        nonlocal kept, nblocks
        if not rows:
            raise ValueError(F"{filename}: the header block ending at line {first_row} has no data rows")
        if block < 0 or nblocks == block:
            kept = (header, rows)
        nblocks += 1

    with open(filename) as f:
        for i, line in enumerate(f):
            stripped = line.strip()
            if stripped.startswith("#"):
                if not in_header and header:
                    close_block()
                    if block >= 0 and kept is not None:
                        break
                    header, rows = [], []
                in_header = True
                header.append(stripped)
            else:
                if in_header:
                    first_row = i
                in_header = False
                if header and stripped:
                    rows.append(stripped)
        else:
            if header:
                close_block()
    if nblocks == 0:
        raise ValueError(F"{filename}: no projected-DOS table found")
    if kept is None:
        raise IndexError(F"{filename} holds {nblocks} block(s), block {block} is out of range")
    hdr, rws = kept
    return _cp2k_pdos_block(filename, hdr, [[float(x) for x in r.split()] for r in rws])


def _cp2k_pdos_is_table(filename):
    """Whether the file holds per-MO projected-DOS tables (a column header starting with MO)."""
    with open(filename) as f:
        for _ in range(12):
            line = f.readline()
            if not line:
                break
            tokens = line.replace("#", " ").split()
            if line.strip().startswith("#") and tokens and tokens[0] == "MO":
                return True
    return False


def find_cp2k_pdos_files(directory, core="*"):
    """
    The per-MO projected-DOS files of a directory whose names match `core` (a glob without the extension,
    e.g. "*k1*" or "*ALPHA*k2*"): the .pdos_raw files of CP2K 2026 and the .pdos files that hold per-MO
    tables - both generations of a directory (a trajectory continued across a CP2K upgrade), the broadened
    .pdos curves of CP2K 2026 skipped.
    """
    raw = sorted(glob.glob(os.path.join(directory, F"{core}.pdos_raw")))
    tables = [f for f in sorted(glob.glob(os.path.join(directory, F"{core}.pdos"))) if _cp2k_pdos_is_table(f)]
    return raw + tables


# the m-resolved component labels of CP2K's PDOS prints (COMPONENTS), the layout the column numbering 3 = s,
# 4 = py, ... of orbitals_cols / angular_momentum_cols assumes
M_RESOLVED_COMPONENTS = (["s", "py", "pz", "px"] + [F"d{m:+d}" if m else "d0" for m in range(-2, 3)]
                         + [F"f{m:+d}" if m else "f0" for m in range(-3, 4)]
                         + [F"g{m:+d}" if m else "g0" for m in range(-4, 5)])


def cp2k_pdos_component_columns(block, cols):
    """
    The projection columns of a block addressed in the column numbering of the CP2K <= 2025 files (3 = the
    first component, 4 the second, ...), the numbering the orbitals_cols / angular_momentum_cols parameters
    use - the same components of either layout. The numbering is that of the m-resolved components (s, py, pz, px,
    d-2 ... d+2, f-3 ... f+3, g-4 ... g+4): a file whose components are another set - a run printed without
    COMPONENTS carries s, p, d as three columns - is refused, since a group summed over the columns that happen to
    exist would mislabel the projections (p plus d under "p"). Columns of that layout beyond the file's components
    (the d group of an element without d functions) are absent and dropped.
    """
    components = list(block["components"])
    ncomp = block["projections"].shape[1]
    if len(components) > 1 and components != M_RESOLVED_COMPONENTS[:len(components)]:
        raise ValueError(F"the file's components {components} are not the m-resolved layout the column numbering "
                         F"assumes ({M_RESOLVED_COMPONENTS[:4]} ...) - a run printed without COMPONENTS carries s, p, "
                         F"d as three columns - print it with COMPONENTS")
    return [c - 3 for c in cols if 3 <= c < 3 + ncomp]


def collect_pdos_files(destination):
    """Move the DOS prints of the working directory into `destination`: the .pdos files, the .pdos_raw files
    (CP2K 2026 writes the per-MO projections there and broadened curves to .pdos) and the .dos files."""
    os.makedirs(destination, exist_ok=True)
    # files by extension - "*pdos" also matched a destination folder named like data-pdos and moved it into itself
    for f in sorted(glob.glob("*.pdos") + glob.glob("*.pdos_raw") + glob.glob("*.dos")):
        if os.path.isfile(f):
            shutil.move(f, os.path.join(destination, os.path.basename(f)))


def collect_inp_files(step, destination):
    """Move the CP2K inputs step 2 generated for `step` into `destination`: the xTB OT and diagonalization inputs and the
    DFT diagonalization input, whichever exist."""
    os.makedirs(destination, exist_ok=True)
    for f in (F"xtb_ot_step_{step}.inp", F"xtb_diag_step_{step}.inp", F"Diag_libra-{step}.inp"):
        if os.path.isfile(f):
            shutil.move(f, os.path.join(destination, f))


def collect_xyz_files(step, destination):
    """Move the coordinate file step 2 extracted for `step` (coord-{step}.xyz) into `destination`."""
    os.makedirs(destination, exist_ok=True)
    f = F"coord-{step}.xyz"
    if os.path.isfile(f):
        shutil.move(f, os.path.join(destination, f))


def collect_log_files(step, destination):
    """Move the CP2K logs step 2 wrote for `step` into `destination`: the xTB OT and diagonalization logs and the DFT
    diagonalization log, whichever exist - called as the step ends, so a run stopped early leaves its logs collected"""
    for f in (F"OUT-ot_{step}.log", F"OUT-diag_{step}.log", F"step_{step}.log"):
        if os.path.isfile(f):
            shutil.move(f, os.path.join(destination, f))


def collect_image_files(step, destination, image_format):
    """Move the orbital images step 2 rendered for `step` (Diag_libra-{step}-*.<format> and Diag_{step}-*.<format>) into
    `destination`"""
    ext = image_format.lower()
    for f in sorted(glob.glob(F"Diag_libra-{step}-*.{ext}") + glob.glob(F"Diag_{step}-*.{ext}")):
        if os.path.isfile(f):
            shutil.move(f, os.path.join(destination, os.path.basename(f)))


def remove_cube_files(step):
    """Remove the cube files CP2K printed for `step` (Diag_libra-{step}-WFN_*.cube and Diag_{step}-WFN_*.cube) once their
    images are rendered"""
    for f in glob.glob(F"Diag_libra-{step}-WFN_*.cube") + glob.glob(F"Diag_{step}-WFN_*.cube"):
        if os.path.isfile(f):
            os.remove(f)


def aux_pdos(
        c1,
        atoms,
        pdos_files,
        margin,
        homo_occ,
        orbitals_cols,
        sigma,
        npoints,
        ave_pdos_convolved_all,
        orbitals,
        labels):
    """
    c1 - index of the atom kinds
    atoms - the
    pdos_files (list of strings): names of the files containing pdos data (.pdos of CP2K <= 2025 or .pdos_raw of
        CP2K 2026, read by read_cp2k_pdos - the last block of each file)
    shift (double): the amount of "padding" around the minimal and maximal values of the energy scale [units: eV]
    homo_occ (double): occupancy of the HOMO: 2 - for non-polarized, 1 - for polarized
    orbital_cols (list of lists of integers): integers that define which columns correspond to which types of orbitals
        (the column numbering of the CP2K <= 2025 files: 3 = the first component)
    sigma (double): broadening of the pDOS
    npoints (int): how many points to use to compte the convolved pDOS

    """

    blocks = [read_cp2k_pdos(pdos_file) for pdos_file in pdos_files]
    cnt = len(blocks)
    energies = sum(b["energies"] for b in blocks) / cnt * units.au2ev
    occupations = sum(b["occupations"] for b in blocks) / cnt
    projections = sum(b["projections"] for b in blocks) / cnt

    e_min = np.min(energies) - margin
    e_max = np.max(energies) + margin
    homo_level = np.max(np.where(occupations == homo_occ))
    homo_energy = energies[homo_level]
    # labels = []

    for c3, orbital_cols in enumerate(orbitals_cols):
        cols = cp2k_pdos_component_columns(blocks[0], orbital_cols)
        if not cols:
            continue
        sum_pdos_ave = np.sum(projections[:, cols], axis=1)
        ave_energy_grid, ave_pdos_convolved = gaussian_function_vector(
            sum_pdos_ave, energies, sigma, npoints, e_min, e_max)
        ave_pdos_convolved_all.append(ave_pdos_convolved)
        pdos_label = F"{atoms[1][c1]}, {orbitals[c3]}"
        labels.append(pdos_label)

    return ave_energy_grid, homo_energy, ave_pdos_convolved_all, labels


# the keys pdos reads from its params dict (its defaults and critical keys included) - refused at the entry
PDOS_KEYS = frozenset((
    "atoms", "is_spin_polarized", "npoints", "orbitals", "orbitals_cols", "path_to_all_pdos", "shift", "sigma"
))


def pdos(params):
    """
    This function computes the weighted pdos for a set of CP2K pdos files.
    Args:
        params (dict):
            * path_to_all_pdos (str): The full path to the pdos files produced by CP2K
            * atoms (list): This list contains the atom types number and names in a separate list.
                            CP2K produces the pdos files in *k{i}*.pdos files where `i` is the atom type number
                            (*k{i}*.pdos_raw for CP2K 2026, taken first when present).
                            e.g.: [ [1,2] , ['Ti', 'O'] ]
            * orbitals (list): A list containing the atomic angular momentum.
            * orbital_cols (list): The columns for specific angular momentum as in `orbitals`
                            e.g. For orbitals of ['s', 'p',        'd',         'f']
                                 [                [3], range(4,7), range(7,12), range(12,19)  ]
            * npoints (integer): The number of grid points for convolution with Gaussian functions.
            * sigma (float): The standard deviation value
            * shift (float): The amount of shifting the grid from the minimum and maximum energy values.
            * is_spin_polarized (int): 0 - non-spin-polarized, 1 - spin-polarized
    Returns:
        ave_energy_grid (nparray): The average energy grid for all pdos files
        homo_energy (float): The value of HOMO energy in eV
        ave_pdos_convolved_all (li st): The list containing all the values
        labels (lis t): A list containing the labels of the orbital resolved pdos
                       `ave_pdos_convolved_all` is sorted based on the labels in this list
        ave_pdos_convolved_total (nparray): The total density of states
    """
    # Critical parameters
    critical_params = ["path_to_all_pdos", "atoms"]
    # Default parameters
    default_params = {"orbitals_cols": [[3], range(4, 7), range(7, 12), range(12, 19)],
                      "orbitals": ['s', 'p', 'd', 'f'],
                      "sigma": 0.05, "shift": 2.0, "npoints": 2000, "is_spin_polarized": 0
                      }
    # Check input
    refuse_unknown_keys(params, PDOS_KEYS, "cp2k.methods.pdos", "params", "pdos does not read")
    comn.check_input(params, default_params, critical_params)

    path_to_all_pdos = params['path_to_all_pdos']
    atoms = params['atoms']
    orbitals_cols = params['orbitals_cols']
    orbitals = params['orbitals']
    npoints = params['npoints']
    sigma = params['sigma']
    shift = params['shift']
    is_spin_polarized = params["is_spin_polarized"]

    if is_spin_polarized == 0:  # non-polarized case
        homo_occ = 2.0
        labels = []
        ave_pdos_convolved_all = []

        for c1, i in enumerate(atoms[0]):
            # Finding all the pdos files
            pdos_files = find_cp2k_pdos_files(path_to_all_pdos, F'*k{i}*')

            ave_energy_grid, homo_energy, ave_pdos_convolved_all, labels = aux_pdos(
                c1, atoms, pdos_files, shift, homo_occ, orbitals_cols, sigma, npoints, ave_pdos_convolved_all, orbitals, labels)

            """
            # Finding all the pdos files
            pdos_files = glob.glob(path_to_all_pdos+F'/*k{i}*.pdos')
            pdos_ave = np.zeros(np.loadtxt(pdos_files[0]).shape)

            cnt = len(pdos_files)
            for c2, pdos_file in enumerate(pdos_files):
                pdos_mat = np.loadtxt(pdos_file)
                if c2==0:
                    pdos_ave = np.zeros(pdos_mat.shape)
                pdos_ave += pdos_mat
            pdos_ave /= cnt
            pdos_ave[:,1] *= units.au2ev
            e_min = np.min(pdos_ave[:,1])-shift
            e_max = np.max(pdos_ave[:,1])+shift
            homo_level = np.max(np.where(pdos_ave[:,2]==2.0))
            homo_energy = pdos_ave[:,1][homo_level]
            for c3, orbital_cols in enumerate(orbitals_cols):
                try:
                    sum_pdos_ave = np.sum(pdos_ave[:,orbital_cols],axis=1)
                    ave_energy_grid, ave_pdos_convolved = gaussian_function_vector(sum_pdos_ave, pdos_ave[:,1], sigma,
                                                                                   npoints, e_min, e_max)
                    ave_pdos_convolved_all.append(ave_pdos_convolved)
                    pdos_label = atoms[1][c1]+F', {orbitals[c3]}'
                    labels.append(pdos_label)
                except:
                    pass
            """

        ave_pdos_convolved_all = np.array(ave_pdos_convolved_all)
        ave_pdos_convolved_total = np.sum(ave_pdos_convolved_all, axis=0)

        return ave_energy_grid, homo_energy, ave_pdos_convolved_all, labels, ave_pdos_convolved_total

    else:  # spin-polarized case
        homo_occ = 1.0

        labels_alp, labels_bet = [], []
        ave_pdos_convolved_all_alp, ave_pdos_convolved_all_bet = [], []

        for c1, i in enumerate(atoms[0]):
            # Finding all the pdos files
            pdos_files_alp = find_cp2k_pdos_files(path_to_all_pdos, F'*ALPHA*k{i}*')
            pdos_files_bet = find_cp2k_pdos_files(path_to_all_pdos, F'*BETA*k{i}*')

            ave_energy_grid_alp, homo_energy_alp, ave_pdos_convolved_all_alp, labels_alp = aux_pdos(
                c1, atoms, pdos_files_alp, shift, homo_occ, orbitals_cols, sigma, npoints, ave_pdos_convolved_all_alp, orbitals, labels_alp)

            ave_energy_grid_bet, homo_energy_bet, ave_pdos_convolved_all_bet, labels_bet = aux_pdos(
                c1, atoms, pdos_files_bet, shift, homo_occ, orbitals_cols, sigma, npoints, ave_pdos_convolved_all_bet, orbitals, labels_bet)

        ave_pdos_convolved_all_alp = np.array(ave_pdos_convolved_all_alp)
        ave_pdos_convolved_total_alp = np.sum(ave_pdos_convolved_all_alp, axis=0)

        ave_pdos_convolved_all_bet = np.array(ave_pdos_convolved_all_bet)
        ave_pdos_convolved_total_bet = np.sum(ave_pdos_convolved_all_bet, axis=0)

        return ave_energy_grid_alp, homo_energy_alp, ave_pdos_convolved_all_alp, labels_alp, ave_pdos_convolved_total_alp, \
            ave_energy_grid_bet, homo_energy_bet, ave_pdos_convolved_all_bet, labels_bet, ave_pdos_convolved_total_bet


# the keys exc_analysis reads from its params dict (its defaults and critical keys included) - refused at the entry
EXC_ANALYSIS_KEYS = frozenset((
    "ci_read_drops", "ci_threshold", "isUKS", "logfile_name", "nsds", "number_of_states", "orbital_space", "path_to_logfiles",
    "tolerance"
))


def exc_analysis(params):
    """
    This function computes the average configuration interaction coefficients for excited states (originally written by Brendan Smith).
    Args:
        params (dict):
            * path_to_logfiles (string): The full path to all logfiles
            * number_of_states (integer): The number of excited states appeared in the excitation analysis of CP2K outputs
            * tolerance (float): the tolerance value for CI coefficients
            * nsds (integer): The number of SDs to be considered for plotting
            * isUKS (integer): A flag for considering restricted or unrestricted spin calculations:
                               - 0 : No UKS
                               - 1 : With UKS
    Returns:
        coeffs_avg (list): The average CI coefficients
        coeffs_error (list): The error bars for average CI coefficients
    """
    # Critical parameters
    critical_params = ["path_to_logfiles", "number_of_states"]
    # Default parameters
    default_params = {"isUKS": 0, "ci_threshold": 0.01, "nsds": 2}
    # Check input
    refuse_tolerance_key(params)
    refuse_unknown_keys(params, EXC_ANALYSIS_KEYS, "cp2k.methods.exc_analysis", "params", "exc_analysis and the tddfpt reader it calls do not read")
    comn.check_input(params, default_params, critical_params)

    path_to_logfiles = params['path_to_logfiles']
    nsds = params['nsds']
    nstates = params['number_of_states']

    logfiles = glob.glob(F"{path_to_logfiles}/*.log")
    params.update({'logfile_name': ''})

    ci_coeffs = []
    for logfile in logfiles:
        params.update({"logfile_name": logfile})
        info, data = read_cp2k_tddfpt_log_file(restrict(params, READ_TDDFPT_LOG_KEYS))
        excitation_energies, ci_basis_raw, ci_coefficients_raw_unnorm, spin_components = data[0], data[1], data[2], data[3]

        ci_coefficients_raw_norm = step2_many_body.normalize_ci_coefficients(ci_coefficients_raw_unnorm)

        for j in range(len(ci_coefficients_raw_norm)):
            for k in range(len(ci_coefficients_raw_norm[j])):
                ci_coefficients_raw_norm[j][k] = ci_coefficients_raw_norm[j][k]**2
        ci_coeffs.append(ci_coefficients_raw_norm)

    nsteps = len(ci_coeffs)

    coeffs = []
    coeffs_avg = []
    coeffs_error = []

    for state in range(nstates):
        coeffs.append([])
        coeffs_avg.append([])
        coeffs_error.append([])

        for sd in range(nsds):

            coeffs[state].append([])
            coeffs_avg[state].append([])
            coeffs_error[state].append([])

            for step in range(nsteps):
                if len(ci_coeffs[step][state]) < nsds and sd > len(ci_coeffs[step][state]) - 1:
                    coeffs[state][sd].append(0.0)
                else:
                    coeffs[state][sd].append(ci_coeffs[step][state][sd])

            mb_coeff_avg, mb_coeff_std = data_stat.scalar_stat(coeffs[state][sd])
            coeffs_avg[state][sd].append(mb_coeff_avg)
            coeffs_error[state][sd].append(1.96 * mb_coeff_std / np.sqrt(nsteps))

    return coeffs_avg, coeffs_error


# the keys extract_energies_sparse reads from its params dict (its defaults and critical keys included) - refused at the entry
EXTRACT_ENERGIES_SPARSE_KEYS = frozenset((
    "dt", "fstep", "istep", "path_to_energy_files", "prefix", "suffix"
))


def extract_energies_sparse(params):
    """
    This function extract the energies vs time data from scipy.sparse files
    Args:
        params (dict):
            * path_to_energy_files (string): The full path to sparse energy files
            * dt (float): The time step
            * prefix (string): The prefix of the files
            * suffix (string): The suffix of the files
            * istep (integer): The first step read
            * fstep (integer): One past the last step - the steps istep .. fstep-1 are read
    Returns:
        md_time (nparray): Contains the md time and can be used for plotting
        energies (nparray): The energies of each state
    """
    critical_params = ["path_to_energy_files"]
    # Default parameters
    default_params = {"dt": 1.0, "prefix": "Hvib_sd_", "suffix": "_re", "istep": 0, "fstep": 5}
    # Check input
    refuse_unknown_keys(params, EXTRACT_ENERGIES_SPARSE_KEYS, "cp2k.methods.extract_energies_sparse", "params", "extract_energies_sparse does not read")
    comn.check_input(params, default_params, critical_params)

    path_to_energy_files = params['path_to_energy_files']
    dt = params['dt']
    prefix = params['prefix']
    suffix = params['suffix']
    istep = params['istep']
    fstep = params['fstep']

    energies = []
    for step in range(istep, fstep):
        file = F'{path_to_energy_files}/{prefix}{step}{suffix}.npz'
        energies.append(np.diag(sp.load_npz(file).todense().real))
    energies = np.array(energies)
    md_time = np.arange(0, energies.shape[0] * dt, dt)

    return md_time, energies


def read_wfn_file(filename):
    """
    This function reads the data stored in wfn files produced by CP2K.
    These data are stored in this format (from the cp2k/src/qs_mo_io.F file):

    From the subroutine 'write_mo_set_low':
    ### ==================================================
    WRITE (ires) natom, nspin, nao, nset_max, nshell_max
    WRITE (ires) nset_info
    WRITE (ires) nshell_info
    WRITE (ires) nso_info

    DO ispin = 1, nspin
         nmo = mo_array(ispin)%nmo
         IF ((ires > 0) .AND. (nmo > 0)) THEN
            WRITE (ires) nmo, &
               mo_array(ispin)%homo, &
               mo_array(ispin)%lfomo, &
               mo_array(ispin)%nelectron
            WRITE (ires) mo_array(ispin)%eigenvalues(1:nmo), &
               mo_array(ispin)%occupation_numbers(1:nmo)
         END IF
         IF (PRESENT(rt_mos)) THEN
            DO imat = 2*ispin - 1, 2*ispin
               CALL cp_fm_write_unformatted(rt_mos(imat), ires)
            END DO
         ELSE
            CALL cp_fm_write_unformatted(mo_array(ispin)%mo_coeff, ires)
         END IF
      END DO
    ### ==================================================
    SUMMARY:
    natom, nspin, nao, nset_max, nshell_max, nset_info, nshell_info, nso_info
    for ispin in range(nspins):
        nmo, homo, lfomo, nelectron, (eigenvalues(1:nmo), occupation_numbers(1:nmo)), mo_coeff

    Args:
        filename (string): The name of the wfn file

    Returns:
        basis_data (list): A list that contains the basis set data
        spin_data (list): A list containing the alpha and beta spin data
        eigen_vals_and_occ_nums (list): A list that contains the energies and occupation numbers.
    """
    wfn_file = io.FortranFile(filename, 'r')
    basis_data = []
    natom, nspin, nao, nset_max, nshell_max = wfn_file.read_ints()
    nset_info = wfn_file.read_ints()
    nshell_info = wfn_file.read_ints()
    nso_info = wfn_file.read_ints()
    basis_data.append(natom)
    basis_data.append(nspin)
    basis_data.append(nao)
    basis_data.append(nset_max)
    basis_data.append(nshell_max)
    basis_data.append(nset_info)
    basis_data.append(nshell_info)
    basis_data.append(nso_info)
    spin_data = []
    eigen_vals_and_occ_nums = []
    mo_coeffs = []
    for spin in range(nspin):
        spin_tmp = []
        nmo, homo, lfomo, nelectron = wfn_file.read_ints()
        spin_tmp.append(nmo)
        spin_tmp.append(homo)
        spin_tmp.append(lfomo)
        spin_tmp.append(nelectron)
        spin_data.append(spin_tmp)
        eigen_val_and_occ_num = wfn_file.read_reals(dtype=np.float64)
        eigen_vals_and_occ_nums.append(eigen_val_and_occ_num)
        mo_coeff = []
        for mo in range(nmo):
            coeffs = wfn_file.read_reals()
            mo_coeff.append(coeffs)
        mo_coeffs.append(mo_coeff)
    wfn_file.close()
    return basis_data, spin_data, eigen_vals_and_occ_nums, mo_coeffs


def write_wfn_file(filename, basis_data, spin_data, eigen_vals_and_occ_nums, mo_coeffs):
    """
    This function writes a set of data including basis sets, spin data, eigenvalues and occupation numbers, and
    MO coefficients into a binary file (wfn) readable by CP2K.
    Args:
        filename (string): The name of the output wfn file.
        basis_data (list): A list that contains the basis set data
        spin_data (list): A list containing the alpha and beta spin data
        eigen_vals_and_occ_nums (list): A list that contains the energies and occupation numbers.
        mo_coeffs (numpy array): The numpy array that contains the MO coefficients.
    Returns:
        None
    """
    wfn_file = io.FortranFile(filename, 'w')
    natom = basis_data[0]
    nspin = basis_data[1]
    nao = basis_data[2]
    nset_max = basis_data[3]
    nshell_max = basis_data[4]
    nset_info = basis_data[5]
    nshell_info = basis_data[6]
    nso_info = basis_data[7]
    wfn_file.write_record(natom, nspin, nao, nset_max, nshell_max)
    wfn_file.write_record(nset_info)
    wfn_file.write_record(nshell_info)
    wfn_file.write_record(nso_info)
    for spin in range(nspin):
        wfn_file.write_record(spin_data[spin][0], spin_data[spin][1], spin_data[spin][2], spin_data[spin][3])
        nmo = spin_data[spin][0]
        wfn_file.write_record(eigen_vals_and_occ_nums[spin])  # , dtype=np.float32)
        # zero_eig_occ = np.zeros(eigen_vals_and_occ_nums[spin].shape)
        # wfn_file.write_record(zero_eig_occ)#, dtype=np.float32)
        for mo in range(nmo):
            wfn_file.write_record(mo_coeffs[spin][mo])
            # zero_coeffs = np.random.random(mo_coeffs[spin][mo].shape)
            # wfn_file.write_record(zero_coeffs)
    wfn_file.close()


def compute_energies_coeffs(ks_mat, overlap):
    """
    This function solves the general eigenvalue problem described above using a Cholesky decomposition
    of the overlap matrix. The eigenvalues are sorted.
    More information: https://doi.org/10.1016/j.cpc.2004.12.014
    Args:
        ks_mat (numpy array): The Kohn-Sham matrix
        overlap (numpy array): The atomic orbital overlap matrix
    Returns:
        eigenvalues (numpy array): The energies (eigenvalues)
        eigenvectors (numpy array): The MO coefficients
    """
    # Cholesky decomposition of the overlap matrix
    U = np.linalg.cholesky(overlap).T
    # One ca also use the following as well but it is computationally more demanding
    # U = scipy.linalg.fractional_matrix_power(S, 0.5)
    U_inv = np.linalg.inv(U)
    UT_inv = np.linalg.inv(U.T)
    K_prime = np.linalg.multi_dot([UT_inv, ks_mat, U_inv])
    # the symmetric solver: eig leaves (near-)degenerate subspaces
    # non-orthogonal, breaking V S V^T = I downstream
    eigenvalues, eigenvectors = np.linalg.eigh(K_prime)
    # Transform back the coefficients
    eigenvectors = np.dot(U_inv, eigenvectors)
    sorted_indices = np.argsort(eigenvalues)
    eigenvectors = eigenvectors[:, sorted_indices].T

    return eigenvalues[sorted_indices], eigenvectors


def compute_energies_coeffs_scipy(ks_mat, overlap):
    """
    This function solves the general eigenvalue problem described above using a Cholesky decomposition
    of the overlap matrix. The eigenvalues are sorted.
    More information: https://doi.org/10.1016/j.cpc.2004.12.014
    Args:
        ks_mat (numpy array): The Kohn-Sham matrix
        overlap (numpy array): The atomic orbital overlap matrix
    Returns:
        eigenvalues (numpy array): The energies (eigenvalues)
        eigenvectors (numpy array): The MO coefficients
    """
    # Cholesky decomposition of the overlap matrix - scipy returns the
    # UPPER factor (S = U^T U) - numpy returns the lower, hence no .T here
    U = scipy.linalg.cholesky(overlap)
    # One ca also use the following as well but it is computationally more demanding
    # U = scipy.linalg.fractional_matrix_power(S, 0.5)
    U_inv = scipy.linalg.inv(U)
    UT_inv = scipy.linalg.inv(U.T)
    # K_prime = scipy.linalg.multi_dot( [UT_inv, ks_mat, U_inv] )
    K_prime = UT_inv @ ks_mat @ U_inv
    # the symmetric solver, as in compute_energies_coeffs
    eigenvalues, eigenvectors = scipy.linalg.eigh(K_prime)
    # Transform back the coefficients
    eigenvectors = U_inv @ eigenvectors
    sorted_indices = np.argsort(eigenvalues)
    eigenvectors = eigenvectors[:, sorted_indices].T

    return eigenvalues[sorted_indices], eigenvectors


def compute_density_matrix(eigenvectors, homo_index):
    """
    This function computes the density matrix: P=2\times c_{occ}\times c_{occ}^T
    Args:
        eigenvectors (numpy array): The set of eigenvectors
        homo_index (integer): The HOMO index to select only the occupied orbitals
    Returns:
        density_mat (numpy array): The density matrix.
    """
    occupied_eigenvectors = eigenvectors[0:homo_index]
    density_mat = 2 * np.dot(occupied_eigenvectors.T, occupied_eigenvectors)
    return density_mat


def compute_convergence(ks_mat, overlap, density_mat):
    """
    This function computes the convergence error based on the commutator relation: e=KPS-SPK
    More information: https://doi.org/10.1016/j.cpc.2004.12.014
    At this point, this function gives not exact results as in CP2K and the results seems to be different.
    TODO: Need to check this in more details by checking the CP2K source code.
    """
    return np.linalg.multi_dot([ks_mat, density_mat, overlap]) - np.linalg.multi_dot([overlap, density_mat, ks_mat])


def scf_timing(log_filename):
    """
    This function returns the timing data related to CP2K log file.
    Args:
        log_filename (string): The name of the logfile
    Returns:
        ncycle (int): Number of SCF cycles in the log file
        convergence (numpy array): The convergence value at each SCF step
        timing (float): The total time of the SCF cycle
    """
    f = open(log_filename, 'r')
    lines = f.readlines()
    f.close()
    for i in range(len(lines)):
        if '*** SCF run ' in lines[i] or 'Leaving inner SCF loop' in lines[i]:
            end = i
        elif 'Step' in lines[i] and 'Convergence' in lines[i]:
            start = i + 2
    timing = 0
    ncycle = 0
    convergence = []
    for i in range(start, end):
        tmp = lines[i].split()
        if len(tmp) > 0:
            ncycle += 1
            timing += float(tmp[3])
            convergence.append(float(tmp[4]))
    return ncycle, np.array(convergence), timing


def resort_ao_matrices(l_vals):
    """
    This function returns the resotring indices for resoting the atomic orbital
    matrices from Psi4 to CP2K order according to this order:

    AO matrices order (example for Cd atom):
    2s, 3s | 3py, 3pz, 3px | 4py, 4pz, 4px | 4d-2, 4d-1, 4d0, 4d+1, 4d+2 | 5d-2, 5d-1, 5d0, 5d+1, 5d+2 | ...
    However, the atomic orbital overla computed from the libint version of Psi4 is not ordered
    as above. The ordering is like this:
    2s, 3s | 3pz, 3px, 3py | 4pz, 4px, 4py | 4d0, 4d+1, 4d-1, 4d+2, 4d-2 | 5d0, 5d+1, 5d-1, 5d+2, 5d-2 | ...
    Therefore, we need to resort the eigenvectors to be able to use the code properly.

    Args:

        l_vals (list): A list containing the angular momentum values for atoms
                       in the order of the MOLog files.

    Returns:

        new_indices (numpy array): The new indices that needs to be used for reordering.

    """
    # new indices
    new_indices = []
    # setting up the counter
    c = 0
    # loop over all the angular momentum values
    for i in range(len(l_vals)):
        l_val = l_vals[i]
        # find the reorder indices needed for this l_val
        reordered_indices = index_reorder_v2(l_val)
        for j in range(len(reordered_indices)):
            # now append it by plus the counter since
            # we aim to do it for all the eigenvectors
            # and l values
            new_indices.append(c + reordered_indices[j])
        # increase the counter with t
        c += len(reordered_indices)
    # Return the new indices
    return new_indices


def index_reorder_v2(l_val):
    """
    This function returns the new ordering of the angular momentum value based on the
    order used in Psi4. Detailed explanation was given for the resort_ao_matrices function.

    Args:

        l_val (integer): The angular momentum value.

    Returns:

        new_order (numpy array): The new order of the indices for the l_val.

    """

    # for s orbital
    if l_val == 0:
        new_order = [1]
    # for p orbital
    elif l_val == 1:
        new_order = [3, 1, 2]
    # for d orbital
    elif l_val == 2:
        new_order = [5, 3, 1, 2, 4]
    # for f orbital
    elif l_val == 3:
        new_order = [7, 5, 3, 1, 2, 4, 6]
    # for g orbital
    elif l_val == 4:
        new_order = [9, 7, 5, 3, 1, 2, 4, 6, 8]

    # The indeices
    return np.array(new_order) - 1


def atom_components_cp2k(filename):
    """
    This function finds the components of the angular momentum of each atom
    in the system and returns a list that can be used to find specific blocks
    in the atomic orbital matrices such as Hamiltonians or overlaps.
    Args:
        filename (string): The name of the AO matrices file
    Returns:
        indices (list): The list of indices related to the angular momentum
                        components of each atom in the system.
    """
    f = open(filename, 'r')
    lines = f.readlines()
    f.close()
    atoms = []
    for i in range(len(lines)):
        tmp = lines[i].split()
        if len(tmp) > 4:
            try:
                atom = int(tmp[1])
                if len(atoms) == 0:
                    atoms.append(atom)
                else:
                    if atom >= atoms[-1]:
                        atoms.append(atom)
                    else:
                        break
            except BaseException:
                pass
    np.unique(atoms).shape
    indices = []
    for i in np.unique(atoms):
        index = list(np.where(atoms == i)[0])
        indices.append(index)
    return indices


def compute_mo_overlap(params):
    r"""
    This function computes the molecular orbital overlap calculations between
    two geometries: $\langle\Phi_{i,R}\|\Phi_{j,R'}\rangle$. It takes a dictionary as parameters.
    Args:
        params (dictionary):
            molden_file_1 (string): The path to the first geometry molden file
            molden_file_2 (string): The path to the second geometry molden file
            is_spherical (bool): The spherical coordinate boolean flga
            nprocs (integer): The number of pocessors
    Returns:
        mo_overlap_matrix (numpy array): The overlap between molecular orbitals
    """
    # Create Libint integral shells for each molden file
    shell_1, l_vals_1 = molden_methods.molden_file_to_libint_shell(params['molden_file_1'], params['is_spherical'])
    shell_2, l_vals_2 = molden_methods.molden_file_to_libint_shell(params['molden_file_2'], params['is_spherical'])
    new_indices = resort_molog_eigenvectors(
        l_vals_1, molden_methods.molden_purity(params['molden_file_1'], l_vals_1))
    eig_vect_1, energies_1 = molden_methods.eigenvectors_molden(params['molden_file_1'], nbasis(shell_1), l_vals_1)
    eig_vect_2, energies_2 = molden_methods.eigenvectors_molden(params['molden_file_2'], nbasis(shell_2), l_vals_2)
    
    # The new eigenvectors
    resortted_eig_vect_1 = []
    resortted_eig_vect_2 = []
    for j in range(len(eig_vect_1)):
        # the new and sorted eigenvector
        eigenvector1 = eig_vect_1[j]
        eigenvector1 = eigenvector1[new_indices]
        eigenvector2 = eig_vect_2[j]
        eigenvector2 = eigenvector2[new_indices]
        # append it to the eigenvectors list
        resortted_eig_vect_1.append(eigenvector1)
        resortted_eig_vect_2.append(eigenvector2)
    resortted_eig_vect_1 = np.array(resortted_eig_vect_1)
    resortted_eig_vect_2 = np.array(resortted_eig_vect_2)
    ao_matrix = compute_overlaps(shell_1, shell_2, params['nprocs'])
    ao_matrix = data_conv.MATRIX2nparray(ao_matrix)
    mo_overlap_matrix = np.linalg.multi_dot([resortted_eig_vect_1, ao_matrix, 
                                             resortted_eig_vect_2.T])
    return mo_overlap_matrix




def read_cp2k_newtonx_output(filename):
    """
    Parse the Newton-X interface file written by &TDDFPT &PRINT &NAMD_PRINT
    (with PRINT_VIRTUALS T): <project>-CP2K_NEWTONX-1_0.inp.

    Contains, at ~1e-12 precision and WITHOUT amplitude thresholding:
      - per state: the FULL MO-basis excitation matrix X (nvirt x nocc,
        L2-normalized - the metrically correct CI expansion - the log's
        excitation-analysis amplitudes are printed in a different metric)
      - per state: PHASES ES EIGENVECTORS (nocc values)
      - OCCUPIED/VIRTUAL MO COEFFICIENTS (nao x nmo, CP2K MOLog AO order)
        and MO EIGENVALUES

    UKS layout (the writer, qs_tddfpt2_restart.F, is spin-generic): the ES
    EIGENVECTORS blocks alternate alpha/beta WITHIN each state, the MO
    coefficient blocks come once per spin, and the scalar blocks (eigenvalues,
    phases) are concatenated alpha-then-beta. The spin channels are detected
    from the MO blocks (their per-spin occupied counts differ from a naive
    split), so UKS parsing requires PRINT_VIRTUALS T.

    Returns:
        dict: X (list of np.ndarray (nvirt, nocc) per state),
              C_occ, C_virt (np.ndarray or None), E_occ, E_virt (np.ndarray or None),
              nspin (1 or 2) - for UKS additionally the beta channel as
              X_b, C_occ_b, C_virt_b, E_occ_b, E_virt_b, phases_occ_b, phases_virt_b
    """
    with open(filename) as fh:
        lines = fh.readlines()

    def read_triplet_matrix(start):
        rows, i = [], start
        while i < len(lines):
            t = lines[i].split()
            if len(t) == 3 and re.match(r"-?\d+$", t[0]) and re.match(r"-?\d", t[2]):
                rows.append((int(t[0]), int(t[1]), float(t[2])))
            elif rows:
                break
            i += 1
        n_r = max(r for r, _, _ in rows)
        n_c = max(c for _, c, _ in rows)
        M = np.zeros((n_r, n_c))
        for r, c, v in rows:
            M[r - 1, c - 1] = v
        return M, i

    X_all, occ_blocks, virt_blocks = [], [], []
    extra = {}
    i = 0
    while i < len(lines):
        s = lines[i].strip()
        if s == "ES EIGENVECTORS":
            M, i = read_triplet_matrix(i + 1)
            X_all.append(M)
            continue
        if s == "OCCUPIED MO COEFFICIENTS":
            M, i = read_triplet_matrix(i + 1)
            occ_blocks.append(M)
            continue
        if s == "VIRTUAL MO COEFFICIENTS":
            M, i = read_triplet_matrix(i + 1)
            virt_blocks.append(M)
            continue
        if s in ("PHASES OCCUPIED ORBITALS", "PHASES VIRTUAL ORBITALS",
                 "OCCUPIED MO EIGENVALUES", "VIRTUAL MO EIGENVALUES"):
            vals, j = [], i + 1
            while j < len(lines):
                t = lines[j].split()
                if len(t) == 1 and re.match(r"-?\d", t[0]):
                    vals.append(float(t[0])); j += 1
                elif vals:
                    break
                else:
                    j += 1
            key = {"PHASES OCCUPIED ORBITALS": "phases_occ",
                   "PHASES VIRTUAL ORBITALS": "phases_virt",
                   "OCCUPIED MO EIGENVALUES": "E_occ",
                   "VIRTUAL MO EIGENVALUES": "E_virt"}[s]
            extra[key] = np.array(vals)
            i = j
            continue
        i += 1
    if not X_all:
        raise ValueError(f"no ES EIGENVECTORS blocks in {filename}")
    if len(occ_blocks) > 2 or len(occ_blocks) != len(virt_blocks):
        raise ValueError(f"{filename}: {len(occ_blocks)} occupied / "
                         f"{len(virt_blocks)} virtual MO blocks - expected "
                         f"matching counts of 1 (restricted) or 2 (UKS)")

    if len(occ_blocks) == 2:
        # UKS: coefficient blocks per spin, ES blocks alternating alpha/beta
        # per state, scalar blocks concatenated alpha-then-beta
        C_occ, C_occ_b = occ_blocks
        C_virt, C_virt_b = virt_blocks
        na, nb = C_occ.shape[1], C_occ_b.shape[1]
        nva = C_virt.shape[1]
        if len(X_all) % 2:
            raise ValueError(f"{filename}: odd number of ES EIGENVECTORS blocks "
                             f"({len(X_all)}) with two spin channels")
        X, X_b = X_all[0::2], X_all[1::2]
        if any(M.shape[1] != na for M in X) or any(M.shape[1] != nb for M in X_b):
            raise ValueError(f"{filename}: ES EIGENVECTORS column counts do not "
                             f"alternate as the per-spin occupied counts "
                             f"({na} alpha / {nb} beta)")
        split = lambda a, n: (None, None) if a is None else (a[:n], a[n:])
        E_occ, E_occ_b = split(extra.get("E_occ"), na)
        E_virt, E_virt_b = split(extra.get("E_virt"), nva)
        p_occ, p_occ_b = split(extra.get("phases_occ"), na)
        p_virt, p_virt_b = split(extra.get("phases_virt"), nva)
    else:
        X = X_all
        C_occ = occ_blocks[0] if occ_blocks else None
        C_virt = virt_blocks[0] if virt_blocks else None
        X_b = C_occ_b = C_virt_b = E_occ_b = E_virt_b = p_occ_b = p_virt_b = None
        E_occ, E_virt = extra.get("E_occ"), extra.get("E_virt")
        p_occ, p_virt = extra.get("phases_occ"), extra.get("phases_virt")
    # the writer UNCONDITIONALLY column-scales X by the occupied-MO phases
    # (qs_tddfpt2_restart.F) - undo it so the amplitudes refer to the raw MOs
    # (the same convention as the molden coefficients). Requires PRINT_PHASES T.
    if p_occ is not None:
        for M in X:
            M *= p_occ[np.newaxis, :]                   # phases are +-1
    if X_b is not None and p_occ_b is not None:
        for M in X_b:
            M *= p_occ_b[np.newaxis, :]
    return {"X": X, "C_occ": C_occ, "C_virt": C_virt,
            "E_occ": E_occ, "E_virt": E_virt,
            "phases_occ": p_occ, "phases_virt": p_virt,
            "nspin": 2 if X_b is not None else 1,
            "X_b": X_b, "C_occ_b": C_occ_b, "C_virt_b": C_virt_b,
            "E_occ_b": E_occ_b, "E_virt_b": E_virt_b,
            "phases_occ_b": p_occ_b, "phases_virt_b": p_virt_b}


def read_cp2k_tdfrc(filename):
    """
    Parse a CP2K TDDFPT multi-state force file (*.tdfrc) produced by
    &PROPERTIES &TDDFPT &PRINT &FORCES (mechanism B).

    File layout per state (verified on CP2K 2026.1-dev):
        # STATE NR.   n            E eV       Oscillator strength:  f
              natom
        <blank>
        natom rows of three floats (TOTAL forces = GS + response, Ha/Bohr)

    States screened out by the oscillator-strength THRESHOLD appear with the
    header only (no force block) - they are returned in `energies`/`fosc`
    but absent from `forces`.

    Returns:
        forces (dict): state index (1-based) -> np.ndarray (natom, 3)
        energies (dict): state index -> excitation energy, Hartree
        fosc (dict): state index -> oscillator strength
    """
    ev2Ha = units.ev2Ha
    forces, energies, fosc = {}, {}, {}
    with open(filename) as f:
        lines = f.readlines()
    i = 0
    while i < len(lines):
        m = re.match(r"\s*#\s*STATE NR\.\s+(\d+)\s+(-?[\d.]+)\s*eV\s+Oscillator strength:\s*(-?[\d.]+)",
                     lines[i])
        if not m:
            i += 1
            continue
        state = int(m.group(1))
        energies[state] = float(m.group(2)) * ev2Ha
        fosc[state] = float(m.group(3))
        i += 1
        if i < len(lines) and re.match(r"\s*(\d+)\s*$", lines[i]):
            nat = int(lines[i].split()[0])
            i += 1
            rows = []
            while i < len(lines) and len(rows) < nat:
                parts = lines[i].split()
                if len(parts) == 3:
                    rows.append([float(x) for x in parts])
                i += 1
            arr = np.array(rows)
            if arr.shape != (nat, 3) or not np.all(np.isfinite(arr)):
                raise ValueError(f"Malformed force block for state {state} in {filename}")
            forces[state] = arr
    if not energies:
        raise ValueError(f"No STATE blocks found in {filename}")
    return forces, energies, fosc


def _ao_overlap_blocks_fast(it):
    """Strict single-pass fast path for the regular MOLog block layout:
    header lines carry ONLY column indices, every block prints the same
    number of data rows ("irow iatom Element shell v ..."), and the
    main-width data lines stream from the file iterator STRAIGHT into one
    C-engine np.loadtxt call - no line list, no joined string, so the
    transient is the loadtxt array (~n^2(1+1/k) doubles) plus the result.
    MOLog data lines are fixed-width, so after block 1 establishes the
    length, a single len() comparison classifies the ~99.9% hot path - the
    full string predicates run only on headers, blanks and the rare
    remainder-width block (side-buffered and parsed the same way). A
    region-end line accidentally matching the length reaches loadtxt and
    raises there. Raises on any structural surprise - the caller falls
    back to the flexible parser."""
    import itertools as _itertools
    headers = []                     # column-index lists, in print order
    rem = []                         # data lines of non-main-width blocks
    state = {"kmain": None, "cur": None, "Lmain": None, "L1": None,
             "uniform": True, "prev_max": 0}

    def classified():
        started = False
        for l in it:
            L = state["Lmain"]
            if L is not None and len(l) == L:              # fixed-width data
                if state["cur"] == state["kmain"]:
                    yield l
                else:
                    rem.append(l)
                continue
            ls = l.strip()
            if not ls:
                continue
            if ls.strip(" 0123456789") == "":              # header: int tokens only
                cols = [int(x) for x in ls.split()]
                # MOLog headers are one contiguous column run continuing the
                # previous one - a stray integer line after the region (a
                # count print) would otherwise inflate the matrix silently
                start = 1 if state["kmain"] is None else state["prev_max"] + 1
                if cols != list(range(start, start + len(cols))):
                    raise ValueError("non-contiguous column header")
                state["prev_max"] = cols[-1]
                if state["kmain"] is None:
                    state["kmain"] = len(cols)             # block 1 sets the main width
                elif state["Lmain"] is None and state["uniform"]:
                    state["Lmain"] = state["L1"]           # lock after block 1
                state["cur"] = len(cols)
                headers.append(cols)
                started = True
                continue
            if ls[0].isdigit():
                if not started:
                    raise ValueError("data before the first header")
                if state["Lmain"] is None:                 # inside block 1
                    if state["L1"] is None:
                        state["L1"] = len(l)
                    elif len(l) != state["L1"]:
                        state["uniform"] = False           # stay on full predicates
                if state["cur"] == state["kmain"]:
                    yield l
                else:
                    rem.append(l)
                continue
            if started:
                break                                      # left the matrix region

    g = classified()
    first = next(g, None)            # the first header fixes kmain for usecols
    if first is None:
        raise ValueError("no matrix blocks")
    kmain = state["kmain"]
    arr = np.loadtxt(_itertools.chain([first], g),
                     usecols=(0,) + tuple(range(4, 4 + kmain)),
                     dtype=float, ndmin=2, comments=None)
    if len({len(h) for h in headers}) > 2:                 # main width + remainder
        raise ValueError("irregular header widths")
    n = max(max(h) for h in headers)
    S = np.zeros((n, n))
    main_b = [b for b, h in enumerate(headers) if len(h) == kmain]
    nrow, ragged = divmod(arr.shape[0], len(main_b))
    if ragged:
        raise ValueError("ragged blocks")
    if nrow == 0:
        raise ValueError("header without data rows")
    for j, b in enumerate(main_b):
        blk = arr[j * nrow:(j + 1) * nrow]
        S[np.ix_(blk[:, 0].astype(int) - 1, np.asarray(headers[b]) - 1)] = \
            blk[:, 1:1 + kmain]
    rem_b = [b for b, h in enumerate(headers) if len(h) != kmain]
    if rem_b:
        k2 = len(headers[rem_b[0]])
        arr2 = np.loadtxt(iter(rem), usecols=(0,) + tuple(range(4, 4 + k2)),
                          dtype=float, ndmin=2)
        nrow2, ragged2 = divmod(arr2.shape[0], len(rem_b))
        if ragged2:
            raise ValueError("ragged blocks")
        if nrow2 == 0:
            raise ValueError("header without data rows")
        for j, b in enumerate(rem_b):
            blk = arr2[j * nrow2:(j + 1) * nrow2]
            S[np.ix_(blk[:, 0].astype(int) - 1, np.asarray(headers[b]) - 1)] = \
                blk[:, 1:1 + k2]
    return S


def _ao_overlap_blocks_flex(it, logfile):
    """Flexible line-by-line fallback: tolerates irregular block shapes at
    python parsing speed. Streams one block at a time into the result
    (allocated from the first block and grown on demand) - the result is the
    only buffer."""
    S = None
    cols, rows_i, vals = None, [], []

    def flush():
        nonlocal S
        m = max(max(rows_i), max(cols))
        if S is None:
            S = np.zeros((m, m))
        elif m > S.shape[0]:                               # irregular log - grow
            S2 = np.zeros((m, m))
            S2[:S.shape[0], :S.shape[1]] = S
            S = S2
        S[np.ix_(np.asarray(rows_i) - 1, np.asarray(cols) - 1)] = \
            np.asarray(vals, dtype=float)

    for l in it:
        t = l.split()
        if not t:
            continue
        # data rows ("irow iatom Element shell v ...") are ~99.9% of the
        # region - test them first with two cheap predicates - the header
        # check with its per-token scan runs only on the rare misses
        if len(t) >= 5 and t[0].isdigit() and t[2][0].isalpha():
            try:
                v = [float(x) for x in t[4:]]
            except ValueError:
                if S is not None or rows_i:                # left the matrix region
                    break
                continue
            rows_i.append(int(t[0]))
            vals.append(v)
            continue
        if all(x.isdigit() for x in t):                   # column-header line
            if cols and rows_i:
                flush()
                rows_i, vals = [], []
            cols = [int(x) for x in t]
            continue
        if S is not None or rows_i:                        # left the matrix region
            break
    if cols and rows_i:
        flush()
    if S is None:
        raise RuntimeError(F"empty AO overlap print in {logfile}")
    return S


# the dbcsr print writes the matrix name as the banner line - the exact names, since a suffix match took
# CP2K's "CORE HAMILTONIAN MATRIX" and "QMMM HAMILTONIAN MATRIX" for the Kohn-Sham matrix and missed the
# unrestricted banners (qs_ks_methods.F, xtb_matrices.F, qs_core_hamiltonian.F, qmmm_tb_methods.F)
KS_BANNERS = ("HAMILTONIAN MATRIX",                                                 # xTB, both spin channels
              "KOHN-SHAM MATRIX",                                                   # GPW, closed shell
              "KOHN-SHAM MATRIX FOR ALPHA SPIN", "KOHN-SHAM MATRIX FOR BETA SPIN")  # GPW, unrestricted
OVERLAP_BANNERS = ("OVERLAP MATRIX", "XTB OVERLAP MATRIX")


def _skip_to_overlap_banner(f):
    """Advance a log-file iterator past the AO-overlap banner line (OVERLAP_BANNERS)."""
    for l in f:
        if l.strip() in OVERLAP_BANNERS:
            return True
    return False


def _banner_offsets(logfile, names):
    """The byte offsets of the lines that are one of `names` - the AO_MATRICES prints of the
    Hamiltonian repeat every SCF iteration, the last one is the converged matrix. One pass
    over the file in binary mode (the text-mode position of an iterated file is not available)."""
    wanted = {n.encode() for n in names}
    offsets, pos = [], 0
    with open(logfile, "rb") as f:
        for l in f:
            if l.strip() in wanted:
                offsets.append(pos)
            pos += len(l)
    return offsets


def _lines_from(f, offset):
    """The decoded lines of the binary file `f` from the banner at `offset` on, the banner line itself consumed."""
    f.seek(offset)
    it = (l.decode(errors="replace") for l in f)
    next(it)
    return it


def _max_asymmetry(M, rows=512):
    """max |M - M^T| taken in row slabs - the whole difference would hold two n x n temporaries"""
    worst = 0.0
    for i in range(0, M.shape[0], rows):
        j = min(i + rows, M.shape[0])
        worst = max(worst, float(np.abs(M[i:j] - M[:, i:j].T).max()))
    return worst


def read_cp2k_ao_ks_print(logfile, n_spins=1):
    """
    The AO Kohn-Sham (Hamiltonian) matrices printed by &DFT &PRINT &AO_MATRICES
    (KOHN_SHAM_MATRIX T, NDIGITS 12) in the same MOLog block layout as the overlap print.
    CP2K prints them at every SCF iteration under the matrix name (KS_BANNERS: xTB
    "HAMILTONIAN MATRIX", GPW "KOHN-SHAM MATRIX", unrestricted GPW "KOHN-SHAM MATRIX FOR
    ALPHA SPIN" / "... FOR BETA SPIN", one print per spin channel) - the last n_spins prints
    are the matrices of the converged density, in the CP2K-internal AO order. One pass over
    the log locates the prints, the wanted ones are parsed from their offsets.

    Returns:
        list of np.ndarray (n, n), one per spin channel
    """
    offsets = _banner_offsets(logfile, KS_BANNERS)
    total = len(offsets)
    if total == 0:
        raise RuntimeError(F"no AO Kohn-Sham matrix print found in {logfile} - the run needs "
                           F"&DFT &PRINT &AO_MATRICES KOHN_SHAM_MATRIX T (NDIGITS 12)")
    if total < n_spins:
        raise ValueError(F"{logfile}: {total} Kohn-Sham matrix prints for {n_spins} spin channels")
    out = []
    with open(logfile, "rb") as f:
        for k in range(total - n_spins, total):
            try:
                H = _ao_overlap_blocks_fast(_lines_from(f, offsets[k]))
            except (AssertionError, ValueError, IndexError, KeyError):
                H = _ao_overlap_blocks_flex(_lines_from(f, offsets[k]), logfile)
            if _max_asymmetry(H) > 1e-8:
                raise ValueError(F"parsed Kohn-Sham matrix not symmetric ({logfile})")
            out.append(0.5 * (H + H.T))
    return out


def read_cp2k_ao_overlap_print(logfile):
    """
    Parse the AO overlap matrix printed by &DFT &PRINT &AO_MATRICES (OVERLAP T,
    NDIGITS 12) - the OVERLAP_DELTAT / Newton-X route.

    Intended use (CP2K-native alternative to the molden+libint route, exactly
    the ODIN doubled-geometry trick): run a DOUBLED geometry (atoms at t-dt
    then atoms at t) with `&DFT &EXCITED_STATES OVERLAP_DELTAT T` - CP2K skips
    the SCF and all properties, builds and prints S in ~1 s. The doubled
    template additionally needs CONNECTIVITY OFF (&TOPOLOGY) and no
    &VDW_POTENTIAL (both die on near-coincident atoms). The matrix is printed
    in CP2K-internal (MOLog) AO order - apply resort_molog_eigenvectors(l_vals)
    to both indices to convert to libint order:

        S = read_cp2k_ao_overlap_print("out.log")
        idx = CP2K_methods.resort_molog_eigenvectors(l_vals)      # one monomer
        St_ao = S[:nao, nao:][np.ix_(idx, idx)]                   # <chi(t-dt)|chi(t)>

    Validated against libint cross-geometry overlaps to 3.5e-7 (molden print
    precision - the CP2K matrix is the exact one in the code's own basis).

    Returns:
        np.ndarray (n, n): the full printed overlap matrix
    """
    with open(logfile) as f:
        if not _skip_to_overlap_banner(f):
            raise RuntimeError(
                F"no AO overlap print found in {logfile} - the OVERLAP_DELTAT run "
                F"produced neither the S_CSR_WRITE file nor the dense log print. "
                F"On stock CP2K (no Libra S_CSR_WRITE patch) set "
                F"overlap_csr_write=False so the generated input carries the dense "
                F"&AO_MATRICES OVERLAP print, or switch to mo_source='molden' + "
                F"ao_overlap_method='libint'; if the print is still missing, the run "
                F"itself failed - check the log tail")
        try:
            S = _ao_overlap_blocks_fast(f)
        except (AssertionError, ValueError, IndexError, KeyError):
            S = None
    if S is None:                                          # re-read for the fallback
        with open(logfile) as f:
            _skip_to_overlap_banner(f)
            S = _ao_overlap_blocks_flex(f, logfile)
    if _max_asymmetry(S) > 1e-10:
        raise ValueError(f"parsed overlap not symmetric ({logfile})")
    return S


def read_cp2k_s_csr(filename, n=None, chunk_rows=None):
    """
    Parse the sparse AO overlap written by &DFT &PRINT &S_CSR_WRITE
    (requires the qs_energy.F patch in tools/cp2k-overlap-deltat-csr.patch for
    OVERLAP_DELTAT runs - upstream only fires this print post-SCF).

    Format: 1-based "row col value" triplets, both triangles, 15-digit
    scientific - more precise AND O(nnz) instead of the O(n^2) dense log print.

    numpy's C reader engages on the filename, on file objects and across
    max_rows chunks alike, so chunking costs ~20% time while capping the
    transient at ~chunk size instead of the ~40 bytes per triplet of the
    whole-file array (never benchmark this under tracemalloc - it taxes the
    chunked reader ~6x and once misattributed the cost). Default: whole
    file. chunk_rows (~200000 is a good size) enables chunking - n (the
    matrix dimension, e.g. 2 x nao on the doubled ODT geometry) preallocates
    the result - out-of-range triplets then raise - and is otherwise grown
    on demand.

    Returns:
        np.ndarray (n, n)
    """
    if chunk_rows is None:
        rows = np.loadtxt(filename)
        if rows.size == 0:
            raise ValueError(f"empty CSR overlap file ({filename})")
        if rows.ndim == 1:
            rows = rows.reshape(1, -1)
        m = int(max(rows[:, 0].max(), rows[:, 1].max()))
        if n is None:
            n = m
        elif m != n:
            # an overlap matrix carries its diagonal, so its triplets span the whole dimension
            raise ValueError(
                f"the CSR overlap spans {m} functions, the declared dimension is {n} ({filename}) - "
                f"the overlap template runs another basis than the input template")
        S = np.zeros((n, n))
        S[rows[:, 0].astype(int) - 1, rows[:, 1].astype(int) - 1] = rows[:, 2]
    else:
        S = None if n is None else np.zeros((n, n))
        hi = 0
        seen = False
        with open(filename) as f:
            while True:
                line = f.readline()                  # numpy warns on a read without data: the next line is looked at first
                while line and not line.strip():
                    line = f.readline()
                if not line:
                    break
                a = np.loadtxt(itertools.chain([line], f), dtype=float, ndmin=2, max_rows=int(chunk_rows))
                if a.size == 0:
                    break
                seen = True
                m = int(a[:, :2].max())
                hi = max(hi, m)
                if S is None:
                    S = np.zeros((m, m))
                elif m > S.shape[0]:
                    if n is not None:
                        raise ValueError(
                            f"triplet index {m} exceeds the declared "
                            f"dimension {n} ({filename})")
                    size = max(m, 2 * S.shape[0])            # grow by doubling
                    S2 = np.zeros((size, size))
                    S2[:S.shape[0], :S.shape[1]] = S
                    S = S2
                S[a[:, 0].astype(int) - 1, a[:, 1].astype(int) - 1] = a[:, 2]
                if a.shape[0] < int(chunk_rows):
                    break
        if not seen:
            raise ValueError(f"empty CSR overlap file ({filename})")
        if n is not None and hi != n:
            raise ValueError(
                f"the CSR overlap spans {hi} functions, the declared dimension is {n} ({filename}) - "
                f"the overlap template runs another basis than the input template")
        if n is None and hi < S.shape[0]:                    # trim growth headroom
            S = np.ascontiguousarray(S[:hi, :hi])
    if _max_asymmetry(S) > 1e-10:
        raise ValueError(f"CSR overlap not symmetric ({filename})")
    return S


def write_xyz(filename, atom_labels, coords_bohr, comment=""):
    """
    Write an xyz file (Angstrom) from a flat coordinate array in Bohr.

    Args:
        filename (str): output path
        atom_labels (list of str): N atomic symbols
        coords_bohr (array-like, 3N): flattened [x1,y1,z1, x2,...] in Bohr
        comment (str): second line of the xyz file
    """
    c = np.asarray(coords_bohr, dtype=float).reshape(-1, 3) / units.Angst
    nat = len(atom_labels)
    if c.shape[0] != nat:
        raise ValueError(f"coords length {3*c.shape[0]} does not match 3*natoms={3*nat}")
    with open(filename, "w") as f:
        f.write(f"{nat}\n{comment}\n")
        for lab, (x, y, z) in zip(atom_labels, c):
            f.write(f"{lab} {x:18.10f} {y:18.10f} {z:18.10f}\n")


def make_cp2k_input(params, working_directory="."):
    """
    Generate a CP2K input file from a template, in a thread-safe manner.

    The template must be a complete, working CP2K input for an
    excited-state force calculation (RUN_TYPE ENERGY_FORCE, &PROPERTIES &TDDFPT,
    &DFT &EXCITED_STATES with a STATE line, &FORCE_EVAL &PRINT &FORCES ON,
    &MO_MOLDEN print if orbitals are needed). This function rewrites:

      - PROJECT / PROJECT_NAME             -> params["project"]
      - COORD_FILE_NAME                    -> params["coord_file"]
      - WFN_RESTART_FILE_NAME  *.wfn       -> {project}-RESTART.wfn
      - WFN_RESTART_FILE_NAME  *.tdwfn     -> {project}-RESTART.tdwfn
      - SCF_GUESS                          -> RESTART (CP2K falls back to ATOMIC
                                              if the restart file does not exist)
      - STATE   (inside &EXCITED_STATES)   -> params["act_state"]  (1-based excited index)
      - RUN_TYPE                           -> ENERGY when params["force_source"] == "none"
      - NSTATES (inside &TDDFPT)           -> params["number_of_states"] (if given)

    If params["act_state"] == 0 (ground state), the whole &EXCITED_STATES ...
    &END block is omitted, so the forces/energy are ground-state ones, while
    the TDDFPT property section still runs (excitation energies + tdwfn
    continuity are preserved).

    Args:
        params (dict):
            input_template (str): path to the template file  [required]
            act_state (int): active state - 0 = ground state   [default: 0]
            project (str): CP2K project name                  [default: "libra"]
            coord_file (str): xyz file name (relative to wd)  [default: "coord.xyz"]
            number_of_states (int or None): rewrite TDDFPT NSTATES  [default: None = keep template]
            input_name (str): output file name                [default: "input.inp"]
            wfn_restart_file (str or None): explicit SCF restart source - injected
                as a DFT-level WFN_RESTART_FILE_NAME if the template has none
                (used by the OT+diag mode)                    [default: None]
        working_directory (str): where the input file is written

    Returns:
        str: path of the generated input file
    """
    template = params["input_template"]
    act_state = int(params.get("act_state", 0))
    project = params.get("project", "libra")
    coord_file = params.get("coord_file", "coord.xyz")
    number_of_states = params.get("number_of_states", None)
    input_name = params.get("input_name", "input.inp")
    # explicit SCF restart source (OT+diag mode) - None -> CP2K's default
    # {project}-RESTART.wfn, which our fixed project name chains automatically
    wfn_restart_file = params.get("wfn_restart_file", None)

    with open(template) as f:
        lines = f.readlines()

    # the &EXCITED_STATES block of an overlap run is its directive, not an
    # excited-forces request - never dropped for act_state=0
    keep_excited = template_is_overlap_run(template)

    # inject a DFT-level WFN_RESTART_FILE_NAME only if the template has none
    # (templates typically rely on the default restart name)
    inject_restart = wfn_restart_file is not None and not any(
        ln.split() and ln.split()[0].upper() == "WFN_RESTART_FILE_NAME"
        and ".tdwfn" not in ln.lower() for ln in lines)

    out = []
    stack = []  # CP2K section stack, upper-case names
    for line in lines:
        keyword, _ = cp2k_keyword(line)

        # --- maintain the section stack ---
        entering, ending = None, keyword.startswith("&END")
        if keyword.startswith("&") and not ending:
            entering = keyword[1:]

        # membership must be evaluated BEFORE the pop so that the
        # "&END EXCITED_STATES" line itself still counts as inside the block
        in_excited = "EXCITED_STATES" in stack or entering == "EXCITED_STATES"
        in_tddfpt = "TDDFPT" in stack or entering == "TDDFPT"

        if ending:
            if stack:
                stack.pop()
        elif entering is not None:
            stack.append(entering)

        # --- drop the whole &EXCITED_STATES block for ground-state runs ---
        if in_excited and act_state == 0 and not keep_excited:
            continue

        # --- keyword rewrites ---
        if keyword in ("PROJECT", "PROJECT_NAME"):
            out.append(f"  PROJECT {project}\n")
        elif keyword == "COORD_FILE_NAME":
            out.append(f"      COORD_FILE_NAME {coord_file}\n")
        elif keyword == "WFN_RESTART_FILE_NAME" and ".tdwfn" in line.lower():
            out.append(f"      WFN_RESTART_FILE_NAME {project}-RESTART.tdwfn\n")
        elif keyword == "WFN_RESTART_FILE_NAME":
            out.append(f"      WFN_RESTART_FILE_NAME "
                       f"{wfn_restart_file or f'{project}-RESTART.wfn'}\n")
        elif keyword == "SCF_GUESS":
            out.append("      SCF_GUESS RESTART\n")
        elif keyword == "RUN_TYPE" and params.get("force_source", "active_state") == "none":
            out.append("  RUN_TYPE ENERGY\n")
        elif keyword == "STATE" and in_excited:
            out.append(f"      STATE {act_state}\n")
        elif keyword == "NSTATES" and in_tddfpt and number_of_states is not None:
            out.append(f"      NSTATES {int(number_of_states)}\n")
        elif keyword == "LIST" and in_tddfpt and number_of_states is not None:
            states = " ".join(str(k + 1) for k in range(int(number_of_states)))
            out.append(f"          LIST {states}\n")
        else:
            out.append(line)
            if inject_restart and entering == "DFT":
                out.append(f"    WFN_RESTART_FILE_NAME {wfn_restart_file}\n")
                inject_restart = False

    os.makedirs(working_directory, exist_ok=True)
    input_path = os.path.join(working_directory, input_name)
    with open(input_path, "w") as f:
        f.writelines(out)
    return input_path


# the CP2K runs of this process while they run - an aborted batch or an interrupted harvest stops them
_RUNNING_CP2K = set()
_RUNNING_LOCK = threading.Lock()


def _terminate_running_cp2k():
    """Stop every CP2K run this process started (an aborted prefetch batch, an interrupted harvest) - a chain
    thread blocked in its run cannot read the abort flag before the run ends."""
    with _RUNNING_LOCK:
        running = list(_RUNNING_CP2K)
    for proc in running:
        if proc.poll() is None:
            proc.terminate()


def execute_cp2k(exe, input_name, logname, wd=".", omp_num_threads=1,
                 mpi_executable=None, nprocs=1, cp2k_data_dir=None):
    """Launch one CP2K run: argv list (no shell), OMP/data-dir env for
    the child only, single-rank mpirun skip, log dedup (CP2K's -o
    APPENDS), and a fail-loud tail on nonzero exit."""
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = str(omp_num_threads)
    if cp2k_data_dir:
        env["CP2K_DATA_DIR"] = cp2k_data_dir
    logfile = os.path.join(wd, logname)
    if os.path.exists(logfile):
        os.remove(logfile)
    cmd = [exe, "-i", input_name, "-o", logname]
    # a single rank gains nothing from mpirun, and OpenMPI's default
    # bind-to-core would pin all OMP threads of the rank onto ONE core.
    # shlex: the launcher may carry flags ("mpirun --bind-to none")
    if mpi_executable is not None and int(nprocs) > 1:
        cmd = shlex.split(str(mpi_executable)) + ["-n", str(nprocs)] + cmd
    proc = subprocess.Popen(cmd, cwd=wd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    with _RUNNING_LOCK:
        _RUNNING_CP2K.add(proc)
    try:
        _, stderr = proc.communicate()
    finally:
        with _RUNNING_LOCK:
            _RUNNING_CP2K.discard(proc)
    if proc.returncode != 0:
        tail = ""
        if os.path.exists(logfile):
            with open(logfile) as f:
                tail = "".join(f.readlines()[-30:])
        raise RuntimeError(
            F"CP2K failed (exit {proc.returncode}) in {wd} ({input_name})\n"
            F"stderr: {stderr.decode()[-2000:]}\nlog tail:\n{tail}")
    return logfile


def _log_contains(path, needle, chunk=8 << 20):
    """whether the bytes `needle` occur in the file - read in chunks that overlap by the needle's length less one,
    a bytes search instead of a Python line loop (the ODT logs run to tens of MB per step)"""
    with open(path, "rb") as fp:
        tail = b""
        while True:
            block = fp.read(chunk)
            if not block:
                return False
            if needle in tail + block:
                return True
            tail = block[-(len(needle) - 1):]


def run_cp2k(coords_bohr, params):
    """
    Execute one CP2K calculation in a trajectory-specific working directory.

    Thread-safe (no os.chdir - subprocess runs with cwd=working_directory), so
    multiple trajectories can run concurrently in separate directories.
    Restart chaining is automatic: with a fixed project name, CP2K overwrites
    {project}-RESTART.wfn / .tdwfn at every step and the generated input
    points SCF_GUESS RESTART at those same files.

    Args:
        coords_bohr (array-like, 3N): current geometry, Bohr
        params (dict):
            atom_labels (list of str): atomic symbols                       [required]
            input_template (str): path to the CP2K template            [required]
            act_state (int): active state (0 = GS)                     [default 0]
            cp2k_exe (str): CP2K executable                            [default "cp2k.psmp"]
            mpi_executable (str or None): e.g. "mpirun" - None = serial [default None]
            nprocs (int): MPI ranks (used with mpi_executable)         [default 1]
                nprocs=1 skips the launcher entirely - for hybrid runs
                (nprocs > 1 with omp_num_threads > 1) add binding flags to
                mpi_executable (e.g. "mpirun --map-by slot:PE=4" or
                "--bind-to none") - Open MPI's default bind-to-core pins
                each rank's OMP threads onto a single core
            omp_num_threads (int): OMP threads for the run             [default 1]
            cp2k_data_dir (str or None): sets CP2K_DATA_DIR            [default None]
            working_directory (str): run directory                     [default "wd"]
            ot_template (str or None): OT pre-convergence template. When given,
                each call first runs a cheap OT ENERGY calculation (project
                {project}_ot, restart chained across steps) and the main run
                restarts from its wavefunction - the two-run scheme of the
                NBRA step2 xTB workflow, for large/hard-SCF systems [default None]
            ot_restart_source (str): the wfn a later step's OT run restarts from -
                "ot" = its own chain's {project}_ot-RESTART.wfn, "diag" = the
                main run's {project}-RESTART.wfn of the previous step (the
                diagonalization's basin, CP2K reads its occupied orbitals); a
                chain's first call has the OT's own file alone     [default "ot"]
            retry_templates (list of str): templates to fall back to, in order,
                when the run fails - each retries the whole step (OT run
                included). Meant for the geometries where the SCF of the main
                template stalls: give a template with a different mixing or
                MAX_SCF, since re-running the same input only repeats the
                failure                                                [default []]
            allow_unconverged_scf (int): 1 accepts a step whose log reports an
                unconverged SCF (only reachable with CP2K's
                IGNORE_CONVERGENCE_FAILURE, which downgrades the abort to a
                warning) - 0 raises on it                                [default 0]
            allow_unconverged_tddfpt (int): 1 accepts a step whose log reports an
                unconverged TDDFPT Davidson ("TDDFPT run did NOT converge") or
                Z-vector solve ("The linear solver didn't converge"), which CP2K
                reports as a warning and runs on from - 0 raises on it   [default 0]
            project (str), coord_file (str), number_of_states (int): see make_cp2k_input

    Returns:
        str: path to the output log file

    Raises:
        RuntimeError: if CP2K exits non-zero (tail of the log is included) with
            the main template and every retry_templates entry, or if the run
            that succeeded reports an unconverged SCF, Davidson or Z-vector solve
    """
    atom_labels = params["atom_labels"]
    exe = params.get("cp2k_exe", "cp2k.psmp")
    mpi = params.get("mpi_executable", None)
    nprocs = int(params.get("nprocs", 1))
    wd = params.get("working_directory", "wd")
    coord_file = params.get("coord_file", "coord.xyz")

    os.makedirs(wd, exist_ok=True)
    write_xyz(os.path.join(wd, coord_file), atom_labels, coords_bohr)

    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = str(params.get("omp_num_threads", 1))
    if params.get("cp2k_data_dir", None):
        env["CP2K_DATA_DIR"] = params["cp2k_data_dir"]

    def _execute(input_name, logname):
        return execute_cp2k(exe, input_name, logname, wd=wd,
                            omp_num_threads=params.get("omp_num_threads", 1),
                            mpi_executable=mpi, nprocs=nprocs,
                            cp2k_data_dir=params.get("cp2k_data_dir", None))

    # ---- optional OT pre-convergence run (large systems / hard SCF) ----
    # Two-run scheme a la the NBRA step2 xTB workflow: a cheap OT ENERGY run
    # converges the density robustly ({project}_ot-RESTART.wfn, chained across
    # steps), then the main diagonalization run restarts from it.
    project = params.get("project", "libra")

    ot_restart = f"{project}_ot-RESTART.wfn"
    ot_done = [False]                   # the OT run of this step completed - its restart is this step's
    ot_source = params.get("ot_restart_source", "ot")
    if ot_source not in ("ot", "diag"):
        raise ValueError(f"ot_restart_source = {ot_source!r} - \"ot\" (the OT chain's own {ot_restart}) or "
                         f"\"diag\" (the main run's {project}-RESTART.wfn of the previous step) is needed")

    def _attempt(template):
        """one whole step: the OT pre-convergence run (where configured, once per
        step) and then the main run from `template` - a retry repeats the main run
        from the restart files of the step's start, restored below, so it does not
        inherit the density a failed attempt left in them, and starts from the OT
        density the first attempt converged (the failure is the main run's)"""
        main_params = dict(params)
        main_params["input_template"] = template
        if params.get("ot_template", None):
            if not ot_done[0]:
                ot_params = dict(params)
                ot_params.update({"input_template": params["ot_template"],
                                  "project": f"{project}_ot",
                                  "input_name": "ot_input.inp",
                                  "act_state": 0})
                # "diag": the OT starts in the main run's basin - the previous step's diagonalization wfn,
                # whose occupied orbitals CP2K reads past the ADDED_MOS (the OT chain's own file otherwise)
                if ot_source == "diag" and os.path.exists(os.path.join(wd, f"{project}-RESTART.wfn")):
                    ot_params["wfn_restart_file"] = f"{project}-RESTART.wfn"
                make_cp2k_input(ot_params, working_directory=wd)
                before = wfn_restart_stamp(os.path.join(wd, ot_restart), set_back=True)
                _execute("ot_input.inp", "ot.log")
                if template_runs_scf(template):
                    refuse_stale_wfn_restart(os.path.join(wd, ot_restart), before, params["ot_template"],
                                             "the main run of the same step restarts from it", "run_cp2k")
                ot_done[0] = True
            main_params["wfn_restart_file"] = ot_restart
        make_cp2k_input(main_params, working_directory=wd)
        main_restart = os.path.join(wd, f"{project}-RESTART.wfn")
        before = wfn_restart_stamp(main_restart, set_back=True)
        logfile = _execute(main_params.get("input_name", "input.inp"), "out.log")
        if template_writes_wfn_restart(template):
            refuse_stale_wfn_restart(main_restart, before, template, "the orbitals' read or the next step's run takes it",
                                     "run_cp2k")
        return logfile

    # a stalled SCF is a property of the geometry, not of the starting density:
    # distorted excited-state geometries carry near-degenerate solutions the
    # mixing ping-pongs between, and every guess falls into the same cycle - so
    # a retry pays only with a template that changes the SCF itself
    retry = params.get("retry_templates", []) or []
    if isinstance(retry, str):
        raise ValueError(f"retry_templates = {retry!r} - a list of template paths is needed (a bare "
                         f"string would be read letter by letter)")
    templates = [params["input_template"]] + list(retry)
    for template in templates:
        if not os.path.isfile(template):
            raise FileNotFoundError(f"CP2K template {template} does not exist")

    def _check_converged(logfile):
        # CP2K aborts on an unconverged SCF, but IGNORE_CONVERGENCE_FAILURE turns that abort into a
        # warning - the run then exits 0 carrying a density, an energy and forces that never converged
        if int(params.get("allow_unconverged_scf", 0)) == 0:
            if _log_contains(logfile, b"SCF run NOT converged"):
                raise RuntimeError(
                    f"CP2K reported an unconverged SCF in {wd} ({logfile}) - its energy and "
                    f"forces are not usable. Fix the SCF (density mixing, MAX_SCF) or add a "
                    f"retry_templates entry that does, allow_unconverged_scf = 1 accepts the "
                    f"step regardless")
        # an unconverged Davidson or Z-vector solve is a warning in the log and the run exits 0 with the
        # roots or the excited-state force it reached
        if int(params.get("allow_unconverged_tddfpt", 0)) == 0:
            for needle, what, knob in ((b"TDDFPT run did NOT converge", "Davidson", "MAX_ITER and MAX_KV of &TDDFPT"),
                                       (b"The linear solver didn't", "Z-vector", "MAX_ITER of &TDDFPT &LINRES"),
                                       (b"The linear solver did NOT converge", "Z-vector", "MAX_ITER of &TDDFPT &LINRES")):
                if _log_contains(logfile, needle):
                    raise RuntimeError(
                        f"CP2K reported an unconverged TDDFPT {what} solve in {wd} ({logfile}) - its excitation "
                        f"energies and excited-state force are not usable. Raise {knob} or add a retry_templates "
                        f"entry that does, allow_unconverged_tddfpt = 1 accepts the step regardless")

    # the restart files of the step's start, kept aside: a retry starts from them (the previous
    # step's converged density), not from the density the failed attempt left behind
    restarts = [os.path.join(wd, f"{project}-RESTART.wfn"), os.path.join(wd, f"{project}_ot-RESTART.wfn")]
    kept = {f: f + ".step-start" for f in restarts if os.path.exists(f)}
    for f, copy_ in kept.items():
        shutil.copy2(f, copy_)

    def _restore_restarts():
        for f in restarts:
            if f.endswith(ot_restart) and ot_done[0]:
                continue                    # this step's converged OT density - the retry starts from it
            if f in kept:
                shutil.copy2(kept[f], f)
            elif os.path.exists(f):
                os.remove(f)                    # absent at the step's start, so absent for the retry

    try:
        for itry, template in enumerate(templates):
            if itry > 0:
                _restore_restarts()
            try:
                logfile = _attempt(template)
                _check_converged(logfile)
            except RuntimeError as err:
                if itry + 1 == len(templates):
                    if len(templates) > 1:
                        raise RuntimeError(
                            f"CP2K failed in {wd} with the main template and all "
                            f"{len(templates) - 1} retry_templates {templates[1:]}\n"
                            f"last error: {err}")
                    raise
                cause = str(err).split("\n")[0]
                print(f"WARNING in run_cp2k: retrying this step with {templates[itry + 1]} after {template}: {cause}")
                continue
            break
    finally:
        for copy_ in kept.values():
            if os.path.exists(copy_):
                os.remove(copy_)
    return logfile


def read_cp2k_forces(logfile):
    """
    Parse atomic forces from a CP2K log ("FORCES| Atomic forces [hartree/bohr]").

    Takes the LAST such block in the file. With &DFT &EXCITED_STATES active,
    these are the excited-state (GS + linear-response) forces of the selected
    state - otherwise ground-state forces.

    Returns:
        np.ndarray (natoms, 3): forces in Hartree/Bohr
    """
    forces, current = [], None
    with open(logfile) as f:
        for line in f:
            if line.lstrip().startswith("FORCES| Atomic forces"):
                current = []
            elif current is not None:
                m = re.match(r"\s*FORCES\|\s+(\d+)\s+(\S+)\s+(\S+)\s+(\S+)", line)
                if m:
                    current.append([float(m.group(k)) for k in (2, 3, 4)])
                elif current:  # rows collected and a non-row line -> block ended
                    forces = current
                    current = None
                elif not line.lstrip().startswith("FORCES|"):
                    current = None  # left the FORCES| region without any rows
                # else: the "FORCES| Atom x y z |f|" header row - keep waiting
    if not forces:
        raise ValueError(f"No 'FORCES| Atomic forces' block found in {logfile}")
    arr = np.array(forces, dtype=float)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Non-finite forces parsed from {logfile} (NaN/Inf)")
    return arr


def read_cp2k_total_energy(logfile):
    """
    Read the final total energy: the LAST "ENERGY| Total FORCE_EVAL" line, Hartree.

    NOTE: when &DFT &EXCITED_STATES is active, this already INCLUDES the
    excitation energy (E = E_GS + omega_state) — verified against the
    'Excited State Energy' block and against E_GS + omega explicitly.
    """
    e = None
    with open(logfile) as f:
        for line in f:
            if line.lstrip().startswith("ENERGY| Total FORCE_EVAL"):
                e = float(line.split()[-1])
    if e is None:
        raise ValueError(f"No 'ENERGY| Total FORCE_EVAL' line found in {logfile}")
    return e


def read_cp2k_excitation_energies(logfile):
    """
    R-TDDFPT excitation energies and oscillator strengths.

    Thin wrapper around cp2k_find_excitation_energies (which parses the
    "TDDFPT|" states table and returns plain eV lists).

    Returns:
        omegas (np.ndarray, nstates): excitation energies in Hartree
        fosc   (np.ndarray, nstates): oscillator strengths
    """
    E, F = cp2k_find_excitation_energies(logfile)
    if len(E) == 0:
        raise ValueError(f"No TDDFPT states table found in {logfile}")
    return np.array(E) * units.ev2Ha, np.array(F)


def read_cp2k_excited_state_info(logfile):
    """
    Parse the 'Excited State Energy'/forces block printed by &EXCITED_STATES.

    Returns:
        dict with keys 'omega' (Hartree, precise 10-decimal value for the
        active state) and, for energy-only runs, 'etot' - or None if the block
        is absent (ground-state run).
    """
    omega, etot = None, None
    with open(logfile) as f:
        for line in f:
            if "Excitation Energy [Hartree]" in line:
                omega = float(line.split()[-1])
            elif "Total Energy [Hartree]" in line:
                etot = float(line.split()[-1])
    if omega is None:
        return None
    return {"omega": omega, "etot": etot}


def compute_state_energy_and_force(coords_bohr, params):
    """
    One full electronic-structure evaluation for the non-NBRA driver:
    run CP2K at `coords_bohr` for state params["act_state"], parse everything.

    Returns:
        dict:
            E_total (float): total energy of the ACTIVE state, Hartree
                             (E_GS + omega for excited states)
            E_gs (float): ground-state total energy, Hartree
            forces (np.ndarray (nat,3)): active-state forces, Ha/Bohr
            omegas (np.ndarray): TDDFPT excitation energies, Hartree
            fosc (np.ndarray): oscillator strengths
            E_adi (np.ndarray, nstates+1): total energies of ALL states
                                           [E_gs, E_gs+omega_1, ...]
            logfile (str): path to the CP2K log (for further parsing, e.g.
                           CI amplitudes via read_cp2k_tddfpt_log_file)

    With params["time_dependent"] = False (ground-state-only mode, template
    without &PROPERTIES &TDDFPT and without &EXCITED_STATES): one GS run,
    E_adi = [E_gs], omegas/fosc empty, forces = ground-state forces.

    params["allow_negative_excitation_energy"] (0, the default): an excitation energy at or below zero is refused -
    the reference breaks down at that geometry (check_excitation_energies) - 1 warns at every such step and hands the
    energies over as they are.
    """
    if not params.get("time_dependent", True):
        run_params = dict(params)
        run_params["act_state"] = 0
        logfile = run_cp2k(coords_bohr, run_params)
        E_gs = read_cp2k_total_energy(logfile)
        if params.get("force_source", "active_state") == "none":
            forces = np.zeros((len(params["atom_labels"]), 3))
        else:
            forces = read_cp2k_forces(logfile)
        return {"E_total": E_gs, "E_gs": E_gs, "forces": forces,
                "omegas": np.array([]), "fosc": np.array([]),
                "E_adi": np.array([E_gs]), "logfile": logfile}

    act_state = int(params.get("act_state", 0))

    if params.get("force_source", "active_state") == "all_states":
        # ---- mechanism B: one GS run + Z-vector solves for ALL listed states.
        # Template must have NO &EXCITED_STATES (main forces = ground state)
        # and must carry &TDDFPT &PRINT &FORCES with a LIST line (rewritten
        # from number_of_states). Returns the extra key forces_all (nstates+1, nat, 3).
        logfile = run_cp2k(coords_bohr, params)
        E_gs = read_cp2k_total_energy(logfile)          # no omega included here
        f_gs = read_cp2k_forces(logfile)
        omegas, fosc = read_cp2k_excitation_energies(logfile)
        wd = params.get("working_directory", "wd")
        project = params.get("project", "libra")
        tdfrc = os.path.join(wd, f"{project}-TDFORCE-1_0.tdfrc")
        f_ex, _, _ = read_cp2k_tdfrc(tdfrc)
        nexc = len(omegas)
        missing = [k for k in range(1, nexc + 1) if k not in f_ex]
        if missing:
            raise ValueError(f"states {missing} have no forces in {tdfrc} - "
                             f"check the LIST line and keep THRESHOLD 0.0 "
                             f"(dark states are screened otherwise)")
        forces_all = np.stack([f_gs] + [f_ex[k] for k in range(1, nexc + 1)])
        if not params.get("spin_flip", 0):       # spin-flip roots lie below their reference by construction
            check_excitation_energies(omegas, F"{wd} step {params.get('timestep', '?')}",
                                      params.get("allow_negative_excitation_energy", 0))
        E_adi = np.concatenate(([E_gs], E_gs + omegas))
        return {"E_total": float(E_adi[act_state]), "E_gs": E_gs,
                "forces": forces_all[act_state], "forces_all": forces_all,
                "omegas": omegas, "fosc": fosc, "E_adi": E_adi, "logfile": logfile}

    logfile = run_cp2k(coords_bohr, params)

    E_total = read_cp2k_total_energy(logfile)
    if params.get("force_source", "active_state") == "none":
        forces = np.zeros((len(params["atom_labels"]), 3))
    else:
        forces = read_cp2k_forces(logfile)
    omegas, fosc = read_cp2k_excitation_energies(logfile)

    if act_state == 0:
        E_gs = E_total
    else:
        info = read_cp2k_excited_state_info(logfile)
        if info is not None:
            # &EXCITED_STATES template: the FORCE_EVAL total includes the
            # active state's omega (10-decimal in the excited-state block)
            E_gs = E_total - info["omega"]
        elif params.get("force_source", "active_state") == "active_state":
            # force_source active_state asks for the force of act_state, but the run carries no
            # excited-state block - the FORCES block is the ground state's
            raise ValueError(
                f"act_state = {act_state} with force_source active_state, but {logfile} carries no "
                f"excited-state block - the template's &EXCITED_STATES section is absent or inactive "
                f"and the FORCES block is the ground state's; activate the section (STATE is "
                f"rewritten per step) or use force_source gs / all_states")
        else:
            # no Excited State Energy block (all_states / forces-free
            # templates run the ground state): the total IS E_gs -
            # subtracting omegas[act_state-1] here shifted every diagonal
            # by the geometry-dependent omega_act
            E_gs = E_total

    if not params.get("spin_flip", 0):           # spin-flip roots lie below their reference by construction
        check_excitation_energies(omegas, F"{params.get('working_directory', 'wd')} step {params.get('timestep', '?')}",
                                  params.get("allow_negative_excitation_energy", 0))
    E_adi = np.concatenate(([E_gs], E_gs + omegas))
    return {"E_total": E_total, "E_gs": E_gs, "forces": forces,
            "omegas": omegas, "fosc": fosc, "E_adi": E_adi, "logfile": logfile}


def fd_force_check(coords_bohr, params, atom, dim, h=0.01):
    """
    Finite-difference validation of the analytic force on one component.

    Runs two displaced CP2K calculations (+h/-h Bohr on atom/dim) in separate
    subdirectories and returns the central-difference force of the ACTIVE
    state's total energy. Compare with read_cp2k_forces()[atom, dim].

    Args:
        coords_bohr (array-like, 3N): geometry, Bohr
        params (dict): same as run_cp2k (act_state selects the state)
        atom (int): 0-based atom index
        dim (int): 0=x, 1=y, 2=z
        h (float): displacement, Bohr

    Returns:
        float: -(E(+h) - E(-h)) / (2h), Hartree/Bohr
    """
    wd0 = params.get("working_directory", "wd")
    E = {}
    for sgn, tag in ((+1.0, "p"), (-1.0, "m")):
        qd = np.array(coords_bohr, dtype=float).copy()
        qd[3 * atom + dim] += sgn * h
        pd = dict(params)
        pd["working_directory"] = f"{wd0}_fd_{atom}{'xyz'[dim]}{tag}"
        E[tag] = compute_state_energy_and_force(qd, pd)["E_total"]
    return -(E["p"] - E["m"]) / (2.0 * h)


def _two_spinor(S):
    """alpha (+) beta block-diagonal spinor matrix. S is either a single array
    (restricted: the block is duplicated, = data_conv.form_block_matrix(S, 0, 0, S))
    or an (S_alpha, S_beta) pair (UKS)."""
    Sa, Sb = S if isinstance(S, (tuple, list)) else (S, S)
    return data_conv.form_block_matrix(Sa, np.zeros((Sa.shape[0], Sb.shape[1])),
                                       np.zeros((Sb.shape[0], Sa.shape[1])), Sb)


def molden_spin_counts(molden_file):
    """
    Per-spin MO counts from a CP2K molden file. The channels are UNEQUAL in
    general: CP2K stores nelec_spin + ADDED_MOS orbitals per spin, so e.g. a
    triplet has two more alpha MOs than beta - a half-split of the stacked
    [MO] section misassigns the channels.

    Returns:
        (n_alpha, n_beta) - n_beta is 0 for restricted files
    """
    with open(molden_file) as f:
        txt = f.read()
    return txt.count("Spin= Alpha"), txt.count("Spin= Beta")


def load_molden_data(molden_file, is_spherical=True, isUKS=False):
    """
    Read a CP2K molden file into libint shells + AO-resorted MO coefficients.

    UKS molden files carry the alpha and beta MOs stacked (alpha first) - with
    isUKS=True the stack is split and the beta channel returned alongside as
    C_b / E_b (same AO resorting - the AO order is a basis property).

    Returns:
        dict: shell (libint shells), C (nmo x nao, resorted to libint AO order),
              E (nmo, orbital energies in Hartree), resort_idx, nspin
              (+ C_b / E_b for isUKS=True)
    """
    na, nb = molden_spin_counts(molden_file)
    if (nb > 0) != bool(isUKS):
        raise ValueError(F"{molden_file} carries nspin={2 if nb else 1} but isUKS={isUKS} - "
                         F"the CP2K template's UKS/MULTIPLICITY must match the isUKS parameter")
    shell, l_vals = molden_methods.molden_file_to_libint_shell(molden_file, is_spherical)
    C, E = molden_methods.eigenvectors_molden(molden_file, nbasis(shell), l_vals)
    idx = resort_molog_eigenvectors(
        l_vals, molden_methods.molden_purity(molden_file, l_vals))
    C = np.array([c[idx] for c in C])
    E = np.array(E)
    out = {"shell": shell, "resort_idx": np.array(idx), "nspin": 2 if isUKS else 1}
    if isUKS:
        out.update({"C": C[:na], "E": E[:na],
                    "C_b": C[na:na + nb], "E_b": E[na:na + nb]})
    else:
        out.update({"C": C, "E": E})
    return out


def mo_window_matrix(C_bra, AO, C_ket, lowest_orbital, highest_orbital):
    """C_bra[w] AO C_ket[w]^T over the MO window w = [lowest_orbital - 1, highest_orbital) as an ndarray:
    the window rows enter the MATRIX products (dgemm), the bilinear form of the other stored MOs is never
    formed. AO is the libint MATRIX of the AO integrals, C_bra / C_ket the MO coefficient rows (nmo x nao),
    the same object for a same-time matrix. Shared by the driver's mo_overlap and the libint step-2 branch."""
    lo, hi = lowest_orbital - 1, highest_orbital
    if np.iscomplexobj(C_bra) or np.iscomplexobj(C_ket):
        # complex coefficients: the complex bilinear form and its real part - the real parts of the inputs
        # would drop the Im(C) AO Im(C)^T term
        AOn = data_conv.MATRIX2nparray(AO, np.float64)
        return np.ascontiguousarray((np.asarray(C_bra[lo:hi]) @ AOn @ np.asarray(C_ket[lo:hi]).T).real)
    Cb = data_conv.nparray2MATRIX(C_bra[lo:hi])
    Ck = Cb if C_ket is C_bra else data_conv.nparray2MATRIX(C_ket[lo:hi])
    return data_conv.MATRIX2nparray(Cb * AO * Ck.T(), np.float64)


def mo_overlap(data1, data2, lowest_orbital, highest_orbital, nprocs=1):
    """
    Windowed MO overlap  S_ij = <phi_i(R1)|phi_j(R2)>  (one spin channel).

    data1/data2 come from load_molden_data (possibly the same object for
    same-time overlaps). The AO overlap is computed with libint for the pair
    of geometries - the MO matrix is sliced to the 1-based orbital window
    [lowest_orbital, highest_orbital].

    Returns:
        np.ndarray (norb_w, norb_w)

    Raises ValueError when the window does not fit the stored MOs (python
    slicing would silently truncate or wrap).
    """
    for d in (data1, data2):
        nmo = d["C"].shape[0]
        if not 1 <= lowest_orbital <= highest_orbital <= nmo:
            raise ValueError(F"orbital window [{lowest_orbital}, {highest_orbital}] does "
                             F"not fit the {nmo} stored MOs (1-based) - increase ADDED_MOS "
                             F"in the template or adjust lowest_orbital/highest_orbital")
    # the libint MATRIX enters the window contraction as it is (window first: O(win*nao^2))
    return mo_window_matrix(data1["C"], compute_overlaps(data1["shell"], data2["shell"], nprocs), data2["C"],
                            lowest_orbital, highest_orbital)


def align_mo_phases(C_prev_aligned, data_curr, St_mo):
    """
    Fix the random MO phases of the current step against the previous one:
    flip the sign of every current MO whose time-overlap diagonal is negative.

    Args:
        C_prev_aligned: unused except for interface symmetry (phases are
            defined by St_mo, which must be <prev_aligned | curr_raw>)
        data_curr (dict): unused here - the CALLER applies the returned
            phases to its MO matrix - kept for call-site symmetry
        St_mo (np.ndarray): time-overlap computed with the RAW current MOs,
            windowed, one spin channel - fixed in place (columns flipped)

    Returns:
        phases (np.ndarray, norb_w): the +-1 factors applied (window orbitals)
    """
    phases = np.sign(np.diag(St_mo))
    phases[phases == 0] = 1.0
    St_mo *= phases[np.newaxis, :]
    return phases


# ========================= TDDFPT CI data ==================================


def tddfpt_log_ci_tuple(out):
    """The CI data of read_cp2k_tddfpt_log_file as the master 4-tuple (E_eV, configs, amplitudes, spins) whichever
    form the reader returned - the devel pair (info, [E_Ha, configs, amplitudes, spins]) or the 4-tuple itself.
    Energies as a float array in eV, configs as lists of lists, amplitudes as float arrays, spins as lists (all
    'alp' when the reader gave none)."""
    if len(out) == 2:
        info, data = out
        E_ev = np.asarray(data[0], dtype=float) / units.ev2Ha
        basis = [np.asarray(c, dtype=int).tolist() for c in data[1]]
        coeff = [np.asarray(a, dtype=float) for a in data[2]]
        spin = list(data[3]) if len(data) > 3 else [["alp"] * len(b) for b in basis]
        return E_ev, basis, coeff, spin
    E_ev, basis, coeff, spin = out
    return (np.asarray(E_ev, dtype=float), [list(b) for b in basis], [np.asarray(a, dtype=float) for a in coeff],
            list(spin))


def read_ci_data(logfile, nstates, ci_threshold=0.01, lowest_orbital=1, highest_orbital=int(1e10),
                 isUKS=False):
    """
    Parse TDDFPT excitation energies + CI expansions from a CP2K log.

    Thin wrapper around read_cp2k_tddfpt_log_file (master format). The cut
    retains configs by |C|^2 > ci_threshold - the log itself only prints
    |C| >= 5e-2, the floor of any log-based read.

    Returns:
        dict: E (np.ndarray nexc, Hartree), configs (list per state of [occ, vir]
              ABSOLUTE 1-based orbital pairs, per spin channel), amps (list per
              state of np.ndarray, NORMALIZED after tolerance truncation),
              spins (list per state, 'alp'/'bet' - beta appears for isUKS logs,
              whose excitation analysis labels every config with its spin),
              window_drops (np.ndarray nexc, the TOTAL CI weight each state
              loses to the read chain - the log's print floor, the tolerance
              cut and the [lowest_orbital, highest_orbital] clip, composed
              against the TDA unit norm - the renormalization below hides it
              from any later norm)

    UKS caveat: the CP2K analysis print (2026.1-dev) decodes the alpha-channel
    flat indices with the beta-channel dimensions, so the alpha [occ, vir]
    labels come out corrupted whenever the channels differ (beta labels and
    all amplitudes/energies are fine) - prefer the NAMD_PRINT vectors for UKS.
    """
    pp = {"logfile_name": logfile, "number_of_states": nstates,
          "ci_threshold": ci_threshold, "isUKS": bool(isUKS)}
    E_ev, basis, coeff, spin = tddfpt_log_ci_tuple(read_cp2k_tddfpt_log_file(pp))
    E = E_ev[:nstates] * units.ev2Ha
    basis = [list(b) for b in basis[:nstates]]
    coeff = coeff[:nstates]
    spin = spin[:nstates]
    # the parser reads only orbital_space - clip the configs to the
    # requested window here, as ci_data_from_newtonx does (out-of-window
    # amplitudes cannot be represented in the windowed overlap machinery)
    lo_w, hi_w = int(lowest_orbital), int(highest_orbital)
    amps = []
    drops = np.zeros(len(basis))
    for k in range(len(basis)):
        keep = [j for j, c in enumerate(basis[k])
                if lo_w <= int(c[0]) and int(c[1]) <= hi_w]
        if not keep:
            raise ValueError(F"read_ci_data: state {k + 1} retains no configs "
                             F"inside orbitals [{lo_w}, {hi_w}] of {logfile}")
        total2 = float(np.sum(np.asarray(coeff[k], dtype=float) ** 2))
        if len(keep) < len(basis[k]):
            basis[k] = [basis[k][j] for j in keep]
            spin[k] = [spin[k][j] for j in keep]
        a = np.array([coeff[k][j] for j in keep], dtype=float)
        drops[k] = 1.0 - float(np.sum(a ** 2)) / total2
        if drops[k] > 1e-6:
            _report_drop("read_ci_data", k + 1, F"dropped CI weight {drops[k]:.2e} to the orbital window "
                         F"[{lo_w}, {hi_w}] (vector renormalized)")
        amps.append(a / np.linalg.norm(a))
    rd = pp.get("ci_read_drops")
    if rd is not None:
        n = min(len(rd), len(drops))
        drops[:n] = compose_drops(rd[:n], drops[:n])
    return {"E": E, "configs": basis, "amps": amps, "spins": spin,
            "window_drops": drops}


# ===================== Backend A: Slater determinants ======================


def sd_overlaps(sd_states, St_mo, S_mo_prev, S_mo_curr, orthonormalize=True,
                sd_states_prev=None, kernel="auto", cache=None):
    """
    SD overlap matrices from windowed one-spin MO overlaps.

    Args:
        sd_states: signed-spin-orbital SD list (GS first), window-relative -
            this is the CURRENT (ket) basis
        St_mo, S_mo_prev, S_mo_curr: (norb_w x norb_w) MO matrices - a single
            array is used for both spin blocks (restricted), an
            (alpha, beta) tuple/list gives each channel its own block (UKS -
            both channels over the same orbital window)
        orthonormalize: normalization of the SD overlaps:
            - "lowdin" or True: Lowdin S^-1/2 sandwiches, both factors
              recomputed from this step's same-time overlaps (the step3
              convention, apply_orthonormalization_scipy) [default]
            - "lowdin_cached": the same Lowdin sandwich, but the bra factor
              S_prev^-1/2 is reused from the previous call via `cache` (the
              cp2k_compute_adi_nbra convention). The cache is guarded by a
              digest of the source overlaps, SD list and kernel (the step3
              guard) and recomputes on any mismatch, so results are
              bit-identical to "lowdin" - a hit is one fractional matrix
              power cheaper - a saving that matters in file-based
              post-processing, not next to a CP2K call
            - "none" or False: raw determinant overlaps (the historical
              dftb_compute_adi behavior - upstream moved that driver to
              Lowdin in 2026-04)
        sd_states_prev: previous-step (bra) SD list if it differs from the
            current one (e.g. per-step energy-sorted bases) [default: sd_states]
        kernel: SD determinant kernel - same names as step3's
            sd_overlap_kernel: "auto" [default] | "batched" | "lemma" | "per_pair"
        cache: mutable dict for the "lowdin_cached" mode - reads and updates
            cache["s_ihalf"] / cache["digest"] (S^-1/2 of this step's ket
            basis and its content key)

    Returns:
        st_sd (nSD x nSD), s_sd_curr (nSD x nSD)
    """
    mode = orthonormalize
    if mode is True:
        mode = "lowdin"
    elif mode is False or mode is None:
        mode = "none"
    if mode not in ("none", "lowdin", "lowdin_cached"):
        raise ValueError(f"unknown orthonormalize mode: {orthonormalize}")
    if mode == "lowdin_cached" and cache is None:
        raise ValueError("orthonormalize='lowdin_cached' requires a cache dict")
    ovlp = mapping.sd_overlap_kernel(kernel)
    if sd_states_prev is None:
        sd_states_prev = sd_states
    n_half = (St_mo[0] if isinstance(St_mo, (tuple, list)) else St_mo).shape[0]
    # the kernels return listed-order overlaps - consistent with the SD2CI
    # amplitudes (built without parities) as-is
    st = ovlp(sd_states_prev, sd_states, _two_spinor(St_mo))
    s1 = ovlp(sd_states_prev, sd_states_prev, _two_spinor(S_mo_prev))
    s2 = ovlp(sd_states, sd_states, _two_spinor(S_mo_curr))
    if mode == "lowdin":
        # two factorizations, not four: the composed helper calls
        # re-factorized s2 three times
        u1 = ortho.get_Lowdin_scipy(s1)
        u2 = ortho.get_Lowdin_scipy(s2)
        st = np.linalg.multi_dot([u1.conj().T, st, u2])
        s2 = np.linalg.multi_dot([u2.conj().T, s2, u2])
    elif mode == "lowdin_cached":
        i1 = None
        if cache.get("digest") == ortho.lowdin_digest(S_mo_prev, repr(sd_states_prev) + kernel):
            i1 = cache.get("s_ihalf")
        if i1 is None:
            i1 = ortho.get_Lowdin_scipy(s1)
        i2 = ortho.get_Lowdin_scipy(s2)
        st = np.linalg.multi_dot([i1.conj().T, st, i2])
        s2 = np.linalg.multi_dot([i2.conj().T, s2, i2])
        cache.update(s_ihalf=i2,
                     digest=ortho.lowdin_digest(S_mo_curr, repr(sd_states) + kernel))
    return st, s2


# ======================= Backend B: citools CSFs ===========================


def ci_overlap_citools(St_mo, ci_prev, ci_curr, homo, lowest_orbital, highest_orbital, nstates):
    """
    CI time-overlap via the citools CSF machinery (spin-adapted singlets).

    Args:
        St_mo: windowed one-spin MO time-overlap (norb_w x norb_w)
        ci_prev, ci_curr: read_ci_data dicts (ABSOLUTE orbital indices)
        homo: absolute 1-based HOMO index
        nstates: total number of states INCLUDING the ground state

    Returns:
        np.ndarray (nstates x nstates)
    """
    data_prev = [ci_prev["E"], [np.array(c) for c in ci_prev["configs"]], ci_prev["amps"]]
    data_curr = [ci_curr["E"], [np.array(c) for c in ci_curr["configs"]], ci_curr["amps"]]
    orbital_space = list(range(lowest_orbital, highest_orbital + 1))
    ovlp_params = {"homo_indx": homo,
                   "nocc": homo - lowest_orbital,
                   "nvirt": highest_orbital - homo,
                   "nelec": (homo - lowest_orbital + 1) * 2,
                   "nstates": nstates,
                   "active_space": orbital_space,
                   "orbital_space": orbital_space}
    st_ci = ci.overlap(_two_spinor(St_mo), data_prev, data_curr, ovlp_params)
    return np.array(st_ci).real


def make_overlap_deltat_input(template_file, csr_write=True):
    """
    Derives the OVERLAP_DELTAT companion input from a regular CP2K template,
    so ao_overlap_method="cp2k" does not require a hand-written
    es_overlap_deltat_* file.

    Transformation rules (everything else - basis sets, XC, SCF, CELL, KINDs -
    is kept verbatim so the overlap run matches the parent electronic
    structure):
        - GLOBAL RUN_TYPE -> ENERGY
        - the &PROPERTIES (TDDFPT), &VDW_POTENTIAL and &MOTION sections are
          dropped (dispersion diverges on the doubled geometry)
        - the &EXCITED_STATES section is replaced by the OVERLAP_DELTAT switch
          (added when the parent has none)
        - csr_write=True adds the &S_CSR_WRITE print (the sparse fast path of
          the Libra CP2K patch) - csr_write=False adds a dense &AO_MATRICES
          OVERLAP print instead - stock-CP2K-compatible, read from the log by
          the same caller
        - CONNECTIVITY OFF is enforced in every &TOPOLOGY section (the doubled
          xyz would otherwise trip the topology generation)
        - the electronic state is re-posed for the doubled system: UKS / LSD /
          SPIN_POLARIZED and MULTIPLICITY are dropped (doubling makes the
          electron count even, so an open-shell parent multiplicity becomes
          inconsistent - the AO overlap is basis-only and spin-independent
          anyway) and any CHARGE is doubled to keep the parity correct

    Args:
        template_file ( string ): path to the parent CP2K input template
        csr_write ( Boolean ): include the &S_CSR_WRITE print [ default: True ]

    Returns:
        string: the text of the derived OVERLAP_DELTAT input
    """
    with open(template_file) as f:
        lines = f.read().splitlines()

    DROP = ("PROPERTIES", "VDW_POTENTIAL", "MOTION")
    # the overlap must be printed somewhere: sparse &S_CSR_WRITE (the Libra
    # CP2K patch) or the dense &AO_MATRICES log print (stock CP2K). The dense
    # print is OWNED by this generator: the source's &AO_MATRICES section (any
    # matrix selection, e.g. the KOHN_SHAM_MATRIX print of a POD template) is
    # dropped and one OVERLAP T section emitted - a substring test on the section
    # name once passed a KOHN_SHAM-only section as an overlap request
    have_out = _scan_overlap_template("\n".join(lines))[0] if csr_write else False
    out = []
    stack = []
    skip_until = None      # stack depth at which a dropped section ends
    did_excited = False

    def emit_excited(indent):
        out.append(F"{indent}&EXCITED_STATES T")
        out.append(F"{indent}  OVERLAP_DELTAT T")
        out.append(F"{indent}&END EXCITED_STATES")

    def emit_overlap_print(indent):
        if csr_write:
            out.append(F"{indent}&S_CSR_WRITE ON")
            out.append(F"{indent}  THRESHOLD 1.0E-12")
            out.append(F"{indent}&END S_CSR_WRITE")
        else:
            out.append(F"{indent}&AO_MATRICES")
            out.append(F"{indent}  OVERLAP T")
            out.append(F"{indent}  NDIGITS 12")
            out.append(F"{indent}&END AO_MATRICES")

    for ln in lines:
        word = ln.strip()
        up = word.upper()
        indent = ln[:len(ln) - len(ln.lstrip())]
        if up.startswith("&END"):
            if skip_until is not None:
                if len(stack) == skip_until:
                    skip_until = None
                stack.pop()
                continue
            if stack and stack[-1] == "DFT":
                if not did_excited:
                    emit_excited(indent + "  ")
                    did_excited = True
                if not have_out:
                    out.append(F"{indent}  &PRINT")
                    emit_overlap_print(indent + "    ")
                    out.append(F"{indent}  &END PRINT")
                    have_out = True
            stack.pop()
            out.append(ln)
            continue
        if up.startswith("&"):
            name = up[1:].split()[0] if len(up) > 1 else ""
            if skip_until is not None:
                stack.append(name)
                continue
            if name in DROP or (name == "EXCITED_STATES" and "DFT" in stack) \
                    or (name == "AO_MATRICES" and not csr_write):
                stack.append(name)
                skip_until = len(stack)
                if name == "EXCITED_STATES" and not did_excited:
                    emit_excited(indent)
                    did_excited = True
                continue
            stack.append(name)
            out.append(ln)
            if name == "PRINT" and stack[-2:-1] == ["DFT"] and not have_out:
                emit_overlap_print(indent + "  ")
                have_out = True
            if name == "TOPOLOGY":
                pass    # CONNECTIVITY enforced in the per-section walk below
            continue
        if skip_until is not None:
            continue
        if up.startswith("RUN_TYPE") and stack and stack[-1] == "GLOBAL":
            out.append(F"{indent}RUN_TYPE ENERGY")
            continue
        if stack and stack[-1] == "DFT":
            key = up.split()[0] if up else ""
            if key in ("UKS", "LSD", "SPIN_POLARIZED", "MULTIPLICITY"):
                continue    # doubled system: re-posed as closed shell (S is spin-independent)
            if key == "CHARGE":
                out.append(F"{indent}CHARGE {2 * int(word.split()[1])}")
                continue
        out.append(ln)

    # every &TOPOLOGY section ends up with exactly CONNECTIVITY OFF:
    # existing directives are replaced, absent ones injected
    fixed = []
    in_topo = False
    topo_sub = []          # subsection names inside the current &TOPOLOGY
    topo_done = False
    for ln in out:
        word = ln.strip()
        up = word.upper()
        indent = ln[:len(ln) - len(ln.lstrip())]
        if in_topo and up.startswith("&END"):
            if topo_sub:
                topo_sub.pop()
            else:
                if not topo_done:
                    fixed.append(F"{indent}  CONNECTIVITY OFF")
                in_topo = False
            fixed.append(ln)
            continue
        if up.startswith("&TOPOLOGY"):
            in_topo = True
            topo_done = False
            fixed.append(ln)
            continue
        if in_topo and up.startswith("&"):
            topo_sub.append(up[1:].split()[0] if len(up) > 1 else "")
            fixed.append(ln)
            continue
        if in_topo and not topo_sub and up.startswith("CONNECTIVITY"):
            fixed.append(F"{indent}CONNECTIVITY OFF")
            topo_done = True
            continue
        fixed.append(ln)
    return "\n".join(fixed) + "\n"



_TEMPLATE_TEXTS = {}


def _template_text(path):
    """The template file's text, cached per (mtime, size): the pre-run
    validators run every trajectory-step and the file rarely changes."""
    st = os.stat(path)
    key = (st.st_mtime_ns, st.st_size)
    hit = _TEMPLATE_TEXTS.get(path)
    if hit is None or hit[0] != key:
        with open(path) as f:
            hit = (key, f.read())
        _TEMPLATE_TEXTS[path] = hit
    return hit[1]


def _template_has_section(text, name):
    """Comment-stripped scan: an active &NAME section (argument not OFF)."""
    for l in text.splitlines():
        ls = l.split("#")[0].split("!")[0].strip().upper()
        if ls.startswith(F"&{name}"):
            t = ls.split()
            return not (len(t) > 1 and t[1] == "OFF")
    return False


CP2K_PRINT_LEVELS = {"ON": -1, "SILENT": 0, "LOW": 1, "MEDIUM": 2, "HIGH": 3, "DEBUG": 4, "OFF": 5}


def read_cp2k_print_key(template, path, default):
    """Whether a CP2K input writes the print key at the end of the section path, e.g. ("SCF", "PRINT", "RESTART"), as
    (written, key level, run level). CP2K writes a print key when the run's &GLOBAL PRINT_LEVEL (IOLEVEL, MEDIUM when
    absent) reaches the key's level: the section's argument (ON at every level, OFF at none, SILENT for a bare section),
    default - the key's own level in CP2K - when the input has no such section. Comment lines are not read, a level CP2K
    does not know is refused."""
    path = [name.upper() for name in path]
    stack = []
    key_level, run_level = default.upper(), "MEDIUM"
    for line in _template_text(template).splitlines():
        keyword, code = cp2k_keyword(line)
        if not keyword:
            continue
        if keyword.startswith("&END"):
            if stack:
                stack.pop()
        elif keyword.startswith("&"):
            stack.append(keyword[1:])
            if stack[-len(path):] == path:
                key_level = (code.split()[1:] or ["SILENT"])[0].upper()
        elif stack == ["GLOBAL"] and keyword in ("PRINT_LEVEL", "IOLEVEL"):
            run_level = (code.split()[1:] or [""])[0].upper()
    if key_level not in CP2K_PRINT_LEVELS:
        raise ValueError(F"{template}: &{' &'.join(path)} {key_level} - CP2K's print levels are {', '.join(CP2K_PRINT_LEVELS)}")
    if run_level not in ("SILENT", "LOW", "MEDIUM", "HIGH", "DEBUG"):
        raise ValueError(F"{template}: &GLOBAL PRINT_LEVEL {run_level} - SILENT, LOW, MEDIUM, HIGH or DEBUG")
    return CP2K_PRINT_LEVELS[run_level] >= CP2K_PRINT_LEVELS[key_level], key_level, run_level


def template_sets_keyword(template, keyword, value=""):
    """Whether an uncommented line of a CP2K input sets the keyword, with value (case-insensitive) in its text when given."""
    for line in _template_text(template).splitlines():
        name, code = cp2k_keyword(line)
        if name == keyword.upper() and value.lower() in code.lower():
            return True
    return False


def cp2k_logical(words):
    """The value of a CP2K logical keyword or section argument from the words after its name - true for a lone name."""
    return (words or ["T"])[0].upper() in ("1", "T", ".T.", "TRUE", ".TRUE.", "Y", "YES", "ON")


def template_is_overlap_run(template):
    """Whether the CP2K input is an overlap run: OVERLAP_DELTAT of &EXCITED_STATES true - a lone keyword is, an explicit F or
    no keyword is not."""
    stack, overlap = [], False
    for line in _template_text(template).splitlines():
        keyword, code = cp2k_keyword(line)
        if keyword.startswith("&END"):
            if stack:
                stack.pop()
        elif keyword.startswith("&"):
            stack.append(keyword[1:])
        elif stack[-1:] == ["EXCITED_STATES"] and keyword == "OVERLAP_DELTAT":
            overlap = cp2k_logical(code.split()[1:])
    return overlap


def template_runs_scf(template):
    """Whether CP2K runs an SCF for the input - the SCF is what restarts from a wfn file and writes one. None for an overlap
    run (OVERLAP_DELTAT) and for the non-self-consistent methods: xTB at GFN_TYPE 0, DFTB with SELF_CONSISTENT off, the
    Harris method (&HARRIS_METHOD on)."""
    stack = []
    method, gfn_type, self_consistent, harris = "GPW", "1", True, False
    for line in _template_text(template).splitlines():
        keyword, code = cp2k_keyword(line)
        words = code.split()[1:]
        if keyword.startswith("&END"):
            if stack:
                stack.pop()
        elif keyword.startswith("&"):
            stack.append(keyword[1:])
            if stack[-2:] == ["DFT", "HARRIS_METHOD"]:
                harris = cp2k_logical(words)
        elif stack[-1:] == ["QS"] and keyword == "METHOD" and words:
            method = words[0].upper()
        elif stack[-1:] == ["XTB"] and keyword == "GFN_TYPE" and words:
            gfn_type = words[0].upper()
        elif stack[-1:] == ["DFTB"] and keyword == "SELF_CONSISTENT":
            self_consistent = cp2k_logical(words)
    return not (template_is_overlap_run(template) or harris or (method == "XTB" and gfn_type == "0")
                or (method == "DFTB" and not self_consistent))


def template_runs_tblite(template):
    """Whether the CP2K input asks for xTB's tblite backend: GFN_TYPE TBLITE of &XTB or an active &TBLITE section there. A
    commented-out line, &TBLITE OFF and &TBLITE_MIXER do not ask for it."""
    stack = []
    for line in _template_text(template).splitlines():
        keyword, code = cp2k_keyword(line)
        words = code.split()[1:]
        if keyword.startswith("&END"):
            if stack:
                stack.pop()
        elif keyword.startswith("&"):
            stack.append(keyword[1:])
            if stack[-2:] == ["XTB", "TBLITE"] and cp2k_logical(words):
                return True
        elif stack[-1:] == ["XTB"] and keyword == "GFN_TYPE" and words and words[0].upper() == "TBLITE":
            return True
    return False


def template_writes_wfn_restart(template):
    """Whether a run of the CP2K input writes its wfn restart file: an SCF (template_runs_scf) with &SCF &PRINT &RESTART on by
    the print rule (read_cp2k_print_key)."""
    return template_runs_scf(template) and read_cp2k_print_key(template, ("SCF", "PRINT", "RESTART"), "LOW")[0]


def refuse_unwritten_wfn_restart(template, reader, where):
    """Refuses a CP2K input that writes no wfn restart file - it runs no SCF (template_runs_scf), or &SCF &PRINT &RESTART is
    off against the input's print level. reader says what takes the file: without it CP2K starts from the atomic guess and
    warns in its own log alone."""
    if not template_runs_scf(template):
        raise ValueError(F"{where}: {template} writes no wfn restart file (CP2K runs no SCF for it) and {reader}")
    written, key_level, run_level = read_cp2k_print_key(template, ("SCF", "PRINT", "RESTART"), "LOW")
    if not written:
        raise ValueError(F"{where}: {template} writes no wfn restart file (&SCF &PRINT &RESTART {key_level} at &GLOBAL PRINT_LEVEL "
                         F"{run_level}) and {reader} - set &RESTART on")


def refuse_missing_wfn_restart(restart, template, reader, where):
    """Refuses to go on when a finished CP2K run left no wfn restart file although its input writes one (a FILENAME or an
    &EACH in &SCF &PRINT &RESTART keeps the default file from appearing) - reader says what takes the file."""
    if not os.path.isfile(restart):
        raise RuntimeError(F"{where}: the run of {template} left no {restart} and {reader} - CP2K would start from the "
                           F"atomic guess. See &SCF &PRINT &RESTART of the template (FILENAME, &EACH) and the run's log")


def wfn_restart_stamp(restart, set_back=False):
    """What tells one writing of a file from the next - its inode, modification time and size, None for a file that
    is not there. set_back True - the stamp before a run that is to rewrite the file - first sets the file's
    modification time back by the smallest step its file system resolves: a rewrite in place (BACKUP_COPIES 0 keeps
    the inode, the size is the same) within one tick of that clock - whole seconds on some shares - carries the time
    the file had and would read as no rewrite. A file whose time cannot be set keeps its stamp."""
    if not os.path.isfile(restart):
        return None
    status = os.stat(restart)
    step = 1
    while set_back and step < status.st_mtime_ns:
        try:
            os.utime(restart, ns=(status.st_atime_ns, status.st_mtime_ns - step))
        except OSError:
            break
        earlier = os.stat(restart)
        if earlier.st_mtime_ns < status.st_mtime_ns:
            status = earlier
            break
        step *= 2
    return (status.st_ino, status.st_mtime_ns, status.st_size)


def refuse_stale_wfn_restart(restart, before, template, reader, where):
    """Refuses to go on when a finished CP2K run did not rewrite a wfn restart file its input writes - before is the file's
    wfn_restart_stamp taken before the run, reader says what takes the file. For a file an earlier run can have left under the
    same name - it is there whatever this run did. A ValueError, which run_cp2k does not retry."""
    after = wfn_restart_stamp(restart)
    if after is None:
        raise ValueError(F"{where}: the run of {template} left no {restart} and {reader}. See &SCF &PRINT &RESTART of the "
                         F"template (FILENAME, &EACH) and the run's log")
    if after == before:
        raise ValueError(F"{where}: the run of {template} did not rewrite {restart} (the file there is an earlier run's) and "
                         F"{reader}. See &SCF &PRINT &RESTART of the template (FILENAME, &EACH) and the run's log")


def _cell_from_lengths(lengths, angles):
    """The A, B, C vectors of the ABC lengths and the ALPHA_BETA_GAMMA angles (degrees): a along x, b in the xy plane."""
    def cos(x):
        return 0.0 if x == 90.0 else math.cos(math.radians(x))
    a, b, c = lengths
    alpha, beta, gamma = angles
    sin_gamma = math.sin(math.radians(gamma))
    cx = c * cos(beta)
    cy = c * (cos(alpha) - cos(beta) * cos(gamma)) / sin_gamma
    cz = math.sqrt(max(c * c - cx * cx - cy * cy, 0.0))
    return [a, 0.0, 0.0], [b * cos(gamma), b * sin_gamma, 0.0], [cx, cy, cz]


def read_cp2k_cell(template):
    """The cell of a CP2K input's &SUBSYS &CELL as (A, B, C, periodic): the vectors in Angstrom as lists of three floats (ABC
    lengths and ALPHA_BETA_GAMMA angles converted, a along x and b in the xy plane), periodic as the PERIODIC value in CP2K's
    spelling (XYZ when the keyword is absent). Comment lines and a nested &CELL_REF are not read, CELL_FILE_NAME and a unit
    other than angstrom are refused."""
    stack = []
    vectors, lengths, angles, periodic, seen = {}, None, None, None, False
    for line in _template_text(template).splitlines():
        keyword, code = cp2k_keyword(line)
        if not keyword:
            continue
        if keyword.startswith("&END"):
            if stack:
                stack.pop()
            continue
        if keyword.startswith("&"):
            stack.append(keyword[1:])
            if stack[-2:] == ["SUBSYS", "CELL"]:
                seen = True
            continue
        if stack[-2:] != ["SUBSYS", "CELL"]:
            continue
        values = code.split()[1:]
        unit = None
        if values and values[0].startswith("["):
            unit = values[0].strip("[]").lower()
            values = values[1:]
        if keyword in ("A", "B", "C", "ABC") and unit not in (None, "angstrom"):
            raise ValueError(F"{template}: &CELL {keyword} in [{unit}] - the cell is read in angstrom")
        if keyword in ("A", "B", "C"):
            vectors[keyword] = [float(v) for v in values[:3]]
        elif keyword == "ABC":
            lengths = [float(v) for v in values[:3]]
        elif keyword == "ALPHA_BETA_GAMMA":
            if unit not in (None, "deg"):
                raise ValueError(F"{template}: &CELL ALPHA_BETA_GAMMA in [{unit}] - the angles are read in degrees")
            angles = [float(v) for v in values[:3]]
        elif keyword == "PERIODIC":
            periodic = values[0].upper()
        elif keyword == "CELL_FILE_NAME":
            raise ValueError(F"{template}: the cell comes from CELL_FILE_NAME - set A_cell_vector, B_cell_vector and "
                             F"C_cell_vector in the runner")
    if not seen:
        raise ValueError(F"{template} has no &SUBSYS &CELL section")
    if len(vectors) == 3 and lengths is None:
        A, B, C = vectors["A"], vectors["B"], vectors["C"]
    elif lengths is not None and not vectors:
        A, B, C = _cell_from_lengths(lengths, angles or [90.0, 90.0, 90.0])
    else:
        raise ValueError(F"{template}: &CELL gives the vectors {sorted(vectors)} and ABC {lengths} - A, B, C or ABC, "
                         F"not both nor a part")
    return A, B, C, periodic or "XYZ"


def fill_cell_from_template(params, template):
    """A periodic run's cell from the template's &SUBSYS &CELL: A_cell_vector, B_cell_vector, C_cell_vector and
    periodicity_type are filled where the runner left them None or absent, a given vector that differs from the template's
    is refused - CP2K ran the template's cell. A given periodicity_type stays: the images are the runner's choice."""
    A, B, C, periodic = read_cp2k_cell(template)
    for key, vector in (("A_cell_vector", A), ("B_cell_vector", B), ("C_cell_vector", C)):
        given = params.get(key)
        if given is None:
            params[key] = vector
        elif not np.allclose(given, vector, rtol=0.0, atol=1e-6):
            raise ValueError(F"{key} {list(given)} differs from the &CELL of {template}, {vector} - the overlaps need the "
                             F"cell CP2K ran")
    if params.get("periodicity_type") is None:
        params["periodicity_type"] = "none" if periodic == "NONE" else periodic


def _scan_overlap_template(text):
    """Comment-stripped scan of a CP2K input: does it request an overlap
    output - an active &S_CSR_WRITE block, or an OVERLAP keyword directly
    inside &AO_MATRICES (nested subsections like &EACH tracked by depth,
    so a keyword after them still counts). A print-key section argument
    OFF disables the section - it must not count as a request."""
    active = [l.split("#")[0].split("!")[0].strip().upper()
              for l in text.splitlines()]

    def sect_off(l):
        t = l.split()
        return len(t) > 1 and t[1] == "OFF"

    has_csr = any(l.startswith("&S_CSR_WRITE") and not sect_off(l)
                  for l in active)
    has_dense, ao_depth, ao_off = False, 0, False
    for l in active:
        if l.startswith("&AO_MATRICES"):
            ao_depth = 1
            ao_off = sect_off(l)
        elif l.startswith("&END"):
            ao_depth = max(0, ao_depth - 1)
        elif l.startswith("&") and ao_depth:
            ao_depth += 1
        elif ao_depth == 1 and not ao_off and re.match(r"OVERLAP(\s+(T|TRUE|\.TRUE\.|ON|YES|1))?\s*$", l):
            has_dense = True
    return has_csr, has_dense

def mulliken_fragment_operators(C_win, S_ao, frag_cols):
    """
    The Mulliken fragment operators over an MO window: P_f = 1/2 (C_f (S C^T)_f + transpose), C_f the
    window MOs restricted to the AO columns of fragment f - the symmetrized oblique projector onto the
    fragment's AO span, whose expectation value is the Mulliken population of the fragment. The
    fragments' operators sum to the window's MO overlap C S C^T.

    Args:
        C_win (array (nwin, n_ao)): window MO coefficients (rows) in the AO order of S_ao
        S_ao (array (n_ao, n_ao)): the AO overlap
        frag_cols (list of index arrays): the AO columns of every fragment

    Returns:
        list over fragments of arrays (nwin, nwin)
    """
    if np.iscomplexobj(C_win):
        # complex coefficients: the complex products and their real part (the real parts of the inputs would
        # drop the Im(C) S Im(C)^T term)
        C_c, S_c = np.asarray(C_win), np.asarray(S_ao)
        SC_c = S_c @ C_c.T
        out = []
        for cols in frag_cols:
            ids = [int(i) for i in cols]
            P = (C_c[:, ids] @ SC_c[ids, :]).real
            out.append(np.ascontiguousarray(0.5 * (P + P.T)))
        return out
    C_m = data_conv.nparray2MATRIX(np.asarray(C_win))
    S_m = data_conv.nparray2MATRIX(np.asarray(S_ao))
    nwin, n_ao = C_m.num_of_rows, C_m.num_of_cols
    SC = S_m * C_m.T()                                                   # (n_ao, nwin), DGEMM
    rows = intList()
    rows.extend(list(range(nwin)))
    out = []
    for cols in frag_cols:
        ids = intList()
        ids.extend([int(i) for i in cols])
        nf = len(ids)
        Cf = MATRIX(nwin, nf)
        pop_submatrix(C_m, Cf, rows, ids)                                # the fragment's AO columns
        SCf = MATRIX(nf, nwin)
        pop_submatrix(SC, SCf, ids, rows)
        P = data_conv.MATRIX2nparray(Cf * SCf, np.float64)              # (nwin, nwin), DGEMM
        out.append(np.ascontiguousarray(0.5 * (P + P.T)))
    return out


def mo_overlaps_via_cp2k(mo_prev, mo_curr, coords_prev_bohr, coords_curr_bohr,
                         lowest_orbital, highest_orbital, params, fragment_atom_lists=None,
                         return_ao_overlap=False, return_ao_time_overlap=False):
    """
    All three windowed MO overlap matrices from ONE CP2K-native OVERLAP_DELTAT
    run on the doubled geometry (prev atoms + curr atoms) - no libint needed.

    The doubled AO matrix supplies S(prev,prev), S(prev,curr) and S(curr,curr)
    as blocks - they are mapped from CP2K (MOLog) to libint AO order with the
    molden-derived resort index and contracted with the cached (phase-aligned)
    previous MOs and the raw current MOs. ~1 s per call even for DFT.

    Args:
        mo_prev, mo_curr: load_molden_data dicts (mo_prev["C"] may be aligned)
        coords_*_bohr (array-like, 3N): the two geometries
        lowest_orbital, highest_orbital: 1-based MO window
        params (dict): atom_labels, overlap_template (an es_overlap_deltat_* input
            with CONNECTIVITY OFF and no VDW section), working_directory,
            cp2k_exe / cp2k_data_dir / omp_num_threads / mpi_executable / nprocs
        fragment_atom_lists (list of lists of int, optional): 1-based atom indices
            of disjoint fragments. When given, the Mulliken fragment operators of
            the current geometry are returned as well: P_f(k,l) = sum_{mu in f}
            C_k,mu (S C)_l,mu, symmetrized, over the MO window - their
            eigenvectors are the MOs localized on fragment f, and the fragments
            covering all atoms sum to S_mo_curr. Needs mo_curr["ao_atom"] (the
            wfn loader supplies it).
        return_ao_overlap (bool): also return the AO overlap of the current geometry (the
            S(curr, curr) block of the doubled run, in the MO coefficients' AO order)
        return_ao_time_overlap (bool): also return the AO time overlap S(prev, curr) of the
            doubled run, in the same AO order - the block that carries any other orbital set
            (the POD block states) from the previous to the current geometry

    Returns:
        St_mo, S_mo_prev, S_mo_curr  (each (norb_w, norb_w)). When the mo
        dicts carry a beta channel (C_b, from the UKS loaders), each of the
        three is instead a [alpha, beta] list - the AO overlap is
        spin-independent, so the single doubled-geometry run serves both
        channels at no extra CP2K cost. With fragment_atom_lists a fourth item
        follows: the list over fragments of P_f, each shaped like S_mo_curr. With
        return_ao_overlap the AO overlap S22 (n_ao, n_ao) follows, with
        return_ao_time_overlap the AO time overlap S12 (n_ao, n_ao) comes last.

    Raises ValueError when the window does not fit the stored MOs (python
    slicing would silently truncate or wrap), and for tabulated/ZDO
    electronic structures (DFTB, NDDO semi-empirics), whose parameterization
    cannot produce the doubled-geometry CROSS overlaps.
    """
    tmpl_text = _template_text(params["overlap_template"])
    tmpl_methods = set(re.findall(r"^\s*METHOD\s+(\S+)", tmpl_text.upper(), re.M))
    bad = tmpl_methods & {"DFTB", "SE", "AM1", "MNDO", "MNDOD", "PDG", "PDDG",
                          "PM3", "PM6", "PM6-FM", "PNNL", "RM1"}
    if bad:
        raise ValueError(
            F"the OVERLAP_DELTAT route cannot serve tabulated/ZDO electronic "
            F"structures (overlap template METHOD {'/'.join(sorted(bad))}): the "
            F"doubled-geometry run needs the CROSS overlaps <phi(R1)|phi(R2)> at "
            F"near-zero interatomic distances, but Slater-Koster tables are "
            F"zero-padded below their physical range (demonstrated on DFTB/CH2O: "
            F"same-copy blocks exact at 1.3e-14, cross diagonals ~0.27 instead of "
            F"~1) and NDDO never materializes basis functions at all - use xTB "
            F"(analytic GTO-fit overlaps, validated end-to-end) or a GTO method")

    # the run must REQUEST an overlap output, or CP2K completes cleanly and
    # emits nothing (a stock-CP2K template with the patch-only &S_CSR_WRITE
    # block commented out and no dense print is the observed failure)
    has_csr, has_dense = _scan_overlap_template(tmpl_text)
    if not (has_csr or has_dense):
        raise ValueError(
            F"the overlap_template {params['overlap_template']} requests NO "
            F"overlap output - the OVERLAP_DELTAT run would complete cleanly "
            F"and emit nothing (neither an active &S_CSR_WRITE block [needs "
            F"the Libra cp2k patch] nor an active &AO_MATRICES OVERLAP dense "
            F"print [stock CP2K]). Add one of the two to the template, or "
            F"drop overlap_template and set overlap_csr_write=False to "
            F"auto-generate the stock-compatible input")
    for d in (mo_prev, mo_curr):
        for suff in ("", "_b"):
            if F"C{suff}" not in d:
                continue
            nmo = d[F"C{suff}"].shape[0]
            if not 1 <= lowest_orbital <= highest_orbital <= nmo:
                raise ValueError(F"orbital window [{lowest_orbital}, {highest_orbital}] does "
                                 F"not fit the {nmo} stored MOs (1-based, "
                                 F"{'beta' if suff else 'alpha'} channel) - increase ADDED_MOS "
                                 F"in the template or adjust lowest_orbital/highest_orbital")
    atom_labels = params["atom_labels"]
    run_params = dict(params)
    run_params.update({"atom_labels": list(atom_labels) + list(atom_labels),
                       "input_template": params["overlap_template"],
                       "act_state": 0})
    for k in ("ot_template", "force_source", "number_of_states"):
        run_params.pop(k, None)
    q2 = np.concatenate([np.asarray(coords_prev_bohr, dtype=float),
                         np.asarray(coords_curr_bohr, dtype=float)])
    project = run_params.get("project", "libra")
    csr = os.path.join(run_params.get("working_directory", "wd"),
                       f"{project}-S_SPIN_1-1_0.csr")
    # consume only a csr written by THIS run - a stale one (e.g. left
    # by a pre-rebuild patched CP2K) would freeze the AO overlap
    if os.path.exists(csr):
        os.remove(csr)
    logfile = run_cp2k(q2, run_params)
    # a supplied process pool runs the parse outside the GIL - in a chain
    # thread the parse would block every other prefetched chain for its
    # full duration - .result() releases the GIL while the worker parses
    pool = params.get("_parse_pool", None)
    if os.path.exists(csr):        # patched CP2K + &S_CSR_WRITE template: O(nnz)
        # the doubled-geometry overlap is (2 nao)^2 - declaring it makes
        # out-of-range triplets raise at parse time - csr_chunk_rows caps
        # the parse transient (whole-file when unset)
        n2 = 2 * mo_curr["C"].shape[1]
        crows = params.get("csr_chunk_rows", None)
        S = pool.submit(read_cp2k_s_csr, csr, n2, crows).result() if pool \
            else read_cp2k_s_csr(csr, n2, crows)
    else:                          # fallback: dense &AO_MATRICES log print
        S = pool.submit(read_cp2k_ao_overlap_print, logfile).result() if pool \
            else read_cp2k_ao_overlap_print(logfile)
    idx = mo_curr["resort_idx"]
    if idx is None:                       # MOs already in MOLog AO order
        idx = np.arange(S.shape[0] // 2)
    n = len(idx)
    if S.shape[0] != 2 * n:
        raise ValueError(f"doubled overlap is {S.shape[0]}x, expected {2*n}")
    ix = np.ix_(idx, idx)
    S11, S12, S22 = S[:n, :n][ix], S[:n, n:][ix], S[n:, n:][ix]
    lo, hi = lowest_orbital - 1, highest_orbital
    frag_cols = None
    if fragment_atom_lists is not None:
        ao_atom = mo_curr.get("ao_atom", None)
        if ao_atom is None:
            raise ValueError("fragment operators need the AO->atom map of the wfn "
                             "loader (mo_source='wfn') - the molden route has none")
        from libra_py import pod as _pod
        # column j of C is the AO idx[j] of the file order - the fragments' AO lists by the POD module's mapper
        frag_cols = [np.asarray(b, dtype=int) for b in _pod.ao_blocks(np.asarray(ao_atom)[idx], fragment_atom_lists)]
    # window BEFORE contracting: O(win * nao^2) instead of O(nao^3) -
    # 20-100x cheaper already at a few thousand AOs. The AO overlap is
    # spin-independent, so the same S blocks serve every spin channel.
    # MATRIX products (DGEMM) through the bulk transfer, the real parts of
    # the three blocks as libra matrices
    S11_m, S12_m, S22_m = (data_conv.nparray2MATRIX(np.asarray(b)) for b in (S11, S12, S22))
    St, S_prev, S_curr, P_frag = [], [], [], []
    for suff in ("", "_b"):
        if F"C{suff}" not in mo_prev or F"C{suff}" not in mo_curr:
            continue
        Cp, Cc = mo_prev[F"C{suff}"][lo:hi], mo_curr[F"C{suff}"][lo:hi]
        Cp_m, Cc_m = data_conv.nparray2MATRIX(np.asarray(Cp)), data_conv.nparray2MATRIX(np.asarray(Cc))
        St.append(data_conv.MATRIX2nparray((Cp_m * S12_m) * Cc_m.T(), np.float64))
        S_prev.append(data_conv.MATRIX2nparray((Cp_m * S11_m) * Cp_m.T(), np.float64))
        S_curr.append(data_conv.MATRIX2nparray((Cc_m * S22_m) * Cc_m.T(), np.float64))
        if frag_cols is not None:
            P_frag.append(mulliken_fragment_operators(Cc, S22, frag_cols))
    if frag_cols is not None:
        # fragment-major, each entry shaped like S_curr
        P_frag = [[P_spin[f] for P_spin in P_frag] for f in range(len(frag_cols))]
        out = (St[0], S_prev[0], S_curr[0], [P[0] for P in P_frag]) if len(St) == 1 else (St, S_prev, S_curr, P_frag)
    else:
        out = (St[0], S_prev[0], S_curr[0]) if len(St) == 1 else (St, S_prev, S_curr)
    if return_ao_overlap:
        out = out + (np.ascontiguousarray(S22),)
    if return_ao_time_overlap:
        out = out + (np.ascontiguousarray(S12),)
    return out


def load_newtonx_mo_data(filename):
    """
    MO data from the &NAMD_PRINT file - the molden-free source (requires
    PRINT_VIRTUALS T and PRINT_PHASES T in the template).

    Returns the same dict layout as load_molden_data minus libint shells:
    C (nmo x nao, CP2K MOLog AO order - pairs directly with the OVERLAP_DELTAT
    matrix, no reordering), E (Hartree), homo (= the occupied count of the
    print, exactly the SCF occupation), resort_idx = None (signals MOLog
    order to mo_overlaps_via_cp2k), and the parsed "newtonx" dict so the CI
    amplitudes need not be re-parsed. For UKS files the beta channel comes
    back as C_b/E_b/homo_b with nspin = 2 (the load_wfn_mo_data convention).
    """
    nx = read_cp2k_newtonx_output(filename)
    if nx["C_occ"] is None or nx["C_virt"] is None:
        raise ValueError(f"{filename} has no MO blocks - set PRINT_VIRTUALS T")
    C = np.vstack([nx["C_occ"].T, nx["C_virt"].T])      # (nmo, nao), MOLog order
    E = np.concatenate([nx["E_occ"], nx["E_virt"]])
    out = {"C": C, "E": E, "homo": nx["C_occ"].shape[1],
           "resort_idx": None, "newtonx": nx, "nspin": nx["nspin"]}
    if nx["nspin"] == 2:
        out["C_b"] = np.vstack([nx["C_occ_b"].T, nx["C_virt_b"].T])
        out["E_b"] = np.concatenate([nx["E_occ_b"], nx["E_virt_b"]])
        out["homo_b"] = nx["C_occ_b"].shape[1]
    return out


def _wfn_ao_atom_map(basis):
    """
    0-based atom index of every AO, in the CP2K-native AO order, from the
    RESTART.wfn header (natom, nspin, nao, nset_max, nshell_max, nset_info,
    nshell_info, nso_info - read_wfn_file). The Fortran arrays are stored
    column-major: nshell_info(nset_max, natom), nso_info(nshell_max, nset_max, natom).
    """
    natom, nao, nset_max, nshell_max = int(basis[0]), int(basis[2]), int(basis[3]), int(basis[4])
    nset_info = np.asarray(basis[5], dtype=int)
    nshell_info = np.asarray(basis[6], dtype=int).reshape(nset_max, natom, order="F")
    nso_info = np.asarray(basis[7], dtype=int).reshape(nshell_max, nset_max, natom, order="F")
    ao_atom = []
    for a in range(natom):
        for iset in range(nset_info[a]):
            for ishell in range(nshell_info[iset, a]):
                ao_atom += [a] * int(nso_info[ishell, iset, a])
    if len(ao_atom) != nao:
        raise ValueError(F"wfn header inconsistency: the shell structure yields "
                         F"{len(ao_atom)} AOs but nao = {nao}")
    return np.asarray(ao_atom, dtype=int)


def _fortran_records(path):
    """The records of a gfortran unformatted sequential file (4-byte length markers)."""
    with open(path, "rb") as fh:
        data = fh.read()
    out, pos = [], 0
    while pos < len(data):
        n = int(np.frombuffer(data[pos:pos + 4], dtype="<i4")[0])
        out.append(data[pos + 4:pos + 4 + n])
        pos += 8 + n
    return out


def _records_to_matrix(records):
    """A matrix written by cp_fm_write_unformatted: one record per column."""
    return np.stack([np.frombuffer(r, dtype="<f8") for r in records], axis=1)


def read_pod_cp2k_files(prefix, need_tmf=False):
    """
    The binary files of CP2K's projection-operator diabatization (Z. Futera's &PROPERTIES
    &ET_COUPLING &PROJECTION with the HAMILTONIAN, WAVEFUNCTION and TRANSF_MATRIX_R/F prints):
    gfortran unformatted sequential records, matrices as one record per column, the spins one
    after the other (an unrestricted run: the alpha blocks' energies, the alpha couplings, then the
    beta ones - the coefficients likewise).

    Args:
        prefix (str): the files' path without extension, e.g. "Diag_50-POD-RESTART-1_0"
        need_tmf (bool): also read the forward transformation S^-1/2 (the inverse of tmr)

    Returns:
        dict: n_spins, n_blocks, n_ao_blk (AOs per block), tmr (S^+1/2, (n_ao, n_ao)), tmf (or
            None), S (the AO overlap tmr^2), energies {(block, spin): block-state energies
            [Ha]}, couplings {(block_i, block_j, spin): H'_ij in the block-state basis [Ha],
            (nmo_i, nmo_j)}, coeffs {(block, spin): block MOs in the AO basis, (n_ao, nmo)}
    """
    hab = _fortran_records(F"{prefix}.hab")
    wfn = _fortran_records(F"{prefix}.wfn")
    tmr = _records_to_matrix(_fortran_records(F"{prefix}.tmr"))
    tmf = _records_to_matrix(_fortran_records(F"{prefix}.tmf")) if need_tmf else None
    n_spins = int(np.frombuffer(hab[0], "<i4")[0])
    n_blocks = int(np.frombuffer(hab[1], "<i4")[0])
    n_ao_blk = np.frombuffer(hab[2], "<i4").tolist()
    if np.frombuffer(wfn[2], "<i4").tolist() != n_ao_blk:
        raise ValueError(F"{prefix}: the .hab and .wfn headers disagree on the block sizes")
    # the records are SPIN-MAJOR: for every spin the block energies (one record per block) and then the coupling
    # blocks (one record per column), the .wfn the blocks' coefficients spin after spin - a restricted run has one
    # spin and either order reads it, an unrestricted run read block-major took molecule B's alpha states as the
    # beta ones of molecule A
    k = 3
    energies = {}
    couplings = {}
    for sp in range(n_spins):
        for ib in range(n_blocks):
            energies[(ib, sp)] = np.frombuffer(hab[k], "<f8").copy()
            k += 1
        for i in range(n_blocks):
            for j in range(i + 1, n_blocks):
                nmo_j = len(energies[(j, sp)])
                couplings[(i, j, sp)] = _records_to_matrix(hab[k:k + nmo_j])
                k += nmo_j
    if k != len(hab):
        raise ValueError(F"{prefix}.hab: {len(hab)} records, {k} expected from the header")
    k = 3
    coeffs = {}
    for sp in range(n_spins):
        for ib in range(n_blocks):
            nmo = len(energies[(ib, sp)])
            coeffs[(ib, sp)] = _records_to_matrix(wfn[k:k + nmo])
            k += nmo
    if k != len(wfn):
        raise ValueError(F"{prefix}.wfn: {len(wfn)} records, {k} expected from the header")
    return {"n_spins": n_spins, "n_blocks": n_blocks, "n_ao_blk": n_ao_blk, "tmr": tmr,
            "tmf": tmf, "S": tmr @ tmr, "energies": energies, "couplings": couplings,
            "coeffs": coeffs}


def pod_cp2k_fragment_operators(pod, C_win, spin=0):
    """The POD fragment projectors over an MO window - libra_py.pod.pod_fragment_operators
    on the read_pod_cp2k_files output (the same dict keys as the native pod_block_states)."""
    from libra_py import pod as _pod
    return _pod.pod_fragment_operators(pod, C_win, spin)


def load_wfn_mo_data(filename):
    """
    MO data from CP2K's binary RESTART.wfn - the zero-cost native source
    (the file is already written every step for restart chaining), valid for
    BOTH ground-state-only and TDDFPT runs, at binary precision.

    Coefficients are in CP2K-native AO order (resort_idx = None -> pairs with
    the OVERLAP_DELTAT matrix - requires ao_overlap_method="cp2k"). Verified:
    C S C^T = I to 3.5e-12 against the native overlap. Per-MO global signs may
    differ from molden/NAMD_PRINT MOs - irrelevant, the driver's cumulative
    phase alignment handles them.

    Returns:
        dict: C (nmo, nao), E (Hartree, exact), occ (occupation numbers),
              homo (1-based index from the file itself), resort_idx = None,
              nspin. UKS files (nspin=2) return the beta channel alongside as
              C_b / E_b / occ_b / homo_b (alpha and beta HOMOs differ in
              general - the file stores both), ao_atom (0-based atom index of
              every AO in the file's AO order - the fragment operators of
              mo_overlaps_via_cp2k need it).
    """
    basis, spin, evocc, moc = read_wfn_file(filename)
    out = {"resort_idx": None, "nspin": len(spin), "ao_atom": _wfn_ao_atom_map(basis)}
    for i, suff in enumerate(("", "_b")[:len(spin)]):
        nmo = int(spin[i][0])
        vals = np.asarray(evocc[i], dtype=np.float64)
        out[F"C{suff}"] = np.array(moc[i], dtype=float)   # (nmo, nao), CP2K order
        out[F"E{suff}"] = vals[:nmo].copy()
        out[F"occ{suff}"] = vals[nmo:2 * nmo].copy()
        out[F"homo{suff}"] = int(spin[i][1])
    return out


def ci_data_from_newtonx(newtonx, omegas_Ha, ci_threshold=1e-6,
                         occ_min=None, vir_max=None):
    """
    Convert NAMD_PRINT excitation matrices into the read_ci_data dict layout
    (configs with ABSOLUTE 1-based orbital indices, thresholded + renormalized
    amplitudes) so it can feed the SD/citools machinery unchanged. For UKS
    parses (newtonx["X_b"] present) each state merges its alpha and beta
    configs ('alp'/'bet' spin tags, per-channel absolute orbital indices) and
    is renormalized over the combined vector - the convention of the CP2K
    excitation vectors themselves.

    Args:
        newtonx: read_cp2k_newtonx_output result
        omegas_Ha (array): excitation energies, Hartree (from the log table)
        ci_threshold: weight cutoff |C|^2 > ci_threshold, applied to
            the exact vectors
        occ_min, vir_max: clip configs to the MO window [occ_min, vir_max]
            (absolute 1-based - out-of-window amplitudes are dropped before
            renormalization - they cannot be represented in the windowed
            overlap machinery anyway)

    The returned dict also carries window_drops (np.ndarray, per state): the
    CI weight lost to the threshold + window clip relative to the full exact
    vector - the renormalization hides it from any later norm.
    """
    configs, amps, spins = [], [], []
    drops = np.zeros(len(newtonx["X"]))
    X_b = newtonx.get("X_b")
    for ist, M in enumerate(newtonx["X"]):
        channels = [(M, "alp")] + ([(X_b[ist], "bet")] if X_b is not None else [])
        conf, a, sp = [], [], []
        total2 = 0.0
        for Mc, tag in channels:
            nvirt, nocc = Mc.shape
            total2 += float(np.sum(Mc ** 2))
            sel = np.argwhere(Mc ** 2 > ci_threshold)
            if occ_min is not None:
                sel = sel[sel[:, 1] + 1 >= occ_min]
            if vir_max is not None:
                sel = sel[nocc + sel[:, 0] + 1 <= vir_max]
            conf += [[int(c) + 1, int(nocc + r) + 1] for r, c in sel]  # [occ, vir] absolute
            a += [Mc[r, c] for r, c in sel]
            sp += [tag] * len(sel)
        a = np.array(a, dtype=float)
        if a.size == 0:
            raise ValueError(F"ci_data_from_newtonx: state {ist + 1} retains no "
                             F"configs above the threshold inside the window")
        drops[ist] = 1.0 - float(np.sum(a ** 2)) / total2
        if drops[ist] > 1e-6:
            _report_drop("ci_data_from_newtonx", ist + 1, F"dropped CI weight {drops[ist]:.2e} to the "
                         F"threshold/MO-window clip (vector renormalized)")
        a /= np.linalg.norm(a)
        configs.append(conf)
        amps.append(a)
        spins.append(sp)
    return {"E": np.asarray(omegas_Ha)[:len(configs)],
            "configs": configs, "amps": amps, "spins": spins,
            "window_drops": drops}


class tmp:
    pass


def _identity_cmatrix(n):
    """A CMATRIX identity of size n."""
    M = CMATRIX(n, n)
    M.identity()
    return M


def fill_adiabatic_hamiltonians(obj, E, st_ci, s_ci=None):
    """The adiabatic Hamiltonian objects of a driver step, each matrix through one bulk conversion instead of
    an element loop: ham_adi = diag(E), time_overlap_adi = St and overlap_adi = s_ci when given (the NBRA twin's
    Lowdin-orthonormalized CI overlap) or the identity. No coupling is handed over: the engine derives the
    couplings of the followed states from time_overlap_adi with its own projector (nac_update_method 2) and
    builds hvib_adi = H - i D (hvib_update_method 1) - a driver's own follower could disagree with the engine's
    at an ambiguous crossing. The CI overlaps of the drivers are real - a complex one is refused."""
    if np.iscomplexobj(st_ci) or (s_ci is not None and np.iscomplexobj(s_ci)):
        raise TypeError("a complex CI overlap reached the adiabatic Hamiltonian fill - the drivers' overlaps are real")
    E = np.asarray(E, dtype=np.float64)
    n = E.shape[0]
    # the CI data may carry more states than the propagated ones - the n x n block of the propagated states
    St = np.asarray(st_ci, dtype=np.float64)[:n, :n]
    obj.ham_adi = data_conv.nparray2CMATRIX(np.diag(E).astype(np.complex128))
    obj.time_overlap_adi = data_conv.nparray2CMATRIX(St.astype(np.complex128))
    if s_ci is None:
        obj.overlap_adi = _identity_cmatrix(n)
    else:
        obj.overlap_adi = data_conv.nparray2CMATRIX(np.asarray(s_ci, dtype=np.float64)[:n, :n].astype(np.complex128))


CP2K_COMPUTE_ADI_NBRA_KEYS = frozenset(("MO_prev", "_nbra_last_input", "act_state", "allow_edge_departures",
                                        "atom_labels", "ci_threshold", "continuity_lost_pop_max", "coordinates_prev",
                                        "data_prev", "is_first_time", "logfile_name", "lowest_orbital",
                                        "nelec_act_space", "nstates", "overlap_filename", "s_ci_inv_prev",
                                        "se_pop_adi", "state_reordering_min_overlap", "time_overlap_filename",
                                        "timestep", "timestep_st", "working_directory_prefix"))
def cp2k_compute_adi_nbra(q, params, full_id):
    """
    Compute adiabatic electronic properties and derivative couplings
    for a single trajectory using CP2K TDDFPT outputs and CI overlap analysis.

    This function performs a single electronic structure evaluation step in a
    trajectory-based nonadiabatic dynamics simulation. It constructs adiabatic
    and vibronic Hamiltonians, evaluates time-overlap matrices between electronic
    states at consecutive time steps, and estimates derivative couplings using
    finite-difference time overlaps.

    The implementation assumes that CP2K TDDFPT calculations have already been
    executed externally and that all required output files (log files and MO
    overlap matrices) are available.

    Parameters
    ----------
    q : MATRIX
        Nuclear coordinates for all trajectories.
        Shape: (3*N_atoms, N_trajectories)
        Units: Bohr

    params : dict
        Dictionary containing simulation parameters and trajectory-specific data.

        Required keys
        -------------
        nstates : int
            Number of adiabatic electronic states.

        logfile_name : str
            Path to CP2K TDDFPT log file. May carry the format fields {timestep}
            / {timestep_st}, filled from the engine's per-step model_params -
            a fixed path is honored (the caller rewrites it per step) but its
            reuse across two engine steps raises.

        time_overlap_filename : str
            Path to sparse MO overlap matrix file (.npz format) - same
            {timestep}/{timestep_st} templating and reuse guard as logfile_name
            ({timestep_st} = the interval start the St pairs with).

        overlap_filename : str
            Path to the sparse MO self-overlap file (.npz) - same templating and
            reuse guard.

        atom_labels : list of str
            Atomic symbols (currently not used directly in this function).

        lowest_orbital : int
            Lowest orbital index included in the overlap matrix (1-based indexing).

        Optional keys
        -------------
        ci_threshold : float, default=1e-6
            CI truncation, |C|^2 > ci_threshold.

        nelec_act_space : int, optional
            Number of electrons in the active space. If not provided,
            the full orbital space is used.

        working_directory_prefix : str, default="wd"
            Prefix for trajectory-specific working directories.
        state_reordering_min_overlap : float, default=1/sqrt(2)
            The continuity floor of the adiabatic states (0 - no check): a state of the previous step of which this
            step's states carry less left the computed states. The active state among them refuses the step, the
            inactive ones refuse above continuity_lost_pop_max, a departure that passes is a line of adi-record.txt
            in the trajectory's working directory.
        continuity_lost_pop_max : float, default=0.001
            The population (se_pop_adi) the inactive states that left may carry for the step to pass with a WARNING.
        allow_edge_departures : bool, default=False
            True lets every departure through, recorded - use it only if you are aware of the implications.

        Internal state (updated in-place)
        --------------------------------
        data_prev : dict
            Previous CI/electronic structure data per trajectory.

        coordinates_prev : dict
            Previous nuclear coordinates per trajectory.

        is_first_time : dict
            Flags indicating first step per trajectory.

        act_state : dict
            Active electronic state per trajectory (currently only used in commented sections).

    full_id : int or object
        Encoded trajectory identifier. The last element corresponds to `itraj`.

    Returns
    -------
    obj : tmp
        Container object with computed electronic properties.

        Attributes
        ----------
        ham_adi : CMATRIX (nstates, nstates)
            Adiabatic Hamiltonian (diagonal energies).

        time_overlap_adi : CMATRIX (nstates, nstates)
            Time-overlap matrix:
                S_ij = <Ψ_i(t) | Ψ_j(t + dt)>
            No coupling is handed over - the engine derives the couplings of the followed states from it
            (nac_update_method 2) and builds the vibronic Hamiltonian (hvib_update_method 1).

        basis_transform : CMATRIX (nstates, nstates)
            Basis transformation matrix (identity).

        d1ham_adi : CMATRIXList (length = ndof)
            Derivatives of Hamiltonian w.r.t. nuclear coordinates
            (currently zero-filled; forces code is commented out).

        dc1_adi : CMATRIXList (length = ndof)
            Derivative couplings per nuclear degree of freedom
            (currently zero-filled unless NACV block is enabled).

    Notes
    -----
    - Ground state energy is set to zero; excited-state energies are averaged
      between previous and current time steps.

    - Time-overlaps are computed at the CI level using molecular orbital overlaps
      and CI coefficients from consecutive steps.

    - Active space selection:
        * If `nelec_act_space` is None → full orbital space is used.
        * Otherwise, a truncated space around HOMO is constructed.

    - The function assumes:
        * Closed-shell (restricted) calculations (`isUKS=False`)
        * Real-valued CI overlaps

    - NACVs (analytic derivative couplings) and forces are currently disabled
      but can be enabled via the commented sections.

    - All trajectory-specific data is stored in `params` to support
      multi-trajectory simulations.

    Limitations
    -----------
    - No phase correction is applied to CI states.
    - Overlap matrix is assumed to be correctly aligned (no orbital reordering).
    - No error handling for missing files (e.g., overlap matrix).
    - Vibronic Hamiltonian neglects diagonal derivative terms.

    Example
    -------
    >>> obj = cp2k_compute_adi(q, params, full_id)
    >>> print(obj.ham_adi)
    >>> print(obj.time_overlap_adi)
    """
    refuse_tolerance_key(params)
    refuse_unknown_keys(params, CP2K_COMPUTE_ADI_NBRA_KEYS, "cp2k.methods.cp2k_compute_adi_nbra", "params", "the CP2K NBRA driver does not read",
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
        missing = [key for key in ("data_prev", "coordinates_prev", "s_ci_inv_prev") if itraj not in params[key]]
        if missing:
            raise RuntimeError(F"in cp2k_compute_adi_nbra - trajectory {itraj} is past its first step but the "
                               F"carried state {missing} is gone: the same params dict must persist across all "
                               F"calls of a trajectory")

    nelec_act_space = params.get("nelec_act_space", None)
    lowest_orbital = params["lowest_orbital"]

    # ================= Read parameters =================
    #dt = float(params.get("dt", 41.0)) # no coupling is derived here, the time step is the engine's
    atom_labels = params["atom_labels"]

    wd_prefix = params.get("working_directory_prefix", "wd")
    wd = f"{wd_prefix}_itraj{itraj}"

    # ================= Run CP2K =================
    # Currently - we just take the external files

    # ================= Previous coordinates =================
    if is_first_time:
        coordinates_prev = coordinates.copy()
    else:
        coordinates_prev = params["coordinates_prev"][itraj].copy()

    # ================= Read electronic structure =================
    nstates = params["nstates"]

    logfile_name = _nbra_step_filename(params, "logfile_name", itraj)
    time_overlap_filename = _nbra_step_filename(params, "time_overlap_filename", itraj)

    read_params = {
        "number_of_states": nstates,
        "logfile_name": logfile_name,
        "ci_threshold": params.get("ci_threshold", 1e-6),
        "isUKS": False,
    }

    info, data_curr = read_cp2k_tddfpt_log_file(read_params)
    # print(f"info = {info}")

    # ================= Previous electronic data =================
    if is_first_time:
        data_prev = copy.deepcopy(data_curr)
    else:
        data_prev = params["data_prev"][itraj]

    # ================= Build object =================
    obj = tmp()
    # the Hamiltonian, the overlaps and the identity basis_transform are filled below - no coupling, the engine
    # derives it from the time overlap

    # ================= Compute overlaps =================
    st_mo = sp.load_npz(time_overlap_filename)
    
    if sp.issparse(st_mo):
        st_mo = st_mo.toarray()  # FIX: no dtype argument allowed
    else:
        st_mo = np.asarray(st_mo)
    st_mo = st_mo.astype(np.float64, copy=False)

    s_mo = sp.load_npz(_nbra_step_filename(params, "overlap_filename", itraj)).todense()

    
    ndim = st_mo.shape[0] // 2
    
    #print(f"ndim = {ndim}")

    orbital_space = list(range(lowest_orbital, lowest_orbital + ndim))

    # ================= Construct active space =================
    if nelec_act_space is None:
        active_space = list(orbital_space)
    else:
        min_indx = info["nocc"] - nelec_act_space // 2 + 1

        if min_indx > info["min_occ"]:
            min_elec = ((info["nocc"] - info["min_occ"]) + 1) * 2
            raise ValueError(f"The `nelec_act_space` should be at least {min_elec}")

        active_space = list(range(min_indx, info["max_vir"] + 1))

    # ================= Compute CI time-overlaps =================
    highest_orbital = lowest_orbital + ndim - 1

    ovlp_params = {
        "homo_indx": info["nocc"],
        "nocc": info["nocc"] - lowest_orbital,
        "nvirt": highest_orbital - info["nocc"],
        "nelec": (info["nocc"] - lowest_orbital + 1) * 2,
        "nstates": nstates,
        "active_space": active_space,
        "orbital_space": orbital_space,
    }

    # print(f"orbital_space: {orbital_space}")
    # print(f"active_space: {active_space}")

    st_ci = ci.overlap(st_mo, data_prev, data_curr, ovlp_params)

    s_ci = ci.overlap(s_mo, data_curr, data_curr, ovlp_params)
    
    s_ci_inv_curr = ortho.lowdin_inverse_sqrt(s_ci)
    s_ci_inv_prev = None
    if is_first_time:
        s_ci_inv_prev = copy.deepcopy(s_ci_inv_curr)
    else:
        stored = params["s_ci_inv_prev"][itraj]
        if stored["digest"] != ortho.carried_state_digest(data_prev):
            raise RuntimeError(F"in cp2k_compute_adi_nbra - the stored Lowdin factor for trajectory {itraj} was "
                               F"not built alongside this call's previous-step data: the carried params state is "
                               F"out of sync between calls")
        s_ci_inv_prev = stored["s_ci_inv"]
    
    s_ci = s_ci_inv_curr @ s_ci @ s_ci_inv_curr
    st_ci = s_ci_inv_prev @ st_ci @ s_ci_inv_curr



    check_adiabatic_departures(st_ci[:nstates, :nstates], params, itraj, int(act_state), wd, "cp2k_compute_adi_nbra")

    # ================= Populate Hamiltonian =================
    # the midpoint excitation energies above the ground state (E_0 = 0) and the Lowdin-orthonormalized CI
    # overlaps - one bulk conversion per matrix, the couplings are the engine's
    E = np.zeros(nstates)
    E[1:] = 0.5 * (np.asarray(data_prev[0][:nstates - 1], dtype=np.float64) + np.asarray(data_curr[0][:nstates - 1], dtype=np.float64))
    fill_adiabatic_hamiltonians(obj, E, st_ci, s_ci=s_ci)
    obj.basis_transform = _identity_cmatrix(nstates)

    # ================= Forces =================
    obj.d1ham_adi = CMATRIXList()
    for idof in range(ndof):
        obj.d1ham_adi.append(CMATRIX(nstates, nstates))

    # for iatom in range(nat):
    #     obj.d1ham_adi[3 * iatom + 0].set(act_state, act_state, complex(-forces[0, iatom]))
    #     obj.d1ham_adi[3 * iatom + 1].set(act_state, act_state, complex(-forces[1, iatom]))
    #     obj.d1ham_adi[3 * iatom + 2].set(act_state, act_state, complex(-forces[2, iatom]))

    # ================= Derivative couplings containers =================
    obj.dc1_adi = CMATRIXList()
    for idof in range(ndof):
        obj.dc1_adi.append(CMATRIX(nstates, nstates))

    # if os.path.exists(f"{wd}/NACV.DAT"):
    #     nacv = read_nacv(f"{wd}/NACV.DAT")
    #     for iatom in range(nat):
    #         for i in range(nstates):
    #             for j in range(nstates):
    #                 obj.dc1_adi[3 * iatom + 0].set(i, j, complex(nacv[i, j, 0, iatom]))
    #                 obj.dc1_adi[3 * iatom + 1].set(i, j, complex(nacv[i, j, 1, iatom]))
    #                 obj.dc1_adi[3 * iatom + 2].set(i, j, complex(nacv[i, j, 2, iatom]))

    # ================= Derivative couplings =================
    # in hvib_adi from fill_adiabatic_hamiltonians above: -i (St_ij - St_ji) / (2 dt), nac_adi stays zero here

    # ================= Store state =================
    # params["MO_prev"][itraj] = MO_curr.copy()
    params["data_prev"][itraj] = copy.deepcopy(data_curr)
    params["coordinates_prev"][itraj] = coordinates.copy()
    params["s_ci_inv_prev"][itraj] = {"digest": ortho.carried_state_digest(data_curr),
                                      "s_ci_inv": copy.deepcopy(s_ci_inv_curr)}
    params["is_first_time"][itraj] = False

    return obj


def _nbra_step_filename(params, key, itraj):
    """Per-step input path of the NBRA driver: the {timestep}/{timestep_st}
    fields are filled from the engine's model_params - a fixed path may not be
    consumed twice in a row for one trajectory (the file would be stale)."""
    template = params[key]
    fields = {k: params[k] for k in ("timestep", "timestep_st") if k in params}
    name = template.format(**fields) if ("{" in template) else template
    seen = params.setdefault("_nbra_last_input", {}).setdefault(key, {})
    if seen.get(itraj) == name and "{" not in template:
        raise RuntimeError(F"{key} = {name!r} was already consumed for trajectory "
                           F"{itraj} on the previous step - a fixed path must be "
                           F"rewritten per step, or carry {{timestep}}/{{timestep_st}}")
    seen[itraj] = name
    return name


def _cp2k_run_params(params, is_first_time, wd, act_state, force_source, nexc, nexc_override=None):
    """The parameters of one CP2K run of the driver: the execution-layer keys of params, the OT pre-convergence
    template only where the SCF starts cold (the trajectory's first call, under ot_first_call_only - later calls
    restart the diagonalization from their own previous wfn), and force_source "gs" always at the GS (drops any
    &EXCITED_STATES section, so the parsed FORCES| block is the S0 forces). nexc_override sets the excited-root
    count of this run over params["number_of_states"] - the force refresh needs the roots up to the new state alone."""
    run_params = {k: params[k] for k in
                  ("atom_labels", "input_template", "ot_template", "ot_restart_source", "time_dependent",
                   "force_source", "cp2k_exe", "cp2k_data_dir",
                   "omp_num_threads", "mpi_executable", "nprocs", "project",
                   "retry_templates", "allow_unconverged_scf", "allow_unconverged_tddfpt", "spin_flip",
                   "allow_negative_excitation_energy")
                  if k in params}
    if params.get("ot_first_call_only", False) and not is_first_time:
        run_params.pop("ot_template", None)
    run_params.update({"act_state": 0 if force_source == "gs" else act_state,
                       "working_directory": wd,
                       "number_of_states": params.get("number_of_states", nexc) if nexc_override is None
                       else nexc_override})
    return run_params


def _remove_stale_prints(wd, project):
    """The fixed-name print files of the previous step - the molden and the NAMD_PRINT NEWTONX input - removed
    before a run, so that a template without the print (a retry template) cannot serve them as this step's."""
    for stale in (F"{wd}/{project}-1_0.molden", F"{wd}/{project}-CP2K_NEWTONX-1_0.inp"):
        if os.path.exists(stale):
            os.remove(stale)


def _overlap_run_params(params, overlap_template, wd):
    """The parameters of the OVERLAP_DELTAT run in wd/odt: the execution-layer keys and allow_unconverged_scf (a property
    of the run, not of a template - retry_templates stay out, they are main-input templates and the overlap run has its
    own), the overlap template and the parse pool of the prefetch."""
    odt = {k: params[k] for k in ("atom_labels", "cp2k_exe", "cp2k_data_dir", "omp_num_threads", "mpi_executable", "nprocs",
                                  "csr_chunk_rows", "allow_unconverged_scf") if k in params}
    odt["overlap_template"] = overlap_template
    odt["working_directory"] = f"{wd}/odt"
    parse_pool = _prefetch_parse_pool(params)
    if parse_pool is not None:
        odt["_parse_pool"] = parse_pool
    return odt


def _spin_flip_manifold(wd, project, mo, S_ao, omegas, n_a_occ, n_b_occ, nmo, nstates, params, what):
    """The spin-flip manifold of one solved geometry: the roots of the TDDFPT restart in wd expanded over the beta
    virtual MOs, their excess <S^2> and spin classes, the coupled roots rotated to pure spins (purify_spin_mixtures) and
    the lowest nstates low-spin states with their roots and force roots - the step's own solve and the displaced solves
    of the force along the velocity read the same construction. `what` names the solve in a refusal."""
    s_ref = s_reference(n_a_occ, n_b_occ)
    low_name = spin_name(s_ref - 1.0)
    s2_low_spin_max = float(params.get("s2_low_spin_max", 0.5))
    s2_high_spin_min = float(params.get("s2_high_spin_min", 1.5))
    td = read_tdwfn(f"{wd}/{project}-RESTART.tdwfn")
    if td["nspins"] != 1 or td["nmo_active"][0] != n_a_occ or td["nao"] != mo["C"].shape[1]:
        raise ValueError(F"{what}: the TDDFPT restart carries {td['nspins']} spin block(s) of {td['nmo_active']} "
                         F"active orbitals over {td['nao']} AOs - a spin-flip run writes one block of the "
                         F"{n_a_occ} alpha occupied responses over {mo['C'].shape[1]} AOs")
    if "E" in mo:
        # with every MO in the wfn the TDDFPT keeps the SCF orbitals, so a degenerate alpha pair keeps its rotation
        check_restart_orbitals(mo["E"][:n_a_occ], nmo, mo["C"].shape[1], wd)
    omegas = np.asarray(omegas, dtype=float)
    nroots = min(td["nstates"], len(omegas))
    S_ab = mo["C"] @ S_ao @ mo["C_b"].T
    X_all, s2_all, cls_all = [], [], []
    for k in range(nroots):
        # the amplitudes for the aligned alpha occupied orbitals - their CP2K phases restore the stored columns
        X, left, total = spin_flip_amplitudes(td["evects"][k][0], mo["C_b"], S_ao, n_b_occ, mo["C"][:n_a_occ])
        if abs(total - 1.0) > 1e-4:
            raise ValueError(F"spin-flip root {k + 1}: the beta MOs of the wfn carry {total:.6f} of the "
                             F"response - ADDED_MOS must cover every virtual of both spins")
        if left > 1e-6:
            raise ValueError(F"spin-flip root {k + 1}: {left:.1e} of the response lies on the beta occupied "
                             F"orbitals - not a spin-flip response of this reference")
        X_all.append(X)
        excess = s2_spin_flip(X, n_a_occ, n_b_occ, S_ab)
        s2_all.append(s2_total(excess, n_a_occ, n_b_occ))
        cls_all.append(classify_spin(excess, s2_low_spin_max, s2_high_spin_min, s_ref))
    # roots coupled by their excess <S^2> within spin_purify_window are rotated to pure spins (purify_spin_mixtures) -
    # a rotated state's energy is the roots' weighted one, its force the weighted one of the roots above the floor
    s2_excess = s2_spin_flip_matrix(X_all, n_a_occ, n_b_occ, S_ab)
    purify_window = float(params.get("spin_purify_window", 2.0 / units.au2ev))
    min_weight = float(params.get("spin_purify_min_weight", 0.05))
    coupling_min = float(params.get("spin_purify_coupling_min", 0.05))
    coupling_ramp = float(params.get("spin_purify_coupling_ramp", 0.05))
    s2_tolerance = float(params.get("spin_purify_s2_tolerance", 0.25))
    window_fade = float(params.get("spin_purify_window_fade", 0.5 / units.au2ev))
    sf_states, purified = purify_spin_mixtures(X_all, omegas[:nroots], s2_excess, purify_window, coupling_min=coupling_min,
                                               coupling_ramp=coupling_ramp, s2_tolerance=s2_tolerance, window_fade=window_fade)
    for st in sf_states:
        st["cls"] = classify_spin(st["s2"], s2_low_spin_max, s2_high_spin_min, s_ref)
    low = [st for st in sf_states if st["cls"] == low_name]
    if len(low) < nstates:
        raise ValueError(F"{what}: {len(low)} {low_name} states among the "
                         F"{nroots} spin-flip roots (<S^2> {np.round(s2_all, 3).tolist()}"
                         + (F", the purified groups {[[r + 1 for r in p['roots']] for p in purified]} -> "
                            F"{[np.round(p['s2'], 3).tolist() for p in purified]}" if purified else "")
                         + F") for {nstates} states - raise number_of_states")
    manifold = low[:nstates]
    # CP2K's 1-based root of every state: the leading root of a purified state, the root itself otherwise
    roots = [int(st["roots"][int(np.argmax(st["weights"]))]) + 1 for st in manifold]
    # the roots a state's force is built from: every root with a weight above spin_purify_min_weight, renormalized
    force_roots = []
    for st in manifold:
        kept = [(int(r) + 1, float(w)) for r, w in zip(st["roots"], st["weights"]) if w > min_weight]
        total_w = sum(w for _, w in kept)
        force_roots.append([(r, w / total_w) for r, w in kept])
    return {"omegas": omegas, "nroots": nroots, "s2_all": s2_all, "cls_all": cls_all, "purified": purified,
            "manifold": manifold, "roots": roots, "force_roots": force_roots}


def _spin_flip_fd_force(params, itraj, coordinates, wd, state, state_roots, forces, nstates, overlap_template, what):
    """The force of a purified state along the step's own displacement (velocity Verlet's mid-step velocity) from the
    purified energies at the geometry displaced by -+ spin_purify_force_fd_step: the roots' weighted forces lack the gap
    times the gradient of the S^2 weights, finite at a crossing (17 meV a step at ethylene's S0 / T1 twist crossing) -
    two energy-only solves (the OT and the Davidson seeded with the step's restart files, the AO overlap job of the
    S^2 block) in wd/fd-minus and wd/fd-plus replace the force's component along the displacement, the components
    across stay the weighted ones. state_roots are the state's (root, weight) pairs the forces were combined from.
    Returns (forces, record line): unchanged and no line where the state is one root or the step is 0, unchanged with a
    line where the trajectory has no previous geometry (its first call)."""
    step = float(params.get("spin_purify_force_fd_step", 0.002 * units.Angst))
    if step < 0.0:
        raise ValueError(F"spin_purify_force_fd_step = {step} - a displacement in Bohr, 0 keeps the roots' weighted forces")
    force_roots = list(state_roots)
    if step == 0.0 or len(force_roots) < 2:
        return forces, ""
    vh = np.asarray(params["sf_step_direction"][itraj], dtype=float)
    if not np.any(vh):
        return forces, (F"  fd force: state {state} of roots {[(r, round(w, 3)) for r, w in force_roots]} without a previous "
                        F"geometry - the weighted forces alone\n")
    project = params.get("project", "libra")
    homo = params["homo"][itraj]
    n_a_occ, n_b_occ = int(homo[0]), int(homo[1])
    LO, HI = int(params["lowest_orbital"]), int(params["highest_orbital"])
    q = np.asarray(coordinates, dtype=float).reshape(-1)
    energies = {}
    for tag, sign in (("minus", -1.0), ("plus", 1.0)):
        wd_fd = F"{wd}/fd-{tag}"
        os.makedirs(wd_fd, exist_ok=True)
        for f in (F"{project}-RESTART.wfn", F"{project}-RESTART.tdwfn", F"{project}_ot-RESTART.wfn"):
            if os.path.exists(F"{wd}/{f}"):          # the step's solution seeds the OT and the Davidson
                shutil.copy(F"{wd}/{f}", F"{wd_fd}/{f}")
        q_fd = q + sign * step * vh
        run_params = _cp2k_run_params(params, False, wd_fd, 0, "none", nstates - 1)
        run_params["force_source"] = "none"                      # the energies alone, as the first call of a trajectory
        _remove_stale_prints(wd_fd, project)
        res_fd = compute_state_energy_and_force(q_fd, run_params)
        mo_fd = load_wfn_mo_data(F"{wd_fd}/{project}-RESTART.wfn")
        ovl = mo_overlaps_via_cp2k(mo_fd, mo_fd, q_fd, q_fd, LO, HI, _overlap_run_params(params, overlap_template, wd_fd),
                                   return_ao_overlap=True)
        sfm = _spin_flip_manifold(wd_fd, project, mo_fd, ovl[3], res_fd["omegas"], n_a_occ, n_b_occ, mo_fd["C"].shape[0],
                                  nstates, params, F"{what}, the solve at {sign * step:+.4g} Bohr along the step")
        energies[tag] = float(res_fd["E_adi"][0]) + float(sfm["manifold"][state]["omega"])
    slope = (energies["plus"] - energies["minus"]) / (2.0 * step)
    f = np.asarray(forces, dtype=float).reshape(-1)
    along = float(np.dot(f, vh))
    f = f + (-slope - along) * vh
    note = (F"  fd force: state {state} of roots {[(r, round(w, 3)) for r, w in force_roots]}, the purified energies "
            F"{energies['minus']:.8f} / {energies['plus']:.8f} Ha at -+ {step:.4g} Bohr along the step, dE/ds {slope:+.6f} "
            F"against the weighted forces' {-along:+.6f} Ha/Bohr - the component along the step replaced\n")
    return f.reshape(np.shape(forces)), note


def _cp2k_force_refresh(params, itraj, coordinates, nat, nstates):
    """The hand-over of the engine's call-back after a change of the active state (hop_force_refresh): the rows of
    the regular call of this step with the new state's row - one CP2K force run for that state at the same
    geometry - where it is NaN (driver_forces.refreshed_rows), nothing else: the caches of the time overlaps stay as
    the regular call left them."""
    if itraj in params["force_refresh"] and itraj not in params.get("E_adi_last", {}):
        raise RuntimeError(F"force_refresh for trajectory {itraj} before its regular call of the step")

    def force_of(new_state):
        wd = F"{params.get('working_directory_prefix', 'wd')}_itraj{itraj}"
        if params.get("spin_flip", 0):
            # the new state's roots of this step with their weights (one root with weight 1 unless the state is a
            # purified mixture), each run on the roots up to it, the forces combined
            total = None
            for root, weight in params["sf_force_roots"][itraj][new_state]:
                run_params = _cp2k_run_params(params, False, wd, root, params.get("force_source", "active_state"),
                                              nstates - 1, nexc_override=root)
                res = compute_state_energy_and_force(coordinates, run_params)
                w_last = np.asarray(params["sf_omegas"][itraj], dtype=float)
                w_now = np.asarray(res["omegas"], dtype=float)
                m = min(w_last.size, w_now.size)
                dev = max(abs(float(res["E_adi"][0]) - float(params["sf_eref"][itraj])),
                          float(np.abs(w_now[:m] - w_last[:m]).max()))
                if dev > 1e-4:
                    raise RuntimeError(F"force_refresh of trajectory {itraj}: the roots at the call-back differ from the "
                                       F"regular call of the step by {dev:.2e} Ha - the geometry moved between them")
                part = weight * np.asarray(res["forces"], dtype=float)
                total = part if total is None else total + part
            total, fd_note = _spin_flip_fd_force(params, itraj, coordinates, wd, new_state, params["sf_force_roots"][itraj][new_state],
                                                 total, nstates, params.get("overlap_template", None) or os.path.join(wd, "overlap_deltat_auto.inp"),
                                                 F"{wd} step {params.get('timestep', '?')} force_refresh")
            if fd_note:
                with open(f"{wd}/spin-flip-record.txt", "a") as rec:
                    rec.write(fd_note)
            return total
        # the roots up to the new state alone (the regular call's variational roots in a smaller subspace) - a hop
        # to the ground state needs none, CP2K aborts on NSTATES 0, so one root stays
        run_params = _cp2k_run_params(params, False, wd, new_state, params.get("force_source", "active_state"),
                                      nstates - 1, nexc_override=max(new_state, 1))
        res = compute_state_energy_and_force(coordinates, run_params)
        e_last = np.asarray(params["E_adi_last"][itraj], dtype=float)
        e_now = np.asarray(res["E_adi"], dtype=float)
        m = min(e_last.size, e_now.size, nstates)
        dev = float(np.abs(e_now[:m] - e_last[:m]).max())
        if dev > 1e-4:
            raise RuntimeError(F"force_refresh of trajectory {itraj}: the energies at the call-back differ from the "
                               F"regular call of the step by {dev:.2e} Ha - the geometry moved between them")
        return res["forces"]

    return refreshed_rows(params, itraj, nat, force_of)


# ======================= the fragment diabatic basis on the fly (dia_basis "fragment") =======================
FRAGMENT_DIA_REORDERINGS = (0, 1, 2, 22, 5, 52)


def fragment_options(params):
    """The localization keys of dia_basis "fragment", step 3's vocabulary verbatim, validated: localized_carrier
    ('hole', 'electron', 'both'), diabatization_scheme ('mulliken' [default] - the Mulliken operators of the step's AO
    overlap over fragment_atom_lists, 'pod' - libra's own POD of the step's Fock matrix over fragment_atom_lists (the
    PySCF driver), 'pod2l' / 'pod2gs' - libra's second-generation POD, the fragments orthogonalized first and the
    fragment states orthonormalized by Lowdin or by Gram-Schmidt keeping pod2gs_kept_block's (0 [default]) (the
    PySCF driver), 'pod_cp2k' - the POD blocks of CP2K's projection prints of the step (the CP2K driver)),
    fragment_atom_lists (1-based atom indices of disjoint fragments, the Mulliken scheme), do_diabatic_state_reordering
    (0 [default]: a swap of two localized states between steps is refused, 1 / 2 / 22: the states follow their identity
    within a tracking group - Sato / Munkres-Kuhn / scipy's assignment, 5 / 52: followed by 2 / 22 and aligned by the
    polar factor of every group), diabatic_state_reordering_alpha (the energy penalty of the assignment),
    diabatic_state_reordering_min_overlap (the continuity threshold, step 3's floor when absent), occupancy_tolerance
    (the integer test of a fragment's orbital count, 0.25 [default]), localized_excitations ('singles' [default]: the
    single excitations localized, the double excitations among the states energy eigenstates, 'doubles': the doubles
    localized as well, by the integer carrier counts of every fragment - the PySCF driver's CASSCF states, refused by
    the CP2K driver whose roots are single excitations), allow_edge_departures (False [default]: a localized state
    that leaves the computed states through their edge - they carry less than the continuity threshold of it -
    refuses the run, True: it is recorded in dia-record.txt and the run goes on - use it only if you are aware of the
    implications)."""
    kind = params.get("localized_carrier", None)
    if kind not in ("hole", "electron", "both"):
        raise ValueError(F"dia_basis='fragment' needs localized_carrier 'hole', 'electron' or 'both', got {kind!r}")
    scheme = params.get("diabatization_scheme", "mulliken")
    if scheme not in ("mulliken", "pod", "pod2l", "pod2gs", "pod_cp2k"):
        raise ValueError(F"diabatization_scheme must be 'mulliken', 'pod' (libra's own POD of the step's Fock matrix), "
                         F"'pod2l' / 'pod2gs' (libra's second-generation POD) or 'pod_cp2k' (CP2K's projection prints), got "
                         F"{scheme!r}")
    atoms = params.get("fragment_atom_lists", None)
    kept_block = int(params.get("pod2gs_kept_block", 0))
    if scheme in ("mulliken", "pod", "pod2l", "pod2gs"):
        if not atoms or len(atoms) < 2 or any(len(a) == 0 for a in atoms):
            raise ValueError(F"diabatization_scheme '{scheme}' needs fragment_atom_lists - at least two non-empty lists of "
                             "1-based atom indices")
        flat = [int(a) for frag in atoms for a in frag]
        if len(set(flat)) != len(flat) or min(flat) < 1:
            raise ValueError(F"fragment_atom_lists must be disjoint 1-based atom indices, got {atoms}")
    reordering = int(params.get("do_diabatic_state_reordering", 0))
    if reordering not in FRAGMENT_DIA_REORDERINGS:
        raise ValueError(F"do_diabatic_state_reordering = {reordering} is not a listed option - "
                         F"{list(FRAGMENT_DIA_REORDERINGS)} are (3, 32, 33 the stochastic reorderings refused, 4 the "
                         F"force-based one is the engine's)")
    tol = float(params.get("occupancy_tolerance", 0.25))
    min_overlap = params.get("diabatic_state_reordering_min_overlap", None)
    excitations = params.get("localized_excitations", "singles")
    if excitations not in ("singles", "doubles"):
        raise ValueError(F"localized_excitations = {excitations!r} is not a listed option - 'singles' (the single excitations "
                         F"localized, the double excitations energy eigenstates of the complement) or 'doubles' (the doubles "
                         F"localized as well, by the integer carrier counts of every fragment - the PySCF driver's CASSCF states)")
    allow = params.get("allow_edge_departures", False)
    if allow not in (False, True):
        raise ValueError(F"allow_edge_departures = {allow!r} is not a listed option - False (a localized state that "
                         F"leaves the computed states through their edge is refused) and True (recorded, the run "
                         F"goes on) are supported")
    return {"kind": kind, "scheme": scheme, "atoms": atoms, "reordering": reordering,
            "alpha": float(params.get("diabatic_state_reordering_alpha", 0.0)),
            "min_overlap": None if min_overlap is None else float(min_overlap), "tol": tol,
            "excitations": excitations, "kept_block": kept_block, "allow_edge_departures": bool(allow)}


def fragment_operators_2block(P_alpha, P_beta=None):
    """The fragment operators of the two spin channels over the MO window in the 2-block active-space layout step 3's
    localization reads (the alpha block first, the beta block second, a restricted run repeats the alpha block)."""
    out = []
    for f, Pa in enumerate(P_alpha):
        Pa = np.asarray(Pa, dtype=float)
        Pb = Pa if P_beta is None else np.asarray(P_beta[f], dtype=float)
        n = Pa.shape[0]
        P = np.zeros((2 * n, 2 * n))
        P[:n, :n] = Pa
        P[n:, n:] = Pb
        out.append(P)
    return out


def _native_ao_order(C, resort_idx):
    """MO coefficients (nmo, nao) in CP2K's native AO order: column j of a MOLog-ordered C is the AO resort_idx[j] of
    the native order (None: C is native already)."""
    if resort_idx is None:
        return np.asarray(C)
    out = np.empty_like(C)
    out[:, np.asarray(resort_idx, dtype=int)] = C
    return out


def follow_fragment_states(V_raw, St_adi, groups, state, reordering=0, alpha=0.0, min_overlap=None, step=0,
                           allow_edge_departures=False):
    """One step of the following of the localized states (the per-step form of step 3's _follow_diabatic_states, the
    same interval helper): V_raw (nadi, ndia) the localized states of the step over the adiabatic states in the
    diabatic index order, St_adi the adiabatic time overlap of the step, state the previous step's {V_followed, A, perm,
    energies} or None at the first step. The states of the earlier step are continued within every group (the
    assignment of reordering 1 / 2 / 22, the signs, the polar alignment of 5 / 52), a continuation below the threshold
    is an edge departure (the computed states no longer carry the state - refused unless allow_edge_departures is
    True, then recorded) or an internal mixing (refused, as step 3 refuses it).

    Returns:
        V (array (nadi, ndia)): the followed and aligned states
        state (dict): V_followed, A, perm, energies (the caller fills energies), step
        record (dict): swap, angle, drift, min_continuity, edges, unresolved, O (the aligned diabatic time overlap of
            the step, None at the first step)
    """
    from libra_py.workflows.nbra import step3
    n = V_raw.shape[1]
    record = {"step": step, "swap": False, "angle": 0.0, "drift": 0.0, "min_continuity": 1.0, "edges": [],
              "unresolved": False, "O": None}
    if state is None:
        V_followed, A, perm = V_raw, np.eye(n), np.arange(n)
    else:
        O = state["V_followed"].T @ np.asarray(St_adi, dtype=float) @ V_raw
        e_prev = state["energies"]
        V_followed, O, perm, A, angle, drift = step3._follow_diabatic_interval(
            V_raw, O, state["A"], groups, reordering, alpha,
            None if e_prev is None else e_prev[state["perm"]], e_prev)
        d = np.abs(np.diag(O))
        inside = np.sqrt(np.sum(O ** 2, axis=1))
        floor = step3.CONTINUITY_FLOOR if min_overlap is None else float(min_overlap)
        edge_idx, mixed_idx, unresolved_idx = step3._classify_continuations(d, inside, floor)
        for c in edge_idx:
            if not allow_edge_departures:
                raise ValueError(F"the localized state {c} of step {step - 1} left the computed states through their "
                                 F"edge: |<{c}|{c}>| = {d[c]:.3f} into step {step}, the states carry {inside[c]:.3f} "
                                 F"of it, its largest other overlap is with the localized state "
                                 F"{step3._partner(O[c], c)} - from step {step} on the label would name another "
                                 F"state. allow_edge_departures True records the departure in dia-record.txt and "
                                 F"lets the run go on - use it only if you are aware of the implications")
            record["edges"].append([step, int(c), round(float(d[c]), 4), round(float(inside[c]), 4),
                                    step3._partner(O[c], c)])
        if len(mixed_idx):
            c = int(mixed_idx[0])
            row = np.abs(O[c]).copy()
            row[c] = -1.0
            partner = int(np.argmax(row))
            raise ValueError(F"the localized state {c} of step {step - 1} carries |<{c}|{c}>| = {d[c]:.3f} into step "
                             F"{step}{' even after the reordering' if reordering else ''}"
                             F"{' and the alignment' if reordering in (5, 52) else ''} (the largest other overlap "
                             F"|<{c}|{partner}>| = {row[partner]:.3f}, the space carries {inside[c]:.3f} of the state, the "
                             F"threshold {floor:.4g}) - the states mix by more than the threshold's angle within one "
                             F"step: the time step does not resolve the crossing (a lower "
                             F"diabatic_state_reordering_min_overlap lets the step through and records it"
                             F"{', do_diabatic_state_reordering 2 / 5 follows the states within their group' if not reordering else ''})")
        record.update(swap=bool(np.any(perm != np.arange(n))), angle=float(angle), drift=float(drift),
                      min_continuity=float(d.min()), unresolved=bool(len(unresolved_idx)), O=O)
    V = V_followed @ A
    return V, {"V_followed": V_followed, "A": A, "perm": perm, "energies": None, "step": step}, record


def fragment_diabatic_step(route, T, sd_lists, P_frag, E_adi, St_adi, kind, state, reordering=0, alpha=0.0,
                           min_overlap=None, tol=0.25, E_orb=None, step=0, ci_ops=None, ci_manifold=False,
                           allow_edge_departures=False):
    """One step of the fragment diabatization on the fly: the localization of step 3 on the step's own data, then the
    following of the localized states against the previous step (follow_fragment_states).

    Args:
        route (str): "ci" - the adiabatic states are CI states, T (nsd, nadi) the SD -> CI matrix of the propagated
            states (column 0 the ground state), the localized states ci_diabatization_step's rotations of the CI states
            per manifold (the SD route's grouping, a reference that joins a manifold - a cation's hole - among them).
            "sd" - the adiabatic states are the energy-sorted SDs, T the sort permutation, the localized states
            sd_diabatization_step's W over the SD basis (E_orb the orbital-energy operator in the 2-block layout).
            "ci_ops" - the hole and electron operators are given over the adiabatic states themselves (ci_ops, the
            spin-flip manifold's spin_flip_carrier_operators), T the identity, sd_lists and P_frag unread - state 0
            stays out of the localization, or with ci_manifold True every state is localized as one manifold (the
            flipped electron relative to the spin-flip reference, a cation's hole states among them), or with
            ci_manifold a list of rows those states as one manifold and the others (state 0, the doubles) as the
            energy eigenstates of the complement ("ci", rank), or with ci_manifold an array (nadi, m) that orthonormal
            span of the excited states (single_excitation_manifold's, row 0 zero) as the one manifold and the
            complement as its energy eigenstates, or with ci_manifold a list of dicts {"span", "counts"} several
            manifolds - the singles (counts 1) and the doubles (counts 2, localized by the integer carrier counts of
            every fragment, double_excitation_manifold's span)
        sd_lists (list of lists of int): the SD basis of the step in the signed spin-orbital notation, the ground
            state first (the driver's sd_states)
        P_frag (list of arrays): the fragment operators in the 2-block window layout (fragment_operators_2block)
        E_adi (array (nadi,)): the adiabatic energies of the propagated states
        St_adi (array (nadi, nadi) or None): the adiabatic time overlap of the step (None at the first step)
        kind, reordering, alpha, min_overlap, tol, allow_edge_departures: the keys of fragment_options
        state (dict or None): the previous step's state (follow_fragment_states), with dia_index
        step (int): the step number, for the records

    Returns:
        U (array (ndia, nadi)): the basis transform of the engine, |adi_I> = sum_A |dia_A> U_AI - the transpose of the
            followed and aligned V
        labels (list of int): the tracking group of every diabatic state (-1 a singleton) - the engine's dia_groups
        state (dict): for the next step (and the restart file)
        record (dict): the step's following record, with pops / pops_hole / energies of the localization
    """
    from libra_py.workflows.nbra import step3
    dia_prev = None if state is None else state["dia_index"]
    E_adi = np.asarray(E_adi, dtype=float)
    T = np.asarray(T, dtype=float)
    if route == "ci_ops":
        if ci_ops is None:
            raise ValueError("fragment_diabatic_step: the 'ci_ops' route needs ci_ops = (O_hole, O_elec) over the states")
        n_all = len(E_adi)
        span, rows, spans = None, None, None
        if isinstance(ci_manifold, list) and ci_manifold and isinstance(ci_manifold[0], dict):
            spans = []
            for i, d in enumerate(ci_manifold):
                W = np.asarray(d["span"], dtype=float)
                if W.ndim != 2 or W.shape[0] != n_all or np.abs(W[0]).max() > 1e-12:
                    raise ValueError(F"fragment_diabatic_step: the manifold span {i} must be ({n_all}, m) over the states "
                                     F"with a zero row for state 0, got {W.shape}")
                spans.append({"span": W, "key": i, "counts": int(d.get("counts", 1))})
        elif isinstance(ci_manifold, np.ndarray):
            span = np.asarray(ci_manifold, dtype=float)
            if span.ndim != 2 or span.shape[0] != n_all or np.abs(span[0]).max() > 1e-12:
                raise ValueError(F"fragment_diabatic_step: the manifold span must be ({n_all}, m) over the states with a "
                                 F"zero row for state 0, got {span.shape}")
        elif ci_manifold is True:
            rows = list(range(n_all))
        elif ci_manifold:
            rows = sorted(int(r) for r in ci_manifold)
        gs_joins = rows is not None and 0 in rows
        if spans is not None:
            manifolds = spans
        elif span is not None:
            manifolds = [{"span": span, "key": 0}]
        else:
            manifolds = [{"rows": rows, "key": 0}] if rows is not None else None
        V_raw, dia_index, pops, pops_hole, energies = step3.ci_diabatization_step(
            np.eye(n_all), list(ci_ops[0]), list(ci_ops[1]), E_adi[1:], kind, dia_prev, tol=tol,
            E_gs=float(E_adi[0]) if manifolds is not None else None, manifolds=manifolds)
    else:
        nact = P_frag[0].shape[0] // 2
        active_space, data_dim = list(range(2 * nact)), 2 * nact
        gs, manifolds, _ = step3.sd_diabatization_groups(sd_lists, kind, active_space, data_dim)
        gs_joins = any(gs in g["rows"] for g in manifolds)
    if route == "ci_ops":
        pass
    elif route == "ci":
        O_hole, O_elec = step3.sd_fragment_operators(sd_lists, P_frag, active_space, data_dim)
        V_raw, dia_index, pops, pops_hole, energies = step3.ci_diabatization_step(
            T, O_hole, O_elec, E_adi[1:], kind, dia_prev, tol=tol, E_gs=float(E_adi[0]), manifolds=manifolds)
    elif route == "sd":
        if E_orb is None:
            raise ValueError("fragment_diabatic_step: the 'sd' route needs the orbital-energy operator E_orb")
        W, dia_index, pops, pops_hole, energies = step3.sd_diabatization_step(
            sd_lists, P_frag, E_orb, kind, dia_prev, active_space, data_dim, tol)
        V_raw = T.T @ W
    else:
        raise ValueError(F"fragment_diabatic_step: route {route!r} is not 'ci', 'sd' or 'ci_ops'")
    n = V_raw.shape[1]
    groups = step3._tracking_groups(dia_index) if reordering else [[c] for c in range(n)]
    V, new_state, record = follow_fragment_states(V_raw, St_adi, groups, state, reordering, alpha, min_overlap, step,
                                                  allow_edge_departures)
    new_state["energies"] = step3._state_energies([energies])[0]
    new_state["dia_index"] = dia_index
    labels = [-1] * n
    for gi, g in enumerate([g for g in groups if len(g) > 1]):
        for c in g:
            labels[c] = gi
    record.update(pops=pops, pops_hole=pops_hole, energies=energies, gs_joins=gs_joins, dia_index=dia_index)
    return V.T, labels, new_state, record


def _dia_index_json(dia_index):
    return json.dumps([[{"fs": sorted(int(o) for o in x)} if isinstance(x, frozenset) else x for x in entry]
                       for entry in dia_index])


def _dia_index_from_json(text):
    return [tuple(frozenset(x["fs"]) if isinstance(x, dict) else x for x in entry) for entry in json.loads(text)]


def fragment_state_save(path, state):
    """The following state of a trajectory written for a restart: the followed states, the alignment, the permutation,
    the energies, the step and the diabatic index."""
    np.savez(path, V_followed=state["V_followed"], A=state["A"], perm=state["perm"], energies=state["energies"],
             step=int(state["step"]), dia_index=np.array(_dia_index_json(state["dia_index"])))


def fragment_state_load(path):
    """The state fragment_state_save wrote."""
    with np.load(path) as f:
        return {"V_followed": f["V_followed"], "A": f["A"], "perm": f["perm"], "energies": f["energies"],
                "step": int(f["step"]), "dia_index": _dia_index_from_json(str(f["dia_index"]))}


def _carried(params, key, itraj, current, is_first_time):
    """Per-trajectory carried state - a missing entry after the first step
    means the params dict was rebuilt between calls - substituting the
    current step would silently zero the time-overlap channel."""
    if is_first_time:
        return current
    store = params.get(key)
    if store is None or itraj not in store:
        raise RuntimeError(
            F"cp2k_compute_adi: carried state '{key}' for trajectory {itraj} "
            F"is missing at timestep {params.get('timestep', '?')} - params "
            F"must persist between driver calls")
    return store[itraj]


def charged_sd_basis(homo_w, num_occ_states, num_unocc_states, norb_w, charge):
    """
    The frozen-orbital determinants of the ionized closed-shell reference over the orbital window, step 3's
    sd_charge basis (step3.koopmans_sd_basis): charge 1 removes one beta electron from each of the num_occ_states
    highest occupied orbitals (the hole basis), charge -1 adds one alpha electron to each of the num_unocc_states
    lowest virtual ones (the electron basis). No ground state is among them.

    Returns:
        sd_unique (list): one [[orbital, orbital], spin] descriptor per determinant, window-relative from 1
        sd_states (list): the determinants in the signed spin-orbital notation of make_sd_basis
    """
    from libra_py.workflows.nbra import step3
    count, held, kw = ((num_occ_states, homo_w, "num_occ_states") if charge == 1 else
                       (num_unocc_states, norb_w - homo_w, "num_unocc_states"))
    if not 1 <= homo_w <= norb_w:
        raise ValueError(F"sd_charge {charge:+d}: the HOMO is orbital {homo_w} of the window's {norb_w} - the "
                         "window must hold it")
    if not 1 <= count <= held:
        raise ValueError(F"sd_charge {charge:+d}: {kw}={count} but the orbital window holds {held} "
                         F"{'occupied' if charge == 1 else 'virtual'} orbitals (window-relative HOMO={homo_w}, "
                         F"window size {norb_w}) - change {kw} or the window")
    reference = [spin * orbital for orbital in range(1, homo_w + 1) for spin in (1, -1)]
    sd_unique, sd_states = step3.koopmans_sd_basis(reference, charge, norb_w)
    first = homo_w - count + 1 if charge == 1 else homo_w + 1
    keep = [k for k, (pair, _) in enumerate(sd_unique) if first <= pair[0] < first + count]
    return [sd_unique[k] for k in keep], [sd_states[k] for k in keep]


def charged_sd_energies(E_gs, eps, sd_unique, lowest_orbital, charge):
    """
    The energies of charged_sd_basis's determinants with frozen orbitals: the reference's energy minus the orbital
    energy of the electron taken (charge 1), plus that of the electron added (charge -1).

    Args:
        E_gs (float): the reference's energy
        eps (array): the orbital energies of the stored orbitals, from orbital 1
        sd_unique (list): the descriptors of charged_sd_basis, window-relative from 1
        lowest_orbital (int): the window's lowest orbital, from 1
        charge (int): 1 or -1
    """
    return np.array([E_gs - charge * eps[orbital + lowest_orbital - 2] for (orbital, _), _ in sd_unique])


def cp2k_compute_adi_impl(q, params, full_id):
    """
    Compute adiabatic properties for one trajectory at one time step, on the fly.

    Args:
        q (MATRIX 3N x ntraj): coordinates of all trajectories, Bohr
        params (dict): model parameters + per-trajectory caches (mutated in place):

            Required:
                atom_labels (list of str), input_template (str), cp2k_exe (str),
                nstates (int): TOTAL number of states incl. ground state
                lowest_orbital, highest_orbital (int): MO window (1-based, absolute)
                sd_charge (int): the charge of the SD basis, step 3's key - 0 [default]
                    the reference and its single excitations, 1 the hole determinants
                    (one beta electron removed from each of the num_occ_states highest
                    occupied orbitals), -1 the electron determinants (one alpha electron
                    added to each of the num_unocc_states lowest virtuals) - with
                    time_dependent False and a closed-shell reference alone - nstates is
                    their number, their energies E_gs - / + the orbital's energy, the GS
                    forces on every state, localized_carrier "hole" / "electron" - each
                    determinant holds every occupied orbital of the window (step 3's hold
                    the active ones alone, the same when lowest_orbital is the first of them)
                num_occ_states, num_unocc_states (int): SD basis window around HOMO
                                                (backend A - must cover the CI configs)
            Optional:
                apply_orthonormalization: normalization of the SD-level
                    overlaps (same name/meaning as in step3's
                    run_step3_sd_nacs_libint): "lowdin"/True [default],
                    "lowdin_cached" (bra factor carried between steps, the
                    cp2k_compute_adi_nbra convention - numerically identical
                    here, one fractional matrix power cheaper), "none"/False
                    (raw determinants - the historical dftb_compute_adi
                    behavior - upstream moved that driver to Lowdin in 2026-04)
                sd_overlap_kernel (str): SD determinant kernel, same values
                    as step3: "auto" [default] | "batched" | "lemma" | "per_pair"
                align_mo_phases (bool): cumulative MO-phase alignment of the
                    orbitals between steps [default: True]. Disabling is
                    incompatible with ci_source="namd_print" (raises) - the
                    NAMD_PRINT amplitudes are re-signed against aligned MOs.
                    NOTE the step3/on-the-fly vocabulary correspondence:
                    step3's apply_phase_correction (state signs of the St
                    sequence) corresponds to the DYNAMICS-level
                    dyn_params["do_phase_correction"], NOT to this flag -
                    step3's do_state_reordering corresponds to the dynamics
                    dyn_params["state_tracking_algo"] - step3's ci_threshold
                    is the same keyword here (unified weight cut, shared
                    with dftb_compute_adi and cp2k_compute_adi_nbra)
                time_dependent (bool): True (default) = TDDFPT CI states with
                    per-state forces. False = ground-state-only mode: states are
                    the fixed KS-SD basis, energies E_gs + orbital gaps, GS
                    forces on every diagonal (needs a template WITHOUT TDDFPT /
                    EXCITED_STATES - nstates must be 1 + num_occ_states*num_unocc_states -
                    sd_state_ordering: "energy" (default) or "identity")
                ao_overlap_method (str): "cp2k" (default) = OVERLAP_DELTAT
                    doubled-geometry run per step (uses overlap_template - when
                    absent, one is auto-generated from input_template via
                    make_overlap_deltat_input - set overlap_csr_write=False for
                    stock CP2K - exact AO overlaps, periodic-capable - the CSR
                    fast path needs the cp2k patch, stock CP2K falls back to
                    the dense log print) - "libint" = molden+libint in-process
                    (no extra CP2K run, nonperiodic)
                ot_first_call_only (bool): run the ot_template pre-convergence
                    only on each trajectory's first call - later calls restart
                    the diagonalization from their own previous-step wfn
                    [default: False]
                ot_restart_source (str): with the OT at every step, the wfn a
                    later call's OT restarts from - "ot" its own chain's
                    {project}_ot-RESTART.wfn, "diag" the previous call's
                    diagonalization wfn {project}-RESTART.wfn (the OT stays in
                    the diagonalization's basin, the diagonalization then
                    converges on the same-geometry OT density) [default: "ot"]
                retry_templates (list of str): the templates run_cp2k tries in
                    turn after an unconverged SCF, each from the restart the
                    failed attempt left [default: none]
                allow_unconverged_scf (bool): accept an unconverged SCF instead
                    of refusing the step [default: False]
                allow_unconverged_tddfpt (bool): accept an unconverged TDDFPT
                    Davidson or Z-vector solve (CP2K warns and runs on) instead
                    of refusing the step [default: False]
                project (str): the CP2K PROJECT name, the stem of the restart
                    and output files [default: "libra"]
                prefetch_trajectories (int): 1 = submit every trajectory's
                    chain to a thread pool on the step's first model call and
                    harvest per engine call, overlapping the CP2K runs
                    [default: 0]. Needs per-trajectory engine calls (raises
                    under isNBRA) - the pools live in a module registry keyed
                    by working_directory_prefix
                max_concurrent_chains (int): concurrent chain cap - 0 [default]
                    = allocated physical cores // (nprocs * omp_num_threads)
                parse_pool_workers (int): fork-process pool size for the
                    overlap parses under prefetch - 0 disables
                    [default: the chain cap]
                csr_chunk_rows (int): parse the ODT CSR overlap in chunks of
                    this many triplet rows, capping the parse transient
                    [default: None = whole file]
                force_source (str): what forces CP2K supplies (the engine-side
                    dyn_params["force_method"] decides how they are used):
                    "active_state" [default] - one Z-vector run at the hopping
                    state (pairs with force_method=1, TSH) -
                    "all_states" - mechanism B: template without
                    &EXCITED_STATES but with &TDDFPT &PRINT &FORCES (LIST is
                    rewritten from number_of_states) - forces for ALL states parsed
                    from the .tdfrc file and placed on every d1ham_adi diagonal
                    (pairs with force_method=2 - Ehrenfest - or
                    force-difference rescaling) -
                    "none" - RUN_TYPE is rewritten to ENERGY and no forces are
                    computed (pairs with force_method=0)
                    "gs" - CP2K always runs at the GROUND state (any
                    &EXCITED_STATES section is dropped) while TDDFPT
                    energies/overlaps are computed as usual - the GS forces go
                    on EVERY d1ham_adi diagonal, so nuclei follow S0
                    regardless of the hopping state (classical-path NBRA -
                    pairs with force_method=1 + the S0 forces)
                mo_source (str): "wfn" (default) = binary RESTART.wfn -
                    zero cost, binary precision, works in GS-SD mode too -
                    "namd_print" (TDDFPT print file) - "molden" (ASCII molden
                    print - needs &MO_MOLDEN in the template, MO precision
                    capped by the print digits). wfn/namd_print need
                    ao_overlap_method="cp2k"
                ci_source (str): "namd_print" (default) = full-precision
                    X vectors from the &TDDFPT &PRINT &NAMD_PRINT file (the
                    template must carry that print with PRINT_VIRTUALS T) -
                    "log" = excitation-analysis block (~5 digits, works with
                    any TDDFPT template) - "tddfpt_restart" = the eigenvectors
                    of the TDDFPT restart file (RESTART.tdwfn), the source of
                    the spin-flip mode: the only one that carries a spin-flip
                    response (the NAMD print projects it on the alpha virtuals)
                spin_flip (int): 0 (default) or 1 - the TDDFPT roots are
                    spin-flip excitations of the high-spin reference of the
                    template (UKS, MULTIPLICITY 3, &TDDFPT SPINFLIP): the roots
                    are read from the TDDFPT restart, expanded over the beta
                    virtual MOs of the wfn restart (ADDED_MOS must cover every
                    virtual, lowest_orbital 1 and highest_orbital the MO count),
                    classified by their spin, and the lowest nstates LOW-SPIN
                    roots (S = S_ref - 1: the singlets of a triplet reference,
                    the doublets of a quartet) are the adiabatic states - the
                    reference is no state of the manifold, the energies E_ref +
                    omega - with the active root in &EXCITED_STATES STATE (the
                    previous step's root is assumed, the force is rerun on the
                    right root when the classification moves it, the first call
                    computes the energies first - a rerun's energies are handed
                    over with its force). Needs time_dependent,
                    force_source "active_state" or "none", mo_source "wfn",
                    ci_source "tddfpt_restart", ao_overlap_method "cp2k",
                    overlap_backend "sd" and dia_basis "none" or "fragment" (with
                    carrier_reference) - the roots' omega, <S^2> and class of
                    every step are appended to <wd>/spin-flip-record.txt
                s2_low_spin_max (float): a root whose excess ||S+ Psi||^2 = <S^2> -
                    Ms (Ms + 1) lies below it is a low-spin partner of the
                    reference [default 0.5]
                s2_high_spin_min (float): a root whose excess lies at or above it
                    carries the reference's own multiplicity (its exact Ms
                    component has the excess 2 S_ref) [default 1.5] - between
                    the two bounds a spin-incomplete mixture, in no manifold
                spin_purify_window (float, Ha): two roots coupled by their
                    excess-<S^2> matrix element within this energy are rotated
                    to the eigenvectors of their block, a group being the
                    strongest coupled pair with every root coupled to all of
                    its members (purify_spin_mixtures, the groups taken by
                    decreasing coupling, a root in one group at most, every
                    group rotated) - a rotated state's energy is the roots'
                    weighted one
                    [default 2 eV: the spin-incomplete root of ethylene mixes
                    into the V state from 1.3 eV above it]
                spin_purify_min_weight (float): the force floor of a rotated
                    state - its force is built from the roots carrying more
                    than this weight, one force run each; below it the energy
                    is the rotated one and the force the leading root's, 0 runs
                    every root's force [default 0.05]
                spin_purify_coupling_min (float): the excess-<S^2> coupling
                    above which two roots are grouped [default 0.05]
                spin_purify_coupling_ramp (float): a coupling ramps in over this
                    width above spin_purify_coupling_min (the cubic step), so
                    that a root crossing the threshold joins or leaves its group
                    with no step - 0 keeps the hard switch [default 0.05]
                spin_purify_s2_tolerance (float): two eigenvectors of a group's
                    S^2 block closer than this are one spin, the energy decides
                    between them (S^2 cannot tell two singlets apart) - 0 keeps
                    the plain eigenvectors [default 0.25]
                spin_purify_window_fade (float, Ha): the band at the window's
                    edge over which a coupling fades out, so that a pair
                    crossing the edge forms or dissolves with no step - 0 keeps
                    the hard edge [default 0.5 eV]
                spin_purify_force_fd_step (float, Bohr): the displacement of the
                    two energy-only solves (the geometry -+ this step along the
                    step's own displacement, the OT and the Davidson seeded with
                    the step's restart files, the AO overlap job) whose purified
                    energies give a mixed state's force along the velocity - the
                    roots' weighted forces lack the gap times the gradient of
                    the S^2 weights, 17 meV a step at ethylene's S0 / T1 twist
                    crossing; the components across the velocity stay the
                    weighted ones, the first call of a trajectory has no
                    direction and keeps them all - 0 keeps the weighted forces
                    [default 0.002 A]
                state_reordering_min_overlap (float): the continuity floor of the
                    adiabatic states [default 1/sqrt(2), step 3's floor, 0 - no
                    check]. In every branch a state of the previous step of which
                    this step's states carry less - the square root of its row's
                    summed squared time overlaps - left the computed states: the
                    active state among them refuses the step, the inactive ones
                    refuse above continuity_lost_pop_max, a departure that passes
                    is a line of <wd>/adi-record.txt, and allow_edge_departures
                    True lets every departure through - use it only if you are
                    aware of the implications. With spin_flip 1 in addition a
                    state whose largest time overlap with this step's states lies
                    below the floor is lost, the manifold changed its identity:
                    the active state lost refuses the step, the inactive ones
                    refuse above continuity_lost_pop_max - under
                    allow_edge_departures True a state that left the computed
                    states is not among the lost ones, a state that splits among
                    this step's states still is
                continuity_lost_pop_max (float): the population (se_pop_adi) the
                    inactive states that left the computed states may carry for
                    the step to pass with a WARNING, and with spin_flip 1 the
                    lost ones with a "continuity lost" line in
                    spin-flip-record.txt - above it the step is refused, and so
                    is every such state when no populations were handed over
                    [default 0.001]
                carrier_reference (str): with spin_flip 1 and dia_basis
                    "fragment", required - "ground": the hole and the electron
                    of every excited root relative to the lowest one, which stays
                    out of the localization (an exciton manifold over a closed
                    shell), "high_spin": the flipped beta electron relative to
                    the spin-flip reference and the hole as its complement within
                    the manifold's orbital span, every root localized together (a
                    cation's hole manifold from the quartet reference: the hole
                    on one molecule or the other, the states of the hole-transfer
                    experiment)
                UKS (open shell): detected from the CP2K output itself (two
                    spin channels) - no flag. The SD basis becomes per-channel
                    electron-only excitations around each spin's own HOMO,
                    sized by num_occ_alpha/num_unocc_alpha (default
                    num_occ_states/num_unocc_states) and num_occ_beta/
                    num_unocc_beta (default = alpha) - the step3 SD
                    vocabulary - in GS-SD mode nstates = 1 + the summed
                    per-channel excitation counts. Requires
                    ao_overlap_method="cp2k" and overlap_backend="sd"
                overlap_backend (str): "sd" (default) or "citools"
                    (spin-adapted singlet CSFs, restricted-only)
                dia_basis (str): "none" (default) or "sd" - declare the SD
                    basis as the DIABATIC basis of the dynamics: the driver
                    then returns basis_transform = the sd2ci matrix (TDDFPT -
                    the energy-sort permutation in GS-SD mode) and
                    ovlp_dia = identity instead of the identity transform.
                    Enables engine-side diabatic initialization
                    (elec_params rep:0 with istate = an SD index: 0 = the
                    reference determinant, k = sd_unique[k-1] - set
                    elec_params ndia = 1 + num_occ*num_unocc SDs, nadi =
                    nstates) and per-step SD populations (Cdia, se_pop_dia).
                    The initial adiabatic surface is sampled from
                    |T[istate, :]|^2 (auto-renormalized) - the neglected
                    weight equals the SD's CI-space leakage. Requires
                    overlap_backend="sd"
                dia_basis_max_drop (float): with dia_basis="sd", the largest
                    CI weight a PROPAGATED state may carry outside the SD
                    basis - the sd2ci dropped weight composed with the
                    read-stage loss (window_drops: the reader renormalizes
                    after its threshold and MO-window cut), checked at every
                    step - beyond it the renormalized T column is noise and
                    the driver raises - widen num_occ_states/num_unocc_states
                    or reduce nstates to satisfy the contract    [default 0.5]
                occupation_threshold (float): a population up to this fraction
                    of the full occupation on an orbital above the electron-
                    count reference (or missing from one below it) is treated
                    as zero: CP2K's printed partition is re-mapped onto the
                    reference and the excitations from the over-counted orbital
                    become reported dropped weight (into sd_capture_max_drop).
                    A larger population is a fractional reference and the
                    driver raises. Set the template's EPS_FERMI_DIRAC to the
                    same value so CP2K's excitation space keeps HOMO->LUMO for
                    populations libra treats as zero - the population check
                    runs only where the log prints MO occupation numbers (&DFT
                    &PRINT &MO OCCUPATION_NUMBERS T)              [default 0.01]
                sd_capture_max_drop (float): the largest total CI weight a
                    PROPAGATED state may lose to the truncation chain the CI
                    overlaps are built from (the read-stage threshold/
                    MO-window clip combined with the sd2ci dropped weight -
                    read-stage only for overlap_backend="citools" - checked
                    at every step) - beyond it the renormalized state
                    poisons st_ci and the driver raises - widen
                    num_occ_states/num_unocc_states (and the MO window) or
                    reduce nstates to satisfy the contract    [default 0.5]
                ci_threshold (float): config retention cut,
                    |amp|^2 > ci_threshold on every route (the log route
                    additionally sits on the 5e-2 print floor)
                                                             [default 1e-6]
                act_state (dict itraj->int): synced by run_dynamics each step
                se_pop_adi (dict itraj->list): the adiabatic populations of the step,
                    synced by run_dynamics each step like act_state - read by the
                    edge check of the adiabatic states and the continuity check of
                    the spin-flip branch
                force_refresh (dict itraj->int): set by the engine's call-back after a hop
                    (hop_force_refresh) - the call hands back the new state's force at the
                    same geometry and nothing else, see _cp2k_force_refresh
                working_directory_prefix (str)                   [default "wd"]
                cp2k_data_dir, omp_num_threads, mpi_executable, nprocs,
                number_of_states: passed to the execution layer
                    (number_of_states defaults to nstates-1)
                dia_basis_hvib (str): "none" [default] or "corrected" -
                    with dia_basis="sd", also supply obj.hvib_dia =
                    H_SD - i D_SD (the SD-frame HST drift correction) -
                    consume with hvib_update_method 0 +
                    ham_transform_method 3 - with dia_basis="fragment" the
                    same correction from the aligned diabatic time overlap
                dia_basis = "fragment": the fragment-localized states as the
                    DIABATIC basis, step 3's localization on the step's own
                    data (fragment_diabatic_step): the Mulliken fragment
                    operators of the OVERLAP_DELTAT overlap (or the POD
                    blocks of CP2K's projection prints) over the MO window,
                    the SD-space hole / electron operators, the CI states
                    rotated into fragment-localized ones (time_dependent) or
                    the SD basis localized (GS-SD mode), followed and aligned
                    against the previous step - the hand-over is the square
                    basis_transform U[dia, adi], the identity ovlp_dia and
                    dia_groups (the tracking group of every diabatic state,
                    -1 a singleton - the engine's dia_tracking_algo 5 aligns
                    them in C++ when the driver does not). Under spin_flip 1
                    the carriers are operators over the states themselves from
                    the spin-flip transition densities and the fragment operators
                    of both spins over the whole MO set, as carrier_reference
                    says: "ground" - the hole and the electron of every excited
                    root relative to the lowest one (its natural occupations
                    split each spin's MO space at 0.5, spin_flip_carrier_operators),
                    "high_spin" - the flipped beta electron and its complement
                    within the manifold's span, every root in the localization
                    (spin_flip_carrier_operators_high_spin) - the localization
                    and following unchanged. The keys are step
                    3's: localized_carrier ('hole' / 'electron' / 'both'),
                    diabatization_scheme ('mulliken' [default] / 'pod_cp2k'),
                    fragment_atom_lists (1-based, disjoint - 'mulliken'),
                    do_diabatic_state_reordering (0 [default] a swap refused,
                    1 / 2 / 22 the states followed within their group,
                    5 / 52 followed and aligned), diabatic_state_reordering_alpha,
                    diabatic_state_reordering_min_overlap, occupancy_tolerance
                    (0.25), allow_edge_departures (False [default] - a
                    localized state that leaves the computed states refuses
                    the run, True - it is recorded and the run goes on, use
                    it only if you are aware of the implications). The
                    following's state persists per trajectory in
                    <wd>/dia-state.npz (a restart resumes it - the time
                    overlap of that call is the identity) and its record in
                    <wd>/dia-record.txt. Requires overlap_backend="sd" and
                    ao_overlap_method="cp2k" - an open-shell reference (a
                    cation's hole) takes the ground state into its manifold


            Caches (auto-created): mo_prev, ci_prev, E_adi_last, force_rows, S_prev,
                homo, sd_basis, coordinates_prev, is_first_time

        full_id: Libra trajectory id - last element = itraj

    Returns:
        obj with CMATRIX fields: ham_adi (diagonal = the total energies at the
        geometry), time_overlap_adi (CI-level), overlap_adi (identity),
        basis_transform (identity), d1ham_adi (list over DOFs, -force at the
        active-state diagonal), dc1_adi (zeros - CP2K TDDFPT has no NACVs, use
        energy-based hop acceptance/rescaling). No coupling: the engine derives
        it from the time overlap (nac_update_method 2).
    """
    refuse_tolerance_key(params)
    # ---------------- trajectory index and coordinates ----------------
    Id = Cpp2Py(full_id)
    itraj = Id[-1]

    coords = q.col(itraj)
    coordinates = data_conv.MATRIX2nparray(coords, float).flatten()
    ndof = coords.num_of_rows
    nat = ndof // 3

    # ---------------- per-trajectory caches ----------------
    for key in ("mo_prev", "ci_prev", "E_adi_last", "force_rows", "S_prev", "sd_prev",
                "coordinates_prev", "is_first_time", "act_state", "homo", "nelec",
                "sf_roots", "sf_force_roots", "sf_prev", "sf_omegas", "sf_eref", "sf_step_direction"):
        params.setdefault(key, {})
    is_first_time = params["is_first_time"].get(itraj, True)
    act_state = int(params["act_state"].get(itraj, 0))

    nstates = int(params["nstates"])
    if "force_refresh" in params:
        # the engine's call-back after a hop (hop_force_refresh): the new state's force, nothing else
        return _cp2k_force_refresh(params, itraj, coordinates, nat, nstates)
    nexc = nstates - 1
    LO = int(params["lowest_orbital"])
    HI = int(params["highest_orbital"])
    backend = params.get("overlap_backend", "sd")
    ci_threshold = params.get("ci_threshold", 1e-6)
    force_source = params.get("force_source", "active_state")
    if force_source not in ("active_state", "all_states", "gs", "none"):
        raise ValueError(F"force_source must be 'active_state', 'all_states', 'gs' or 'none', "
                         F"got {force_source!r}")
    # the KS-SD mode has no excited-state machinery: the frozen-orbital SD
    # energies are orbital-energy differences whose state forces would need
    # orbital-energy gradients CP2K does not provide, the template carries
    # no &EXCITED_STATES block (the rewriter only rewrites, never injects)
    # and every run returns GROUND-state forces regardless of the hopping
    # state - "active_state"/"all_states" would silently mislabel a
    # classical-path run
    if not params.get("time_dependent", True) and force_source in ("active_state", "all_states"):
        raise ValueError(
            F'force_source="{force_source}" needs TDDFPT excited states, but '
            'time_dependent=False (the KS-SD mode) computes GROUND-state '
            'forces for every state. Use force_source="gs" (the same forces, '
            'declared honestly as classical-path) or "none", or '
            'time_dependent=True for real state-dependent forces')
    dia_basis = params.get("dia_basis", "none")
    if dia_basis not in ("none", "sd", "fragment"):
        raise ValueError(F"dia_basis must be 'none', 'sd' or 'fragment', got {dia_basis!r}")
    frag = fragment_options(params) if dia_basis == "fragment" else None
    sd_charge = int(params.get("sd_charge", 0))
    if sd_charge not in (0, 1, -1):
        raise ValueError(F"sd_charge = {sd_charge} has no branch here (implemented: 0 the reference and its single "
                         "excitations, 1 the hole determinants, -1 the electron determinants)")
    if sd_charge != 0:
        if params.get("time_dependent", True) or params.get("spin_flip", 0):
            raise ValueError(F"sd_charge {sd_charge:+d} is the frozen-orbital determinant basis of the ionized "
                             "reference - it requires time_dependent=False without spin_flip")
        own_carrier = "hole" if sd_charge == 1 else "electron"
        if frag is not None and frag["kind"] != own_carrier:
            raise ValueError(F"localized_carrier {frag['kind']!r} does not fit sd_charge {sd_charge:+d} - its SD "
                             F"basis holds {own_carrier} determinants alone")
        count_key = "num_occ" if sd_charge == 1 else "num_unocc"
        count = int(params.get(F"{count_key}_alpha", params[F"{count_key}_states"]))
        if nstates != count:
            raise ValueError(F"sd_charge {sd_charge:+d} requires nstates = {count_key}_states = {count}, the number "
                             F"of its determinants - got {nstates}")
    if frag is not None and frag["excitations"] == "doubles":
        raise ValueError("localized_excitations 'doubles' localizes double excitations - the CP2K driver's TDDFPT and spin-flip "
                         "roots are single excitations of their reference, the PySCF driver's CASSCF states hold doubles")
    if frag is not None and params.get("ao_overlap_method", "cp2k") != "cp2k":
        raise ValueError('dia_basis="fragment" reads the step\'s AO overlap of the OVERLAP_DELTAT run - it requires '
                         'ao_overlap_method="cp2k"')
    if frag is not None and params.get("overlap_backend", "sd") != "sd":
        raise ValueError('dia_basis="fragment" localizes on the SD basis - it requires overlap_backend="sd"')
    if dia_basis == "sd" and params.get("overlap_backend", "sd") != "sd":
        raise ValueError('dia_basis="sd" declares the SD basis as the diabatic basis '
                         'via the sd2ci matrix - it requires overlap_backend="sd"')
    dia_max_drop = float(params.get("dia_basis_max_drop", 0.5))
    cap_max_drop = float(params.get("sd_capture_max_drop", 0.5))
    dia_hvib = params.get("dia_basis_hvib", "none")
    if dia_hvib not in ("none", "corrected"):
        raise ValueError(F"dia_basis_hvib must be 'none' or 'corrected', got {dia_hvib!r}")
    if dia_hvib == "corrected" and dia_basis not in ("sd", "fragment"):
        raise ValueError('dia_basis_hvib="corrected" needs dia_basis="sd" or "fragment"')
    st_sd = None
    if not 0.0 <= dia_max_drop <= 1.0:
        raise ValueError(F"dia_basis_max_drop must be in [0, 1], got {dia_max_drop}")
    if not 0.0 <= cap_max_drop <= 1.0:
        raise ValueError(F"sd_capture_max_drop must be in [0, 1], got {cap_max_drop}")
    spin_flip = params.get("spin_flip", 0)
    if spin_flip not in (0, 1):
        raise ValueError(F"spin_flip = {spin_flip!r} is not a listed option - 0 (the roots are excitations of the "
                         F"reference's own spin) or 1 (spin-flip roots of a high-spin reference)")
    if spin_flip:
        s2_low_spin_max = float(params.get("s2_low_spin_max", 0.5))
        s2_high_spin_min = float(params.get("s2_high_spin_min", 1.5))
        if not 0.0 < s2_low_spin_max <= s2_high_spin_min:
            raise ValueError(F"s2_low_spin_max = {s2_low_spin_max} and s2_high_spin_min = {s2_high_spin_min} - "
                             F"0 < s2_low_spin_max <= s2_high_spin_min is needed")
        if dia_basis == "fragment":
            carrier_reference = params.get("carrier_reference", None)
            if carrier_reference not in ("ground", "high_spin"):
                raise ValueError(F"spin_flip 1 with dia_basis 'fragment' needs carrier_reference 'ground' (the carriers "
                                 F"of the excited roots relative to the lowest one, which stays out of the "
                                 F"localization) or 'high_spin' (the flipped electron relative to the spin-flip "
                                 F"reference and the hole as its complement, every root localized) - got "
                                 F"{carrier_reference!r}")
            frag["carrier_reference"] = carrier_reference
        needs = (("time_dependent", True, (True,), "the spin-flip roots are TDDFPT states"),
                 ("force_source", "active_state", ("active_state", "none"), "CP2K gives the force of one root"),
                 ("mo_source", "wfn", ("wfn",), "the beta virtual MOs come from the wfn restart"),
                 ("ci_source", "namd_print", ("tddfpt_restart",), "only the TDDFPT restart carries a spin-flip "
                                                                  "response"),
                 ("ao_overlap_method", "cp2k", ("cp2k",), "the AO overlap of the step comes from the OVERLAP_DELTAT "
                                                          "run"),
                 ("overlap_backend", "sd", ("sd",), "the flipped determinants go through the determinant kernels"),
                 ("dia_basis", "none", ("none", "fragment"), "the flipped determinants are no diabatic basis - "
                                                              "'fragment' localizes the carriers of the roots as "
                                                              "carrier_reference says"))
        for key, default, allowed, why in needs:
            if params.get(key, default) not in allowed:
                raise ValueError(F"spin_flip 1 needs {key} in {list(allowed)} - {why} - got "
                                 F"{params.get(key, default)!r}")
    # tblite runs (&XTB &TBLITE): CP2K's TDDFPT excited-state force assembly
    # calls the native-xTB Coulomb Hessian (xtb_ehess), whose neighbor lists a
    # tblite run never populates - hard segfault, verified
    # (qs_tddfpt2_forces.F:1358 -> xtb_ehess.F:146 - unfixed upstream). Refuse
    # BEFORE any CP2K time is spent. (OE_CORR is not guarded: the local CP2K
    # patch dispatches tddfpt_oecorr to build_tblite_ks_matrix.)
    # every template run_cp2k may run - the main one and the retry_templates - passes the validators
    templates = [params["input_template"]] + list(params.get("retry_templates", []) or [])
    if params.get("time_dependent", True) and force_source in ("active_state", "all_states"):
        for template in templates:
            if template_runs_tblite(template):
                raise ValueError(
                    F"CP2K's TDDFPT excited-state forces call the native-xTB Coulomb "
                    F"Hessian (xtb_ehess), whose neighbor lists tblite runs never "
                    F"populate - segfault, verified (qs_tddfpt2_forces.F:1358 -> "
                    F"xtb_ehess.F:146) - in {template}. Use force_source='gs'/'none' (spectrum + GS "
                    F"forces work), time_dependent=False, or native xTB")
    # the active state's force comes through an active &EXCITED_STATES
    # section - without it the FORCES block of a TDDFPT run is the ground
    # state's, handed over as the active state's with no diagnostic
    if params.get("time_dependent", True) and force_source == "active_state":
        for template in templates:
            if not _template_has_section(_template_text(template), "EXCITED_STATES"):
                raise ValueError(
                    F"force_source active_state needs an active &EXCITED_STATES section in {template} - "
                    F"without it the FORCES block is the ground state's; activate the section (STATE is "
                    F"rewritten per step) or use force_source gs / all_states")
    # the file-fed MO sources need their print in the template - the run
    # would otherwise complete and leave no MO file (a commented-out
    # &MO_MOLDEN block is the observed case)
    mo_source = params.get("mo_source", "wfn")
    if mo_source in ("molden", "namd_print"):
        need = "MO_MOLDEN" if mo_source == "molden" else "NAMD_PRINT"
        for template in templates:
            if not _template_has_section(_template_text(template), need):
                raise ValueError(
                        F"mo_source='{mo_source}' needs an active &{need} print in "
                        F"{template} - the run would complete and "
                        F"leave no MO file")
    # the wfn restart files the next runs read must be written
    if params.get("ot_template", None) and any(template_runs_scf(template) for template in templates):
        refuse_unwritten_wfn_restart(params["ot_template"], "the main run of the same step restarts from it", "cp2k_compute_adi")
    for template in templates:
        if mo_source == "wfn":
            refuse_unwritten_wfn_restart(template, "the orbitals are read from it (mo_source 'wfn')", "cp2k_compute_adi")
        elif template_sets_keyword(template, "SCF_GUESS") and template_runs_scf(template):
            refuse_unwritten_wfn_restart(template, "the next step restarts from it", "cp2k_compute_adi")
    wd = f"{params.get('working_directory_prefix', 'wd')}_itraj{itraj}"

    # ---------------- run CP2K (execution layer) ----------------
    # a fresh trajectory must not inherit restart files from an older run in
    # the same directory (a stale .tdwfn from a different system hard-aborts
    # CP2K: "Incompatible number of atomic orbitals")
    if is_first_time:
        for f in glob.glob(os.path.join(wd, "*-RESTART.wfn*")) + \
                 glob.glob(os.path.join(wd, "*-RESTART.tdwfn*")):
            os.remove(f)

    sf_root_guess = None
    if spin_flip:
        # the CP2K root of the active singlet is known after this step's roots are classified: the previous step's
        # root is assumed for the force run (rerun on the right root below when the roots moved), the first call
        # computes the energies alone
        sf_prev_roots = params["sf_roots"].get(itraj)
        sf_root_guess = None if sf_prev_roots is None else int(sf_prev_roots[act_state])
        run_params = _cp2k_run_params(params, is_first_time, wd, sf_root_guess or 0, force_source, nexc)
        if sf_root_guess is None:
            run_params["force_source"] = "none"
    else:
        run_params = _cp2k_run_params(params, is_first_time, wd, act_state, force_source, nexc)
    _remove_stale_prints(wd, run_params.get("project", "libra"))
    _prefetch_abort_check(params)                # a failed sibling chain stops this one before its CP2K run
    res = compute_state_energy_and_force(coordinates, run_params)
    E_adi_curr = res["E_adi"][:nstates]
    forces = res["forces"]

    # ---------------- MO overlaps ----------------
    project = run_params.get("project", "libra")
    if mo_source == "wfn":
        # zero-cost binary-precision MOs from the restart file (GS and TD modes)
        if params.get("ao_overlap_method", "cp2k") != "cp2k":
            raise ValueError('mo_source="wfn" requires ao_overlap_method="cp2k"')
        mo_curr = load_wfn_mo_data(f"{wd}/{project}-RESTART.wfn")
    elif mo_source == "namd_print":
        # fully CP2K-native pipeline: MOs from the &NAMD_PRINT file (MOLog AO
        # order) - requires the cp2k AO backend (no libint shells available)
        if params.get("ao_overlap_method", "cp2k") != "cp2k":
            raise ValueError('mo_source="namd_print" requires '
                             'ao_overlap_method="cp2k" (no libint shells)')
        if not params.get("time_dependent", True):
            raise ValueError('mo_source="namd_print" needs a TDDFPT run '
                             '(&NAMD_PRINT is a TDDFPT print)')
        mo_curr = load_newtonx_mo_data(f"{wd}/{project}-CP2K_NEWTONX-1_0.inp")
    else:
        molden_file = f"{wd}/{project}-1_0.molden"
        mo_curr = load_molden_data(molden_file,
                                   isUKS=molden_spin_counts(molden_file)[1] > 0)

    isUKS = mo_curr.get("nspin", 1) == 2
    if itraj not in params["homo"]:
        # the reference occupation comes from the ELECTRON COUNT of the log,
        # never from a printed partition (under &SMEAR CP2K counts every orbital
        # populated beyond EPS_FERMI_DIRAC as occupied) - the wfn's own aufbau
        # homo must agree with it
        ref = reference_occupation(res["logfile"], isUKS=isUKS)
        if "homo" in mo_curr:
            wfn_h = [mo_curr["homo"], mo_curr["homo_b"]] if isUKS else [mo_curr["homo"]]
            if wfn_h != (list(ref) if isUKS else [ref]):
                raise ValueError(
                    F"the wfn restart's HOMO {wfn_h} disagrees with the electron-count "
                    F"reference {ref} of {res['logfile']} - the wfn and the log describe "
                    F"different electron counts or spin treatments")
        params["homo"][itraj] = tuple(ref) if isUKS else ref
    homo = params["homo"][itraj]        # int, or (homo_alpha, homo_beta) for UKS
    homos = list(homo) if isUKS else [homo]

    mo_prev = _carried(params, "mo_prev", itraj, mo_curr, is_first_time)
    if params.get("ao_overlap_method", "cp2k") == "cp2k":
        # CP2K-native AO overlaps (OVERLAP_DELTAT doubled-geometry run)
        # a user template is shared - the auto-generated one is per working
        # directory and stays call-local - under prefetch_trajectories the
        # impl runs concurrently for several trajectories and a shared-params
        # write would race
        overlap_template = params.get("overlap_template", None)
        if overlap_template is None:
            auto = os.path.join(wd, "overlap_deltat_auto.inp")
            if not os.path.exists(auto):
                with open(auto, "w") as f:
                    f.write(make_overlap_deltat_input(params["input_template"],
                                                      params.get("overlap_csr_write", True)))
                print(F"overlap_template not provided - auto-generated from "
                      F"{params['input_template']} -> {auto}")
            overlap_template = auto
        coords_prev = _carried(params, "coordinates_prev", itraj,
                               coordinates, is_first_time)
        odt = _overlap_run_params(params, overlap_template, wd)
        _prefetch_abort_check(params)
        # the Mulliken fragment operators of the step ride on the same AO overlap - they need the AO -> atom map, which
        # the wfn loader carries and the other MO sources take from the step's wfn restart (the basis layout is the
        # run's, read once)
        frag_atoms = frag["atoms"] if (frag is not None and frag["scheme"] == "mulliken") else None
        if frag_atoms is not None and mo_curr.get("ao_atom", None) is None:
            if "_ao_atom_map" not in params:
                basis_w, _, _, _ = read_wfn_file(f"{wd}/{project}-RESTART.wfn")
                params["_ao_atom_map"] = _wfn_ao_atom_map(basis_w)
            mo_curr["ao_atom"] = params["_ao_atom_map"]
        _ovl = mo_overlaps_via_cp2k(mo_prev, mo_curr, coords_prev, coordinates, LO, HI, odt,
                                    fragment_atom_lists=frag_atoms, return_ao_overlap=bool(spin_flip))
        St_mo, S_prev, S_curr = _ovl[:3]
        P_frag_win = _ovl[3] if frag_atoms is not None else None
        S_ao_curr = _ovl[3 + (frag_atoms is not None)] if spin_flip else None
    else:
        if isUKS:
            raise ValueError('ao_overlap_method="libint" is restricted-only in '
                             'the driver - UKS runs need ao_overlap_method="cp2k"')
        S_curr = mo_overlap(mo_curr, mo_curr, LO, HI)
        S_prev = _carried(params, "S_prev", itraj, S_curr, is_first_time)
        St_mo = mo_overlap(mo_prev, mo_curr, LO, HI)
        P_frag_win = None

    # per-channel views (the overlap builders return [alpha, beta] lists for
    # UKS) - the restricted path is the one-channel special case
    St_ch = list(St_mo) if isUKS else [St_mo]
    Sp_ch = list(S_prev) if isUKS else [S_prev]
    Sc_ch = list(S_curr) if isUKS else [S_curr]
    # a freshly produced MO self-overlap must be a clean identity -
    # anything else means the producing chain is broken NOW (the same
    # gate step2 applies to the same producer)
    for _k, _sc in enumerate(Sc_ch):
        ortho.validate_overlap_matrix(
            np.asarray(_sc), F"S_mo(t) channel {_k} (cp2k driver)",
            require_identity=0.05)
    C_keys = ("C", "C_b")[:len(St_ch)]

    # cumulative MO phase alignment: flip current MOs (in place, so the cache
    # carries aligned orbitals forward) and remember the phases for the CI data
    if params.get("align_mo_phases", True):
        phases_ch = []
        for k, ck in enumerate(C_keys):
            ph = align_mo_phases(mo_prev[ck], mo_curr, St_ch[k])
            mo_curr[ck][LO - 1:HI, :] *= ph[:, np.newaxis]
            Sc_ch[k] = ph[:, np.newaxis] * Sc_ch[k] * ph[np.newaxis, :]
            phases_ch.append(ph)
    else:
        # raw MO gauge: only safe when nothing downstream assumes aligned MOs
        if params.get("ci_source", "namd_print") == "namd_print":
            raise ValueError("align_mo_phases=False is incompatible with "
                             "ci_source='namd_print': the NAMD_PRINT amplitudes "
                             "are re-signed against the aligned MOs")
        phases_ch = [np.ones(HI - LO + 1) for _ in C_keys]

    # spinor-ready SD-machinery inputs ((alpha, beta) pairs for UKS)
    St_in = tuple(St_ch) if isUKS else St_ch[0]
    Sp_in = tuple(Sp_ch) if isUKS else Sp_ch[0]
    Sc_in = tuple(Sc_ch) if isUKS else Sc_ch[0]

    # SD-overlap options - apply_orthonormalization and sd_overlap_kernel use
    # the step3 vocabulary (run_step3_sd_nacs_libint) with the same meanings
    sd_orthon = params.get("apply_orthonormalization", "lowdin")
    sd_kernel = params.get("sd_overlap_kernel", "auto")
    sd_cache = None
    if str(sd_orthon) == "lowdin_cached":
        if is_first_time:
            print("WARNING: apply_orthonormalization='lowdin_cached' is not recommended in the "
                  "on-the-fly driver: it only saves one small matrix power per step, negligible "
                  "next to the CP2K call, and ties each step to the previous one's cache. "
                  "Consider 'lowdin' (the default). Results are identical - the cache is "
                  "digest-guarded and recomputes on any mismatch.")
            params.setdefault("s_ihalf_prev", {})[itraj] = {}
        sd_cache = params.setdefault("s_ihalf_prev", {}).setdefault(itraj, {})

    time_dependent = params.get("time_dependent", True)
    if sd_charge != 0 and isUKS:
        raise ValueError(F"sd_charge {sd_charge:+d} needs a closed-shell reference - the wfn file holds two spin "
                         "channels")
    if "sd_basis" not in params and not spin_flip:
        # per-spin excitation counts follow the step3 SD vocabulary: the alpha
        # window defaults to num_occ_states/num_unocc_states, beta to alpha
        noa = int(params.get("num_occ_alpha", params["num_occ_states"]))
        nua = int(params.get("num_unocc_alpha", params["num_unocc_states"]))
        if sd_charge != 0:
            params["sd_basis"] = charged_sd_basis(homos[0] - LO + 1, noa, nua, HI - LO + 1, sd_charge)
        elif isUKS:
            params["sd_basis"] = make_sd_basis(
                homos[0] - LO + 1, noa, nua, HI - LO + 1,
                homo_beta_w=homos[1] - LO + 1,
                num_occ_beta=int(params.get("num_occ_beta", noa)),
                num_unocc_beta=int(params.get("num_unocc_beta", nua)))
        else:
            params["sd_basis"] = make_sd_basis(homos[0] - LO + 1, noa, nua,
                                               HI - LO + 1)
    sd_unique, sd_states = params["sd_basis"] if not spin_flip else (None, None)

    if spin_flip:
        # ---------------- the spin-flip manifold ----------------
        # the roots of the high-spin reference read from the TDDFPT restart and expanded over the beta virtual MOs,
        # every root classified by its spin, the lowest nstates low-spin roots handed over as the states
        n_a_occ, n_b_occ = int(homos[0]), int(homos[1])
        nmo = mo_curr["C"].shape[0]
        if LO != 1 or HI != nmo:
            raise ValueError(F"spin_flip needs the whole MO set in the orbital window - lowest_orbital 1 and "
                             F"highest_orbital {nmo} (the beta virtual expansion of the roots is complete over every "
                             F"virtual) - got {LO}..{HI}")
        sfm = _spin_flip_manifold(wd, project, mo_curr, S_ao_curr, res["omegas"], n_a_occ, n_b_occ, nmo, nstates, params,
                                  F"{wd} step {params.get('timestep', '?')}")
        omegas, nroots, s2_all, cls_all = sfm["omegas"], sfm["nroots"], sfm["s2_all"], sfm["cls_all"]
        purified, manifold, roots, force_roots = sfm["purified"], sfm["manifold"], sfm["roots"], sfm["force_roots"]
        # the step's own displacement, velocity Verlet's mid-step velocity - the direction of the force correction
        d_step = coordinates - np.asarray(coords_prev, dtype=float).reshape(-1)
        params["sf_step_direction"][itraj] = d_step / np.linalg.norm(d_step) if np.any(d_step) else np.zeros_like(d_step)
        E_ref = float(res["E_adi"][0])
        E_adi_curr = E_ref + np.array([st["omega"] for st in manifold])
        mixed_inside = [k + 1 for k in range(nroots) if cls_all[k] == "mixed" and omegas[k] < manifold[-1]["omega"]]
        # the force of the active state: one run per contributing root, the first run's reused when it is one of them
        needed = [r for r, _ in force_roots[act_state] if r != sf_root_guess]
        rerun = force_source == "active_state" and len(needed) > 0
        fd_note = ""
        if rerun:
            run_forces = {r: np.asarray(res["forces"], dtype=float) for r, _ in force_roots[act_state] if r == sf_root_guess}
            for r in needed:
                run_params = _cp2k_run_params(params, False, wd, r, force_source, nexc)
                res_force = compute_state_energy_and_force(coordinates, run_params)
                w_force = np.asarray(res_force["omegas"], dtype=float)
                if w_force.size < nroots:
                    raise RuntimeError(F"{wd} step {params.get('timestep', '?')}: the force run on root {r} returned "
                                       F"{w_force.size} roots for the step's {nroots}")
                dev = max(abs(float(res_force["E_adi"][0]) - E_ref), float(np.abs(w_force[:nroots] - omegas[:nroots]).max()))
                if dev > 1e-5:
                    raise RuntimeError(F"{wd} step {params.get('timestep', '?')}: the force run on root {r} gives roots "
                                       F"{dev:.1e} Ha away from the step's")
                run_forces[r] = np.asarray(res_force["forces"], dtype=float)
                # the energies of the solution that gave the force - the first run's differ from it by the SCF and
                # TDDFPT convergence noise (up to the 1e-5 Ha tolerated above), which entered the total energy at every rerun
                E_ref = float(res_force["E_adi"][0])
                omegas = w_force
            forces = sum(w * run_forces[r] for r, w in force_roots[act_state])
            E_adi_curr = E_ref + np.array([float(np.dot(st["weights"], omegas[st["roots"]])) for st in manifold])
            forces, fd_note = _spin_flip_fd_force(params, itraj, coordinates, wd, act_state, force_roots[act_state], forces,
                                                  nstates, odt["overlap_template"], F"{wd} step {params.get('timestep', '?')}")
        params["sf_roots"][itraj] = roots
        params["sf_force_roots"][itraj] = force_roots
        params["sf_omegas"][itraj] = omegas
        params["sf_eref"][itraj] = E_ref
        # the flipped determinants and the time overlaps of the states - the sign of every state continues the
        # previous step's, as align_ci_state_signs does for the spin-conserving states
        if "sf_basis" not in params:
            params["sf_basis"] = spin_flip_sd_basis(n_a_occ, n_b_occ, nmo)
        sd_states, sf_index = params["sf_basis"]
        T_curr = spin_flip_sd2ci([st["X"] for st in manifold], sf_index, len(sd_states))
        T_prev = _carried(params, "sf_prev", itraj, T_curr, is_first_time)
        st_sd, _ = sd_overlaps(sd_states, St_in, Sp_in, Sc_in, orthonormalize=sd_orthon, kernel=sd_kernel,
                               cache=sd_cache)
        st_ci = T_prev.T @ st_sd @ T_curr
        # a previous state without a continuation above state_reordering_min_overlap is lost: the active state lost refuses the
        # step, an inactive one above continuity_lost_pop_max of its population (se_pop_adi), every one without the populations
        lost_note = ""
        if not is_first_time:
            from libra_py.workflows.nbra import step3
            floor = float(params.get("state_reordering_min_overlap", step3.CONTINUITY_FLOOR))
            continuity = np.abs(st_ci).max(axis=1)
            partner = np.abs(st_ci).argmax(axis=1)
            lost = [k for k in range(nstates) if continuity[k] < floor]
            for p in sorted(set(int(x) for x in partner)):
                claimants = sorted((k for k in range(nstates) if int(partner[k]) == p), key=lambda k: continuity[k])
                lost += [k for k in claimants[:-1] if k not in lost]        # two states on one partner: the weaker has none
            if params.get("allow_edge_departures", False) is True:
                # a state that left the computed states passes here - the check at the hand-over records it
                lost = [k for k in lost if carried_by_states(st_ci)[k] >= floor]
            if lost:
                lost = sorted(lost)
                k = min(lost, key=lambda j: continuity[j])
                E_prev = np.asarray(params["E_adi_last"][itraj], dtype=float)
                pops = params.get("se_pop_adi", {}).get(itraj)
                lost_pop = None if pops is None else float(sum(float(pops[j]) for j in lost))
                pop_max = float(params.get("continuity_lost_pop_max", CONTINUITY_LOST_POP_MAX))
                what = (F"{wd} step {params.get('timestep', '?')}: the state {k} of the previous step "
                        F"({E_prev[k] * units.au2ev:.4f} eV) continues into no state of this step - its largest time "
                        F"overlap |<{k}|{int(partner[k])}>| = {continuity[k]:.3f} (state {int(partner[k])} at "
                        F"{E_adi_curr[int(partner[k])] * units.au2ev:.4f} eV) lies below state_reordering_min_overlap "
                        F"{floor:.4g}, the partners {partner.tolist()} - the manifold changed its identity: the roots "
                        F"{roots}, <S^2> {np.round(s2_all, 3).tolist()}"
                        + (F", the purified groups {[[r + 1 for r in p['roots']] for p in purified]}" if purified else "")
                        + " (spin-flip-record.txt)")
                if act_state in lost:
                    raise ValueError(F"{what} - the active state {act_state} is among the lost states {lost}, its force "
                                     F"would be another state's")
                if lost_pop is None:
                    raise ValueError(F"{what} - no populations handed over (se_pop_adi), every lost state refuses the step")
                if lost_pop > pop_max:
                    raise ValueError(F"{what} - the lost states {lost} carry the population {lost_pop:.4f}, above "
                                     F"continuity_lost_pop_max {pop_max:g}")
                print(F"WARNING cp2k_compute_adi_impl: {what} - the lost states {lost} carry the population {lost_pop:.4f}, "
                      F"below continuity_lost_pop_max {pop_max:g}, the step passes", flush=True)
                lost_note = (F"  continuity lost: states {lost}, the largest overlaps {np.round(continuity[lost], 3).tolist()}, "
                             F"the population {lost_pop:.4f} below continuity_lost_pop_max {pop_max:g} - passed\n")
        sf_signs = np.ones(nstates)
        for k in range(nstates):
            if st_ci[k, k] < 0.0:
                st_ci[:, k] *= -1.0
                T_curr[:, k] *= -1.0
                sf_signs[k] = -1.0
        params["sf_prev"][itraj] = T_curr
        # the states in the sign convention of the hand-over - the fragment operators of dia_basis "fragment" read them
        X_states = [st["X"] * sf_signs[k] for k, st in enumerate(manifold)]
        T_dia = None
        with open(f"{wd}/spin-flip-record.txt", "a") as rec:
            rec.write(F"step {params.get('timestep', '?')}  E_ref {E_ref:.8f} Ha  states -> roots {roots}  "
                      F"active {act_state}"
                      + (F"  force runs on roots {[r for r in needed]} of {[(r, round(w, 3)) for r, w in force_roots[act_state]]}, "
                         F"their energies handed over" if rerun else "")
                      + (F"  mixed roots inside the manifold's range {mixed_inside}" if mixed_inside else "") + "\n")
            for k in range(nroots):
                st = roots.index(k + 1) if (k + 1) in roots else "-"
                rec.write(F"  root {k + 1:3d}  omega {omegas[k] * units.au2ev:9.4f} eV  <S^2> {s2_all[k]:.4f}  "
                          F"{cls_all[k]:8s}  state {st}\n")
            for p in purified:
                rec.write(F"  purified roots {[r + 1 for r in p['roots']]} -> <S^2> {np.round(p['s2'], 3).tolist()}  "
                          F"weights {[np.round(w, 3).tolist() for w in p['weights']]}\n")
            for k, st in enumerate(manifold):
                if st["group"] is not None:
                    rec.write(F"  state {k} = roots {[r + 1 for r in st['roots']]} weights {np.round(st['weights'], 3).tolist()}  "
                              F"omega {st['omega'] * units.au2ev:9.4f} eV  <S^2> {st['s2']:.4f}  {st['cls']}\n")
            if lost_note:
                rec.write(lost_note)
            if fd_note:
                rec.write(fd_note)
    elif time_dependent:
        # ---------------- CI data, phase-consistent ----------------
        if params.get("ci_source", "namd_print") == "namd_print":
            # full-precision unthresholded X vectors from &NAMD_PRINT
            # (reuse the parse if the MOs came from the same file)
            nx_file = f"{wd}/{params.get('project', 'libra')}-CP2K_NEWTONX-1_0.inp"
            if mo_curr.get("newtonx") is None and not os.path.isfile(nx_file):
                raise ValueError('ci_source="namd_print" (the default) needs the '
                                 '&TDDFPT &PRINT &NAMD_PRINT section (PRINT_VIRTUALS '
                                 'T) in the input template; set ci_source="log" to '
                                 'parse the excitation-analysis block instead')
            nx = mo_curr.get("newtonx") or read_cp2k_newtonx_output(nx_file)
            # the SD basis is built ONCE for the electron-count reference. A printed
            # partition wider than it (orbitals above the reference populated
            # beyond EPS_FERMI_DIRAC under &SMEAR) is re-partitioned onto the
            # reference: the extra orbitals become virtuals, excitations FROM them
            # are counted as dropped weight (named, fed to the capture check),
            # excitations INTO them are absent from the smeared vectors. Where the
            # log prints MO occupations they are checked against
            # occupation_threshold - a population beyond it is a fractional
            # reference and raises. The electron count itself may never change
            theta = float(params.get("occupation_threshold", 0.01))
            if not 0.0 <= theta < 1.0:
                raise ValueError(F"occupation_threshold must be in [0, 1), got {theta}")
            ecount = read_cp2k_electron_count(res["logfile"])
            if params["nelec"].get(itraj) is None:
                params["nelec"][itraj] = list(ecount["nelec_printed"])
            elif list(ecount["nelec_printed"]) != params["nelec"][itraj]:
                raise ValueError(
                    F"the electron count changed along trajectory {itraj}: "
                    F"{params['nelec'][itraj]} at the first step, {ecount['nelec_printed']} "
                    F"now ({res['logfile']}) - a changed charge or multiplicity, nothing "
                    F"downstream is valid")
            nx, repart_drops, moved = repartition_newtonx(
                nx, list(homos) if isUKS else homos[0], theta,
                occupations=read_cp2k_mo_occupations(res["logfile"]),
                nelec=ecount["nelec_printed"])
            if moved and "repartition" not in _warned_smeared_partition:
                _warned_smeared_partition.add("repartition")
                print(F"cp2k_compute_adi: {nx_file} counts orbital(s) {moved} as occupied "
                      F"beyond the electron-count reference {homos} (&SMEAR population "
                      F"above EPS_FERMI_DIRAC) - re-partitioned onto the reference, the "
                      F"excitations from them are counted as dropped weight and reported "
                      F"through the capture check (once per process)")
            if isUKS and nx.get("nspin", 1) != 2:
                raise ValueError("the run is UKS but the NAMD_PRINT file has no "
                                 "per-spin MO blocks - set PRINT_VIRTUALS T (the "
                                 "spin channels cannot be told apart without them)")
            amps_prealigned = False
            if params.get("mo_source", "wfn") == "wfn":
                # X follows the NAMD-print MO sign convention - the wfn MOs
                # carry arbitrary per-MO signs. Re-signing against the ALIGNED
                # current C converts X to the aligned-MO convention in one shot
                # (relative raw signs AND the cumulative alignment phases), so
                # the phase loop below must be skipped for these amplitudes.
                # the wfn may hold fewer MOs than the NAMD print (nmo =
                # nocc + ADDED_MOS under diagonalization) - re-sign over the
                # shared MOs and truncate X to the wfn virtual range (the
                # dropped rows reference MOs the wfn route cannot overlap) -
                # per spin channel for UKS (independent MO sets and counts)
                nx = dict(nx)
                trunc2 = 0.0
                total2 = 0.0
                for ck, xk, ok, vk in (("C", "X", "C_occ", "C_virt"),
                                       ("C_b", "X_b", "C_occ_b", "C_virt_b"))[:len(C_keys)]:
                    nocc = nx[ok].shape[1]
                    nmo = mo_curr[ck].shape[0]
                    C_namd = np.vstack([nx[ok].T, nx[vk].T])[:nmo]
                    s = np.sign(np.sum(mo_curr[ck] * C_namd, axis=1))
                    trunc2 = trunc2 + np.array([np.sum(M[nmo - nocc:] ** 2)
                                                for M in nx[xk]])
                    total2 = total2 + np.array([np.sum(M ** 2) for M in nx[xk]])
                    nx[xk] = [M[:nmo - nocc] * s[np.newaxis, :nocc] * s[nocc:, np.newaxis]
                              for M in nx[xk]]
                amps_prealigned = True
            ci_curr = ci_data_from_newtonx(nx, res["omegas"][:nexc], ci_threshold,
                                           occ_min=LO, vir_max=HI)
            if np.any(repart_drops > 0.0):
                # the weight lost to excitations from the re-partitioned orbitals
                # belongs in the capture metric like every other truncation, and
                # is reported once per state like every other truncation - a large
                # loss under the cap must not pass in silence
                rd = repart_drops[:len(ci_curr["window_drops"])]
                for k in np.nonzero(rd > 1e-6)[0]:
                    _report_drop("cp2k_compute_adi (the re-partition)", k + 1,
                                 F"dropped CI weight {rd[k]:.2e} to excitations from the re-partitioned "
                                 F"orbital(s) {moved} (a smeared population counted as occupied by CP2K)")
                ci_curr["window_drops"] = compose_drops(rd, ci_curr["window_drops"])
            if amps_prealigned:
                # fold the wfn-virtual-range truncation into the capture
                # metric - the wfn virtual range cuts those X rows before ci_data_from_newtonx
                # counts them, and the renormalization hides the loss
                tw = (trunc2 / total2)[:len(ci_curr["window_drops"])]
                for k in np.nonzero(tw > 1e-6)[0]:
                    _report_drop("cp2k_compute_adi (the wfn virtual range)", k + 1,
                                 F"dropped CI weight {tw[k]:.2e} to the wfn virtual range (fewer wfn MOs than "
                                 F"NAMD-print rows)")
                ci_curr["window_drops"] = compose_drops(tw, ci_curr["window_drops"])
        else:
            amps_prealigned = False
            if isUKS:
                raise ValueError(
                    'ci_source="log" is unreliable for UKS: the CP2K excitation-'
                    'analysis print decodes the alpha-channel configurations with '
                    'the beta-channel dimensions (verified on CP2K 2026.1-dev: a '
                    '9a->10a amplitude printed as "8 (alp) -> 15 (alp)" = the '
                    'alpha flat index re-decoded with nocc/nvirt of beta), so the '
                    'alpha labels are corrupted whenever the channels differ - '
                    'use ci_source="namd_print" (exact, unaffected)')
            ci_curr = read_ci_data(res["logfile"], nexc, ci_threshold, LO, HI,
                                   isUKS=isUKS)
        if not amps_prealigned:
            for confs, amps, csp in zip(ci_curr["configs"], ci_curr["amps"],
                                        ci_curr["spins"]):
                for k, (c, sp) in enumerate(zip(confs, csp)):
                    ph = phases_ch[0] if sp == "alp" else phases_ch[1]
                    amps[k] *= ph[c[0] - LO] * ph[c[1] - LO]
        ci_prev = _carried(params, "ci_prev", itraj, ci_curr, is_first_time)

        # ---------------- CI time-overlap: backend A or B ----------------
        if backend == "sd":
            st_sd, _ = sd_overlaps(sd_states, St_in, Sp_in, Sc_in,
                                   orthonormalize=sd_orthon, kernel=sd_kernel,
                                   cache=sd_cache)
            T_prev, _ = sd2ci_matrix(ci_prev, sd_unique, LO)
            T_curr, ci_drops = sd2ci_matrix(ci_curr, sd_unique, LO)
            # fold in the read-stage clip loss - the readers renormalize
            # after the threshold/MO-window cut, so sd2ci alone undercounts
            rd = ci_curr.get("window_drops")
            if rd is not None:
                n = min(len(rd), len(ci_drops) - 1)
                ci_drops[1:1 + n] = compose_drops(ci_drops[1:1 + n], rd[:n])
            # every propagated state's overlaps are built from its window
            # remnant - a mostly-dropped state yields well-formed but
            # meaningless couplings, so fail here rather than propagate them
            check_sd_capture(ci_drops, nstates, cap_max_drop,
                             knob="sd_capture_max_drop")
            st_ci = T_prev.T @ st_sd @ T_curr
            align_ci_state_signs(st_ci, ci_curr, T_curr)
            # the CI data may carry more excitations than the propagated
            # nstates (the template's NSTATES) - the diabatic transform must be
            # exactly (1+nSD, nstates) - columns = the propagated states
            T_dia = T_curr[:, :nstates]
            if dia_basis == "sd":
                check_sd_capture(ci_drops, nstates, dia_max_drop)
        elif backend == "citools":
            if isUKS:
                raise ValueError('overlap_backend="citools" builds spin-adapted '
                                 'singlet CSFs - restricted-only; use '
                                 'overlap_backend="sd" for UKS')
            # the CSF overlaps consume the read-clipped renormalized vectors -
            # the read-stage loss is the whole capture metric on this backend
            rd = ci_curr.get("window_drops")
            if rd is not None:
                check_read_capture(rd, nstates, cap_max_drop)
            st_ci = ci_overlap_citools(St_mo, ci_prev, ci_curr, homo, LO, HI, nstates)
            align_ci_state_signs(st_ci, ci_curr)
        else:
            raise ValueError(f"unknown overlap_backend '{backend}'")
    else:
        # ------- ground-state-only mode: KS-SD (electron-only) states -------
        # States = the fixed single-particle SD basis (GS first) - energies =
        # E_gs + orbital-energy gaps - forces = GS forces for every state
        # (classical-path picture, like the libra-template KS/SD workflows).
        # sd_charge 1 / -1: the hole / electron determinants alone, no GS among them
        if sd_charge == 0 and nstates != 1 + len(sd_unique):
            raise ValueError(f"time_dependent=False requires nstates = "
                             f"1 + num_occ_states*num_unocc_states = {1 + len(sd_unique)}, "
                             f"got {nstates}")
        eps_ch = [mo_curr["E"]] + ([mo_curr["E_b"]] if isUKS else [])
        E_gs = res["E_gs"]
        if sd_charge != 0:
            E_states = charged_sd_energies(E_gs, eps_ch[0], sd_unique, LO, sd_charge)
        else:
            E_states = np.array([E_gs] + [E_gs + eps[v + LO - 2] - eps[o + LO - 2]
                                          for (o, v), spin in sd_unique
                                          for eps in [eps_ch[0 if spin == "alp" else 1]]])
        if params.get("sd_state_ordering", "energy") == "energy":
            order = np.argsort(E_states)
        else:
            order = np.arange(nstates)
        E_adi_curr = E_states[order]
        sd_sorted = [sd_states[k] for k in order]
        # GS-SD "adiabatic" states ARE the energy-sorted SDs, so the dia->adi
        # transform is the sort permutation over the fixed sd_states order
        T_dia = np.zeros((nstates, nstates))
        for j in range(nstates):
            T_dia[order[j], j] = 1.0
        sd_prev_sorted = _carried(params, "sd_prev", itraj, sd_sorted,
                                  is_first_time)
        st_ci, _ = sd_overlaps(sd_sorted, St_in, Sp_in, Sc_in,
                               orthonormalize=sd_orthon, kernel=sd_kernel,
                               cache=sd_cache, sd_states_prev=sd_prev_sorted)
        params["sd_prev"][itraj] = sd_sorted

    check_adiabatic_departures(np.asarray(st_ci)[:nstates, :nstates], params, itraj, act_state, wd,
                               "cp2k_compute_adi_impl")

    # ---------------- build the returned object ----------------
    # the energies AT the geometry: the hop acceptance, the momentum rescaling and the saved total energy read
    # them there, and the two-point integrators average the two ends of a step by themselves
    obj = tmp()

    if dia_basis == "sd":
        # the SD basis is declared as the DIABATIC basis: U[dia, adi] =
        # <SD_i|state_j> - the sd2ci matrix (TDDFPT states) or the energy-sort
        # permutation (GS-SD mode). Row indices follow the fixed sd_states
        # order: 0 = the reference determinant, k = sd_unique[k-1] (under
        # sd_charge no reference, k = sd_unique[k]). Together
        # with the identity diabatic metric this enables rep = 0 (diabatic)
        # initialization in the engine and per-step SD populations
        # (Cdia = U Cadi) - the engine's elec_params must carry
        # ndia = 1 + len(sd_unique) (len(sd_unique) under sd_charge) and nadi = nstates
        obj.basis_transform = data_conv.nparray2CMATRIX(np.asarray(T_dia, dtype=complex))
        ndia_sd = T_dia.shape[0]
        obj.ovlp_dia = _identity_cmatrix(ndia_sd)
        # frame-corrected diabatic vibronic Hamiltonian: H_SD - i D_SD,
        # with the HST drift D_SD = (St_SD - St_SD^T)/(2 dt) from the SD
        # time-overlaps - removes the SD-frame-drift part of the
        # quasi-diabatic model error (the span part is irreducible for a
        # CI-projected Hamiltonian). Consumed by the engine under
        # hvib_update_method 0 + ham_transform_method 3 - a
        # hvib_update_method 1 rebuild (ham_dia - i*nac_dia, nac_dia = 0)
        # disagrees by construction and fail-louds
        if dia_hvib == "corrected":
            if st_sd is None:
                raise ValueError('dia_basis_hvib="corrected" needs the SD '
                                 'time-overlap path (overlap_backend="sd" '
                                 'with TDDFPT states)')
            dt_c = float(params.get("dt", 41.0))
            H_sd = T_dia @ np.diag(np.asarray(E_adi_curr[:nstates], dtype=float)) @ T_dia.T
            D_sd = (np.asarray(st_sd) - np.asarray(st_sd).T) / (2.0 * dt_c)
            obj.hvib_dia = data_conv.nparray2CMATRIX(H_sd - 1j * D_sd)
    elif dia_basis == "fragment":
        # the fragment-localized states are the DIABATIC basis: step 3's localization on the step's own fragment
        # operators and SD basis, followed and aligned against the previous step (fragment_diabatic_step), handed over
        # as the square U[dia, adi] with the identity metric and the tracking groups the engine's dia_tracking_algo
        # aligns (dia_groups) - the state of the following persists per trajectory for a restart
        if frag["scheme"] in ("pod", "pod2l", "pod2gs"):
            raise ValueError(F"diabatization_scheme {frag['scheme']!r} (libra's own POD of the Fock matrix) is the PySCF "
                             F"driver's - the CP2K driver reads CP2K's projection prints with 'pod_cp2k', or the Mulliken "
                             F"operators with 'mulliken'")
        if P_frag_win is None:
            # the POD blocks of the step's projection prints, written next to the wfn restart
            hits = sorted(glob.glob(f"{wd}/{project}-POD-RESTART-*.hab"))
            if not hits:
                raise ValueError(f"diabatization_scheme 'pod_cp2k' needs CP2K's projection prints "
                                 f"{wd}/{project}-POD-RESTART-*.hab - the &PROPERTIES &ET_COUPLING &PROJECTION section "
                                 f"with the HAMILTONIAN, WAVEFUNCTION and TRANSF_MATRIX prints in the template")
            pod = read_pod_cp2k_files(hits[0][:-4])
            idx_nat = mo_curr.get("resort_idx", None)
            P_a = pod_cp2k_fragment_operators(pod, _native_ao_order(mo_curr["C"], idx_nat)[LO - 1:HI], 0)
            P_b = pod_cp2k_fragment_operators(pod, _native_ao_order(mo_curr["C_b"], idx_nat)[LO - 1:HI], 1) if isUKS else None
        elif isUKS:
            P_a, P_b = [P[0] for P in P_frag_win], [P[1] for P in P_frag_win]
        else:
            P_a, P_b = P_frag_win, None
        P2 = fragment_operators_2block(P_a, P_b)
        eps_a = np.asarray(mo_curr["E"], dtype=float)[LO - 1:HI]
        eps_b = np.asarray(mo_curr["E_b"], dtype=float)[LO - 1:HI] if isUKS else eps_a
        E_orb = np.diag(np.concatenate([eps_a, eps_b]))
        timestep = int(params.get("timestep", 0))
        dia_states = params.setdefault("dia_state", {})
        state_file = f"{wd}/dia-state.npz"
        if is_first_time and timestep > 0 and os.path.exists(state_file):
            # a restart: the following continues from the persisted state (the adiabatic time overlap of this call is
            # the identity, as the driver's own hand-over at a restart - the states align against the saved ones)
            dia_states[itraj] = fragment_state_load(state_file)
            print(f"dia_basis fragment: the following of trajectory {itraj} resumed from {state_file} "
                  f"(saved at step {dia_states[itraj]['step']})")
        elif is_first_time:
            dia_states[itraj] = None
        St_frag = None if dia_states.get(itraj) is None else np.asarray(st_ci, dtype=float)[:nstates, :nstates]
        if spin_flip:
            # the carriers as operators over the states themselves: "ground" - the hole and the electron of the excited
            # roots relative to the lowest one (its natural occupations split the MO spaces, state 0 stays out),
            # "high_spin" - the flipped beta electron relative to the reference and its complement, every root in the
            # localization (one manifold) - the localization and following on them
            if P_b is None:
                raise ValueError("dia_basis 'fragment' under spin_flip needs the fragment operators of both spins")
            gamma_a, gamma_b = spin_flip_densities(X_states, n_a_occ, n_b_occ, nmo)
            high_spin = frag["carrier_reference"] == "high_spin"
            if high_spin:
                O_hole_sf, O_elec_sf, _ = spin_flip_carrier_operators_high_spin(gamma_b, P_b, n_b_occ)
            else:
                O_hole_sf, O_elec_sf, _ = spin_flip_carrier_operators(gamma_a, gamma_b, P_a, P_b)
            U_frag, dia_labels, dia_states[itraj], rec = fragment_diabatic_step(
                "ci_ops", np.eye(nstates), None, None, E_adi_curr[:nstates], St_frag, frag["kind"],
                dia_states.get(itraj), frag["reordering"], frag["alpha"], frag["min_overlap"], frag["tol"], None,
                timestep, ci_ops=(O_hole_sf, O_elec_sf), ci_manifold=high_spin,
                allow_edge_departures=frag["allow_edge_departures"])
            with open(f"{wd}/spin-flip-record.txt", "a") as rec_f:
                for k in range(0 if high_spin else 1, nstates):
                    rec_f.write(F"  state {k}  hole on the fragments {np.round([O[k, k] for O in O_hole_sf], 3).tolist()}  "
                                F"electron {np.round([O[k, k] for O in O_elec_sf], 3).tolist()}\n")
        else:
            U_frag, dia_labels, dia_states[itraj], rec = fragment_diabatic_step(
                "ci" if time_dependent else "sd", T_dia, sd_states, P2, E_adi_curr[:nstates], St_frag, frag["kind"],
                dia_states.get(itraj), frag["reordering"], frag["alpha"], frag["min_overlap"], frag["tol"], E_orb,
                timestep, allow_edge_departures=frag["allow_edge_departures"])
        fragment_state_save(state_file, dia_states[itraj])
        with open(f"{wd}/dia-record.txt", "a") as rf:
            if rec["O"] is None:
                rf.write(f"# step perm swap angle drift min_continuity edges unresolved - the diabatic index {rec['dia_index']}"
                         f"{', the reference joins its manifold' if rec['gs_joins'] else ''}\n")
            rf.write(f"{timestep} {list(int(c) for c in dia_states[itraj]['perm'])} {int(rec['swap'])} {rec['angle']:.4f} "
                     f"{rec['drift']:.4f} {rec['min_continuity']:.6f} {rec['edges']} {int(rec['unresolved'])}\n")
        obj.basis_transform = data_conv.nparray2CMATRIX(np.asarray(U_frag, dtype=complex))
        obj.ovlp_dia = _identity_cmatrix(nstates)
        obj.dia_groups = [int(x) for x in dia_labels]
        if dia_hvib == "corrected" and rec["O"] is not None:
            # the frame-corrected diabatic vibronic Hamiltonian of the localized basis: H_dia - i D_dia with the HST
            # drift D_dia = (O - O^T) / (2 dt) from the aligned diabatic time overlap of the step
            dt_c = float(params.get("dt", 41.0))
            H_dia = U_frag @ np.diag(np.asarray(E_adi_curr[:nstates], dtype=float)) @ U_frag.T
            D_dia = (rec["O"] - rec["O"].T) / (2.0 * dt_c)
            obj.hvib_dia = data_conv.nparray2CMATRIX(H_dia - 1j * D_dia)
    else:
        obj.basis_transform = _identity_cmatrix(nstates)

    # ham_adi, time_overlap_adi and the identity overlap_adi in one pass - the couplings are the engine's, from
    # the time overlap with its own projector
    fill_adiabatic_hamiltonians(obj, E_adi_curr[:nstates], st_ci)

    # the diagonal force terms of every degree of freedom as one array, then one diagonal CMATRIX per degree of
    # freedom through the bulk transfer
    forces_all = res.get("forces_all", None)   # mechanism B: per-state forces, the first nstates of them
    # mechanism A: the active state alone - GS mode and force_source "gs" / "none" put the GS forces on every diagonal
    active = act_state if (time_dependent and force_source == "active_state") else None
    rows = force_diagonals(nstates, ndof, nat, forces, forces_all, active)
    fill_diagonal_forces(obj, rows)
    params["force_rows"][itraj] = rows                  # for the engine's call-back after a hop

    # ---------------- store per-trajectory state ----------------
    params["mo_prev"][itraj] = mo_curr
    if time_dependent and not spin_flip:
        params["ci_prev"][itraj] = ci_curr
    params["E_adi_last"][itraj] = E_adi_curr.copy()
    params["S_prev"][itraj] = Sc_ch if isUKS else Sc_ch[0]
    params["coordinates_prev"][itraj] = coordinates.copy()
    params["is_first_time"][itraj] = False

    return obj


# Live prefetch state (executors, in-flight futures) keyed by
# working_directory_prefix: model_params is deepcopied at every
# generic_recipe entry and executors are not picklable, and the rep-0
# init phase must find the SAME pools as the production loop.
# Concurrent runs in one process already need distinct prefixes (they
# would share run directories otherwise).
_PREFETCH_STATES = {}


def _allocation_cores():
    """Physical cores available to this process: the affinity mask with
    SMT siblings collapsed (sysfs topology). Logical count when the
    topology is unreadable - cpu_count where affinity is absent."""
    try:
        cpus = os.sched_getaffinity(0)
    except AttributeError:
        return os.cpu_count() or 1
    cores = set()
    for c in cpus:
        try:
            base = F"/sys/devices/system/cpu/cpu{c}/topology"
            with open(F"{base}/core_id") as f:
                cid = f.read().strip()
            with open(F"{base}/physical_package_id") as f:
                pid = f.read().strip()
            cores.add((pid, cid))
        except OSError:
            return len(cpus)
    return max(1, len(cores))


def _prefetch_key(params):
    return str(params.get("working_directory_prefix", "wd"))


def _prefetch_state(params):
    """This driver instance's live prefetch state (created empty)."""
    return _PREFETCH_STATES.setdefault(_prefetch_key(params), {})


def _prefetch_parse_pool(params):
    """The live parse pool, if the dispatcher created one (never creates)."""
    state = _PREFETCH_STATES.get(_prefetch_key(params))
    return state.get("parse_pool") if state else None


def _prefetch_abort_check(params):
    """Between the stages of a prefetch chain: stop promptly once a sibling chain failed. Outside a batch
    (prefetch_trajectories 0) the registry's flag belongs to another run of this process and is ignored."""
    if not int(params.get("prefetch_trajectories", 0)):
        return
    st = _PREFETCH_STATES.get(_prefetch_key(params))
    if st is not None and st.get("abort"):
        raise RuntimeError("prefetch batch aborted after a failed chain")


def _shutdown_prefetch_pools():
    """Release every live executor - for a caller that ends a run (the tests). At interpreter exit the executors'
    worker threads are joined before any atexit handler runs, so a registration there could stop nothing - an
    aborted or interrupted batch terminates its CP2K runs instead (_terminate_running_cp2k)."""
    for state in _PREFETCH_STATES.values():
        for key in ("pool", "parse_pool"):
            ex = state.pop(key, None)
            if ex is not None:
                ex.shutdown(wait=False, cancel_futures=True)
    _PREFETCH_STATES.clear()


def _prefetch_pools(state, params, ntraj):
    """The executors of this driver instance's registry entry, sized for ntraj chains - the chain pool returned,
    the parse pool beside it in the entry - recycled when the sizing inputs change (a new run reuses the prefix).
    Shared by the regular batch of a step and the force refresh of its call-back."""
    nprocs = max(1, int(params.get("nprocs", 1)))
    omp = max(1, int(params.get("omp_num_threads", 1)))
    sig = (ntraj, nprocs, omp,
           int(params.get("max_concurrent_chains", 0)),
           int(params.get("parse_pool_workers", -1)))
    if state.get("sig") == sig:
        return state["pool"]                # the executors exist exactly while the signature holds
    # sizing inputs changed (a new run reuses the prefix): recycle the executors
    for key in ("pool", "parse_pool"):
        ex = state.pop(key, None)
        if ex is not None:
            ex.shutdown(wait=False, cancel_futures=True)
    state["sig"] = sig
    # one CP2K run occupies nprocs x omp_num_threads PHYSICAL
    # cores - the default cap packs the allocation with exactly
    # that footprint (affinity-masked, SMT siblings collapsed -
    # cpu_count would report the whole node's logical CPUs).
    # Riding on top, uncounted: the parse workers (a full core
    # each, ~1-2 s bursts when chains finish together) and the
    # ~1-core GIL-serial python tail - brief time-sharing beats
    # reserving cores that would idle between bursts
    cap = int(params.get("max_concurrent_chains", 0)) or \
        max(1, _allocation_cores() // (nprocs * omp))
    state["pool"] = ThreadPoolExecutor(max_workers=min(cap, ntraj))
    # the overlap parses hold the GIL for seconds when run inside a
    # chain thread, stalling every other chain - a fork-context
    # process pool runs them truly in parallel (parse_pool_workers:
    # 0 disables). Forked and warmed up HERE, in the main thread,
    # BEFORE any chain thread exists - forking a threaded process
    # is not safe
    pworkers = int(params.get("parse_pool_workers", min(cap, ntraj)))
    if pworkers > 0 and multiprocessing.current_process().daemon:
        # a daemonic worker (mp.Pool batch parallelism) cannot fork
        # children - parses run inline in the chain threads, and the
        # outer process pool already covers cross-batch parallelism
        pworkers = 0
    if pworkers > 0:
        state["parse_pool"] = ProcessPoolExecutor(
            max_workers=pworkers,
            mp_context=multiprocessing.get_context("fork"))
        warm = [state["parse_pool"].submit(time.sleep, 0.05)
                for _ in range(pworkers)]
        for w in warm:
            w.result()
    return state["pool"]


def _cp2k_refresh_dispatch(q, params, full_id):
    """The engine's call-back after the hops of a step (hop_force_refresh) comes once, with
    params["force_refresh"] = {trajectory: new state} for every trajectory to refresh, and is delivered trajectory
    by trajectory as the regular call is: the first delivery of a call-back submits one force run per listed
    trajectory to the pool of the regular batch (harvested by then - the hops follow the step's model calls),
    every listed trajectory harvests its own, a trajectory not listed hands back the empty object at once. The two
    call-backs a step may have (a relabel's before the second half kick, the hops' after it) are two batches,
    told apart by their dicts. A failed run re-raises at its own trajectory's harvest."""
    Id = Cpp2Py(full_id)
    itraj = Id[-1]
    refresh = params["force_refresh"]
    if itraj not in refresh:
        return ForceHandover()
    state = _prefetch_state(params)
    key = (int(params.get("timestep", -1)), tuple(sorted((int(k), int(v)) for k, v in refresh.items())))
    if state.get("refresh_key") != key:
        leftovers = state.get("refresh_futures") or {}
        if leftovers:
            for f in leftovers.values():
                f.cancel()
            raise RuntimeError(
                F"force refresh {state['refresh_key']}: {len(leftovers)} of the submitted force runs were never "
                F"harvested - the engine does not deliver the call-back per trajectory here; set "
                F"prefetch_trajectories=0")
        pool = _prefetch_pools(state, params, q.num_of_cols)
        state["refresh_key"] = key
        state["refresh_futures"] = {
            j: pool.submit(cp2k_compute_adi_impl, q, params, Py2Cpp_int(list(Id[:-1]) + [j]))
            for j in refresh}
    fut = state["refresh_futures"].pop(itraj, None)
    if fut is None:                     # an unexpected repeat delivery - run directly
        return cp2k_compute_adi_impl(q, params, full_id)
    try:
        return fut.result()
    except BaseException:
        state["abort"] = True
        _terminate_running_cp2k()
        for f in state["refresh_futures"].values():
            f.cancel()
        state["refresh_futures"] = {}
        raise


def _cp2k_prefetch_dispatch(q, params, full_id):
    """One batch per timestep: the first call of a step submits EVERY
    trajectory's chain (the CP2K runs + the python assembly) to a thread
    pool held in a module registry keyed by working_directory_prefix
    (model_params is deepcopied at generic_recipe entry - live executors
    must stay out of it) and returns its own result - the
    engine-sequenced calls for the remaining trajectories harvest their
    futures. subprocess waits release the GIL, so the CP2K chains overlap
    while the python parts interleave. Rests on what the engine already
    guarantees: all trajectories' coordinates are final before the step's
    first model call, act_state is synced from the previous step, and the
    per-trajectory carried state is keyed by itraj. A failed chain
    re-raises at its own trajectory's harvest."""
    Id = Cpp2Py(full_id)
    itraj = Id[-1]
    timestep = int(params.get("timestep", -1))
    state = _prefetch_state(params)
    # a new step, or a second pass over the step (the recipe's init call and the first dynamics step both
    # evaluate t0 - the step cache serves the trajectories whose key held, the others come here again): a
    # batch of the trajectories the cache does not serve, never a serial run per trajectory
    if state.get("timestep") != timestep or not state.get("futures"):
        leftovers = state.get("futures") or {}
        if leftovers:
            # the engine harvested only part of the batch - it is not
            # calling the model once per trajectory (isNBRA shares one
            # child Hamiltonian): every step would submit ntraj chains
            # and run ~ntraj-fold CP2K work
            for f in leftovers.values():
                f.cancel()
            raise RuntimeError(
                F"prefetch step {state['timestep']}: {len(leftovers)} of the "
                F"submitted chains were never harvested - the engine does "
                F"not call the model per trajectory here; set "
                F"prefetch_trajectories=0")
        ntraj = q.num_of_cols
        pool = _prefetch_pools(state, params, ntraj)
        state["timestep"] = timestep
        state["abort"] = False
        state["futures"] = {
            j: pool.submit(cp2k_compute_adi_impl, q, params,
                           Py2Cpp_int(list(Id[:-1]) + [j]))
            for j in range(ntraj) if _step_cached(params, j, _step_key(q, params, j)) is None}
    fut = state["futures"].pop(itraj, None)
    if fut is None:                     # an unexpected repeat call - run directly
        return cp2k_compute_adi_impl(q, params, full_id)
    try:
        return fut.result()
    except BaseException:
        # the failed chain aborts the run - cancel the queued sibling
        # chains, stop the running CP2K runs and flag the chains to stop
        # between stages
        state["abort"] = True
        _terminate_running_cp2k()
        for f in state["futures"].values():
            f.cancel()
        state["futures"] = {}
        raise


class _StepCache(dict):
    """The per-trajectory results of the current step, kept in model_params for the run's lifetime - shared, not
    copied, by the deep copies the dynamics makes of the dict, and a placeholder in the dict's record"""
    def __deepcopy__(self, memo):
        return self

    def __repr__(self):
        return "<step cache>"


def _step_key(q, params, itraj):
    """What one evaluation of the driver depends on: the step, the trajectory's active state (its forces) and its
    geometry"""
    return (int(params.get("timestep", -1)), int(params.get("act_state", {}).get(itraj, 0)),
            data_conv.MATRIX2nparray(q.col(itraj), float).tobytes())


def _step_cached(params, itraj, key):
    """the trajectory's result of this step, if the step cache holds one for the same key"""
    hit = params.get("_step_results", {}).get(itraj)
    return hit[1] if hit is not None and hit[0] == key else None


CP2K_COMPUTE_ADI_KEYS = frozenset(("E_adi_last", "S_prev", "_ao_atom_map", "_step_results", "act_state",
                                   "align_mo_phases", "allow_edge_departures", "allow_negative_excitation_energy",
                                   "allow_unconverged_scf", "allow_unconverged_tddfpt",
                                   "ao_overlap_method", "apply_orthonormalization", "atom_labels",
                                   "carrier_reference", "ci_prev", "ci_source", "ci_threshold", "continuity_lost_pop_max",
                                   "coordinates_prev",
                                   "cp2k_data_dir", "cp2k_exe", "csr_chunk_rows", "dia_basis", "dia_basis_hvib",
                                   "dia_basis_max_drop", "dia_state", "diabatic_state_reordering_alpha",
                                   "diabatic_state_reordering_min_overlap", "diabatization_scheme",
                                   "do_diabatic_state_reordering", "dt", "force_refresh", "force_rows",
                                   "force_source", "fragment_atom_lists", "highest_orbital", "homo",
                                   "input_template", "is_first_time", "localized_carrier", "localized_excitations",
                                   "lowest_orbital", "max_concurrent_chains", "mo_prev", "mo_source",
                                   "mpi_executable", "nelec", "nprocs", "nstates", "num_occ_alpha", "num_occ_beta",
                                   "num_occ_states", "num_unocc_alpha", "num_unocc_beta", "num_unocc_states",
                                   "number_of_states", "occupancy_tolerance", "occupation_threshold",
                                   "omp_num_threads", "ot_first_call_only", "ot_restart_source", "ot_template", "overlap_backend",
                                   "overlap_csr_write", "overlap_template", "parse_pool_workers",
                                   "pod2gs_kept_block", "prefetch_trajectories", "project", "retry_templates",
                                   "s2_high_spin_min", "s2_low_spin_max", "s_ihalf_prev", "sd_basis", "sd_charge",
                                   "sd_capture_max_drop", "sd_overlap_kernel", "sd_prev", "sd_state_ordering", "se_pop_adi",
                                   "sf_basis", "sf_eref", "sf_force_roots", "sf_omegas", "sf_prev", "sf_roots", "sf_step_direction",
                                   "spin_flip", "spin_purify_coupling_min", "spin_purify_coupling_ramp", "spin_purify_force_fd_step",
                                   "spin_purify_min_weight",
                                   "spin_purify_s2_tolerance", "spin_purify_window", "spin_purify_window_fade", "state_reordering_min_overlap",
                                   "time_dependent", "timestep", "working_directory_prefix"))
def cp2k_compute_adi(q, params, full_id):
    """Traceback-printing wrapper: C++ callers swallow Python exceptions. A repeated call for the same step, active
    state and geometry (the recipe's init call and the first dynamics step both evaluate t0) is served from the
    step's result instead of a second CP2K evaluation."""
    try:
        refuse_tolerance_key(params)
        refuse_unknown_keys(params, CP2K_COMPUTE_ADI_KEYS, "cp2k.methods.cp2k_compute_adi", "params", "the CP2K driver does not read",
                            skip=MODEL_CALL_KEYS)
        # the engine's call-back after the hops (hop_force_refresh) is a batch of its own on the step's pool
        if "force_refresh" in params:
            if int(params.get("prefetch_trajectories", 0)):
                return _cp2k_refresh_dispatch(q, params, full_id)
            return cp2k_compute_adi_impl(q, params, full_id)
        itraj = Cpp2Py(full_id)[-1]
        key = _step_key(q, params, itraj)
        obj = _step_cached(params, itraj, key)
        if obj is not None:
            return obj
        if int(params.get("prefetch_trajectories", 0)):
            obj = _cp2k_prefetch_dispatch(q, params, full_id)
        else:
            obj = cp2k_compute_adi_impl(q, params, full_id)
        params.setdefault("_step_results", _StepCache())[itraj] = (key, obj)
        return obj
    except Exception:
        import traceback, sys
        traceback.print_exc()
        sys.stdout.flush(); sys.stderr.flush()
        raise
