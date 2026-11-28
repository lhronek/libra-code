# *********************************************************************************
# * Copyright (C) 2019-2024 Alexey V. Akimov
# *
# * This file is distributed under the terms of the GNU General Public License
# * as published by the Free Software Foundation, either version 3 of
# * the License, or (at your option) any later version.
# * See the file LICENSE in the root directory of this distribution
# * or <http://www.gnu.org/licenses/>.
# ***********************************************************************************
"""
.. module:: dynamics
   :platform: Unix, Windows
   :synopsis: This module implements a wrapper function for doing Ehrenfest/TSH/Verlet/etc. dynamics
       List of functions:
           * init_nuclear_dyn_var(Q, P, M, params, rnd)
           * init_electronic_dyn_var(params, isNBRA, rnd)
           * init_amplitudes(q, Cdia, Cadi, dyn_params, compute_model, model_params, transform_direction=0)
           * run_dynamics(_q, _p, _iM, _Cdia, _Cadi, _states, _dyn_params, compute_model, _model_params, rnd)
           * generic_recipe(q, p, iM, _dyn_params, compute_model, _model_params, _init_elec, rnd)
           * run_multiple_sets(init_cond, _dyn_params, compute_model, _model_params, _init_nucl, _init_elec, rnd)

.. moduleauthor:: Alexey V. Akimov

"""

__author__ = "Alexey V. Akimov"
__copyright__ = "Copyright 2019 Alexey V. Akimov"
__credits__ = ["Alexey V. Akimov"]
__license__ = "GNU-3"
__version__ = "1.0"
__maintainer__ = "Alexey V. Akimov"
__email__ = "alexvakimov@gmail.com"
__url__ = "https://quantum-dynamics-hub.github.io/libra/index.html"


import functools
import os
import sys
import math
import copy
import json
import time
if sys.platform == "cygwin":
    from cyglibra_core import *
elif sys.platform == "linux" or sys.platform == "linux2":
    from liblibra_core import *

import util.libutil as comn
from libra_py.params_check import refuse_unknown_keys, restrict
from libra_py.blas_threads import blas_thread_limit
import libra_py.units as units
import libra_py.data_outs as data_outs
import libra_py.data_savers as data_savers
import libra_py.data_conv as data_conv
import numpy as np
import libra_py.tsh_stat as tsh_stat
# import libra_py.dynamics as dynamics_io

from . import save


def _with_blas_cap(param_pos, param_name="_dyn_params"):
    """Cap the BLAS/OpenMP pools for the WHOLE dynamics entry: the init
    phases (the initial Hamiltonian diagonalization per trajectory, the
    density-matrix and basis-transform setup) run before the propagation
    loop's own cap and otherwise engage the pools at full machine width.
    param_pos/param_name locate the dyn_params dict in the wrapped
    signature (positional or keyword call) - blas_num_threads: default 1,
    explicit 0 = leave the pools alone."""
    def deco(fn):
        @functools.wraps(fn)
        def wrapped(*args, **kwargs):
            prms = (args[param_pos] if param_pos < len(args)
                    else kwargs.get(param_name, {}))
            nbt = prms.get("blas_num_threads", 1) if hasattr(prms, "get") else 1
            with blas_thread_limit(1 if nbt is None else nbt):
                return fn(*args, **kwargs)
        return wrapped
    return deco


_TSH_METHOD_NAMES = {-1: "no hops", 0: "FSSH", 1: "GFSH", 2: "MSSH", 3: "LZ",
                     4: "ZN", 5: "DISH", 6: "MASH", 7: "FSSH2", 8: "FSSH3",
                     9: "GFSH original"}
_ENSEMBLE_NAMES = {0: "NVE", 1: "NVT"}


def _params_json_default(obj):
    """JSON fallback for non-serializable parameter values: matrices reduce
    to shape tags (the payloads do not belong in a provenance file)."""
    if hasattr(obj, "num_of_rows") and hasattr(obj, "num_of_cols"):
        return F"<{type(obj).__name__} {obj.num_of_rows}x{obj.num_of_cols}>"
    if isinstance(obj, range):
        return list(obj)
    return repr(obj)


# the keys of dyn_params that neither the engine nor run_dynamics reads but libra's own runners carry in the same dict
# (the tutorial convention) - the old format: accepted with a warning, their place is runner_params (appended to the
# records) or the runner's own dicts
# the engine's own parameters (save.ENGINE_KEYS) - every C++ entry that takes the parameter dict receives
# restrict(dyn_params, ENGINE_KEYS), the python-layer keys stay here
ENGINE_KEYS = save.ENGINE_KEYS
RUNNER_KEYS = ("nstates", "istate", "istep", "seed", "x0", "p0", "masses", "k", "which_adi_states", "which_dia_states",
               "rep_ham", "elec_init_type", "nucl_init_type", "wait_time", "dir_prefix")
# the keys generic_recipe adds to dyn_params for itself before calling run_dynamics
LIBRA_LAYER_KEYS = ("direct_init", "ntraj")
# the keys of the electronic initialization dict: dyn_variables_electronic.cpp's readers (init_electronic_dyn_var, init_amplitudes,
# init_density_matrix, init_active_states, init_auxiliary_variables) plus generic_recipe's ndia / nadi - the C++ ignores an
# unknown key silently
INIT_ELEC_KEYS = frozenset(("extern_dm", "init_dm_type", "init_type", "is_nbra", "istate", "istates", "m_aux_var", "nadi", "ndia", "nstates", "ntraj",
                            "p_aux_var", "rep", "sqc_gamma", "sqc_window", "verbosity", "y_aux_var"))
# the keys of the nuclear initialization dict: dyn_variables_nuclear.cpp's init_nuclear_dyn_var plus generic_recipe's ndof
INIT_NUCL_KEYS = frozenset(("force_constant", "init_type", "mass", "ndof", "ntraj", "p", "p_init", "p_width", "q", "q_init", "q_width"))


def check_dyn_params_keys(dyn_params, known):
    """The keys of dyn_params against the engine (the exported parameters of dyn_control_params), the keys of
    run_dynamics (known) and the ones generic_recipe adds: an unknown key is refused naming it and the nearest known key
    (params_check.refuse_unknown_keys - the engine ignores an unknown key silently, a misspelled one did nothing for a
    year), a runner-level key of the old format is accepted with a warning"""
    engine = {k for k in dir(dyn_control_params) if isinstance(getattr(dyn_control_params, k), property)}
    allowed = engine | set(known) | set(LIBRA_LAYER_KEYS)
    refuse_unknown_keys(dyn_params, allowed, "run_dynamics", "dyn_params", "neither the engine (dyn_control_params) nor run_dynamics reads",
                        skip=RUNNER_KEYS)
    old = sorted(k for k in dyn_params if k in RUNNER_KEYS)
    if old:
        print(F"WARNING in run_dynamics(): dyn_params carries the runner-level keys {old} - neither the engine nor run_dynamics "
              F"reads them (the old format): pass them as runner_params (appended to the _dyn_params.txt record) or keep them "
              F"in the runner's own dicts")


def _dump_simulation_params(prefix, dyn_params, model_params, init_params, runner_params=None):
    """Write the full merged parameter dictionaries into
    {prefix}/simulation-params.json."""
    payload = {"dyn_params": dyn_params, "model_params": model_params}
    if init_params:
        payload.update(init_params)
    if runner_params:
        payload["runner_params"] = runner_params
    os.makedirs(prefix, exist_ok=True)
    with open(F"{prefix}/simulation-params.json", "w") as f:
        json.dump(payload, f, indent=2, default=_params_json_default)


def _print_simulation_params(dyn_params, nadi, ntraj, init_params=None, model_params=None):
    """The curated run-settings block: groups organized by meaning, keys 1:1
    with the parameter dicts (dotted init_elec./init_nucl./model_params.
    paths match the JSON structure), values right-aligned to column 80."""
    IND, W = 24, 80

    def row(key, val, label=""):
        left = (label + " " * IND)[:IND]
        s = left + key
        return s + str(val).rjust(W - len(s))

    def named(value, names):
        v = int(value)
        return F"{names[v]} ({v})" if v in names else v

    dashes = " " * IND + "-" * (W - IND)
    p = dyn_params
    lines = [
        row("nsteps:", p["nsteps"], "SIMULATION"),
        row("dt [fs]:", F"{p['dt'] * units.au2fs:.4f}"),
        row("ntraj:", ntraj),
        row("nstates (nadi):", nadi),
        row("icond:", p["icond"]),
        dashes,
    ]
    if init_params:
        ie = init_params.get("init_elec", {})
        inl = init_params.get("init_nucl", {})
        if ie:
            lines += [row("init_elec.rep:", ie.get("rep", "n/a"), "INITIAL CONDITIONS"),
                      row("init_elec.init_type:", ie.get("init_type", "n/a")),
                      row("init_elec.istate:", ie.get("istate", "n/a")),
                      row("init_elec.init_dm_type:", ie.get("init_dm_type", "n/a"))]
            if int(ie.get("init_type", 0)) in (2, 3, 4, 21):
                ist = ie.get("istates", [])
                val = ist if len(ist) <= 6 else F"list({len(ist)})"
                lines.append(row("init_elec.istates:", val))
            if int(ie.get("init_type", 0)) in (5, 6):
                g = ie.get("sqc_gamma", 0.366 if int(ie["init_type"]) == 5 else 1.0 / 3.0)
                lines.append(row("init_elec.sqc_window:", "square" if int(ie["init_type"]) == 5 else "triangle"))
                lines.append(row("init_elec.sqc_gamma:", g))
        if inl:
            lines += [row("init_nucl.init_type:", inl.get("init_type", "n/a")),
                      row("init_nucl.ndof:", inl.get("ndof", "n/a"))]
        if ie or inl:
            lines.append(dashes)
    lines += [
        row("ham_update_method:", p["ham_update_method"], "HAMILTONIAN"),
        row("ham_transform_method:", p["ham_transform_method"]),
        row("time_overlap_method:", p["time_overlap_method"]),
        row("isNBRA:", p["is_nbra"]),
        row("nfiles:", p["nfiles"]),
    ]
    if model_params and "model" in model_params:
        lines.append(row("model_params.model:", model_params["model"]))
    lines += [
        dashes,
        row("nac_update_method:", p["nac_update_method"], "NACs"),
        row("nac_algo:", p["nac_algo"]),
        row("hvib_update_method:", p["hvib_update_method"]),
        row("do_nac_phase_correction:", p["do_nac_phase_correction"]),
        dashes,
        row("rep_tdse:", p["rep_tdse"], "ELECTRONIC PROPAGATION"),
        row("electronic_integrator:", p["electronic_integrator"]),
        row("num_electronic_substeps:", p["num_electronic_substeps"]),
        row("state_tracking_algo:", p["state_tracking_algo"]),
        row("dia_tracking_algo:", p.get("dia_tracking_algo", 0)),
        row("do_phase_correction:", p["do_phase_correction"]),
    ]
    if int(p.get("do_phase_correction", 0)) and "phase_correction_tol" in p:
        lines.append(row("phase_correction_tol:", p["phase_correction_tol"]))
    tracking = int(p["state_tracking_algo"])
    if tracking in (2, 21, 22, 4, -12, 52, 62):   # the label twins read MK_alpha and MK_scaling_function too
        for key in ("MK_alpha", "MK_verbosity", "MK_scaling_function"):
            if key in p:
                lines.append(row(F"{key}:", p[key]))
    if tracking in (1, 2, 21, 22, 4, -12, 52, 62) and "state_tracking_gap_max" in p:
        lines.append(row("state_tracking_gap_max:", p["state_tracking_gap_max"]))
    if tracking in (3, 32, 33):
        for key in ("convergence", "max_number_attempts",
                    "min_probability_reordering"):
            if key in p:
                lines.append(row(F"{key}:", p[key]))
    if int(p.get("do_ssy", 0)):
        lines.append(row("do_ssy:", p["do_ssy"]))
    lines += [
        dashes,
        row("force_method:", p["force_method"], "NUCLEAR MOTION"),
        row("rep_force:", p["rep_force"]),
    ]
    if int(p["force_method"]) == 2 and int(p["rep_force"]) == 1 and "ehrenfest_force_option" in p:
        lines.append(row("ehrenfest_force_option:", p["ehrenfest_force_option"]))
    if int(p["force_method"]) == 2 and float(p.get("sqc_gamma", 0.0)) != 0.0:
        lines.append(row("sqc_gamma:", p["sqc_gamma"]))
    if int(p["force_method"]) == 2 and "ehrenfest_normalized" in p:
        lines.append(row("ehrenfest_normalized:", p["ehrenfest_normalized"]))
    lines += [
        row("ensemble:", named(p["ensemble"], _ENSEMBLE_NAMES)),
        row("Temperature [K]:", F"{p['Temperature']:.2f}"),
    ]
    if int(p.get("ensemble", 0)) == 1:
        tdofs = p.get("thermostat_dofs", [])
        lines.append(row("thermostat_dofs:",
                         F"list({len(tdofs)})" if len(tdofs) > 6 else tdofs))
        tp = p.get("thermostat_params", {})
        if isinstance(tp, dict) and 0 < len(tp) <= 6:
            for tk in sorted(tp):
                lines.append(row(F"thermostat_params.{tk}:", tp[tk]))
        elif tp:
            lines.append(row("thermostat_params:", F"dict({len(tp)})"))
    cdofs = p.get("constrained_dofs", [])
    if cdofs:
        lines.append(row("constrained_dofs:",
                         F"list({len(cdofs)})" if len(cdofs) > 6 else cdofs))
    if int(p.get("entanglement_opt", 0)):
        lines.append(dashes)
        lines.append(row("entanglement_opt:", p["entanglement_opt"], "ENTANGLEMENT"))
        for key in ("ETHD3_alpha", "ETHD3_beta"):
            if key in p:
                lines.append(row(F"{key}:", p[key]))
    lines += [
        dashes,
        row("tsh_method:", named(p["tsh_method"], _TSH_METHOD_NAMES), "SURFACE HOPPING"),
        row("rep_sh:", p["rep_sh"]),
        row("hop_acceptance_algo:", p["hop_acceptance_algo"]),
        row("momenta_rescaling_algo:", p["momenta_rescaling_algo"]),
    ]
    tshm = int(p["tsh_method"])
    if tshm == 7 and "fssh2_revision" in p:
        lines.append(row("fssh2_revision:", p["fssh2_revision"]))
    if tshm == 8:
        for key in ("fssh3_size_option", "fssh3_approach_option",
                    "fssh3_decomp_option", "fssh3_dt", "fssh3_max_steps",
                    "fssh3_err_tol"):
            if key in p:
                lines.append(row(F"{key}:", p[key]))
    if tshm in (3, 4):
        for key in ("rep_lz", "lz_target_space"):
            if key in p:
                lines.append(row(F"{key}:", p[key]))
    if tshm == 5 and "dish_decoherence_event_option" in p:
        lines.append(row("dish_decoherence_event_option:",
                         p["dish_decoherence_event_option"]))
        if int(p["dish_decoherence_event_option"]) in (2, 21) and "dish_decoherence_event_probability" in p:
            lines.append(row("dish_decoherence_event_probability:",
                             p["dish_decoherence_event_probability"]))
    if int(p.get("use_boltz_factor", 0)):
        lines.append(row("use_boltz_factor:", p["use_boltz_factor"]))
    if float(p.get("reorg_energy", 0.0)) != 0.0:
        lines.append(row("reorg_energy:", p["reorg_energy"]))
    if int(p.get("use_Jasper_Truhlar_criterion", 0)):
        lines.append(row("use_Jasper_Truhlar_criterion:",
                         p["use_Jasper_Truhlar_criterion"]))
    if int(p.get("enforce_state_following", 0)):
        lines.append(row("enforce_state_following:", p["enforce_state_following"]))
        if "enforced_state_index" in p:
            lines.append(row("enforced_state_index:", p["enforced_state_index"]))
    if int(p.get("use_qtsh", 0)):
        lines.append(dashes)
        lines.append(row("use_qtsh:", p["use_qtsh"], "QTSH"))
        if "qtsh_force_option" in p:
            lines.append(row("qtsh_force_option:", p["qtsh_force_option"]))
    if int(p.get("use_kcrpmd", 0)):
        lines.append(dashes)
        lines.append(row("use_kcrpmd:", p["use_kcrpmd"], "KC-RPMD"))
        for key in ("kcrpmd_eta", "kcrpmd_a", "kcrpmd_b", "kcrpmd_c",
                    "kcrpmd_gamma", "kcrpmd_gammaKP"):
            if key in p:
                lines.append(row(F"{key}:", p[key]))
    if int(p.get("thermally_corrected_nbra", 0)):
        lines.append(dashes)
        lines.append(row("thermally_corrected_nbra:",
                         p["thermally_corrected_nbra"], "TC-NBRA"))
        for key in ("total_energy", "tcnbra_nu_therm", "tcnbra_nhc_size",
                    "tcnbra_do_nac_scaling"):
            if key in p:
                lines.append(row(F"{key}:", p[key]))
    lines.append(dashes)
    deco = int(p["decoherence_algo"])
    if deco == -1:
        lines.append(("DECOHERENCE" + " " * IND)[:IND] +
                     "No decoherence (decoherence_algo = -1)")
    else:
        lines.append(row("decoherence_algo:", deco, "DECOHERENCE"))
        lines.append(row("decoherence_times_type:", p.get("decoherence_times_type", "n/a")))
        lines.append(row("dephasing_informed:", p.get("dephasing_informed", "n/a")))
        for key in ("decoherence_rates", "ave_gaps"):
            if key in p and hasattr(p[key], "num_of_rows"):
                lines.append(row(F"{key}:", _params_json_default(p[key])))
        if deco == 0 and "sdm_norm_tolerance" in p:
            lines.append(row("sdm_norm_tolerance:", p["sdm_norm_tolerance"]))
        if deco in (1, 8) and "instantaneous_decoherence_variant" in p:
            lines.append(row("instantaneous_decoherence_variant:", p["instantaneous_decoherence_variant"]))
        if deco in (1, 3, 4, 5, 6, 7, 8) and "collapse_option" in p:      # every amplitude collapse takes it
            lines.append(row("collapse_option:", p["collapse_option"]))
        if deco in (5, 6):
            for key in ("coherence_threshold", "e_mask", "use_xf_force",
                        "project_out_aux", "tp_algo", "use_td_width"):
                if key in p:
                    lines.append(row(F"{key}:", p[key]))
        dtt = int(p.get("decoherence_times_type", -1))
        if dtt == 1:
            for key in ("decoherence_C_param", "decoherence_eps_param"):
                if key in p:
                    lines.append(row(F"{key}:", p[key]))
        if dtt in (2, 3, 4):
            for key in ("schwartz_decoherence_inv_alpha",
                        "schwartz_interaction_width"):
                if key in p:
                    lines.append(row(F"{key}:", p[key]))
    lines.append(dashes)
    lines.append(row("parameters dumped to:", "simulation-params.json"))
    print("\n".join(lines), flush=True)


def _sync_nbra_flag(dyn_params):
    """The C++ layer reads isNBRA, the python layers is_nbra - accept
    either spelling and write both (isNBRA wins when both differ)."""
    v = int(dyn_params.get("isNBRA", dyn_params.get("is_nbra", 0)))
    dyn_params["isNBRA"] = dyn_params["is_nbra"] = v
    return v


@_with_blas_cap(1)
def run_dynamics(dyn_var, _dyn_params, ham, compute_model, _model_params, rnd, init_params=None, runner_params=None,
                 ham_initialized=False):
    """

    Args:
        dyn_var ( dynamic_variables ): contains all the dynamical variables (momenta, coordinates, forces,
            quantum amplitudes, active states, projectors, etc.)

        init_params ( dictionary ): the init_elec / init_nucl dictionaries of generic_recipe, for the printout and
            the simulation-params.json dump [ default: None ]

        ham_initialized ( bool ): True when the caller evaluated the model at the initial geometry with these very
            dyn_params and model_params (generic_recipe's start of an adiabatic-native model in the other
            representation) - the initial evaluation here is skipped, the model is called once at the start
            [ default: False ]

        runner_params ( dictionary ): the runner's own keys (the init values nstates / istate / x0 / p0 / masses / k,
            the plot lists which_adi_states / which_dia_states, istep, seed, rep_ham, the step-4 selectors) - not read
            here, appended to the _dyn_params.txt and simulation-params.json records so the plots keep reading them
            from one file. Left in dyn_params (the old format) they are accepted with a warning naming them; any other
            key of dyn_params that neither the engine nor run_dynamics reads is refused, with the nearest known key
            named - the engine ignores an unknown key silently [ default: None ]

        dyn_params ( dictionary ): parameters controlling the execution of the dynamics
            Can contain:

            ///===============================================================================
            ///================= Computing Hamiltonian-related properties ====================
            ///===============================================================================

            * **dyn_params["rep_tdse"]** ( int ): Selects the representation in which nuclear/electronic
                (Ehrenfest core) dynamics is executed. This is the representation chosen as the main
                one to represent the time-dependent wavefunction and the one used to integrate the TD-SE

                - 0: diabatic representation, wfc
                - 1: adiabatic representation, wfc [ default ]
                - 2: diabatic representation, density matrix (e.g. Liouville's picture)
                - 3: adiabatic representation, density matrix (e.g. Liouville's picture)
                - 4: MMST adiabatic representation, wfc - reserved, not implemented (rejected by
                     sanity_check - use rep_tdse 1 with force_method 2 and sqc_gamma)

                2 and 3 propagate the density matrix alone - the amplitudes keep their t0 values: the
                Ehrenfest and QTSH forces and energies (force_method 2 / 3) and the decoherence rates
                (decoherence_times_type 2 / 4 / 5) take their density-matrix forms tr(A rho) there, the
                collapse-type corrections and DISH act on the variable of their basis in every representation (the
                adiabatic one for decoherence_algo 0 / 1 / 3 / 4 / 7 and DISH under rep_sh 1, the diabatic one for
                decoherence_algo 8 and DISH under rep_sh 0) - the propagated one when the representation matches,
                otherwise the corrected variable is written through into the propagated one (adopt_adiabatic /
                adopt_diabatic) before the end-of-step recompute - SHXF / MQCXF (5 / 6) derive it for each half
                step in the frame of the amplitude propagation (the previous step's basis until the last
                substep's relabel) and write it back - an explicit
                Cadi / Cdia / q_mm / p_mm in properties_to_save is refused and the default list drops them

            * **dyn_params["ham_update_method"]** ( int ): How to update Hamiltonian and which type of
                Hamiltonian to update

                - 0: don't update any Hamiltonians
                - 1: recompute only diabatic Hamiltonian [ default ]
                - 2: recompute only adiabatic Hamiltonian

            * **dyn_params["ham_transform_method"]** ( int ): How to transform the Hamiltonians between
                representations

                - 0: don't do any transforms
                - 1: diabatic->adiabatic according to internal diagonalization [ default ]
                - 2: diabatic->adiabatic according to internally stored basis transformation
                  matrix [ requires ham_update_method = 1 and a model-supplied
                  obj.basis_transform - the model's smooth gauge replaces the internal
                  diagonalization - no eigenvector branch switches ]
                - 3: adiabatic->diabatic according to internally stored basis transformation
                  matrix [ requires ham_update_method = 2 - materializes ham_dia =
                  S U ham_adi U^H S every step - the H_SD readout and the diabatic
                  propagation/hopping unlock ]
                - 4: adiabatic->diabatic according to local diabatization method
                  [ requires ham_update_method = 2, ndia = nadi and supplied
                  time-overlaps - ham_dia = V^H ham_adi V in the cumulative
                  trajectory frame - smooth by construction, the materialized
                  local-diabatization picture. The frame OWNS the diabatic slot:
                  the saved basis_transform is V^H (the frame, not a model
                  transform), and the frame is not persisted across restarts.
                  A propagation in the frame (rep_tdse 0 or 2) needs a rotation
                  projector (state_tracking_algo -1, 5, 6 or -12, 52, 62): a relabel projector
                  makes the frame a signed permutation and the frame Hamiltonian
                  a gauge-smoothed diagonal, admitted as the analysis readout of
                  the adiabatic propagation (rep_tdse 1) alone ]

                With ham_update_method = 2 (adiabatic-native models) option 1 is
                skipped: such a model never populates the diabatic Hamiltonian, so
                there is nothing to transform from - the default 1 is therefore
                safe for every model type


            * **dyn_params["dia_tracking_algo"]** ( int ): the alignment of the model-supplied diabatic basis under
                ham_transform_method 3 (the engine's side of the CP2K driver's dia_basis "fragment")

                - 0: none - the supplied basis_transform is taken as handed over [ default ]
                - 5: every group of the model's dia_groups (the same label, two or more states) is continued from
                  the previous step by the polar factor of its block of the diabatic time overlap U_prev St U^H
                  (the BDCSVD of state_tracking_algo 5 on the block), the rows of U rotated by R^H and stored back -
                  the supplied time overlap (time_overlap_method 0), a square U and the model's dia_groups are
                  required, a model-supplied hvib_dia and the driver's own alignment (do_diabatic_state_reordering
                  5 / 52) are refused alongside: one side aligns


            * **dyn_params["rep_sh"]** ( int ): selects the representation which is
                used to perform surface hopping

                - 0: diabatic representation
                - 1: adiabatic representation [ default ]


            * **dyn_params["rep_lz"]** ( int ): The representation to compute LZ probabilitieis:

                - 0: diabatic, Eq. 1 of the Belyaev-Lebedev paper [ default ]
                - 1: adiabatic, Eq. 3 of the Belyaev-Lebedev paper, crossing point is determined
                     by the sign change of the diabatic gap
                - 2: adiabatic, Eq. 3 of the Belyaev-Lebedev paper, crossing point is determined
                     by the sign change of the NAC
                - 3: diabatic, generalized-linear LZ - Eq. (3) of Belyaev, Lasser, Trigila
                     (JCP 140, 224108 (2014)) at the gap minimum of the linearized passage -
                     needs a populated ham_dia like option 0, but detects the minimum from
                     the two-step segment (also catches coupling-sweep passages)
                - 4: adiabatic, true Belyaev-Lebedev - Eq. (4) of the same paper: 3-point
                     local minimum of the adiabatic gap with parabolic extrapolation. Needs
                     NO diabatic data and NO NACs - the first two steps (and the two after a
                     restart) propose nothing while the energy history fills


            * **dyn_params["rep_force"]** ( int ): In which representation to compute forces.
                To clarify - the forces in both representations shall be equivalent, so this flag actually
                selects the type of the properties needed to compute such forces.
                For instance, if it is set to 0, we may be using the derivatives
                of the diabatic Hamiltonians, diabatic states overlaps, etc.

                - 0: diabatic
                - 1: adiabatic [ default ]
                With force_method 1 (the force of the active state) rep_force must equal rep_sh - the hopping basis
                supplies the state (sanity_check refuses the cross pairing), the mean-field forces and an enforced
                state (enforce_state_following 1) take either


            * **dyn_params["force_method"]** ( int ): How to compute forces in the dynamics:

                - 0: don't compute forces at all - e.g. we do not really need them
                - 1: state-specific  as in the TSH or adiabatic (including adiabatic excited states) [ default ]
                - 2: Ehrenfest - under rep_tdse 2 / 3 from the density matrix, -tr(dH rho) / tr(S rho)
                - 3: QTSH force - under rep_tdse 2 / 3 from the density matrix as well
                - 4: KC-RPMD force

                With isNBRA == 1 and ntraj > 1 option 0 runs, and option 1 is
                admitted when combined with enforce_state_following = 1,
                momenta_rescaling_algo = 0 and ensemble = 0 (classical-path
                on-the-fly NBRA - the forces are trajectory-invariant, one
                column serves all trajectories) - anything else needs
                per-trajectory forces, which the single shared child
                Hamiltonian cannot supply (rejected at the head of
                update_Hamiltonian_variables)


            * **dyn_params["ehrenfest_force_option"]** ( int ): the Ehrenfest (mean-field) force expression
                in the adiabatic representation (force_method == 2, rep_force == 1):

                - 0: all terms, including the derivative-coupling contribution - energy-conserving with
                     every electronic integrator [ default ]
                - 1: drop the derivative-coupling terms - the local-diabatization-consistent variant for
                     the bare-energy integrators (0-2, 10-12)


            * **dyn_params["ehrenfest_normalized"]** ( int ): normalization of the mean-field force and
                potential energy (force_method == 2):

                - 1: divide by <c|S|c> - the Ehrenfest form for normalized amplitudes [ default ]
                - 0: un-normalized - the Meyer-Miller mapping form F = -Re c^H dH c + gamma tr(dH),
                     E = c^H H c - gamma tr(H) (with sqc_gamma), for SQC-window-sampled amplitudes
                     (init_type 5/6) whose |c|^2 = 1 + N gamma is not 1


            * **dyn_params["sqc_gamma"]** ( double ): Gamma parameter in the Meyer-Miller Hamiltonian of form:
                H = sum_{i,j} H_{ij} [ 1/(2 hbar) * (q_i - i * p_j) * (q_j + i * p_i) - gamma * delta_ij ]
 
                - 0.0: corresponds to Ehrenfest force [ default ]

                Adds gamma * sum_i dE_i/dR (= gamma * d tr(S^-1 H)/dR in the diabatic representation) to
                the mean-field force of force_method == 2 in either rep_force. The term rides the Ehrenfest
                normalization by <c|S|c>: SQC-sampled amplitudes with |c|^2 = 1 + N gamma get a uniformly
                1/(1 + N gamma)-scaled force - the un-normalized MMST force, window sampling and binning of
                a full SQC run are not provided


            * **dyn_params["enforce_state_following"]** ( int ): Wheather we want to enforce nuclear dynamics
                to be on a given state, regardlenss of the TSH transitions. Note: only matters is `force_method == 1`

                - 0: no [ default ]
                - 1: yes


            * **dyn_params["enforced_state_index"]** (int): If we enforce the nuclear dynamics to be on a given state,
                what is the index of that state [any integer >- 0, default = 0 ]

                The default value of 0 enforces the nuclear dynamics to be on the ground state.
                This is a convenient way of doing NBRA calculations with model systems without the need for
                pre-computing the trajectories


            * **dyn_params["time_overlap_method"]** ( int ): the flag to select how the time-overlaps are computed:

                - 0: don't compute it (perhaps because it was already pre-computed or read)
                - 1: explicitly compute it from the wavefunctions (the Hamiltonian shall have the basis_transform
                     variables updated)  [ default ]


            * **dyn_params["nac_update_method"]** ( int ): How to update NACs and vibronic Hamiltonian before
               electronic TD-SE propagation:

                - 0: don't update them (e.g. for simplest NAC)
                - 1: update according to changed momentum and existing derivative couplings [ default ]
                - 2: update according to time-overlaps (only time-derivative NACs)

                With isNBRA == 1 and ntraj > 1 option 1 is rejected - it rebuilds
                couplings from per-trajectory momenta on the single shared child -
                use 0 (supplied couplings, the NBRA convention) or 2 (HST/NPI
                from the shared time-overlap)


            * **dyn_params["nac_algo"]** ( int ): How to compute time-derivative NACs

                - -1: don't, e.g. we use NACs from somewhere else [ default ]
                -  0: use HST formula (if nac_update_method==2)
                -  1: use NPI of Meek and Levine (if nac_update_method==2)


            * **dyn_params["hvib_update_method"]** ( int ): How to update Hvib

                - 0: don't update them (e.g. if it is read externally)
                - 1: update according to regular formula: Hvib = Ham - i * hbar * NAC [ default ]


            * **dyn_params["do_ssy"]** ( int ): Whether to modify the Hamiltonian in the dynamics according
                the Shenvi-Subotnik-Yang (SSY) method, see my Chapter Eq. 3.27 Note, that this is only applied
                in the adiabatic representation

                - 0: don't [ default ]
                - 1: do


            * **dyn_params["do_phase_correction"]** ( int ): the algorithm to correct phases on adiabatic states

                - 0: no phase correction
                - 1: according to our phase correction algorithm [ default ]


            * **dyn_params["phase_correction_tol"]** ( double ): The minimal magnutude of the matrix element
               for which we'll be computing the phase correction. If the overlap is zero, then we don't really
               care about the phase, but if it is not, then this parameter sets out threshold for when we do. [ default: 1e-3 ]


            * **dyn_params["do_nac_phase_correction"]** ( int ):  New phase correction, directly applied to NACs.
               Intended to be used mostly with state_tracking_algo == 4, although can be useful with other state
               tracking algorithms. Should not be used together with `do_phase_correction`

                - 0: no correction [ default ]
                - 1: do this correction


            * **dyn_params["state_tracking_algo"]** ( int ): the algorithm to keep track of the states' identities

                - -1: use LD approach, it includes phase correction too [ default ]
                - 0: no state tracking
                - 1: method of Kosuke Sato (may fail by getting trapped into an infinite loop)
                - 2: Munkres-Kuhn (Hungarian) algorithm 
                - 21: ChatGPT-generated Munkres-Kuhn (Hungarian) algorithm
                - 22: Jonker-Volgenant shortest augmenting path - the algorithm of scipy's linear_sum_assignment in
                  C++, the same assignment as 2 and 21
                - 3: experimental stochastic algorithm, the original version with elimination (known problems)
                - 32: experimental stochastic algorithms with all permutations (too expensive)
                - 33: the improved stochastic algorithm with good scaling and performance, on par with the mincost
                The stochastic reorderings 3, 32 and 33 are refused by the parameter check: the projector update
                (update_proj_adi -> compute_projector) receives no random generator, so there they would keep the
                identity permutation, i.e. run as algorithm 0 under another name.
                - 4: new, experimental force-based tracking
                - 5: SVD-based LD - the polar factor V U^H of the time overlap from its SVD, the rotation of -1
                  without the inverse
                - 6: adaptive SVD-based LD - the singular directions weighted sigma / (sigma + eps), the lost
                  subspace completed by the identity, then the polar factor
                - -12, 52, 62: the rotations of -1, 5, 6 with the labels by the Jonker-Volgenant assignment of
                  |T|^2 (the port behind 22): the amplitudes those of -1, 5, 6, the active state's label the
                  assignment's permutation instead of the largest weight of its moved unit vector, which can
                  send two states to one label at a near 50/50 mixing - the engine twin of step 3's
                  do_diabatic_state_reordering 5 / 52


            * **dyn_params["MK_alpha"]** ( double ): Munkres-Kuhn alpha
                (selects the range of orbitals included in reordering) [default: 0.0]


            * **dyn_params["state_tracking_gap_max"]** ( double ): the largest energy gap [a.u.] a state-tracking
                relabel may cross (the relabel routes 1, 2, 21, 22, 4 and the label twins -12, 52, 62): a relabel is
                a crossing inside the step and nearly degenerate, one across a wider gap means the time overlap does
                not describe the states the energies belong to and the step is refused (check_relabel_gap) - MK_alpha
                only damps such a pairing's cost, it cannot refuse it when the diagonal overlaps vanish; 0 refuses
                every relabel [default: 0.5 eV = 0.018375]


            * **dyn_params["MK_verbosity"]** ( double ): Munkres-Kuhn verbosity:

                - 0: no extra output [ default ]
                - 1: print details for debugging


            * **dyn_params["MK_scaling_function"]** ( int ): energy-aware scaling of the
                Munkres-Kuhn / Hungarian cost matrix, |S_ij|^2 * f(dE_ij) with dE_ij = E_i - E_j:

                - 0: f = exp(-(MK_alpha * dE_ij)^2) [ default ]
                - 1: f = exp(-MK_alpha * |dE_ij|)
                - 2: f = exp(-MK_alpha * max(dE_ij, 0))
                - -1: f = 1 (no scaling)


            * **dyn_params["convergence"]** ( int ):  A swtich for stochastic reordering algorithm 3 (and variants)
                to choose what happens when an acceptable permutation isn't generated in the set number of attempts:

                - 0: returns the identity permutation (does not require convergence) [ default ]
                - 1: exits and prints an error (requires convergence)


            * **dyn_params["max_number_attempts"]** ( int ): The maximum number of hops that an be
                attempted before either choosing the identity or exiting in stochastic reordering algorithm 3 (and variants).
                Default: 100


            * **dyn_params["min_probability_reordering"]** ( double ): The probability threshold for stochastic
                state reordering algorithm. If a probability for a multi-state stransition is below this value,
                it will be disregarded and set to 0
                The rest of the probabilities will be renormalized
                Default: 0.0


            ///===============================================================================
            ///================= Surface hopping: proposal, acceptance =======================
            ///===============================================================================

            * **dyn_params["tsh_method"]** ( int ): Surface hop proposal methodology:

                - [-1]: adiabatic dynamics, no hops [ default ]
                - 0: Fewest Switches Surface Hopping (FSSH)
                - 1: Global Flux Surface Hopping (GFSH)
                - 2: Markov-State Surface Hopping (MSSH)
                - 3: Landau-Zener (LZ) options
                - 4: Zhu-Nakamura (ZN) options
                - 5: DISH (in the hopping basis of rep_sh - the adiabatic states under 1, the Lowdin diabatic states under 0)
                - 6: MASH
                - 7: FSSH2
                - 8: FSSH3
                - 9: GFSH (original)


            * **dyn_params["hop_acceptance_algo"]** ( int ): Options to control the acceptance of the proposed hops:

                - 0: accept all proposed hops  [ default ]

                - 10: based on adiabatic energy - accept only those hops that can obey the energy conservation with
                    adiabatic potential energies
                - 11: based on diabatic energy - same as 10, but we use diabatic potential energies

                - 20: based on derivative coupling vectors - accept only those hops that can obey the energy conservation
                    by rescaling nuclear velocities along the directions of derivative couplings for the quantum nuclear DOFs
                - 21: based on difference of state-specific forces - same as 20, but the rescaling is done along the vector
                    parallel to the difference of adiabatic forces on initial and target states

                - 31: accept hops with the probability taken from the quantum Boltzmann distribution
                - 32: accept hops with the probability taken from the classical Maxwell-Boltzmann distribution
                - 33: accept hops with the probability taken from the updated quantum Boltzmann distribution (experimental)

                - 40: based on possibility to conserve energy using tcnbra_ekin variables (for TC-NBRA)


            * **dyn_params["momenta_rescaling_algo"]** ( int ): Options to control nuclear momenta changes upon successful
                or frustrated hops.

                - 0: don't rescale [ default ]

                - 100: based on adiabatic energy, don't reverse on frustrated hops
                - 101: based on adiabatic energy, reverse on frustrated hops
                - 110: based on diabatic energy, don't reverse on frustrated hops
                - 111: based on diabatic energy, reverse on frustrated hops

                - 200: along derivative coupling vectors, don't reverse on frustrated hops
                - 201: along derivative coupling vectors, reverse on frustrated hops
                - 210: along difference of state-specific forces, don't reverse on frustrated hops
                - 211: along difference of state-specific forces, reverse on frustrated hops

                - 40: does not rescale velocities, but rescales  tcnbra_ekin variables


            * **dyn_params["use_Jasper_Truhlar_criterion"]** ( int ): A flag to turn on/off the Jasper-Truhlar criterion
                for reversal of velocities on frustrated hops. According to: Jasper, A. W.; Truhlar, D. G. Chem. Phys. Lett.
                2003, 369, 60− 67

                - 0: don't use this criterion (naive handling)
                - 1: use it [ default ] - the velocities are reversed along the direction d_{a,j} if
                    a) (F_a * d_{a,j}) * (F_j * d_{a,j}) < 0 and b) (v * d_{a,j}) * (F_j * d_{a,j}) < 0
                    where a - is the active state index;  Only in effect, if `momenta_rescaling_algo == 201`


            * **dyn_params["use_boltz_factor"]** ( int ): A flag to scale the proposed hopping probabilities by the
                Boltzmann factor. This is needed for the libra_py/workflows/nbra calculations, where the hop proposal
                probability also includes the factor to account for the hop acceptance probabilities

                - 0: don't scale [ default ]
                - 1: do scale


            //=========== FSSH2 options ==========

            * **dyn_params["fssh2_revision"]** ( int ): Whether to use the revised FSSH2

                - 0: use the FSSH2 as it was formulated in the original paper [ default ]
                - 1: apply the revised version


            //=========== FSSH3 options ==========

            * **dyn_params["fssh3_size_option"]** ( int ): The size of the vectorized density matrix in equations
                to determine hopping probabilites/fluxes

                - 0: N elements - only populations; the matrices are overdetermined [ default - the live proposal ]
                - 1: N^2 elements - first N elements are populations, then Re and Im parts of upper-triangular coherences
                         that is rho_{0,1}, rho_{0,2}, ... rho_{0,N-1}, rho_{1,2}, ... rho_{1,N-1}, ... rho_{N-2,N-1}
                         (the uncalled hopping_probabilities_fssh3_dev alone - refused with tsh_method 8)


            * **dyn_params["fssh3_approach_option"]** ( int ): The approach to determine the hopping probabilities

                - 0: based on master equation, rho(t+dt) = J * rho(t);  J matrix contains hopping probabilities directly  [ defualt ]
                - 1: based on kinetic approach, drho/dt = J * rho; J matrix contains fluxes
                - 2: the kinetic approach with the banded initial guess of the rate matrix in run_opt


            * **dyn_params["fssh3_decomp_option"]** ( int ): The matrix decomposition method for solving the least-squares problem,
                read by the uncalled hopping_probabilities_fssh3_dev alone - the live proposal fits the rate matrix by
                run_opt's gradient descent and has no decomposition step, so the value is inert under tsh_method 8

                - 0: bdcSvd
                - 1: fullPivLu
                - 2: fullPivHouseholderQr
                - 3: completeOrthogonalDecomposition [ default ]

            * **dyn_params["fssh3_dt"]** ( double ): The time-step of the optimization procedure in the FSSH3 calculations
                Default: 0.001 a.u.


            * **dyn_params["fssh3_max_steps"]** ( int ): The maximal number of steps in the FSSH3 optimization step
                Default: 1000


            * **dyn_params["fssh3_err_tol"]** ( double ): FSSH3 error tolerance
                Default: 1e-7

            //=========== QTSH options ==========

            * **dyn_params["use_qtsh"]** ( int ): Whether to use QTSH

                - 0: don't apply [ default ]
                - 1: use it

            * **dyn_params["qtsh_force_option"]** ( int ): Nonclassical force options in the adiabatic QTSH

                - 0: Considering only the first-order force, i.e., off-diagonal Ehrenfest force
                - 1: The whole force including the second-order term is used [default]


            //=========== KC-RPMD options ==========

            * **dyn_params["use_kcrpmd"]** ( int ): Whether to use KC-RPMD

                - 0: don't apply [ default ]
                - 1: use it


            ///===============================================================================
            ///================= Decoherence options =========================================
            ///===============================================================================


            * **dyn_params["decoherence_algo"]** ( int ): Selector of the method to incorporate decoherence.

                - [-1]: no decoherence [ default ]
                - 0: SDM and alike (in the hopping basis of rep_sh - the Lowdin diabatic variable, lists and rates under 0)
                - 1: instantaneous decoherence options (ID-S, ID-A, ID-C)
                - 2: AFSSH - refused: its application apply_afssh is commented out upstream (2022-11-07)
                     and nothing else dispatches on 2
                - 3: BCSH of Linjun Wang (in the hopping basis of rep_sh - the Lowdin diabatic variable, lists and rates under 0)
                - 4: MF-SD of Bedard-Hearn, Larsen, Schwartz (in the hopping basis of rep_sh - the Lowdin diabatic variable, lists and rates under 0) - the
                     diabatic collapse rescales the momentum isotropically, as the diabatic hop rescaling does
                - 5: SHXF of Min
                - 6: MQCXF
                - 7: DISH, rev2023 (in the hopping basis of rep_sh - the Lowdin diabatic variable, lists and rates under 0)
                - 8: the instantaneous decoherence in the diabatic basis - for the diabatic hopping (rep_sh 0): the
                     variants of 1 on the diabatic state lists, the collapses and projections on the Lowdin diabatic
                     state (the plain diabatic state for an identity metric), written through into the propagated
                     adiabatic variable under rep_tdse 1 / 3 - 1 is its adiabatic twin for rep_sh 1 (sanity_check
                     pairs them)


            * **dyn_params["sdm_norm_tolerance"]** ( double ): Corresponds to the "tol" parameter in the sdm function.
                It controls how much the norm of the old state can be larger than 1.0  before the code stops
                with the error message [ default : 0.0 ]

                Note: only matters if decoherence_algo == 0


            * **dyn_params["dish_decoherence_event_option"]** ( int ):  Selects the how to sample decoherence
                events in the DISH. Note: only matters if dyn_params["tsh_method"] == 5

                - 0: compare the coherence time counter with the decoherence time (simplified DISH)
                - 1: compare the coherence time counter with a time drawn anew at every step from the exponential
                    distribution with the parameter lambda = 1/decoherence time. A state alone then has its event after
                    about sqrt(pi * decoherence time * dt / 2) on average - sooner than the decoherence time and
                    dependent on the time step, not the Poisson statistics the original DISH meant (the option 2 gives
                    those) [ default ]
                - 2: events without a memory: whatever its counter says, a state has an event in a step with the
                    probability that dyn_params["dish_decoherence_event_probability"] selects, and at most one state
                    of a trajectory has one (probabilities that sum to more than 1 are scaled down together)
                - 21: events without a memory as with 2, but every state draws on its own, and all states with an
                    event in a step are handled in that step one after another, in a random order
                - 22: a number kept per state: it is drawn from the exponential distribution of mean 1 and every step
                    uses up dt/decoherence time of it, also while the state waits. A state with nothing left of its
                    number has its event - one state of a trajectory in a step - and its new number is added to what
                    the old one went below zero by. A state's events come at the rate 1/decoherence time at any time
                    step, as long as the states of a trajectory ask for less than one event a step


            * **dyn_params["dish_decoherence_event_probability"]** ( int ): The probability of a decoherence event of
                a state in one time step, read by the options 2 and 21 of dyn_params["dish_decoherence_event_option"]

                - 0: dt/decoherence time - the mean time between the events of a state is its decoherence time, and
                    the chance of no event over a time T is that of a rate higher by about the factor
                    1 + dt/(2 decoherence time)
                - 1: 1 - exp(-dt/decoherence time) - the chance of no event of a state over a time T is
                    exp(-T/decoherence time) at any time step [ default ]


            * **dyn_params["decoherence_times_type"]** ( int ): Type of dephasing times/rates calculation:

                - -1: set all dephasing rates to zero [ default ]
                - 0: use the rates read out from the input
                - 1: use the energy-based decoherence method (EDC)
                - 2: Schwartz - mean-field Force-based decoherence with `schwartz_decoherence_inv_alpha`
                     (under rep_tdse 2 / 3 the mean-field force comes from the density matrix)
                - 3: Schwartz - pair-wise-based decoherences 
                - 4: Schwartz - mean-field Force-based decoherence with `schwartz_interaction_width`
                     (under rep_tdse 2 / 3 from the density matrix as well) - both Schwartz-1 forms (2 and 4) compare
                     the state forces with the mean-field force without the derivative-coupling term for the
                     bare-energy integrators (0-2, 9-12, 19) and with it otherwise, as ehrenfest_force_option 1 / 0
                - 5: Gu-Franco (|rho_ij| sqrt(4 lambda kB T) - under rep_tdse 2 / 3 read from the density matrix)
                     needs reorg_energy > 0 (lambda, no physical default) and Temperature > 0 (T), refused otherwise

                With isNBRA == 1 and ntraj > 1 options 2 and 4 are rejected -
                Schwartz 1 builds per-trajectory mean-field forces on the single
                shared child - use 1 (EDC, the NBRA convention) or 0


            * **dyn_params["schwartz_decoherence_inv_alpha"]** ( MATRIX(ndof, 1) ): a matrix of 1/alpha - the parameters
                used in GWP in computing decoherence rates [ default: NULL ]


            * **dyn_params["schwartz_interaction_width"]** ( MATRIX(ndof, 1) ): the parameters for the spatial extent
                of NAC in computing decoherence rates [ default: NULL ]


            * **dyn_params["reorg_energy"]** ( double ): reorganization energy of the bath - the lambda of the Gu-Franco
                rates (decoherence_times_type 5), which refuse a non-positive value, no physical default
                [ units: Ha, default: 0.0 Ha ]


            * **dyn_params["decoherence_C_param"]** ( double ): An empirical parameter used in the EDC method [ default: 1.0 Ha]


            * **dyn_params["decoherence_eps_param"]** ( double ): An empirical parameter used in the EDC method [ default: 0.1 Ha]


            * **dyn_params["dephasing_informed"]** ( int ): A flag to apply the dephasing-informed approach of Sifain et al.
                to correct dephasing times:

                - 0: don't apply [ default ]
                - 1: use it, will need also the `ave_gaps` input


            * **dyn_params["instantaneous_decoherence_variant"]** ( int ): Option to control the instantaneous
                decoherence methodology, used with decoherence_algo == 1 (every variant) and 8 (the diabatic
                chain, the variants 0, 1 and 2 alone - 3 and 4 are refused with it)

                - 0: ID-S
                - 1: ID-A [default] - if the proposed hop is not successful, we project back to the initial state
                                      if the proposed hop is accepted - we project onto that state
                - 2: ID-C - consistent ID - an experimental algorithm
                - 3: ID-A, new: if the proposed hop is not successful, we project out the proposed states
                                if the proposed hop is accepted - we project onto that state
                - 4: ID-F, new: if the proposed hop is not successful, we project out the proposed states
                                but we don't do anything if the hop is successful


            * **dyn_params["collapse_option"]** ( int ): How to collapse wavefunction amplitudes in the decoherence schemes -
                every amplitude collapse takes it (the instantaneous decoherence, DISH, DISH rev2023, BCSH, MF-SD, SHXF / MQCXF
                and the diabatic twins), the density forms carry no phase; a collapse leaves a global phase per trajectory, so
                the option moves the saved amplitudes' phase and no observable:

                - 0: by rescaling the magnitude of the amplitude vector elements, but preserving "phase" [ default ]
                - 1: by resetting the amplitudes to 1.0+0.0j. This option changes phase


            * **dyn_params["decoherence_rates"]** ( MATRIX(ntates, nstates) ): the matrix of dephasing rates [ units: a.u. of time ^-1 ]


            * **dyn_params["ave_gaps"]** ( MATRIX(ntates, nstates) ): A matrix that contains the averaged
                moduli of the energy gaps: E_ij = <|E_i - E_j|>.  It is needed when dephasing_informed option is used


            * **dyn_params["wp_width"]** ( MATRIX(ndof, 1) ): Widths of all DOFs for Gaussian function as an
                approximation to adiabatic wave packets. According to the choice of the Gaussian width approximation,
                this parameter has different meanings:

                - A constant width in the fixed-width approximation, that is, `use_td_width == 0`
                - The initial width in the free-particle Gaussian wave packet approximation, that is, `use_td_width == 1`
                - The interaction width in the Schwarz scheme, that is, `use_td_width == 2`
                - No influence on the dynamics since the width will be determined by internal variables in the Subotnik scheme,
                    that is, `use_td_width == 3`

                Only used with independent-trajectory XF methods, that is, `decoherence_algo == 5 or 6`


            * **dyn_params["wp_v"]** ( MATRIX(ndof,1) ): The velocity of Gaussian wave packet in the free-particle Gaussian
                approximation, that is, `use_td_width == 1` Only used with independent-trajectory XF methods, that is,
                with `decoherence_algo == 5 or 6`


            * **dyn_params["coherence_threshold"]** ( double ): A population threshold for creating/destroying auxiliary
                trajectories. [ default: 0.01 ]. Only used with independent-trajectory XF methods, that is, with
                `decoherence_algo == 5 or 6`


            * **dyn_params["e_mask"]** ( double ): The masking parameter for computing nabla phase vectors. [ default: 0.0001 Ha ]
                Only used with the MQCXF method, that is, `decoherence_algo == 5`


            * **dyn_params["use_xf_force"]** (int): Whether to use the decoherence force in MQCXF.
                The corresponding electronic propagation is adjusted for the energy conservation.
                Only used with `decoherence_algo == 6`

                - 0: don't use it, so for XF-methods this is only Ehrenfest-like force; EhXF [ default ]
                - 1: The whole force including the XF-correction; MQCXF


            * **dyn_params["project_out_aux"]** (int): Whether to project out the density on an auxiliary
                trajectory when its motion is classically forbidden. Only used with independent-trajectory XF methods,
                that is, `decoherence_algo == 5 or 6`

                - 0: don't [default]
                - 1: do


            * **dyn_params["tp_algo"]** (int): Turning-point algorithm for auxiliary trajectories
                Only used with independent-trajectory XF methods, that is, `decoherence_algo == 5 or 6`

               - 0: no treatment of a turning point
               - 1: collapse to the active state [default]
               - 2: fix auxiliary positions of adiabatic states except for the active state
               - 3: keep auxiliary momenta of adiabatic states except for the active state


            * **dyn_params["use_td_width"]** (int): Whether to use the td Gaussian width for the nuclear
                wave packet approximation. This option can be considered when it comes to unbounded systems.
                This approximation is based on a nuclear wave packet on a free surface:
                \\sigma_x(t)=\\sqrt[\\sigma_x(0)^2 + (wp_v * t)^2]
                Only used with independent-trajectory XF methods, that is, `decoherence_algo == 5 or 6`

                - 0: no td width; use the fixed-width Gaussian approximation [ default ]
                - 1: the td Gaussian width from a free particle Gaussian wave packet, \\sigma(t)=\\sqrt[\\sigma(0)^2 + (wp_v * t)^2]
                - 2: the Schwarz scheme where the width depends on the instantaneous de Broglie
                     wavelength, \\sigma(t)^(-2) = [\\sigma(0)^2 * P/ (4 * PI) ]^2
                - 3: the Subotnik scheme where the width is given as a sum of pairwise widths depending on the auxiliary
                     variables, \\sigma_ij(t)^2 = |R_i - R_j| / |P_i - P_j|

            ///===============================================================================
            ///================= NBRA options =========================================
            ///===============================================================================

            * **dyn_params["direct_init"]** (int): 0 is the only accepted value - the key is read since 2023 and
                used nowhere, so generic_recipe and the RPI patch dynamics refuse any other value [ default: 0 ]

            * **dyn_params["isNBRA"]** (int): A flag for NBRA calculations. Since in NBRA, the Hamiltonian is
              the same for all the trajectories we can only compute the Hamiltonian related properties once for one
              trajectory and increase the speed of calculations. If we set the value to 1 it will consider the NBRA
              type calculations and other integers the Hamiltonian related properties are computed for all trajectories.

              - 0: no NBRA - Hamiltonians for all trajectories are computed explicitly [ default ]
              - 1: the NBRA is involved - the calculations of the Hamiltonian are conducted for only 1 trajectory,
                   and re-used by all other SH trajectories.

              With ntraj > 1 this admits only the file-based-NBRA parameter
              island: force_method 0, nac_update_method 0 or 2, and
              decoherence_times_type other than 2 or 4 - plus the
              state-enforced live-force peninsula (force_method 1 +
              enforce_state_following 1 + momenta_rescaling_algo 0 +
              ensemble 0, classical-path on-the-fly NBRA). Off-island
              combinations need per-trajectory quantities the shared child
              cannot supply and are rejected at the head of
              update_Hamiltonian_variables


            ///===============================================================================
            ///================= Entanglement of trajectories ================================
            ///===============================================================================

            * **dyn_params["entanglement_opt"]** ( int ): A selector of a method to couple the trajectories in this ensemble:

                - 0: no coupling across trajectories [ default ]
                - 1: ETHD
                - 2: ETHD3 (experimental)
                - 22: another flavor of ETHD3 (experimental)
                (no RPMD coupling exists - the former 3 named no code)


            * **dyn_params["ETHD3_alpha"]** ( double ): Gaussian exponents that dresses up the trajectories in the ETHD3 method
                in the coordinate space, that is   ~exp(-alpha*(R-R0)^2 ) [ default: 0.0 ]


            * **dyn_params["ETHD3_beta"]** ( double ): Gaussian exponents that dresses up the trajectories in the ETHD3 method
                in the coordinate space, that is   ~exp(-alpha*(P-P0)^2 ) [ default: 0.0 ]


            ///===============================================================================
            ///================= QTAG parameters =============================================
            ///===============================================================================

            * **dyn_params["qtag_pot_approx_method"]** ( int ): How to approximate the Hamiltonian matrix elements
              for trajectories that belong to different (or same) surfaces

                - 0 : BAT [ default ]
                - 1 : LHA
                - 2 : LHAe
                - 3 : BATe

            ///===============================================================================
            ///================= Bath, Constraints, and Dynamical controls ===================
            ///===============================================================================

            * **dyn_params["Temperature"]** ( double ): Temperature of the system, read also in NVE runs by
                the Boltzmann hop acceptances (hop_acceptance_algo 31 / 32), the Boltzmann scaling of the
                proposals (use_boltz_factor), the KC-RPMD forces and the Gu-Franco rates (decoherence_times_type 5)
                - must not be negative, and 0 K is refused by the KC-RPMD forces (force_method 4, use_kcrpmd 1),
                the acceptance 32 and the Gu-Franco rates, which have no zero-temperature limit
                [ units: K, default: 300 K ]


            * **dyn_params["ensemble"]** ( int ): Which ensemble to use in the dynamics.

                - 0: NVE [ default ]
                - 1: NVT


            * **dyn_params["thermostat_params"]** ( dict ): Parameters controlling the thermostat,
                only relevant for `ensemble = 1`  [ default: {} ]


            * **dyn_params["thermostat_dofs"]** ( list of ints ): Thermostat DOFs
                This list contains the indices of nuclear DOFs which shall be coupled to a thermostat directly.
                [ default: [] ]


            * **dyn_params["quantum_dofs"]** ( list of ints ): Quantum-classical partitioning
                This list of integers contains the indices of nuclear DOFs which chall be treated "quantum-mechanically", well
                including with TSH that is. These DOFs will determine the velocity-rescaling-based acceptance of the hops,
                and these DOFs will be rescaled when the transition is accepted
                [ default: all DOFs ]

                Note: this default is different from the C++ default, where we just use [0]


            * **dyn_params["constrained_dofs"]** ( list of ints ):  Constrained DOFs
                This list of integers contains the indices of the nuclear DOFs to be constrained - their momenta will be constantly
                reset to zero, so the corresponding coordinates will stay fixed
                [ default: [] ]


            * **dyn_params["dt"]** ( double ): the nuclear and electronic integration
                timesteps [ units: a.u. of time, default: 41.0 a.u. = 1 fs ]


            * **dyn_params["num_electronic_substeps"]** ( int ): the number of electronic integration substeps per
                a nuclear step, such that dt_el = dt_nucl / num_electronic_substeps

            * **dyn_params["electronic_integrator"]** ( int ): the method for electronic TD-SE integration:

              rep_tdse = 0 (diabatic): 1** - with NBRA. The diabatic basis needs no reprojection (the coupling sits
              in Hvib_dia itself), so the adiabatic variants that differ only by the T dressing coincide here - a
              metric that moves within the step takes the Lowdin-frame form of every step (propagate_electronic_lowdin),
              an electronic substep its own share of that move

                -1              - No propagation

                 0              - Lowdin exp_ with 2-point Hvib_dia
                 1              - based on QTAG propagator
                 2              - based on modified QTAG propagator (Z at two times): the amplitudes follow the
                                  eigenvectors of ham_dia - no transfer between its eigenstates, the solver's sign
                                  of each eigenvector enters the diabatic amplitudes, Hvib_dia's NAC is not read
                 3              - non-Hermitian integrator with 2-point Hvib_dia: exp(-i S^-1 Hvib_dia dt)
                 4, 5, 6        - the same 2-point step as 3 (the adiabatic 4 / 5 / 6 differ by the T dressing only)
                 7, 8           - split 2-point: exp(old half), exp(new half), the metric moving half-way in each
                 9              - 2-point Hvib_dia with the second Magnus term: exp(-i (A + B) dt/2 + (dt^2/12) [A, B]),
                                  A the old and B the new S^-1 Hvib_dia - for Hvib_dia linear in the step 0 and 3-6 have
                                  the error constant -1/12 and 7, 8 have +1/24, this one neither
                10              - crude splitting by rotations: old half, new half
                11              - symmetric splitting by rotations: old quarter, new half, old quarter
                12, 14, 15      - 2-point Hvib_dia by rotations (the adiabatic 12 / 14 / 15 coincide here)
                13              - 1-point Hvib_dia (the old Hamiltonian) by rotations
                19              - same as 9, but with rotations
              The variants by rotations (10-15, 19) split the pairwise couplings of Hvib_dia - a symmetric splitting,
              second order in |coupling| dt / hbar. A diabatic Hamiltonian carries its couplings off the diagonal, so
              they follow their exp_ partners only while |coupling| dt / hbar << 1: at 0.24 rad a step the populations
              are off by 0.7 within 2e4 steps where 9 is off by 0.01 (in the adiabatic representation the propagated
              matrix is nearly diagonal and the twins agree to 1e-4)

              Any other value is refused by sanity_check - it would leave the amplitudes untouched

              rep_tdse = 1 (adiabatic):  1** - with NBRA

                -1              -  No propagation

                 0              -  ld, with crude splitting,  with exp_  [ default ]
                 1              -  ld, with symmetric splitting, with exp_
                 2              -  ld, original, with exp_
                 3              -  1-point, Hvib integration, with exp_
                 4              -  2-points, Hvib integration, with exp_ (undressed average - loses the coupling at
                                   eigenvector flips, averages two labellings at a step that relabels states)
                 5              -  2-points, Hvib integration with the new point T-dressed, with exp_
                 6              -  same as 4, but without projection matrices (T_new = I) - refused at a step whose
                                   projector moves a label
                 7              -  split 2-point Hvib: exp(old half), T-dressed exp(new half), one reprojection
                 8              -  the same propagator as 7
                 9              -  ld, original with the second Magnus term: exp(-i (A + B) dt/2 + (dt^2/12) [A, B]), A the
                                   old and B the new Hamiltonian in the old frame - for H linear in the step 2 has the
                                   error constant -1/12 and 0 has +1/24, this one neither
              The projector family must match the integrator family (enforced by sanity_check):
              0-2, 9 and 10-12, 19 need a rotation projector (state_tracking_algo -1/5/6 or their label twins
              -12/52/62), 3-8 and 13-15 a relabel projector (state_tracking_algo 0/1/2/21/22). The +100 variants
              (100-115) share the classification and pin the child Hamiltonian.

                10              -  same as 0, but with rotations
                11              -  same as 1, but with rotations
                12              -  same as 2, but with rotations
                13              -  same as 3, but with rotations
                14              -  same as 4, but with rotations (the same at flips and relabels)
                15              -  same as 5, but with rotations
                19              -  same as 9, but with rotations

              rep_tdse = 2 ( diabatic, density matrix formalism): 1** - with NBRA

                 0              -  mid-point Hvib with the second-point correction of Hvib
                 9              -  same as 0 with the second Magnus term (i dt/12) (A S^-1 B - B S^-1 A) in the mid-point
                                   Hamiltonian

              rep_tdse = 3 ( adiabatic, density matrix formalism): 1** - with NBRA

                 0              -  the twin of the amplitude integrator 0: rho -> U rho U^H with its two half
                                   exponentials around the relabel
                 1              -  the twin of the amplitude integrator 1 (the symmetric splitting B T A T^H B on rho)

                10              -  the twin of the amplitude integrator 10 (the rotation propagator on the columns of rho)
                11              -  the twin of the amplitude integrator 11 (the symmetric splitting with rotations)
                 9              -  same as 0 with the second Magnus term (i dt/12) [A, B] in the mid-point Hamiltonian
                19              -  same as 9, but with rotations of the Liouvillian - not the twin of the amplitude
                                   19, the trace kept to the rotation sequence's own error
                20              -  Zhu Liouvillian - a scheme of its own, not a twin: the coherence phases driven by
                                   sqrt(E_tot - E_i) with the total energy of the active state (TSH runs only)


            * **dyn_params["ampl_transformation_method"]** (int): Whether transform the amplitudes by the T
              transformation matrix:

              - 0: do not transform by the T matrix (naive, but potentially correct approach): the switch that
                assume_always_consistent 1 is, with its rules
              - 1: do transform it (as in LD, but maybe not needed if we directly transform basis)


            * **dyn_params["assume_always_consistent"]** (int): If set to True (1), we will force the reprojection matrix
              T_new to be the identity matrix. This effectively removes basis-reprojection (local diabatization) approach
              and turns on the "naive" approach where no trivial crossings exist - a step whose projector moves a
              label is refused. ampl_transformation_method 0 is the same switch.

              - 0: No - we do want to use the LD approaches by default. [ default]
              - 1: Yes - with couplings computed along the run (nac_update_method 1 or 2) set
                do_nac_phase_correction 1: do_phase_correction does not reach the amplitudes, and an eigenvector
                that switches its sign makes the population transfer through that passage wrong


            * **dyn_params["thermally_corrected_nbra"]** (int): Flag setting to use the thermal correction to NBRA:

              - 0: No [default]
              - 1: Yes, rescale NACs


            * **dyn_params["hop_force_refresh"]** (int): after a change of the active state (an accepted hop, a
              relabel at a crossing), call the model back at the same geometry for the force of the new active state
              - for models that hand over the force of their active state alone (the on-the-fly drivers under
              force_source "active_state"), whose new state's row is NaN then (the sentinel of a row not handed
              over - a zero force is a force) and whose next half kick would otherwise run force-free. The model
              receives params["force_refresh"] = {trajectory: new state} and returns the forces, only its
              d1ham_adi is ingested. compute_dynamics owns both call-backs: a relabel's before the second half
              kick of its step, a hop's after the hops of the step. Needs force_method 1, rep_sh 1 and isNBRA 0:

              - 0: No [default]
              - 1: Yes


            * **dyn_params["total_energy"]** (double): Total energy of the system - should be set according to the
              initial condition of the experiment. Used by the nbra rescaling approach (experimental method) [ units: a.u. ]
              [Default = 0.01 a.u.]


            * **dyn_params["tcnbra_nu_therm"]** (double): Frequency of the auxiliary thermostats in the TC-NBRA method
              [Default = 0.001]


            * **dyn_params["tcnbra_nhc_size"]** (int): Length of the auxiliary NHC thermostat in the TC-NBRA method [units: unitless]
              [Default = 1]


            * **dyn_params["tcnbra_do_nac_scaling"]** (int): Whether to rescale NACs to reflect the fact that the
              instantaneous velocities may be different from those in the ground state sampling. This would rescale off-diagonal
              elements of NAC, Hvib, and time-overlap matrices. Does not rescale derivative coupling vectors cause the chances
              are - they won't be used in NBRA or if they are used, it is not NBRA anymore.

              - 0: - do not rescale NACs etc.
              - 1: - do rescale them [ default ]

            ///===============================================================================
            ///================= Variables specific to Python version: saving ================
            ///===============================================================================


            * **dyn_params["nsteps"]** ( int ): the number of the dynamical steps to do [ default: 1 ]


            * **dyn_params["nprint"]** ( int ): the number of steps in between data saves [ default: 1 ]


            * **dyn_params["print_params"]** ( int ): what to report about the simulation
                parameters at the start of the run:

                - 0: nothing [ default ]
                - 1: a curated settings block to stdout + the full parameter dictionaries
                    dumped to {prefix}/simulation-params.json
                - 2: additionally the full dyn_params echoed to stdout


            * **dyn_params["prefix"]** ( string ): the name of the folder to be created by this function.
                All the data files will be created in that folder [ default: "out" ]


            * **dyn_params["hdf5_output_level"]** ( int ): controls what info to save into HDF5 files (as we run)

                - -1: all returned values are None [ default ]
                - 0: also, all return values are none
                - 1: 1-D info - Relevant variables to request to save: ["timestep", "time", "Ekin_ave", "Epot_ave", "Etot_ave",
                    "Etherm", "E_NHC", "dEkin_ave", "dEpot_ave", "dEtot_ave", "tcnbra_thermostat_energy", "tcnbra_ekin", "ekin_aux_var" ]
                - 2: 2-D info - Relevant variables to request to save: ["states", "states_dia", "se_pop_adi", "se_pop_dia",
                    "sh_pop_adi", "sh_pop_dia", "sh_pop_adi_TR", "sh_pop_dia_TR", "mash_pop_adi", "mash_pop_dia", 
                    "sqc_pop_adi", "sqc_pop_dia", "fssh3_average_errors"] - the active state of the representation
                    a run does not hop in (states_dia under rep_sh 1, states under rep_sh 0) is redrawn every step
                    from the density transformed with its diagonal set to the active-state indicator (Tempelaar
                    and Reichman 2018), so its changes are samples, not hops, and sh_pop_dia / sh_pop_adi count
                    those samples while sh_pop_dia_TR / sh_pop_adi_TR carry their expectation
                - 3: 3-D info - Relevant variables to request to save: [ "D_adi", "D_dia", "q", "p", "f", "Cadi", "Cdia", "coherence_adi", "coherence_dia", "q_mm", "p_mm",
                    "wp_width", "p_quant", "VP", "f_xf", "qtsh_f_nc" ]
                - 4: 4-D info - Relevant variables to request to save: ["hvib_adi", "hvib_dia", "St", "basis_transform", 
                    "projector", "q_aux", "p_aux", "nab_phase"]
                - 5: 5-D info - Relevat variables to request to save: ["dc1_adi"]


            * **dyn_params["mem_output_level"]** ( int ): controls what info to save into HDF5 files (all at the end)

                Same meaning and output as with hdf5_output_level, except all the variables are first stored in memory
                (while the calcs are running) and then they are written into the HDF5 file at the end of the calculations.
                This is a much faster version of hdf5 saver.


            * **dyn_params["txt_output_level"]** ( int ): controls what info to save into TXT files

                Same meaning and output as with hdf5_output_level, except all the variables are written as text files. [ default: -1 ]


            * **dyn_params["use_compression"]** ( int ): whether to use the compression when writing the info into HDF5 files

                - 0: don't use it [ default ]
                - 1: use the compression, with the level defined by the `compression_level` parameter. However,
                     we found that the compression slows down the processing significantly and sometimes
                     creates even larger files, so it is not recommended to use it

            * **dyn_params["compression_level"]** ( list of 3 ints ): the compression level for ints, doubles, and complex, respectively.
                The larger the value, the higher the compression. [ default: [0, 0, 0] ]


            * **dyn_params["progress_frequency"]** ( double ):  at what intervals print out some "progress" messages. For
                instance, if you have `nsteps = 100` and `progress_frequency = 0.1`, the code will notify you every 10 steps.
                Set it to 0 (or None) to disable the progress printout - e.g. for all but one of the parallel batches,
                which otherwise all repeat the same " step = " counts. [ default : 0.1 ]

                Note: this doesn't affect the frequency of the data saving to the file - at this point, we save the information for every
                timestep


            * **dyn_params["properties_to_save"]** ( list of string ): describes what properties to save to the HDF5 files. Note that
                if some properties are not listed in this variable, then they are not saved, even if `mem_output_level` suggests they may be
                saved. You need to BOTH set the appropriate `mem_output_level` AND `properties_to_save`

                A name no saver writes is refused (save.check_properties_to_save) - the legacy SH_pop, SH_pop_raw, D_adi_raw,
                D_dia_raw and Ekin_ave_qtsh with what replaces them, any other unknown name with the nearest known one.

                [ default: the list in the code below - the energies, states, the se / sh populations, D_adi, D_dia,
                           q, p, f, Cadi, Cdia, q_mm, p_mm, hvib_adi, hvib_dia, St, basis_transform, projector ]

            * **dyn_params["nfiles"]** ( int ): the number of Hamiltonian files a file-fed model holds, -1 for a model
                that computes its Hamiltonian. The endpoint of step i reads file icond + i + 1 and the interval start
                icond + i, so a run ends inside the window (nsteps <= nfiles - icond - 1) unless periodic_dynamics
                reuses it - one file reused periodically is a constant Hamiltonian [ default: -1 ]

            * **dyn_params["icond"]** ( int ): the file index the trajectory starts from [ default: 0 ]

            * **dyn_params["periodic_dynamics"]** ( int ): 1 = the loaded window is reused periodically (the file
                index wraps at nfiles, the seam carries a discontinuous Hamiltonian), 0 = a run past the window is
                refused [ default: 0 ]

        ham (nHamiltonian): object controlling Hamiltonian-related calculations

        compute_model ( PyObject ): the pointer to the Python function that performs the Hamiltonian calculations

        _model_params ( dictionary ): contains the selection of a model and the parameters
            for that model Hamiltonian

        rnd ( Random ): random numbers generator object


    Returns:
        None: saves the data to files
    """

    # Create copies of the input dynamical variables, so we could run several such
    # functions with the same input variables without worries that they will be altered
    # inside of each other
    #sys.exit(0)

    #model_params = dict(_model_params)
    model_params = copy.deepcopy(_model_params)
    dyn_params = dict(_dyn_params)

    nstates = model_params["nstates"]

    # Parameters and dimensions
    critical_params = []
    default_params = {}
    # ================= Computing Hamiltonian-related properties ====================
    default_params.update({"rep_tdse": 1, "ham_update_method": 1, "ham_transform_method": 1,
                           "rep_sh": 1, "rep_lz": 0, "rep_force": 1,
                           "force_method": 1, "enforce_state_following": 0, "enforced_state_index": 0,
                           "time_overlap_method": 0, "nac_update_method": 1, "nac_algo": 0,
                           "hvib_update_method": 1, "do_ssy": 0,
                           "do_phase_correction": 1, "phase_correction_tol": 1e-3,
                           "do_nac_phase_correction": 0,
                           "state_tracking_algo": -1, "MK_alpha": 0.0, "MK_verbosity": 0,
                           "state_tracking_gap_max": 0.5 / 27.211386245988,
                           "convergence": 0, "max_number_attempts": 100, "min_probability_reordering": 0.0,
                           "is_nbra": 0, "icond": 0, "nfiles": -1, "periodic_dynamics": 0, "thermally_corrected_nbra": 0,
                           "hop_force_refresh": 0, "total_energy": 0.01,
                           "tcnbra_nu_therm": 0.001, "tcnbra_nhc_size": 1, "tcnbra_do_nac_scaling": 1
                           })

    # ================= Surface hopping: proposal, acceptance =======================
    default_params.update({"tsh_method": -1, "hop_acceptance_algo": 0, "momenta_rescaling_algo": 0,
                           "use_Jasper_Truhlar_criterion": 1,
                           "use_boltz_factor": 0
                           })

    # ================= FSSH2 specific ====================
    default_params.update({"fssh2_revision": 0})

    # ================= FSSH3 specific ====================
    default_params.update({"fssh3_size_option": 0, "fssh3_approach_option": 0, "fssh3_decomp_option": 3,
                           "fssh3_dt": 0.001, "fssh3_max_steps": 1000, "fssh3_err_tol": 1e-7
                           })

    # ================= QTSH specific ====================
    default_params.update({"use_qtsh": 0, "qtsh_force_option": 1})

    # ================= KC-RPMD specific ====================
    default_params.update({"use_kcrpmd": 0})

    # ================= Decoherence options =========================================
    default_params.update(
        {
            "decoherence_algo": -1,
            "sdm_norm_tolerance": 0.0,
            "dish_decoherence_event_option": 1,
            "dish_decoherence_event_probability": 1,
            "decoherence_times_type": -1,
            "reorg_energy":0.0,
            "decoherence_C_param": 1.0,
            "decoherence_eps_param": 0.1,
            "dephasing_informed": 0,
            "instantaneous_decoherence_variant": 1,
            "collapse_option": 0,
            "decoherence_rates": MATRIX(
                nstates,
                nstates),
            "ave_gaps": MATRIX(
                nstates,
                nstates),
            "schwartz_decoherence_inv_alpha": MATRIX(
                dyn_var.ndof,
                1),
            "schwartz_interaction_width": MATRIX(
                dyn_var.ndof,
                1),
            "wp_width": MATRIX(
                dyn_var.ndof,
                1),
            "wp_v": MATRIX(
                dyn_var.ndof,
                1),
            "coherence_threshold": 0.01,
            "e_mask": 0.0001,
            "use_xf_force": 0,
            "project_out_aux": 1,
            "tp_algo": 1,
            "use_td_width": 0})

    # ================= Entanglement of trajectories ================================
    default_params.update({"entanglement_opt": 0, "ETHD3_alpha": 0.0, "ETHD3_beta": 0.0})

    # ================= Bath, Constraints, and Dynamical controls ===================
    default_params.update({"Temperature": 300.0, "ensemble": 0, "thermostat_params": {},
                           "quantum_dofs": None, "thermostat_dofs": [], "constrained_dofs": [],
                           "dt": 1.0 * units.fs2au, "num_electronic_substeps": 1,
                           "omp_num_threads": 1, "blas_num_threads": 1,
                           "electronic_integrator": 0
                           })

    # ================= Variables specific to Python version: saving ================
    default_params.update({"nsteps": 1,
                           "nprint": 1,
                           "print_params": 0,
                           "prefix": "out",
                           "prefix2": "out2",
                           "hdf5_output_level": -1,
                           "mem_output_level": -1,
                           "txt_output_level": -1,
                           "txt2_output_level": -1,
                           "use_compression": 0,
                           "compression_level": [0,
                                                 0,
                                                 0],
                           "progress_frequency": 0.1,
                           "properties_to_save": ["timestep",
                                                  "time",
                                                  "Ekin_ave",
                                                  "Epot_ave",
                                                  "Etot_ave",
                                                  "dEkin_ave",
                                                  "dEpot_ave",
                                                  "dEtot_ave",
                                                  "states",
                                                  "se_pop_adi",
                                                  "se_pop_dia",
                                                  "sh_pop_adi",
                                                  "D_adi",
                                                  "D_dia",
                                                  "q",
                                                  "p",
                                                  "f",
                                                  "Cadi",
                                                  "Cdia",
                                                  "q_mm",
                                                  "p_mm",
                                                  "hvib_adi",
                                                  "hvib_dia",
                                                  "St",
                                                  "basis_transform",
                                                  "projector"]})

    check_dyn_params_keys(dyn_params, set(default_params) | set(critical_params))
    comn.check_input(dyn_params, default_params, critical_params)

    # dm_dia is a derived quantity in the adiabatic representations, costing
    # two nadi x nadi matrix products per trajectory per step, and is consumed
    # only by diabatic-representation hopping/dynamics and the diabatic
    # observables among the requested outputs. Resolved HERE, after the
    # defaults merge - the default properties list itself carries diabatic
    # observables, so an earlier resolution against a user dict without
    # properties_to_save would skip dm_dia and save them as silent zeros
    if dyn_params.get("compute_dm_dia", -1) == -1:
        # Saved properties backed by dm_dia: D_dia directly -
        # se_pop_dia, coherence_dia and mash_pop_dia via compute_average_dm(0) -
        # sh_pop_adi_TR via compute_average_sh_pop_TR(1) - the transformed
        # populations read the OPPOSITE representation's density matrix
        dia_props = {"D_dia", "se_pop_dia", "coherence_dia",
                     "mash_pop_dia", "sqc_pop_dia", "sh_pop_adi_TR"}
        # the diabatic Ehrenfest / QTSH forces of the density-matrix representations read dm_dia too
        need = (dyn_params["rep_tdse"] in (0, 2)) or (dyn_params["rep_sh"] == 0) \
            or bool(dia_props.intersection(dyn_params["properties_to_save"])) \
            or (dyn_params["force_method"] in (2, 3) and dyn_params["rep_force"] == 0)
        dyn_params["compute_dm_dia"] = 1 if need else 0

    # the density-matrix representations propagate the density matrix alone - the amplitudes and the mapping
    # variables keep their t0 values: an explicit request for them is refused, the default list drops them
    if dyn_params["rep_tdse"] in (2, 3):
        frozen_props = ("Cadi", "Cdia", "q_mm", "p_mm")
        named = [k for k in dyn_params["properties_to_save"] if k in frozen_props]
        if named and "properties_to_save" in _dyn_params:
            raise ValueError(F"properties_to_save names {named}: the amplitudes are not propagated under rep_tdse = "
                             F"{dyn_params['rep_tdse']} (the density matrix is) - save D_adi / D_dia or the se_pop_* "
                             F"populations instead")
        if named:
            print(F"rep_tdse = {dyn_params['rep_tdse']}: {named} dropped from the default properties_to_save - the "
                  F"amplitudes are not propagated in the density-matrix representations")
            dyn_params["properties_to_save"] = [k for k in dyn_params["properties_to_save"] if k not in frozen_props]

    prefix = dyn_params["prefix"]
    prefix2 = dyn_params["prefix2"]
    rep_tdse = dyn_params["rep_tdse"]
    # rep_ham = dyn_params["rep_ham"]
    nsteps = dyn_params["nsteps"]
    nprint = int(dyn_params["nprint"])
    if nprint < 1:
        # ceil(nsteps/nprint) sizes every saver buffer and i/nprint indexes it
        raise ValueError(F"nprint = {nprint}: the save stride must be a positive integer")
    dt = dyn_params["dt"]
    phase_correction_tol = dyn_params["phase_correction_tol"]
    hdf5_output_level = dyn_params["hdf5_output_level"]
    mem_output_level = dyn_params["mem_output_level"]
    txt_output_level = dyn_params["txt_output_level"]
    txt2_output_level = dyn_params["txt2_output_level"]
    do_phase_correction = dyn_params["do_phase_correction"]
    state_tracking_algo = dyn_params["state_tracking_algo"]
    force_method = dyn_params["force_method"]
    properties_to_save = dyn_params["properties_to_save"]
    save.check_properties_to_save(properties_to_save)      # a name no saver writes is refused here, not allocated and left at zero
    use_compression = dyn_params["use_compression"]
    compression_level = dyn_params["compression_level"]
    ensemble = dyn_params["ensemble"]
    time_overlap_method = dyn_params["time_overlap_method"]
    decoherence_algo = dyn_params["decoherence_algo"]
    # accept either NBRA spelling and sync both (the C++ layer reads
    # isNBRA, the python layers is_nbra - isNBRA wins when both differ)
    is_nbra = _sync_nbra_flag(dyn_params)
    icond = dyn_params["icond"]    # Setting the initial geoemtry in the dynamics
    nfiles = dyn_params["nfiles"]  # The number of loaded Ham files
    periodic_dynamics = dyn_params["periodic_dynamics"]
    if periodic_dynamics not in (0, 1):
        raise ValueError(F"periodic_dynamics = {periodic_dynamics} has no branch (0 = the loaded window is read once, "
                         F"1 = reused periodically)")
    # the endpoint of step i reads file icond + i + 1 - the last one lies inside the loaded window
    if nfiles > 0 and not periodic_dynamics and icond + nsteps + 1 > nfiles:
        raise ValueError(F"the run reads file index {icond + nsteps} of the {nfiles} loaded files (the endpoint of step i "
                         F"is file icond + i + 1) - nsteps <= nfiles - icond - 1 = {nfiles - icond - 1}, or "
                         F"periodic_dynamics 1")
    tsh_method = dyn_params["tsh_method"]
    thermally_corrected_nbra = dyn_params["thermally_corrected_nbra"]
    total_energy = dyn_params["total_energy"]
    use_qtsh = dyn_params["use_qtsh"]
    qtsh_force_option = dyn_params["qtsh_force_option"]
    use_kcrpmd = dyn_params["use_kcrpmd"]

    states = intList()

    ndia = dyn_var.ndia  # Cdia.num_of_rows
    nadi = dyn_var.nadi  # Cadi.num_of_rows
    nnucl = dyn_var.ndof  # q.num_of_rows
    ntraj = dyn_var.ntraj  # q.num_of_cols

    if (dyn_params["quantum_dofs"] is None):
        dyn_params["quantum_dofs"] = list(range(nnucl))

    if dyn_params["print_params"] > 0:
        _print_simulation_params(dyn_params, nadi, dyn_var.ntraj, init_params, model_params)
        _dump_simulation_params(prefix, dyn_params, model_params, init_params, runner_params)
    if dyn_params["print_params"] > 1:
        for key in sorted(dyn_params.keys()):
            print(F"  {key} = {dyn_params[key]}")

    # Initialize savers
    #_savers = save.init_tsh_savers(dyn_params, model_params, nsteps, ntraj, nnucl, nadi, ndia)
    # the runner's own keys reach the _dyn_params.txt record (the plots read istep and nstates there)
    record_params = dict(dyn_params)
    if runner_params:
        record_params.update(runner_params)
    _savers = save.init_tsh_savers(record_params, model_params, math.ceil(nsteps / nprint), ntraj, nnucl, nadi, ndia)

    # Open and close the output files for further writing
    if _savers["txt_saver"] is not None:
        _savers["txt_saver"].save_data_txt(F"{prefix}", properties_to_save, "w", 0)

    if _savers["txt2_saver"] is not None:
        _savers["txt2_saver"].save_data_txt(F"{prefix2}", properties_to_save, "w", 0)

    # at the init call no interval has been propagated yet - timestep_st = icond
    # is the upcoming interval's start (consumed only by the nac_update_method 2
    # init path, where it is the correct file)
    model_params.update({"timestep": icond, "timestep_st": icond})

    if not ham_initialized:
        update_Hamiltonian_variables(restrict(dyn_params, ENGINE_KEYS), dyn_var, ham, ham, compute_model, model_params, 0)
        update_Hamiltonian_variables(restrict(dyn_params, ENGINE_KEYS), dyn_var, ham, ham, compute_model, model_params, 1)

    # the diabatic-representation hop proposals (tsh_method 3 with rep_lz 0/1,
    # tsh_method 4) detect crossings in ham_dia and index it by adiabatic
    # state: they need a populated, SQUARE diabatic Hamiltonian - from
    # compute_diabatic, or supplied as obj.ham_dia by an adiabatic-native model
    _tshm = dyn_params.get("tsh_method", -1)
    if (_tshm == 3 and dyn_params.get("rep_lz", 0) in (0, 1, 3)) or _tshm == 4:
        if ndia != nadi:
            raise ValueError(F"tsh_method = {_tshm} detects crossings in the diabatic "
                             F"Hamiltonian indexed by adiabatic state, which needs a square "
                             F"diabatic basis - here ndia = {ndia}, nadi = {nadi}")
        _H0 = ham.get_ham_dia(Py2Cpp_int([0, 0]))
        if np.abs(data_conv.MATRIX2nparray(_H0, complex)).max() == 0.0:
            raise ValueError(F"tsh_method = {_tshm} detects crossings in the diabatic "
                             F"Hamiltonian, but ham_dia is all-zero after the initial model "
                             F"call - supply obj.ham_dia from the model, or use rep_lz = 2 "
                             F"(adiabatic-only detection, tsh_method 3)")

    therm = ThermostatList()
    if ensemble == 1:
        for traj in range(ntraj):
            therm.append(Thermostat(dyn_params["thermostat_params"]))
            therm[traj].set_Nf_t(len(dyn_params["thermostat_dofs"]))
            therm[traj].init_nhc()

    # decoherence_algo 2 (A-FSSH) is refused by sanity_check - its application is commented out upstream, the
    # moments allocated here were never integrated
    #if decoherence_algo == 2:
    #    dyn_var.allocate_afssh()
    if decoherence_algo == 3:  # BCSH
        dyn_var.allocate_bcsh()
    elif decoherence_algo == 5:  # SHXF
        dyn_var.allocate_shxf()
    elif decoherence_algo == 6:  # MQCXF
        dyn_var.allocate_mqcxf()
    elif decoherence_algo == 9:  # simple decoherence
        dyn_var.allocate_simple_decoherence()

    if tsh_method == 5 or decoherence_algo == 7:  # DISH or DISH_rev2023
        dyn_var.allocate_dish()
    if tsh_method == 7 or tsh_method == 8 or tsh_method == 9:  # FSSH2 or FSSH3 or original GFSH
        dyn_var.allocate_fssh2()

    if thermally_corrected_nbra == 1:
        dyn_var.allocate_tcnbra()

    if use_qtsh == 1:  # QTSH
        dyn_var.allocate_qtsh()

    if use_kcrpmd == 1:  # KC-RPMD
        dyn_var.allocate_kcrpmd()

    # the previous-step cache: allocate only its read-set (aux_mode 1) -
    # a full mirror would also re-copy every allocated array on each
    # per-step copy_content (measured 1.1 s/step at a full-window shape)
    ham_aux = nHamiltonian(ham, 1)
    ham_aux.copy_content(ham);

    prms = dyn_control_params()
    prms.set_parameters(restrict(dyn_params, ENGINE_KEYS))

    # Copy diabatic-to-adiabatic basis transformation to the dynamical variable
    dyn_var.update_basis_transform(ham)

    # Re-derive the dependent electronic variables with the just-computed
    # Hamiltonian: with ham_update_method==2 the generic_recipe-level init ran
    # against a not-yet-computed ham (U = 0), leaving ampl_dia/dm_dia zero -
    # the first save (which happens before the first step) would record them.
    # The prev-dm snapshot (FSSH2/FSSH3/GFSH-orig - self-gated otherwise) must
    # be taken from these refreshed matrices.
    dyn_var.update_amplitudes(restrict(dyn_params, ENGINE_KEYS), ham)
    dyn_var.update_density_matrix(restrict(dyn_params, ENGINE_KEYS), ham, 1)
    dyn_var.save_curr_dm_into_prev()

    # Recompute the orthogonalized reprojection matrices, stored in
    # dyn_var.proj_adi this calculaitons used ham.children[i].time_overlap
    # matrix, updated in the previous step
    update_proj_adi(prms, dyn_var, ham, ham_aux)
    # the init projector spans the PREVIOUS interval (the supplied
    # time-overlap at icond is <t_-1|t_0>) - under transform 4 the call
    # above accumulated it into the frame, anchoring V one interval
    # early - re-anchor at t0 (the documented V(0) = I)
    if int(dyn_params.get("ham_transform_method", 1)) == 4:
        dyn_var.reset_ld_frame()
    update_forces(prms, dyn_var, ham)

    # Do the propagation
    # Cap the BLAS pool inside the propagation loop (restored on exit): the
    # in-dynamics matrix products are too small for threaded BLAS - the pool
    # handoff rivals the arithmetic. blas_num_threads: default 1 - 0 = leave as is
    nbt = dyn_params.get("blas_num_threads", 1)
    with blas_thread_limit(1 if nbt is None else nbt):
        for i in range(nsteps):
            # Energies
            Ekin, Epot, Etot, dEkin, dEpot, dEtot = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
            Etherm, E_NHC = 0.0, 0.0
            #print("Saving data for step ", i)
            save.save_tsh_data_1234_new(_savers, dyn_params, i, dyn_var, ham)

            # ============ Propagate ===========
            index = i + icond + 1  ### AVA: added +1 on 3/18/2026 for the debug
            # the model serves two channels from one clock: the Hamiltonian of the
            # NEW endpoint (timestep = i + icond + 1) and the time-overlap of the
            # interval being propagated, <t_i|t_i+1>, whose left-edge file index is
            # the interval START - passed explicitly as timestep_st
            index_st = i + icond
            if nfiles > 0 and periodic_dynamics:
                index = index % nfiles
                index_st = index_st % nfiles
            model_params.update({"timestep": index, "timestep_st": index_st})
            model_params["act_state"] = { itraj : dyn_var.act_states[itraj] for itraj in range(ntraj)  } 
            # the adiabatic populations the step propagates - the CP2K spin-flip driver weighs its lost states by them
            C_adi = data_conv.MATRIX2nparray(dyn_var.get_ampl_adi())
            model_params["se_pop_adi"] = {itraj: (np.abs(C_adi[:, itraj]) ** 2).tolist() for itraj in range(ntraj)}


            compute_dynamics(dyn_var, restrict(dyn_params, ENGINE_KEYS), ham, ham_aux, compute_model, model_params, rnd, therm)

            # the time-overlap of the interval just crossed - saved post-step so
            # frame i means [t_i, t_i+1] under both time_overlap_method values
            save.save_time_overlaps(_savers, dyn_params, i, dyn_var, ham)

            # the text tables follow the same saving stride as the HDF5/mem savers:
            # the buffers hold ceil(nsteps/nprint) rows, so append only on the
            # steps that actually stored data, addressing the STRIDED row
            if _savers["txt_saver"] is not None and i % nprint == 0:
                _savers["txt_saver"].save_data_txt(F"{prefix}", properties_to_save, "a", int(i / nprint))

            if _savers["txt2_saver"] is not None and i % nprint == 0:
                _savers["txt2_saver"].save_data_txt(F"{prefix2}", properties_to_save, "a", 0)

    if _savers["mem_saver"] is not None:
        _savers["mem_saver"].save_data(F"{prefix}/mem_data.hdf", properties_to_save, "w")
        return _savers["mem_saver"]


# def generic_recipe(q, p, iM, _dyn_params, compute_model, _model_params, _init_elec, rnd):
@_with_blas_cap(0)
def refresh_init_force_rows(dyn_params, dyn_var, ham, compute_model, model_params):
    """The force rows of the sampled initial active states, as the engine's refresh_force_rows fills them within a step:
    a start in the other representation (rep 0 under rep_sh 1) samples the adiabatic active state from the amplitudes
    after the model's first call, which computed its forces for the runner's act_state - a model handing over the
    active state's force alone (the on-the-fly drivers under force_source active_state) then holds NaN in the sampled
    state's row and the first half kick would stop the run. For every trajectory whose sampled state differs from the
    model's act_state, whose new row is NaN and whose old row carries a force, the model is called back once with
    params["force_refresh"] = {trajectory: state} and act_state updated (hop_force_refresh 1) - without the option the
    start is refused, naming the remedy. Rows every model fills (force_source all_states, a model Hamiltonian) are left
    alone."""
    if int(dyn_params.get("rep_sh", 1)) != 1 or int(dyn_params.get("force_method", 1)) != 1:
        return
    ntraj, ndof = dyn_var.ntraj, dyn_var.ndof
    act_prev = dict(model_params.get("act_state", {}))
    act_now = {itraj: int(dyn_var.act_states[itraj]) for itraj in range(ntraj)}
    refresh = {}
    for itraj in range(ntraj):
        new = act_now[itraj]
        old = int(act_prev.get(itraj, new))
        if old == new:
            continue
        child = Py2Cpp_int([0, itraj])
        missing = old_carries = False
        for idof in range(ndof):
            d1 = ham.get_d1ham_adi(idof, child)
            if np.isnan(d1.get(new, new).real):
                missing = True
            if not np.isnan(d1.get(old, old).real):
                old_carries = True
        if missing and old_carries:
            refresh[itraj] = new
    model_params["act_state"] = act_now
    if not refresh:
        return
    if int(dyn_params.get("hop_force_refresh", 0)) != 1:
        raise ValueError(F"generic_recipe: the initial active states {refresh} sampled from the start's amplitudes differ "
                         F"from the model's act_state {dict((t, act_prev.get(t)) for t in refresh)} and the model handed over "
                         F"the force of its act_state alone (the sampled state's row is NaN) - the first half kick would run "
                         F"force-free: set hop_force_refresh = 1 (the model is called back at the start geometry for the "
                         F"sampled state's force) or hand over every state's force (force_source all_states)")
    model_params["force_refresh"] = refresh
    try:
        ham.compute_adiabatic(compute_model, dyn_var.get_coords(), model_params, 1)
    finally:
        model_params.pop("force_refresh", None)
    for itraj, new in refresh.items():
        child = Py2Cpp_int([0, itraj])
        if any(np.isnan(ham.get_d1ham_adi(idof, child).get(new, new).real) for idof in range(ndof)):
            raise RuntimeError(F"generic_recipe: the call-back for the initial active state {new} of trajectory {itraj} "
                               F"returned no force (the row stays NaN)")


def generic_recipe(_dyn_params, compute_model, _model_params, _init_elec, _init_nucl, rnd, runner_params=None):
    """
    This function initializes electronic variables and Hamiltonians for a given set of
    nuclear variables (those are needed, not initialized here) and then runs the calculations
    on multiple trajectories

    Args:
        _dyn_params ( dictionary ): control parameters for running the dynamics
            see the documentation of the :func:`libra_py.dynamics.run_dynamics` function

        compute_model ( PyObject ): the pointer to the Python function that performs the Hamiltonian calculations

        _model_params ( dictionary ): contains the selection of a model and the parameters
            for that model Hamiltonian. In addition to all the parameters, should contain the
            key

            * **_model_params["model0"]** ( int ): the selection of the model to be used to compute diabatic-to-adiabatic
                transformation. The particular value chosen here depends on the way the `compute_model` functions is defined

               :Note: the function selected should be able to generate the transformation matrix.

        _init_elec ( dictionary ): control parameters for initialization of electronic variables
            see the documentation of the :func:`libra_py.dynamics.init_electronic_dyn_var` function

        _init_nucl (dict): controls how to sample nuclear DOFs from what the user provides. Can contain:
          * **_init_nucl["init_type"]** (int) : the type of the sampling:
            - 0 : Coords and momenta are set exactly to the given value
            - 1 : Coords are set, momenta are sampled
            - 2 : Coords are sampled, momenta are set
            - 3 : Both coords and momenta are samples [ default ]
          * **_init_nucl["ndof"]** (int) : the number of nuclear DOFs [default: 1]
          * **_init_nucl["q"]** ( list of `ndof` doubles ): average coordinate of all trajectories, for each nuclear DOF,
                  a.u. of lenth [ default: [0.0] ]
          * **_init_nucl["p"]** ( list of `ndof` doubles ): average momentum of all trajectories, for each nuclear DOF,
                  a.u. of lenth [ default: [0.0] ]
          * **_init_nucl["mass"]** (list of `ndof` doubles): the mass for each nuclear DOF, in a.u. of mass [ default: [2000.0] ]
          * **_init_nucl["force_constant"]** (list of `ndof` doubles) : the force constant of the harmonic oscillator in each
                  nuclear DOF, determins the width of the coordinate and momentum samplings [ default: [0.001] ]

        rnd ( Random ): random numbers generator object - controls the initialization of nuclear DOFs

        runner_params ( dictionary ): the runner's own keys, handed to run_dynamics for the records - see there
            [ default: None ]

    Returns:
        tuple : tuple returned by the :func:`libra_py.dynamics.run_dynamics` function



    """

    model_params = copy.deepcopy(_model_params)
    dyn_params = dict(_dyn_params)
    init_elec = dict(_init_elec)
    init_nucl = dict(_init_nucl)
    refuse_unknown_keys(init_elec, INIT_ELEC_KEYS, "generic_recipe", "init_elec", "neither the electronic initializers nor generic_recipe reads")
    refuse_unknown_keys(init_nucl, INIT_NUCL_KEYS, "generic_recipe", "init_nucl", "neither the nuclear initializer nor generic_recipe reads")

    # ========== Model params ==========
    comn.check_input(model_params, {}, ["model0"])

    # ========== Nuclear params ==========
    # First check the inputs for the initialization of nuclear variables
    comn.check_input(init_nucl, {"init_type": 3, "ndof": 1, "q": [0.0], "p": [0.0], "mass": [2000.0],
                                 "force_constant": [0.01], "q_width": [1.0], "p_width": [1.0]}, [])
    ndof = len(init_nucl["mass"])

    # ========== Dynamics params ==========
    # Now, we can use the information of ndof to define the default quantum_dofs
    comn.check_input(dyn_params, {"rep_tdse": 1, "rep_sh": 1, "is_nbra": 0, "direct_init": 0, "ntraj": 1,
                                  "quantum_dofs": list(range(ndof))
                                  }, [])

    # Extract info from the updated dyn_params. Historically two spellings of
    # accept either NBRA spelling and sync both (single resolver)
    is_nbra = _sync_nbra_flag(dyn_params)

    ntraj = dyn_params["ntraj"]
    # direct_init is read here since 2023 and used nowhere - 0 is the only value that does what it says
    direct_init = dyn_params["direct_init"]
    if int(direct_init) != 0:
        raise ValueError(F"generic_recipe: direct_init = {direct_init} - the key has no implementation (read and never used), "
                         F"0 is the only accepted value")

    # ========== Electronic params =========
    # Setup the electronic variables
    init_elec.update({"is_nbra": is_nbra})
    comn.check_input(init_elec, {"ndia": 1, "nadi": 1}, [])

    # Extract information from the updated electronic variables
    ndia = init_elec["ndia"]
    nadi = init_elec["nadi"]

    # sys.exit(0)

    # Setup the dynamical variables object
    dyn_var = dyn_variables(ndia, nadi, ndof, ntraj)

    # Initialize nuclear variables
    dyn_var.init_nuclear_dyn_var(init_nucl, rnd)

    #print("Initial coordinates")
    # dyn_var.get_coords().show_matrix()
    #sys.exit(0)

    # Initialize electronic variables
    # SQC window sampling (init_type 5 square / 6 triangle) fixes the Meyer-Miller
    # gamma of the whole run: the dynamics must carry the same sqc_gamma and the
    # un-normalized mean-field force - a silent mismatch would be a different method
    if int(init_elec.get("init_type", 0)) in (5, 6):
        g_init = float(init_elec.get("sqc_gamma", -1.0))
        if g_init < 0.0:
            g_init = 0.366 if int(init_elec["init_type"]) == 5 else 1.0 / 3.0
        if abs(float(dyn_params.get("sqc_gamma", 0.0)) - g_init) > 1e-12:
            raise ValueError(F"SQC window sampling (init_type {init_elec['init_type']}) uses gamma = {g_init}, "
                             F"but dyn_params['sqc_gamma'] = {dyn_params.get('sqc_gamma', 0.0)} - set them equal")
        if int(dyn_params.get("force_method", 1)) == 2 and int(dyn_params.get("ehrenfest_normalized", 1)) != 0:
            raise ValueError("SQC window sampling gives |c|^2 = 1 + N gamma - the mean-field force must be the "
                             "un-normalized Meyer-Miller form: set dyn_params['ehrenfest_normalized'] = 0")
    dyn_var.init_amplitudes(init_elec, rnd)
    dyn_var.init_density_matrix(init_elec)
    # dyn_var.init_active_states(init_elec, rnd)
    dyn_var.init_auxiliary_variables(init_elec, rnd)

    # Setup the hierarchy of Hamiltonians
    ham = nHamiltonian(ndia, nadi, ndof)
    if is_nbra == 1:
        ham.add_new_children(ndia, nadi, ndof, 1)
    else:
        ham.add_new_children(ndia, nadi, ndof, ntraj)
    if dyn_params.get("ham_update_method", 1) == 2:
        # adiabatic-native models supply forces and couplings in the
        # adiabatic representation only - the diabatic derivative tier
        # (2 x nnucl x ndia^2 complex per level) would be dead weight -
        # the value matrices stay fully allocated
        ham.init_all(0, 1)
        ham.init_adi_derivatives(1)
    else:
        # der_lvl 1: the TSH machinery reads values and first derivatives
        # only - second-derivative arrays are allocated on demand by the
        # model ingestion when a model supplies them
        ham.init_all(1, 1)

    # Compute internals of the Hamiltonian objects
    # the init model calls run on the LIVE model_params: a driver's carried state (the
    # previous step's data, the prefetch batch, the step cache) must reach run_dynamics,
    # whose first step evaluates the same geometry - on a copy the driver evaluated t0 a
    # second time. The keys the init overrides are put back after the calls
    model_params1 = model_params
    _init_keys = ("model", "timestep", "timestep_st")
    _init_saved = {key: model_params[key] for key in _init_keys if key in model_params}
    # the trajectory starts at frame icond - the init model call must
    # evaluate there, or timestep-dependent models (file-fed NBRA, the
    # on-the-fly drivers) initialize every icond from frame 0
    icond0 = int(dyn_params.get("icond", 0))
    model_params1.update({"model": model_params["model0"],
                          "timestep": icond0, "timestep_st": icond0})

    # We set up this temporary dict such that we we request diabatic Ham calculations
    # followed by the transformation to the adiabatic one - this is what we need to get
    # the transformation matrices to convert amplitudes between the representations
    dyn_params1 = dict(dyn_params)
    ham_initialized = False

    #sys.exit(0)
    if dyn_params.get("ham_update_method", 1) == 2:
        # an adiabatic-native model never populates the diabatic matrices
        # (ham_dia, hvib_dia, d1ham_dia, time_overlap_dia stay zero) - any
        # diabatic-representation request would consume them silently: the
        # local-diabatization integrator annihilates the amplitudes, hops see
        # zero couplings, forces come out zero. ham_transform_method 3
        # rotates ham_adi into ham_dia every step (hvib_dia follows), which
        # legitimizes diabatic propagation and hopping for square AND
        # rectangular transformations (the projected dynamics is exact for
        # amplitudes in range(U) - a drifting SD frame adds the
        # quasi-diabatic model error - quantified in the dia-init stage-2
        # study). Diabatic forces would need dU/dR, which no driver
        # supplies
        transform34 = int(dyn_params.get("ham_transform_method", 1)) in (3, 4)
        if (int(dyn_params.get("ham_transform_method", 1)) == 4
                and dyn_var.ndia != dyn_var.nadi):
            raise ValueError("ham_transform_method = 4 builds the square "
                             "local-diabatization frame - ndia must equal nadi "
                             F"(got {dyn_var.ndia} and {dyn_var.nadi})")
        # the diabatic values of every representation key: rep_tdse 0 (amplitudes) and 2 (the density matrix),
        # rep_sh 0, rep_force 0
        for key, what, dia_values in (("rep_tdse", "TDSE propagation", (0, 2)),
                                      ("rep_sh", "surface hopping", (0,)),
                                      ("rep_force", "force evaluation", (0,))):
            value = int(dyn_params.get(key, 1))
            if value in dia_values:
                if key != "rep_force" and transform34:
                    continue
                if key == "rep_force":
                    hint = "diabatic forces need dU/dR - keep rep_force = 1"
                else:
                    hint = F"use ham_transform_method = 3 or 4, or an adiabatic {key} (1, or 3 for the density matrix)"
                raise ValueError(F"{key} = {value} requests diabatic-representation {what}, "
                                 F"but adiabatic-native models (ham_update_method = 2) "
                                 F"do not build the needed diabatic matrices here - {hint}")
        # Adiabatic-native models (on-the-fly drivers, file-fed NBRA) are not
        # called at init by default, so basis_transform keeps its all-zero
        # allocation. Harmless for adiabatic initialization (rep = 1), but for
        # rep = 0 both the amplitude conversion and the active-state sampling
        # need the model's transformation matrix at t = 0 - run the model once
        # (one extra model call at the initial geometry). The model must
        # supply obj.basis_transform and obj.ovlp_dia (identity for
        # orthonormal diabats) for the diabatic side to be meaningful.
        # the t0 amplitude conversion also needs the model's U when the
        # diabatic side is PROPAGATED (rep_tdse/rep_sh = 0 under transform 3)
        dia_consumed = (dyn_params.get("rep_tdse", 1) in (0, 2)
                        or dyn_params.get("rep_sh", 1) == 0)
        if init_elec.get("rep", 1) == 0 or dia_consumed:
            update_Hamiltonian_variables(restrict(dyn_params1, ENGINE_KEYS), dyn_var, ham, ham, compute_model, model_params1, 0)
            update_Hamiltonian_variables(restrict(dyn_params1, ENGINE_KEYS), dyn_var, ham, ham, compute_model, model_params1, 1)
            # the same dyn_params, timestep icond and geometry as run_dynamics' start evaluation, and the same model
            # when model0 is the run's model - that evaluation is skipped then (a driver's step is a full
            # electronic-structure run)
            ham_initialized = _init_saved.get("model", model_params["model0"]) == model_params["model0"]
            # the model call above fills the CHILDREN Hamiltonians. A square
            # basis_transform defaults to identity (diabats = adiabats), but a
            # rectangular one (ndia != nadi) has no canonical default - it stays
            # zero unless the model supplies obj.basis_transform, and the dia->adi
            # conversion and the surface sampling below would then silently give
            # all-zero amplitudes and a state-0 collapse
            child = Py2Cpp_int([0, 0])
            U = ham.get_basis_transform(child)
            if np.abs(data_conv.MATRIX2nparray(U, complex)).max() == 0.0:
                raise ValueError("rep = 0 initialization: basis_transform is still all-zero "
                                 "after the model call - declaring ndia != nadi promises a "
                                 "model-supplied dia->adi transform (CP2K driver: "
                                 "dia_basis='sd'); square bases default to identity")
            S_dia = ham.get_ovlp_dia(child)
            G = U.H() * S_dia * U
            dev = np.abs(data_conv.MATRIX2nparray(G, complex) - np.eye(G.num_of_rows)).max()
            print(F"generic_recipe: rep = 0 init through the model basis_transform "
                  F"({U.num_of_rows}, {U.num_of_cols}); max|U^H S_dia U - 1| = {dev:.2e}")
    else:
        # a model-supplied smooth gauge (transform 2) must also govern the t0
        # basis_transform - hardcoding 1 here would stamp the LAPACK gauge at
        # the init point and put a spurious flip into the first time-overlap
        _tm0 = 2 if int(dyn_params.get("ham_transform_method", 1)) == 2 else 1
        dyn_params1.update({"ham_update_method": 1, "ham_transform_method": _tm0})
        # update_Hamiltonian_q( dyn_params1, dyn_var, ham, compute_model, model_params1)
        # print( dyn_params1 )
        # print(model_params1)
        # sys.exit()
        update_Hamiltonian_variables(restrict(dyn_params1, ENGINE_KEYS), dyn_var, ham, ham, compute_model, model_params1, 0)
        # sys.exit(0)
        update_Hamiltonian_variables(restrict(dyn_params1, ENGINE_KEYS), dyn_var, ham, ham, compute_model, model_params1, 1)
    for key in _init_keys:
        if key in _init_saved:
            model_params[key] = _init_saved[key]
        else:
            model_params.pop(key, None)

    #sys.exit(0)

    # non-orthogonal diabats: the diabatic hop machinery (rep_sh 0, rep_force 0, the
    # LZ/ZN diabatic detection) works in the Lowdin frame S^-1/2 of the diabats
    # (nHamiltonian::lowdin_dia) - the hopping states are the symmetrically
    # orthonormalized diabats with the transformed energies, forces and populations.
    # Say so once per run - the plain se_pop_dia readout stays |C_i|^2
    if int(dyn_params.get("rep_sh", 1)) == 0 or int(dyn_params.get("rep_force", 1)) == 0:
        S0 = ham.get_ovlp_dia(Py2Cpp_int([0, 0]))
        s_dev = np.abs(data_conv.MATRIX2nparray(S0, complex) - np.eye(S0.num_of_rows)).max()
        if s_dev > 1e-12:
            print(F"NOTE: rep_sh/rep_force 0 with non-orthogonal diabats (ovlp_dia deviates from "
                  F"identity by {s_dev:.2e}) - the diabatic hop machinery works in the Lowdin "
                  F"frame S^-1/2 |i>: the hopping states are the orthonormalized diabats, with "
                  F"the transformed energies, forces and hopping populations (se_pop_dia and "
                  F"sh_pop_dia report the Lowdin states)")

    # Update internal dynamical variables using the computed properties of the Hamiltonian objects
    # Set up the "rep_tdse" variable here to the representation that coinsides with the initial representation
    # of electronic variables - this will convert the amplitudes to the proper representation
    dyn_var.update_basis_transform(ham)
    dyn_var.update_amplitudes({"rep_tdse": init_elec["rep"]}, ham)
    #sys.exit(0)
    if int(dyn_params["rep_tdse"]) in (2, 3) and int(init_elec.get("init_dm_type", 0)) == 0:
        # the density-matrix representations propagate the DM itself: seed the
        # propagated side from the t0-synchronized amplitudes through the
        # amplitude-representation branches (dm_dia is the plain-coefficient
        # C C^H in every branch, S enters only the dia<->adi conversions)
        seed_prms = dict(dyn_params)
        seed_prms["rep_tdse"] = 0 if int(dyn_params["rep_tdse"]) == 2 else 1
        # the seed converts, it does not propagate - the integrator of the propagated representation need not
        # exist in the amplitude one (Zhu's 20 under rep_tdse 3), 0 is implemented in every representation
        seed_prms["electronic_integrator"] = 0
        dyn_var.update_density_matrix(restrict(seed_prms, ENGINE_KEYS), ham, 1)
    dyn_var.update_density_matrix(restrict(dyn_params, ENGINE_KEYS), ham, 1)
    #sys.exit(0)
    if dyn_params["rep_sh"] == 1:
        dyn_var.init_active_states(init_elec, rnd)
    elif dyn_params["rep_sh"] == 0:
        dyn_var.init_active_states_dia(init_elec, rnd)
    # the savers read the other representation's active states at t0, before the first
    # step's sync - sample them here with the same gate and sampler as every step
    prms0 = dyn_control_params()
    prms0.set_parameters(restrict(dyn_params, ENGINE_KEYS))
    if need_active_states_diff_rep(prms0) == 1:
        dyn_var.set_active_states_diff_rep(int(dyn_params["rep_sh"]), rnd)

    # the sampled initial active state may differ from the model's act_state of its first call - a model handing over
    # the active state's force alone is called back for the sampled state's row (hop_force_refresh), as after a hop
    refresh_init_force_rows(dyn_params, dyn_var, ham, compute_model, model_params)

    # print("Initial adiabatic amplitudes")
    # dyn_var.get_ampl_adi().show_matrix()

    # print("Initial diabatic amplitudes")
    # dyn_var.get_ampl_dia().show_matrix()

    # print("Initial adiabatic DM")
    # dyn_var.get_dm_adi(0).show_matrix()

    # print("Initial diabatic DM")
    # dyn_var.get_dm_dia(0).show_matrix()
    #sys.exit(0)
    if dyn_params["rep_sh"] == 1:
        print("Active states (adiabatic)")
        print(Cpp2Py(dyn_var.act_states))

        print("Initial adiabatic populations")
        pops_sh1 = dyn_var.compute_average_sh_pop(1)
        print(Cpp2Py(pops_sh1))

    elif dyn_params["rep_sh"] == 0:
        print("Active states (diabatic)")
        print(Cpp2Py(dyn_var.act_states_dia))

        print("Initial diabatic populations")
        pops_sh0 = dyn_var.compute_average_sh_pop(0)
        print(Cpp2Py(pops_sh0))

    # Finally, start the dynamics calculations
    #sys.exit(0)
    # the diabatic alignment runs on one side: the engine's dia_tracking_algo 5 (from the supplied U and St) or the
    # driver's do_diabatic_state_reordering 5 / 52 (dia_basis 'fragment') - both would rotate a group twice
    if int(dyn_params.get("dia_tracking_algo", 0)) == 5 and \
            int(model_params.get("do_diabatic_state_reordering", 0)) in (5, 52):
        raise ValueError("dia_tracking_algo 5 aligns the diabatic groups in the engine and the driver's "
                         "do_diabatic_state_reordering 5 / 52 aligns them too - pick one side (2 / 22 in the "
                         "driver with 5 in the engine, or 5 / 52 in the driver with 0)")
    res = run_dynamics(dyn_var, dyn_params, ham, compute_model, model_params, rnd,
                       init_params={"init_elec": init_elec, "init_nucl": init_nucl}, runner_params=runner_params,
                       ham_initialized=ham_initialized)
    return res


def run_multiple_sets(init_cond, _dyn_params, compute_model, _model_params, _init_nucl, _init_elec, rnd):
    """
    This function runs a series of NA-MD calculations for (potentially) different initial
    conditions and returns an object that contains results for each of the
    runs, and/or just stores the results into the corresponding folders.

    Args:

      init_cond ( list of 3-element lists ): mean coordinates and momenta as well as the masses of all DOFs

          The format is this:
          init_cond =
            init_cond[0] = [q0, p0, M0 ]  <- 0-th set of initial variables
            init_cond[1] = [q1, p1, M1 ]  <- 1-st set of initial variables
            ...                           etc.
            init_cond[N] = [qN, pN, MN ]

          Here, q0 = [q00, q01, ... q0<ndof>], same for p0 and M0

      _dyn_params ( list of dictionaries ): control parameters for running the dynamics.
          Each item of the list is a dictionary for a particular set of initial conditions.
          see the documentation of the :func:`libra_py.dynamics.run_dynamics` function

      compute_model ( list of PyObject objects ): the pointers to the Python functions
          that performs the Hamiltonian calculations, one per each initial conditions set

      _model_params ( list of dictionaries ): contains the selection of a model and the parameters
          for that model Hamiltonian. Each item corresponds to a particular simulation set.
          In addition to all the parameters, should contain the key:

          * **_model_params["model0"]** ( int ): the selection of the model to be used to compute diabatic-to-adiabatic
          transformation. The particular value chosen here depends on the way the `compute_model` functions is defined

              :Note: the function selected should be able to generate the transformation matrix.

      _init_nucl ( list of dictionary ): control parameters for initialization of nuclear variables
          One item per each initial conditions set.
          see the documentation of the :func:`libra_py.dynamics.init_nuclear_dyn_var` function

      _init_elec ( dictionary ): control parameters for initialization of electronic variables.
          One item per each initial conditions set.
          see the documentation of the :func:`libra_py.dynamics.init_electronic_dyn_var` function

      rnd ( Random ): random numbers generator object

    Returns:
        list : each element of the list is a tuple returned by the
            :func:`libra_py.dynamics.run_dynamics` function
            Each such element represents the results for a particular set of calculations

    """

    res = []
    for icond_indx, icond in enumerate(init_cond):

        output_prefix = _dyn_params[icond_indx]["prefix"]
        dyn_params = dict(_dyn_params[icond_indx])

        q0, p0, M0 = icond[0], icond[1], icond[2]  # each one is a ndof-elements list
        q, p, iM = init_nuclear_dyn_var(q0, p0, M0, _init_nucl[icond_indx], rnd)

        dyn_params.update({"prefix": F"{output_prefix}_{icond_indx}"})

        res_i = generic_recipe(
            q,
            p,
            iM,
            dyn_params,
            compute_model[icond_indx],
            _model_params[icond_indx],
            _init_elec[icond_indx],
            rnd)
        res.append(res_i)

    return res
