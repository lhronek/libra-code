"""The force rows a driver hands to the engine: the diagonal force terms -dE_i/dx per degree of freedom and state
(d1ham_adi), the rows of the states a driver does not compute NaN (the sentinel the engine's checks read - a zero
force is a force), the hand-over of the engine's call-back after a change of the active state (hop_force_refresh),
the check of the excitation energies and the edge check of the adiabatic states at the hand-over of the time overlap,
shared by the on-the-fly drivers."""
import os
import numpy as np
from liblibra_core import CMATRIX, CMATRIXList
from libra_py import data_conv, units

# the default of continuity_lost_pop_max: the population the states that left the computed states may carry
CONTINUITY_LOST_POP_MAX = 0.001


def check_excitation_energies(omegas, where, allow=0):
    """A linear-response excited state below its reference (an excitation energy <= 0) is the reference breaking down -
    the two lowest states invert, the forces and the energies handed over jump from step to step - and is refused with
    the states and the energies named (eV), or, with allow (params['allow_negative_excitation_energy']) 1, warned about
    at every such step and handed over as it is. `where` names the run (the working directory, the step)."""
    if allow not in (0, 1):
        raise ValueError(F"allow_negative_excitation_energy = {allow!r} is not a listed option - 0 (an excitation energy "
                         F"at or below zero is refused) or 1 (warned about at every such step, the energies handed over)")
    omegas = np.asarray(omegas, dtype=float)
    bad = np.nonzero(omegas <= 0.0)[0]
    if len(bad):
        listed = ", ".join(F"state {k + 1}: {omegas[k] * units.au2ev:.3f} eV" for k in bad)
        text = (F"{where}: excitation energies at or below zero ({listed}) - the reference breaks down at this geometry "
                F"and the propagation on these states is meaningless, an open-shell or multireference treatment is needed "
                F"here")
        if allow:
            print(F"WARNING: {text} (allow_negative_excitation_energy 1 - the energies are handed over as they are)")
            return
        raise RuntimeError(text)


def carried_by_states(st):
    """What the states of a step carry of every state of the previous step: sqrt(sum_j |st[k, j]|^2) of the time
    overlap st[k, j] = <state k of the previous step|state j of this step> - 1 for a state that stays among them."""
    return np.sqrt(np.sum(np.abs(np.asarray(st)) ** 2, axis=1))


def check_adiabatic_departures(st, params, itraj, act_state, wd, who):
    """The edge check of the adiabatic states on the time overlap a driver hands to the engine. A state of the
    previous step of which this step's states carry less than params['state_reordering_min_overlap'] (1/sqrt(2), step
    3's floor [default], 0 - no check) left the computed states: the engine's tracking has no state to continue it
    into, and from this step on its label names another state. The step is refused when the active state is among
    them, when they carry more than params['continuity_lost_pop_max'] (0.001 [default]) of the population the engine
    hands over (se_pop_adi), and when no populations were handed over. params['allow_edge_departures'] True (False
    [default]) lets every departure through. A departure that passes is a WARNING naming the driver (who) and a line
    of <wd>/adi-record.txt: the step, the states, what this step's states carry of them, their population, the active
    state and the key that let the step pass. Returns the states that left."""
    from libra_py.workflows.nbra import step3
    floor = float(params.get("state_reordering_min_overlap", step3.CONTINUITY_FLOOR))
    pop_max = float(params.get("continuity_lost_pop_max", CONTINUITY_LOST_POP_MAX))
    allow = params.get("allow_edge_departures", False)
    if not 0.0 <= floor <= 1.0:
        raise ValueError(F"state_reordering_min_overlap = {floor!r} is not a share of a state - 0 (no check) to 1")
    if not 0.0 <= pop_max <= 1.0:
        raise ValueError(F"continuity_lost_pop_max = {pop_max!r} is not a population - 0 to 1")
    if allow not in (False, True):
        raise ValueError(F"allow_edge_departures = {allow!r} is not a listed option - False (an adiabatic state that "
                         F"leaves the computed states refuses the step by the active state and the population) and "
                         F"True (recorded, the run goes on) are supported")
    carried = carried_by_states(st)
    left = [int(k) for k in np.nonzero(carried < floor)[0]]
    if not left:
        return left
    step = params.get("timestep", "?")
    names = ", ".join(str(k) for k in left)
    shares = ", ".join(F"{carried[k]:.3f} of state {k}" for k in left)
    what = (F"{wd} step {step}: the state{'s' if len(left) > 1 else ''} {names} of the previous step left the "
            F"computed states - this step's {np.asarray(st).shape[1]} states carry {shares}, below "
            F"state_reordering_min_overlap {floor:.4g}")
    advice = ("allow_edge_departures True records the departure in adi-record.txt and lets the run go on - use it "
              "only if you are aware of the implications")
    pops = params.get("se_pop_adi", {}).get(itraj)
    pop = None if pops is None else float(sum(float(pops[k]) for k in left))
    pop_text = "not handed over" if pop is None else F"{pop:.4f}" if pop == 0.0 or pop >= 5e-5 else F"{pop:.1e}"
    if allow:
        passed_by = "allow_edge_departures"
    elif act_state in left:
        raise ValueError(F"{what} - the active state {act_state} is among them, from this step on its energy and "
                         F"force would be another state's. {advice}")
    elif pop is None:
        raise ValueError(F"{what} - no populations were handed over (se_pop_adi), so every state that leaves "
                         F"refuses the step. {advice}")
    elif pop > pop_max:
        raise ValueError(F"{what} - they carry the population {pop_text}, above continuity_lost_pop_max {pop_max:g}. "
                         F"{advice}")
    else:
        passed_by = "continuity_lost_pop_max"
    print(F"WARNING {who}: {what} - the active state is {act_state}, their population {pop_text}, the step passes by "
          F"{passed_by} (adi-record.txt)", flush=True)
    os.makedirs(wd, exist_ok=True)
    record = F"{wd}/adi-record.txt"
    header = not os.path.exists(record)
    with open(record, "a") as rf:
        if header:
            rf.write("# step left carried population active_state passed_by - the states of the previous step that "
                     "left the computed states and what this step's states carry of them\n")
        rf.write(F"{step} {left} {[round(float(carried[k]), 4) for k in left]} "
                 F"{'None' if pop is None else format(pop, '.6g')} {act_state} {passed_by}\n")
    return left


class ForceHandover:
    """The object a driver returns to the engine's call-back: d1ham_adi and dc1_adi alone, or nothing"""
    pass


def fill_diagonal_forces(obj, diagonals):
    """d1ham_adi of a driver step from an (ndof, nstates) array of the diagonal force terms -dE_i/dx: one
    diagonal CMATRIX per degree of freedom through one bulk conversion each, in place of nstates element sets
    per degree of freedom, and dc1_adi as the zero matrices of the same size."""
    diagonals = np.asarray(diagonals, dtype=np.float64)
    ndof, nstates = diagonals.shape
    obj.d1ham_adi = CMATRIXList()
    obj.dc1_adi = CMATRIXList()
    for idof in range(ndof):
        obj.d1ham_adi.append(data_conv.nparray2CMATRIX(np.diag(diagonals[idof]).astype(np.complex128)))
        obj.dc1_adi.append(CMATRIX(nstates, nstates))


def force_diagonals(nstates, ndof, nat, forces, forces_all=None, active_state=None):
    """The (ndof, nstates) array of the diagonal force terms -dE_i/dx of a driver step, row 3 iat + k: every
    state's own forces from forces_all (nstates_all, nat, 3) when given - its first nstates states, a CP2K run
    may carry more excited states than are propagated - the forces (nat, 3) on the active state alone when
    active_state is given, the other states NaN (the sentinel of a row not handed over, which the engine's checks
    read - a zero force is a force), the same forces on every state otherwise. Rows beyond 3 nat stay zero."""
    diagonals = np.zeros((ndof, nstates))
    if forces_all is not None:
        forces_all = np.asarray(forces_all, dtype=np.float64)
        if forces_all.shape[0] < nstates:
            raise ValueError(F"per-state forces for {forces_all.shape[0]} states cannot fill {nstates} propagated "
                             F"states")
        diagonals[:3 * nat] = -forces_all[:nstates].transpose(1, 2, 0).reshape(3 * nat, nstates)
    elif active_state is not None:
        diagonals[:3 * nat] = np.nan
        diagonals[:3 * nat, active_state] = -np.asarray(forces, dtype=np.float64).reshape(3 * nat)
    else:
        diagonals[:3 * nat] = -np.asarray(forces, dtype=np.float64).reshape(3 * nat, 1)
    return diagonals


def refreshed_rows(params, itraj, nat, force_of):
    """The hand-over of the engine's call-back after a change of the active state (hop_force_refresh:
    params["force_refresh"] = {trajectory: new active state}): the rows handed over at the trajectory's regular
    call of the step (params["force_rows"]), the new state's row computed by force_of(new_state) - the forces
    (nat, 3) on that state at the same geometry - when the row is NaN (not handed over), nothing else. A
    trajectory absent from the call-back hands back an empty object, a row the regular call filled (the ground
    state, force_source all_states or gs, a Niehaus FRC.DAT) hands the rows back as they are."""
    obj = ForceHandover()
    refresh = params["force_refresh"]
    if itraj not in refresh:
        return obj
    if itraj not in params.get("force_rows", {}):
        raise RuntimeError(F"force_refresh for trajectory {itraj} before its regular call of the step")
    rows = np.array(params["force_rows"][itraj], dtype=np.float64)
    new_state = int(refresh[itraj])
    if np.isnan(rows[:3 * nat, new_state]).any():
        rows[:3 * nat, new_state] = -np.asarray(force_of(new_state), dtype=np.float64).reshape(3 * nat)
        params["force_rows"][itraj] = rows
    fill_diagonal_forces(obj, rows)
    return obj
