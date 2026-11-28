/*********************************************************************************
* Copyright (C) 2019 Alexey V. Akimov
*
* This file is distributed under the terms of the GNU General Public License
* as published by the Free Software Foundation, either version 2 of
* the License, or (at your option) any later version.
* See the file LICENSE in the root directory of this distribution
* or <http://www.gnu.org/licenses/>.
*
*********************************************************************************/
/**
  \file dyn_control_params.h
  \brief The file implements a class to store the control parameters
*/


#ifndef DYN_CONTROL_PARAMS_H
#define DYN_CONTROL_PARAMS_H

#if defined(USING_PCH)
#include "../pch.h"
#else
#include <boost/python.hpp>
#include <boost/python/suite/indexing/vector_indexing_suite.hpp>
#endif

#include "../math_linalg/liblinalg.h"
#include "../Units.h"


/// liblibra namespace
namespace liblibra{


using namespace liblinalg;

/// libdyn namespace
namespace libdyn{

namespace bp = boost::python;



class dyn_control_params{

  public:

  ///===============================================================================
  ///================= Computing Hamiltonian-related properties ====================
  ///===============================================================================
  /**
    Selects the representation in which nuclear/electronic (Ehrenfest core) dynamics 
    is executed. This is the representation chosen as the main one to represent the 
    time-dependent wavefunction and the one used to integrate the TD-SE
    
    Options:
     - 0: diabatic representation, wfc
     - 1: adiabatic representation, wfc [ default ]
     - 2: diabatic representation, density matrix (e.g. Liouville's picture)
     - 3: adiabatic representation, density matrix (e.g. Liouville's picture)
          2 and 3 propagate the density matrix alone - the amplitudes keep their t0 values: the
          Ehrenfest and QTSH forces and energies (force_method 2 / 3) and the decoherence rates
          (decoherence_times_type 2 / 4 / 5) take their density-matrix forms tr(A rho) there, the
          collapse-type corrections and DISH act on the variable of their basis in every representation
          (the adiabatic one for decoherence_algo 0 / 1 / 3 / 4 / 7 and DISH under rep_sh 1, the diabatic
          one for decoherence_algo 8 and DISH under rep_sh 0) - the propagated one when the representation
          matches, otherwise the corrected variable is written through into the propagated one
          (adopt_adiabatic / adopt_diabatic) before the end-of-step recompute - SHXF / MQCXF (5 / 6) derive
          it for each half step in the frame of the amplitude propagation (the previous step's basis until the
          last substep's relabel) and write it back,
          the python layer
          refuses an explicit Cadi / Cdia / q_mm / p_mm in properties_to_save and drops them from
          the default list
     - 4: MMST adiabatic representation, wfc - reserved, not implemented (no
          electronic propagation exists for it - rejected by sanity_check)
  */
  int rep_tdse;


  /** 
   How to update Hamiltonian and which type of Hamiltonian to update

   Options:
     - 0: don't update any Hamiltonians
     - 1: recompute only diabatic Hamiltonian [ default ]
     - 2: recompute only adiabatic Hamiltonian
  */
  int ham_update_method;


  /** 
   How to transform the Hamiltonians between representations

   Options:
     - 0: don't do any transforms
     - 1: diabatic->adiabatic according to internal diagonalization [ default ]
     - 2: diabatic->adiabatic according to internally stored basis transformation matrix
          [ requires ham_update_method == 1 and a model-supplied obj.basis_transform ]
     - 3: adiabatic->diabatic according to internally stored basis transformation matrix
          [ requires ham_update_method == 2 ]
     - 4: adiabatic->diabatic according to local diabatization method
          [ requires ham_update_method == 2 and ndia == nadi ]

  */
  int ham_transform_method;


  /**
   The representation to run the SH.

   Options: 
     - 0: diabatic
     - 1: adiabatic [ default ]
   With non-orthogonal diabats (ovlp_dia != I) the diabatic hop machinery - hopping
   populations and fluxes, state energies for acceptance/rescaling, rep_force 0 forces,
   the LZ/ZN diabatic detection - works in the Lowdin frame S^-1/2 of the diabats
   (nHamiltonian::lowdin_dia): the hopping states are the symmetrically orthonormalized
   diabats, identical to them at S = I, and the initial active states follow the Lowdin
   populations of the initial amplitudes. se_pop_dia stays the plain |C_i|^2
   A coordinate-dependent metric enters through dS = dc1_dia + dc1_dia^H: the state
   forces and LZ gap velocities carry the total derivative of X H X, the hop flux the
   generator X Hvib X + i (dY/dt) X
  */
  int rep_sh;


  /** 
    The representation to compute LZ probabilitieis.
 
    Options:
      - 0: diabatic, Eq. 1 of the Belyaev-Lebedev paper [ default ]
      - 1: adiabatic, Eq. 3 of the Belyaev-Lebedev paper, crossing point is determined
           by the sign change of the diabatic gap
      - 2: adiabatic, Eq. 3 of the Belyaev-Lebedev paper, crossing point is determined
           by the sign change of the NAC
  */
  int rep_lz;


  /**
    Which states may receive LZ/ZN/BLLZ proposals from the active state:
      - 0: energy-adjacent only - a pair is eligible iff no third state's
           energy lies strictly inside its interval at the evaluation step
           (a pairwise minimum with intervening states is not a two-state
           passage - equals lz.py's target_space 0 on energy-sorted states)
      - 1: all pairs with detected crossings [ default ]
  */
  int lz_target_space;


  /** 
    In which representation to compute forces. To clarify - the forces
    in both representations shall be equivalent, so this flag actually
    selects the type of the properties needed to compute such forces.
    For instance, if it is set to 0, we may be using the derivatives
    of the diabatic Hamiltonians, diabatic states overlaps, etc.

    Options:
      - 0: diabatic
      - 1: adiabatic [ default ]

    With force_method 1 (the force of the active state) rep_force must equal rep_sh - the hopping basis supplies the
    state, the other representation's force indexed by that label is a different state's (sanity_check refuses it);
    the mean-field forces (force_method 2 / 3) and an enforced state (enforce_state_following 1) take either
  */
  int rep_force;


  /** 
    How to compute forces in the dynamics.
 
    Options:
      - 0: don't compute forces at all - e.g. we do not really need them
      - 1: state-specific  as in the TSH or adiabatic (including adiabatic excited states) [ default ]
      - 2: Ehrenfest and MMST (SQC) - under rep_tdse 2 / 3 from the density matrix, -tr(dH rho) / tr(S rho)
      - 3: QTSH force - under rep_tdse 2 / 3 from the density matrix as well
      - 4: KC-RPMD force

    With isNBRA == 1 and ntraj > 1 option 0 runs, and option 1 is
    admitted when combined with enforce_state_following = 1,
    momenta_rescaling_algo = 0 and ensemble = 0 (classical-path
    on-the-fly NBRA - the forces are trajectory-invariant, one column
    serves all trajectories) - anything else needs per-trajectory
    forces, which the single shared child Hamiltonian cannot supply
    (rejected at the head of update_Hamiltonian_variables)
  */
  int force_method;

  /**
    Ehrenfest (mean-field) force expression in the adiabatic representation,
    used with force_method == 2 and rep_force == 1

    Options:
      - 0: all terms, including the derivative-coupling contribution - the
           energy-conserving form for every electronic integrator [ default ]
      - 1: drop the derivative-coupling terms - the local-diabatization-
           consistent variant for the bare-energy integrators (0-2, 10-12)
  */
  int ehrenfest_force_option;

  /**
    Normalization of the mean-field (force_method == 2) force and potential energy

    Options:
      - 1: divide by <c|S|c> - the Ehrenfest form for normalized amplitudes [ default ]
      - 0: un-normalized - the Meyer-Miller mapping form, F = -Re c^H dH c + gamma tr(dH),
           E = c^H H c - gamma tr(H) with sqc_gamma, for SQC-window-sampled amplitudes
           whose |c|^2 = 1 + N gamma is not 1
  */
  int ehrenfest_normalized;


  /**
    Gamma parameter in the Meyer-Miller Hamiltonian of form:
    
    H = sum_{i,j} H_{ij} [ 1/(2 hbar) * (q_i - i * p_j) * (q_j + i * p_i) - gamma * delta_ij ]

    Options: 
      - 0.0: corresponds to Ehrenfest force [ default ]

    Adds gamma * sum_i dE_i/dR (= gamma * d tr(S^-1 H)/dR in the diabatic
    representation) to the mean-field force of force_method == 2 in either
    rep_force. The term rides the Ehrenfest normalization by <c|S|c>: SQC-sampled
    amplitudes with |c|^2 = 1 + N gamma get a uniformly 1/(1 + N gamma)-scaled
    force - the un-normalized MMST force, window sampling and binning of a full
    SQC run are not provided
  */
  double sqc_gamma;


  /** 
    Wheather we want to enforce nuclear dynamics to be on a given state, regardlenss of the TSH transitions
 
    Options:
      - 0: no [ default ]
      - 1: yes

    Note: only matters is `force_method == 1`
  */
  int enforce_state_following; 

  /** 
    If we enforce the nuclear dynamics to be on a given state, what is the index of that state [any integer >- 0, default = 0 ]
 
    The default value of 0 enforces the nuclear dynamics to be on the ground state. This is a convenient way of doing NBRA calculations
    with model systems without the need for pre-computing the trajectories 

  */
  int enforced_state_index;  


  /**
    How do get the time-overlaps in the dynamics.

    Options:
      - 0: don't compute it (perhaps because it was already pre-computed or read)
      - 1: explicitly compute it from the wavefunctions (the Hamiltonian shall have the basis_transform variables updated)  [ default ]
  */
  int time_overlap_method;


  /** 
    How to update NACs 

    Options:
      - 0: don't update them (e.g. for simplest NAC)
      - 1: update according to changed momentum and existing derivative couplings [ default ]
      - 2: update according to time-overlaps (only time-derivative NACs)

    With isNBRA == 1 and ntraj > 1 option 1 is rejected - it rebuilds
    couplings from per-trajectory momenta on the single shared child -
    use 0 (supplied couplings, the NBRA convention) or 2 (HST/NPI from
    the shared time-overlap)
  */
  int nac_update_method;


  /**
    How to compute time-derivative NACs
 
    Options:
      - -1: don't, e.g. we use NACs from somewhere else [ default ]
      -  0: use HST formula (if nac_update_method==2)
      -  1: use NPI of Meek and Levine (if nac_update_method==2)
  */
  int nac_algo;


  /** 
    How to update Hvib 

    Options:
      - 0: don't update them (e.g. if it is read externally)
      - 1: update according to regular formula: Hvib = Ham - i * hbar * NAC [ default ]
  */
  int hvib_update_method;


  /** 
    Whether to modify the Hamiltonian in the dynamics according the Shenvi-Subotnik-Yang (SSY)
    method, see my Chapter Eq. 3.27
    Note, that this is only applied in the adiabatic representation

    Options:
      - 0: don't [ default ]
      - 1: do
  */
  int do_ssy;


  /** 
    The algorithm to correct phases on adiabatic states

    Options: 
      - 0: no phase correction
      - 1: according to our phase correction algorithm [ default ]
  */
  int do_phase_correction;


  /** 
    The minimal magnitude of the matrix element for which we'll be computing the phase correction
    If the overlap is zero, then we don't really care about the phase, but if it is not, then this
    parameter sets out threshold for when we do.  [ default: 1e-3 ]
  */
  double phase_correction_tol;

  
  /**
    New phase correction, directly applied to NACs. Intended to be used mostly with state_tracking_algo == 4,
    although can be useful with other state tracking algorithms. Should not be used together with 
    `do_phase_correction`

    Options:
      - 0: no correction [ default ]
      - 1: do this correction
  */
  int do_nac_phase_correction; 


  /** 
    State tracking algorithm:
      - -1: use LD approach, it includes phase correction too [ default ]
      - 0: no state tracking
      - 1: method of Kosuke Sato (may fail by getting trapped into an infinite loop)
      - 2: Munkres-Kuhn (Hungarian) algorithm 
      - 21: ChatGPT-generated Munkres-Kuhn (Hungarian) algorithm
      - 22: Jonker-Volgenant shortest augmenting path (the algorithm of scipy's linear_sum_assignment) - the same
            assignment as 2 and 21
      - 3: experimental stochastic algorithm, the original version with elimination (known problems)
      - 32: experimental stochastic algorithms with all permutations (too expensive)
      - 33: the improved stochastic algorithm with good scaling and performance, on par with the mincost
      - 4: new, experimental force-based tracking
      - 5: SVD-reformulated LD approach of Granucci and Persico - the polar factor V U^H of the time overlap
      - 6: adaptive SVD-based LD - the singular directions weighted sigma / (sigma + eps), the lost subspace
           completed by the identity, then the polar factor
      - -12, 52, 62: the rotations of -1, 5, 6 with the labels by the Jonker-Volgenant assignment of |T|^2 - the
           amplitudes those of -1, 5, 6, the active state's label the assignment's permutation instead of the
           largest weight of its moved unit vector, which can send two states to one label at a near 50/50 mixing


  */
  int state_tracking_algo;


  /**
    The alignment of the model-supplied diabatic basis under ham_transform_method 3 (the engine's side of the
    fragment diabatization of the CP2K driver):
      - 0: none - the supplied basis_transform is taken as handed over [ default ]
      - 5: every group of the supplied dia_groups (the same label, two or more states) is continued from the
           previous step by the polar factor of its block of the diabatic time overlap U_prev St U^H (the
           BDCSVD of state_tracking_algo 5 on the block), the rows of U rotated by R^H and stored back - the
           supplied time overlap (time_overlap_method 0) and a square U are required; the driver's own alignment
           (do_diabatic_state_reordering 5 / 52) is then refused by the python layer, one side aligns
  */
  int dia_tracking_algo;


  /** 
    Munkres-Kuhn alpha (selects the range of orbitals included in reordering) [default: 0.0]
  */
  double MK_alpha;

  /**
    The largest energy gap a state-tracking relabel may cross [a.u., default: 0.5 eV]. A relabel that pairs a state
    with another is a crossing inside the step, nearly degenerate by definition - one across a wider gap means the
    time overlap does not describe the states the energies belong to, and the step is refused (check_relabel_gap,
    at every route that chooses a label permutation: 1, 2, 21, 22, 4 and the label twins -12, 52, 62); 0 refuses
    every relabel
  */
  double state_tracking_gap_max;

  /**
    Munkres-Kuhn verbosity.
 
    Options:
      - 0: no extra output [ default ]
      - 1: prints extra details on what the algorithm is doing, for debugging
  */
  int MK_verbosity;

  /**
    Choice of the scaling function for the cost matrix in the Munkres-Kuhn (Hungarian) algorithm

    Options:
      - 0 : exp(- alpha^2 * |dE_ij|^2 )  [default]
      - 1 : exp(- alpha * |dE_ij| )
      - 2 : exp(-alpha * max(dE_ij, 0) )
      - -1 : 1 - no scaling

  */
  int MK_scaling_function;

  /**
    A swtich for stochastic reordering algorithm 3 to choose what happens when an acceptable permutation isn't generated in the set number of attempts:
                0: returns the identity permutation (does not require convergence)
                1: exits and prints an error (requires convergence)
  */
  int convergence;
  
  /**
    The maximum number of hops that an be attempted before either choosing the identity or exiting in stochastic reordering algorithm 3. 
  */
  int max_number_attempts;

  /**
    The probability threshold for stochastic state reordering algorithm. 
    If a probability for a multi-state stransition is below this value, it will be disregarded and set to 0
    The rest of the probabilities will be renormalized
    Default: 0.0 
  */
  double min_probability_reordering; 


  ///===============================================================================
  ///================= Surface hopping: proposal, acceptance =======================
  ///===============================================================================

  /** 
    Surface hop proposal methodology.

    Options: 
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
  */
  int tsh_method;


  /**
    Options to control the acceptance of the proposed hops.

    Options:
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
        31-33 read the energies of the hopping states - adiabatic for rep_sh 1, the Lowdin-frame
        diabatic energies for rep_sh 0 - so diabatic hops get the same detailed balance

      - 40: based on possibility to conserve energy using tcnbra_ekin variables (for TC-NBRA)
  */
  int hop_acceptance_algo;


  /**
    Options to control nuclear momenta changes upon successful or frustrated hops.

    Options:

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
    An accepted hop whose energy difference the chosen rescaling cannot absorb or supply
    (null or vanishing direction, no kinetic energy to draw on) is reverted as a frustrated
    hop, with a once-per-process warning naming the pair - the consistent pairs (10 with
    100/101, 11 with 110/111, 20 with 200/201, 21 with 210/211) never trigger it
  */
  int momenta_rescaling_algo;


  /**
    A flag to turn on/off the Jasper-Truhlar criterion for reversal of velocities on frustrated hops.
    According to: Jasper, A. W.; Truhlar, D. G. Chem. Phys. Lett. 2003, 369, 60− 67

    Options:
    
      - 0: don't use this criterion (naive handling)
      - 1: use it [ default ] - the velocities are reversed along the direction d_{a,j} if
        a) (F_a * d_{a,j}) * (F_j * d_{a,j}) < 0 and b) (v * d_{a,j}) * (F_j * d_{a,j}) < 0 
        where a - is the active state index;  Only in effect, if `momenta_rescaling_algo == 201`
        

  */
  int use_Jasper_Truhlar_criterion;


  /**
    A flag to scale the proposed hopping probabilities by the
    Boltzmann factor. This is needed for the libra_py/workflows/nbra calculations, where the hop proposal 
    probability also includes the factor to account for the hop acceptance probabilities

    Options:

      - 0: don't scale [ default ]
      - 1: do scale
  */
   int use_boltz_factor;


  //=========== FSSH2 options ==========
  /**
    Whether to use the revised FSSH2

    Options:

      - 0: use the FSSH2 as it was formulated in the original paper [ default ]
      - 1: apply the revised version 
  */
  int fssh2_revision;


  //=========== FSSH3 options ==========
  /**
    The size of the vectorized density matrix in equations to determine hopping probabilites/fluxes

    Options:

      - 0: N elements - only populations; the matrices are overdetermined [ default - the live proposal ]
      - 1: N^2 elements - first N elements are populations, then Re and Im parts of upper-triangular coherences
                         that is rho_{0,1}, rho_{0,2}, ... rho_{0,N-1}, rho_{1,2}, ... rho_{1,N-1}, ... rho_{N-2,N-1}
                         (the uncalled hopping_probabilities_fssh3_dev alone - sanity_check refuses it with tsh_method 8)
  */
  int fssh3_size_option;

  /**
    The approach to determine the hopping probabilities:

    Options:

      - 0: based on master equation, rho(t+dt) = J * rho(t);  J matrix contains hopping probabilities directly  [ defualt ]
      - 1: based on kinetic approach, drho/dt = J * rho; J matrix contains fluxes
      - 2: the kinetic approach with the banded initial guess of the rate matrix in run_opt
    (the GFSH branches of -1 exist in the uncalled hopping_probabilities_fssh3_dev alone - not an option)
  */
  int fssh3_approach_option;

  /** 
    The matrix decomposition method for solving the least-squares problem - read by the uncalled
    hopping_probabilities_fssh3_dev alone: the live proposal fits the rate matrix by run_opt's gradient
    descent and has no decomposition step, so the value is inert under tsh_method 8.

    Options:
      - 0: bdcSvd
      - 1: fullPivLu
      - 2: fullPivHouseholderQr
      - 3: completeOrthogonalDecomposition [ default ]
  */
  int fssh3_decomp_option;

  
  /**
    The time-step of the optimization procedure in the FSSH3 calculations
    Default: 0.001 a.u.
  */
  double fssh3_dt;


  /**
    The maximal number of steps in the FSSH3 optimization step
    Default: 1000
  */
  int fssh3_max_steps;


  /**
    FSSH3 error tolerance
    Default: 1e-7
  */
  double fssh3_err_tol;

  
  //=========== QTSH options ==========
  /**
    Whether to use QTSH
    
    Options:

      - 0: don't apply [ default ]
      - 1: use it 
  */
  int use_qtsh;
  
  
  /**
    Nonclassical force options in the adiabatic QTSH. Only used with `use_qtsh == 1`

  Options:
      - 0: Considering only the first-order force, i.e., off-diagonal Ehrenfest force
      - 1: The whole force including the second-order term is used [default]

  */
  int qtsh_force_option;


  //=========== KC-RPMD options ==========
  /**
    Whether to use KC-RPMD 
    
    Options:

      - 0: don't apply [ default ]
      - 1: use it 
  */
  int use_kcrpmd;
 
  /**
    KC-RPMD free energy parameter eta
    Default: 6.28 (dimensionless)
  */
  double kcrpmd_eta;

  /**
    KC-RPMD kinetic constraint parameter a
    Default: 0.1 (dimensionless)
  */
  double kcrpmd_a;

  /**
    KC-RPMD heavy-side parameter b
    Default: 1000. (dimensionless)
  */
  double kcrpmd_b;

  /**
    KC-RPMD kinetic constraint switching parameter c
    Default: 1.0 (dimensionless)
  */
  double kcrpmd_c;

  /**
    KC-RPMD Langevin frictional coefficient within donor-acceptor basin 
    Default: 0.0 a.u. (inverse time)
  */
  double kcrpmd_gamma;

  /**
    KC-RPMD Langevin frictional coefficient within kinked-pair regime 
    Default: 0.0 a.u. (inverse time)
  */
  double kcrpmd_gammaKP;

  
  ///===============================================================================
  ///================= Decoherence options =========================================
  ///===============================================================================

  /**
    Selector of the method to incorporate decoherence.

    Options:

      - [-1]: no decoherence [ default ]
      - 0: SDM and alike (in the hopping basis of rep_sh - the Lowdin diabatic variable, lists and rates under 0)
      - 1: instantaneous decoherence options (ID-S, ID-A, ID-C)
      - 2: AFSSH - refused: its application apply_afssh is commented out upstream (2022-11-07) and
           nothing else dispatches on 2
      - 3: BCSH of Linjun Wang (in the hopping basis of rep_sh - the Lowdin diabatic variable, lists and rates under 0)
      - 4: MF-SD of Bedard-Hearn, Larsen, Schwartz (in the hopping basis of rep_sh - the Lowdin diabatic variable, lists and rates under 0) - the diabatic
           collapse rescales the momentum isotropically, as the diabatic hop rescaling does
      - 5: SHXF of Min
      - 6: MQCXF
      - 7: DISH, rev2023 (in the hopping basis of rep_sh - the Lowdin diabatic variable, lists and rates under 0)
      - 8: the instantaneous decoherence in the diabatic basis - for the diabatic hopping (rep_sh 0): the
           variants of 1 on the diabatic state lists, the collapses and projections on the Lowdin diabatic state
           (the plain diabatic state for an identity metric), written through into the propagated adiabatic
           variable under rep_tdse 1 / 3 - 1 is its adiabatic twin for rep_sh 1 (sanity_check pairs them)
      - 9: SCOTSH = state coherence transfer TSH (experimental) - the adiabatic hopping alone (rep_sh 1)

  */
  double decoherence_algo;


  /**
    Corresponds to the "tol" parameter in the sdm function. It controls 
    how much the norm of the old state can be larger than 1.0  before the 
    code stops with the error message [ default: 0.0 ]

    Note: only matters if decoherence_algo == 0
  **/
  double sdm_norm_tolerance;


  /**
    Selects the how to sample decoherence events in the DISH.
    Possible options:
      - 0: compare the coherence time counter with the decoherence time (simplified DISH) 
      - 1: compare the coherence time counter with a time drawn anew at every step from the exponential distribution
           with the parameter lambda = 1/decoherence time. A state alone then has its event after about
           sqrt(pi * decoherence time * dt / 2) on average - sooner than the decoherence time and dependent on the time
           step, not the Poisson statistics the original DISH meant (the option 2 gives those) [ default ]
      - 2: events without a memory: whatever its counter says, a state has an event in a step with the probability
           that dish_decoherence_event_probability selects, and at most one state of a trajectory has one
           (probabilities that sum to more than 1 are scaled down together)
      - 21: events without a memory as with 2, but every state draws on its own, and all states with an event in a
            step are handled in that step one after another, in a random order
      - 22: a number kept per state: it is drawn from the exponential distribution of mean 1 and every step uses up
            dt/decoherence time of it, also while the state waits. A state with nothing left of its number has its
            event - one state of a trajectory in a step - and its new number is added to what the old one went below
            zero by. A state's events come at the rate 1/decoherence time at any time step, as long as the states of
            a trajectory ask for less than one event a step

    Note: only matters if tsh_method == 5
  **/
  int dish_decoherence_event_option;

  /**
    The probability of a decoherence event of a state in one time step, read by the options 2 and 21 of
    dish_decoherence_event_option.
    Possible options:
      - 0: dt/decoherence time - the mean time between the events of a state is its decoherence time, and the chance
           of no event over a time T is that of a rate higher by about the factor 1 + dt/(2 decoherence time)
      - 1: 1 - exp(-dt/decoherence time) - the chance of no event of a state over a time T is
           exp(-T/decoherence time) at any time step [ default ]
  **/
  int dish_decoherence_event_probability;


  /**
    Type of dephasing times/rates calculation:

      - -1: set all dephasing rates to zero [ default ]
      - 0: use the rates read out from the input 
      - 1: use the energy-based decoherence method (EDC)    
      - 2: Schwartz - mean-field Force-based decoherence (Schwartz 1), using inv_alpha (under rep_tdse 2 / 3
           the mean-field force comes from the density matrix)
      - 3: Schwartz - pair-wise-based decoherence, (Schwartz 2), using inv_alpha
      - 4: Schwartz - mean-field Force-based decoherence (Schwartz 1), but using interaction width (under
           rep_tdse 2 / 3 from the density matrix as well)
           - both Schwartz-1 forms (2 and 4) compare the state forces with the mean-field force without the
           derivative-coupling term for the bare-energy integrators (0-2, 9-12, 19) and with it otherwise, the
           convention of ehrenfest_force_option 1 / 0
      - 5: Gu-Franco (|rho_ij| sqrt(4 lambda kB T) - under rep_tdse 2 / 3 read from the density matrix)
           needs reorg_energy > 0 (lambda, no physical default) and Temperature > 0 (T), refused otherwise

    With isNBRA == 1 and ntraj > 1 options 2 and 4 are rejected -
    Schwartz 1 builds per-trajectory mean-field forces on the single
    shared child - use 1 (EDC, the NBRA convention) or 0
  */  
  int decoherence_times_type;


  /**
    MATRIX(ndof, 1) of 1/alpha - the parameters used in GWP in
    computing decoherence rates [ default: NULL ]
  */
  MATRIX* schwartz_decoherence_inv_alpha;
  
  /**
    MATRIX(ndof, 1) - the parameters for the spatial extent of NAC in
    computing decoherence rates [ default: NULL ]
  */
  MATRIX* schwartz_interaction_width;


  /**
    An empirical parameter used in the EDC method: [ default = 1.0 Ha ]
  */ 
  double decoherence_C_param;


  /**
    An empirical parameter used in the EDC method: [ default = 0.1 Ha ]
  */ 
  double decoherence_eps_param;


  /**
    A flag to apply the dephasing-informed approach of Sifain et al 
    to correct dephasing times: 

      - 0: don't apply [ default ]
      - 1: use it 
  */
  int dephasing_informed; 


  /**
    Option to control the instantaneous decoherence methodology,
    only used with decoherence_algo == 1

      - 0: ID-S
      - 1: ID-A [default] - if the proposed hop is not successful, we project back to the initial state
                            if the proposed hop is accepted - we project onto that state
      - 2: ID-C - consistent ID - an experimental algorithm
      - 3: ID-A, new: if the proposed hop is not successful, we project out the proposed states
                      if the proposed hop is accepted - we project onto that state
      - 4: ID-F, new: if the proposed hop is not successful, we project out the proposed states
                      but we don't do anything if the hop is successful
  */
  int instantaneous_decoherence_variant;


  /**
    How to collapse wavefunction amplitudes in the decoherence schemes - every amplitude collapse takes it (the
    instantaneous decoherence, DISH, DISH rev2023, BCSH, MF-SD, SHXF / MQCXF and the diabatic twins); the density
    forms carry no phase. A collapse leaves a global phase per trajectory, so the option moves the saved amplitudes'
    phase and no observable:
      - 0: by rescaling the magnitude of the amplitude vector elements, but preserving "phase" [ default ]
      - 1: by resetting the amplitudes to 1.0+0.0j. This option changes phase 

  */
  int collapse_option;


  /**
    Dephasing rates provided by user
    [ default : NULL ]
  */
  MATRIX* decoherence_rates;


  /**
    A matrix that contains the averaged moduli of the energy gaps:
    E_ij = <|E_i - E_j|>
    It is needed when dephasing_informed option is used
    [ default : NULL ]
  */
  MATRIX* ave_gaps;


  /**
    MATRIX(ndof, 1) Widths of all DOFs for Gaussian function as an 
    approximation to adiabatic wave packets. According to the choice of the Gaussian width approximation,
    this parameter has different meanings:
                
        - A constant width in the fixed-width approximation, that is, `use_td_width == 0`
        - The initial width in the free-particle Gaussian wave packet approximation, that is, `use_td_width == 1`
        - The interaction width in the Schwarz scheme, that is, `use_td_width == 2`
        - No influence on the dynamics since the width will be determined by internal variables in the Subotnik scheme, 
          that is, `use_td_width == 3`

    Only used with independent-trajectory XF methods, that is, `decoherence_algo == 5 or 6`
    [ default : NULL ]
  */
  MATRIX* wp_width;


  /**
    MATRIX(ndof, 1) The velocity of Gaussian wave packet in the free-particle Gaussian  approximation, 
    that is, `use_td_width == 1` Only used with independent-trajectory XF methods, that is, 
    with `decoherence_algo == 5 or 6` [ default : NULL ]
  */
  MATRIX* wp_v;


  /**
    A population threshold for creating/destroying auxiliary trajectories. [ default: 0.01 ]. 
    Only used with independent-trajectory XF methods, that is, with `decoherence_algo == 5 or 6`
  */
  double coherence_threshold;


  /**
    The masking parameter for computing nabla phase vectors. [ default: 0.0001 Ha ]
    Only used with the MQCXF method, that is, `decoherence_algo == 5`
  */
  double e_mask;


  /**
    Whether to use the decoherence force in MQCXF. The corresponding electronic propagation 
    is adjusted for the energy conservation. Only used with `decoherence_algo == 6`

  Options:
      - 0: don't use it, so for XF-methods this is only Ehrenfest-like force; EhXF [ default ]
      - 1: The whole force including the XF-correction; MQCXF 

  */
  int use_xf_force;


  /**
    Whether to project out the density on an auxiliary trajectory when its motion is classically 
    forbidden. Only used with independent-trajectory XF methods, that is, `decoherence_algo == 5 or 6`
 
    Options:
        - 0: don't [default]
        - 1: do
  */
  int project_out_aux;


  /**
    Turning-point algorithm for auxiliary trajectories. Only used with independent-trajectory XF methods, 
    that is, `decoherence_algo == 5 or 6`

    Options:
        - 0: no treatment of a turning point
        - 1: collapse to the active state [default]
        - 2: fix auxiliary positions of adiabatic states except for the active state
        - 3: keep auxiliary momenta of adiabatic states except for the active state
  */
  int tp_algo;
  

  /**
    Whether to use the td Gaussian width for the nuclear wave packet approximation
    This option can be considered when it comes to unbounded systems.
    This approximation is based on a nuclear wave packet on a free surface:
    \sigma_x(t)=\sqrt[\sigma_x(0)^2 + (wp_v * t)^2]
    Only used with independent-trajectory XF methods, that is, `decoherence_algo == 5 or 6`
  
    Options:
        - 0: no td width; use the fixed-width Gaussian approximation [ default ]
        - 1: the td Gaussian width from a free particle Gaussian wave packet, \sigma(t)=\sqrt[\sigma(0)^2 + (wp_v * t)^2]
        - 2: the Schwarz scheme where the width depends on the instantaneous de Broglie 
             wavelength, \sigma(t)^(-2) = [\sigma(0)^2 * P/ (4 * PI) ]^2
        - 3: the Subotnik scheme where the width is given as a sum of pairwise widths depending on the auxiliary 
             variables, \sigma_ij(t)^2 = |R_i - R_j| / |P_i - P_j| 

  */
  int use_td_width;


  /**
    For SCOTSH: 
    Gap correlation time - to control the calculation of decoherence rates via the running-average of the 
    the energy gap fluctuations 

    Should be multiples of integration time-step dt.
    [ units: a.u. of time, default: 41.0 a.u. = 1 fs ]
  */
  double gap_correlation_time;


  ///===============================================================================
  ///================= NBRA options =========================================
  ///===============================================================================

  /**
    A flag for NBRA calculations. Since in NBRA, the Hamiltonian is the same for all the trajectories
    we can only compute the Hamiltonian related properties once for one trajectory and increase the speed of calculations.
    If we set the value to 1 it will consider the NBRA type calculations and other integers the Hamiltonian related properties
    are computed for all trajectories.

    Options:
      - 0: no NBRA - Hamiltonians for all trajectories are computed explicitly [ default ]
      - 1: the NBRA is involved - the calculations of the Hamiltonian are conducted for only 1 trajectory, 
           and re-used by all other SH trajectories.  

    With ntraj > 1 this admits only the file-based-NBRA parameter
    island: force_method 0, nac_update_method 0 or 2, and
    decoherence_times_type other than 2 or 4 - plus the state-enforced
    live-force peninsula (force_method 1 + enforce_state_following 1 +
    momenta_rescaling_algo 0 + ensemble 0, classical-path on-the-fly
    NBRA). Off-island combinations need per-trajectory quantities the
    shared child cannot supply and are rejected at the head of
    update_Hamiltonian_variables
  */
  int isNBRA;

  /**
    Whether to keep the diabatic density matrix dm_dia updated along the
    dynamics. In the adiabatic representations (rep_tdse = 1 or 3) it is a
    derived quantity costing two nadi x nadi matrix products per trajectory
    per step. Options:
      -  1: always compute [ the legacy behavior and the C++-level default ]
      -  0: never compute
      - -1: auto - resolved to 0/1 by dynamics/tsh/compute.py based on
            rep_tdse, rep_sh and the requested outputs ("D_dia")
  */
  int compute_dm_dia;

  /**
    The number of OpenMP threads used in the per-trajectory loops of the TSH
    machinery (electronic propagation, amplitude and density-matrix updates,
    projector updates). Only deterministic, per-trajectory-independent work is
    parallelized - hop decisions and the other consumers of the random number
    generator stay serial - so the results are identical for any value of
    this parameter. Compose the total budget with any process-level
    parallelism (e.g. Pool batches x omp_num_threads). [ default: 1 ]
  */
  int omp_num_threads;


  ///===============================================================================
  ///================= Entanglement of trajectories ================================
  ///===============================================================================

  /**
    A selector of a method to couple the trajectories in this ensemble.

    Options:
      - 0: no coupling [ default ]
      - 1: ETHD
      - 2: ETHD3 (experimental)
      - 22: another flavor of ETHD3 (experimental)
    (no RPMD coupling exists - the former 3 named no code)
  */
  int entanglement_opt;


  /**
    Gaussian exponents that dresses up the trajectories in the ETHD3 method
    in the coordinate space, that is   ~exp(-alpha*(R-R0)^2 ) [ default: 0.0 ]
  */
  double ETHD3_alpha;


  /**
    Gaussian exponents that dresses up the trajectories in the ETHD3 method
    in the momentum space, that is   ~exp(-beta*(P-P0)^2 ) [ default: 0.0 ]
  */
  double ETHD3_beta;


  ///===============================================================================
  ///================= QTAG parameters =============================================
  ///===============================================================================

  /**
    How to approximate the Hamiltonian matrix elements for trajectories that belong 
    to different (or same) surfaces

    Options:
      - 0 : BAT [ default ]
      - 1 : LHA
      - 2 : LHAe
      - 3 : BATe 
  */
  int qtag_pot_approx_method;

  ///===============================================================================
  ///================= Bath, Constraints, and Dynamical controls ===================
  ///===============================================================================

  /**
    Temperature of the system, K - read also in NVE runs by the Boltzmann hop acceptances (hop_acceptance_algo 31 / 32),
    the Boltzmann scaling of the proposals (use_boltz_factor), the KC-RPMD forces and the Gu-Franco rates
    (decoherence_times_type 5) - must not be negative, and 0 K is refused by the KC-RPMD forces (force_method 4,
    use_kcrpmd 1), the acceptance 32 and the Gu-Franco rates, which have no zero-temperature limit [ default: 300 K]
  */ 
  double Temperature;


  /**
    Which ensemble to use in the dynamics. 

    Options:
      - 0: NVE [ default ]
      - 1: NVT
  */
  int ensemble;

  
  /**
    Thermostat parameters 
  */
  bp::dict thermostat_params;


  /**
    Thermostat DOFs

    This list contains the indices of nuclear DOFs which shall be coupled to a thermostat directly.
    [ default: [] ]
  */
  vector<int> thermostat_dofs;


  /**
    Quantum-classical partitioning

    This list of integers contains the indices of nuclear DOFs which chall be treated "quantum-mechanically", well
    including with TSH that is. These DOFs will determine the velocity-rescaling-based acceptance of the hops,
    and these DOFs will be rescaled when the transition is accepted 
    [ default: [0] ]
  */
  vector<int> quantum_dofs;


  /**
    Constrained DOFs

    This list of integers contains the indices of the nuclear DOFs to be constrained - their momenta will be constantly 
    reset to zero, so the corresponding coordinates will stay fixed
    [ default: [] ]
  */
  vector<int> constrained_dofs; 


  /** 
    the nuclear and electronic integration timesteps [ units: a.u. of time, default: 41.0 a.u. = 1 fs ]
  */
  double dt;


  /**
    the number of electronic integration substeps per a nuclear step, such that dt_el = dt_nucl / num_electronic_substeps
  */
  int num_electronic_substeps; 


  /**
    the method for electronic TD-SE integration:

    rep_tdse = 0 (diabatic): 1** - with NBRA. The diabatic basis needs no reprojection, so the adiabatic variants
    that differ only by the T dressing coincide here - a metric that moves within the step takes the Lowdin-frame form
    of every step, an electronic substep its own share of that move

        -1              - No propagation

         0              - Lowdin exp_ with 2-point Hvib_dia 
         1              - based on QTAG propagator
         2              - based on modified QTAG propagator (Z at two times): the amplitudes follow the eigenvectors
                          of ham_dia - no transfer between its eigenstates, the solver's sign of each eigenvector
                          enters the diabatic amplitudes, Hvib_dia's NAC is not read
         3              - non-Hermitian integrator with 2-point Hvib_dia
         4, 5, 6        - the same 2-point step as 3
         7, 8           - split 2-point: exp(old half), exp(new half), the metric moving half-way in each
         9              - 2-point Hvib_dia with the second Magnus term: exp(-i (A + B) dt/2 + (dt^2/12) [A, B]), A the old
                          and B the new S^-1 Hvib_dia - for Hvib_dia linear in the step 0 and 3-6 have the error constant
                          -1/12 and 7, 8 have +1/24, this one neither
        10              - crude splitting by rotations: old half, new half
        11              - symmetric splitting by rotations: old quarter, new half, old quarter
        12, 14, 15      - 2-point Hvib_dia by rotations
        13              - 1-point Hvib_dia (the old Hamiltonian) by rotations
        19              - same as 9, but with rotations

      The variants by rotations (10-15, 19) split the pairwise couplings of Hvib_dia - a symmetric splitting, second
      order in |coupling| dt / hbar. A diabatic Hamiltonian carries its couplings off the diagonal, so they follow
      their exp_ partners only while |coupling| dt / hbar << 1: at 0.24 rad a step the populations are off by 0.7
      within 2e4 steps where 9 is off by 0.01 (in the adiabatic representation the propagated matrix is nearly
      diagonal and the twins agree to 1e-4)
    
    rep_tdse = 1 (adiabatic):  1** - with NBRA

        -1              -  No propagation

         0              -  ld, with crude splitting,  with exp_  [ default ]
         1              -  ld, with symmetric splitting, with exp_
         2              -  ld, original, with exp_
         3              -  1-point, Hvib integration, with exp_
         4              -  2-points, Hvib integration, with exp_ (undressed average - loses the coupling at eigenvector flips,
                           averages two labellings at a step that relabels states)
         5              -  2-points, Hvib integration with the new point T-dressed, with exp_
         6              -  same as 4, but without projection matrices (T_new = I) - refused at a step whose projector moves
                           a label
         7              -  split 2-point Hvib: exp(old half), T-dressed exp(new half), one reprojection
         8              -  the same propagator as 7
         9              -  ld, original with the second Magnus term: exp(-i (A + B) dt/2 + (dt^2/12) [A, B]), A the old and
                           B the new Hamiltonian in the old frame - for H linear in the step 2 has the error constant
                           -1/12 and 0 has +1/24, this one neither
      The projector family must match the integrator family (enforced by sanity_check):
      0-2, 9 and 10-12, 19 need a rotation projector (state_tracking_algo -1/5/6 or their label twins -12/52/62),
      3-8 and 13-15 a relabel projector (state_tracking_algo 0/1/2/21/22) - the +100 variants share the
      classification.

        10              -  same as 0, but with rotations
        11              -  same as 1, but with rotations
        12              -  same as 2, but with rotations
        13              -  same as 3, but with rotations
        14              -  same as 4, but with rotations (the same at flips and relabels)
        15              -  same as 5, but with rotations
        19              -  same as 9, but with rotations

    rep_tdse = 2 ( diabatic, density matrix formalism): 1** - with NBRA

         0              -  mid-point Hvib with the second-point correction of Hvib
         9              -  same as 0 with the second Magnus term (i dt/12) (A S^-1 B - B S^-1 A) in the mid-point Hamiltonian

    rep_tdse = 3 ( adiabatic, density matrix formalism): 1** - with NBRA

         0              -  the twin of the amplitude integrator 0: rho -> U rho U^H with its two half exponentials
                           around the relabel
         1              -  the twin of the amplitude integrator 1 (the symmetric splitting B T A T^H B on rho)

        10              -  the twin of the amplitude integrator 10 (the rotation propagator on the columns of rho)
        11              -  the twin of the amplitude integrator 11 (the symmetric splitting with rotations)
         9              -  same as 0 with the second Magnus term (i dt/12) [A, B] in the mid-point Hamiltonian
        19              -  same as 9, but with rotations of the Liouvillian - not the twin of the amplitude 19, the trace
                           kept to the rotation sequence's own error
        20              -  Zhu Liouvillian - a scheme of its own, not a twin: the coherence phases driven by
                           sqrt(E_tot - E_i) with the total energy of the active state (TSH runs only)

  */
  int electronic_integrator;


  /**
    Whether transform the amplitudes by the T transformation matrix
         0              - do not transform by the T matrix (naive, but potentially correct approach): the switch that
                          assume_always_consistent 1 is, with its rules
         1              - do transform it (as in LD, but maybe not needed if we directly transform basis)
  */
  int ampl_transformation_method;
  
   
  /**
    If set to True (1), we will force the reprojection matrix T_new to be the identity matrix. This effectively
    removes basis-reprojection (local diabatization) approach and turns on the "naive" approach where
    no trivial crossings exist - a step whose projector moves a label is refused. ampl_transformation_method 0 is the
    same switch.

    Options:

      - 0: No - we do want to use the LD approaches by default. [ default]
      - 1: Yes - with couplings computed along the run (nac_update_method 1 or 2) set do_nac_phase_correction 1:
           do_phase_correction does not reach the amplitudes, and an eigenvector that switches its sign makes the
           population transfer through that passage wrong
  */
  int assume_always_consistent;

 
  /**
    Flag setting to use the thermal correction to NBRA: 0 - no (default approach); 1 - rescale NACs
  */
  int thermally_corrected_nbra;


  /**
    After a change of the active state (an accepted hop, a relabel at a crossing), call the model back at
    the same geometry for the force of the NEW active state (compute_dynamics hands
    params["force_refresh"] = {trajectory: new state} to the model and ingests the returned d1ham_adi alone -
    a relabel's before the second half kick, a hop's after the hops): 0 - no, 1 - yes, for models that hand over
    the force of their active state alone (the on-the-fly drivers under force_source "active_state"), whose new
    state's row is NaN (not handed over) after a hop and whose next half kick would otherwise run force-free.
    Needs force_method 1, rep_sh 1 and isNBRA 0.
  */
  int hop_force_refresh;


  /**
    Total energy of the system - should be set according to the initial condition of the experiment
    Used by the nbra rescaling approach (experimental method) [ units: a.u. ]
    Default = 0.01 a.u.
  */ 
  double total_energy;


  /**
    Frequency of the auxiliary thermostats in the TC-NBRA method
    Default = 0.001
  */
  double tcnbra_nu_therm; 


  /**
    Length of the auxiliary NHC thermostat in the TC-NBRA method [units: unitless]
    Default = 1 
  */
  int tcnbra_nhc_size;


  /**
    Whether to rescale NACs to reflect the fact that the instantaneous velocities 
    may be different from those in the ground state sampling. This would rescale off-diagonal
    elements of NAC, Hvib, and time-overlap matrices. Does not rescale derivative coupling
    vectors cause the chances are - they won't be used in NBRA or if they are used, it is not
    NBRA anymore.
    0 - do not rescale NACs etc. 
    1 - do rescale them [ default ]
  */
  int tcnbra_do_nac_scaling;
  

  /**
    Properties to save

    A Python list contains property name to print out. This variable won't affect the dynamical results directly,
    but is read for reducing redundant calculations.
  */
  bp::list properties_to_save;


  /**
    Reorganization energy of the bath, Ha - the lambda of the Gu-Franco rates (decoherence_times_type 5), which
    refuse a non-positive value (no physical default)
    default: 0.0 Ha
  */
  double reorg_energy;
  


  dyn_control_params();
  dyn_control_params(const dyn_control_params& x);
  ~dyn_control_params();

  void sanity_check();
  int rotation_projector() const;   ///< 1 for the St-rotation projectors -1, 5, 6 and their label twins -12, 52, 62
  int no_reprojection() const;      ///< 1 under assume_always_consistent 1 or ampl_transformation_method 0: T taken as I
  void set_parameters(bp::dict params);

  /// the MATRIX parameters (NULL = unset) take a copy of x, the matrix held before is freed
  static void set_matrix_parameter(MATRIX*& slot, const MATRIX& x);



  friend bool operator == (const dyn_control_params& n1, const dyn_control_params& n2){
    return &n1 == &n2;
  }
  friend bool operator != (const dyn_control_params& n1, const dyn_control_params& n2){
    return !(n1 == n2);  // only compare addresses
  }


};




/// the option groups of the hop machinery - the one definition of the code lists the sanity rows and the
/// rescaling helpers read (the dispatch chains compare the codes themselves)
int rescaling_is_uniform(int res);        ///< 100, 101, 110, 111 - the kinetic energy rescaled uniformly
int rescaling_is_directional(int res);    ///< 200, 201, 210, 211 - the momentum rescaled along a vector
int rescaling_along_nac(int res);         ///< 200, 201 - along the derivative coupling (210, 211: the force difference)
int rescaling_reads_adiabatic(int res);   ///< 100, 101, 200, 201, 210, 211, 40 - adiabatic energies or vectors
int rescaling_reads_diabatic(int res);    ///< 110, 111 - diabatic (Lowdin) energies
int acceptance_reads_adiabatic(int acc);  ///< 10, 20, 21, 40
int acceptance_reads_diabatic(int acc);   ///< 11

} // libdyn
}// liblibra

#endif // DYN_CONTROL_PARAMS_H
