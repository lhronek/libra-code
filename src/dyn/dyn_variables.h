/*********************************************************************************
* Copyright (C) 2021-2023 Alexey V. Akimov
*
* This file is distributed under the terms of the GNU General Public License
* as published by the Free Software Foundation, either version 3 of
* the License, or (at your option) any later version.
* See the file LICENSE in the root directory of this distribution
* or <http://www.gnu.org/licenses/>.
*
*********************************************************************************/
/**
  \file dyn_variables.h
  \brief The file implements a class to store the dynamical variables of need for various methods
*/


#ifndef DYN_VARIABLES_H
#define DYN_VARIABLES_H

#if defined(USING_PCH)
#include "../pch.h"
#else
#include <boost/python.hpp>
#include <boost/python/suite/indexing/vector_indexing_suite.hpp>
#endif 

#include "../math_linalg/liblinalg.h"
#include "../math_random/librandom.h"
#include "../math_specialfunctions/libspecialfunctions.h"
#include "../nhamiltonian/libnhamiltonian.h"
#include "dyn_control_params.h"
#include "thermostat/Thermostat.h"



/// liblibra namespace
namespace liblibra{


using namespace liblinalg;
using namespace librandom;
using namespace libnhamiltonian;


/// libdyn namespace
namespace libdyn{

using namespace libthermostat;

namespace bp = boost::python;



CMATRIX transform_amplitudes(int rep_in, int rep_out, CMATRIX& C, nHamiltonian& ham);


class dyn_variables{

  public:

  ///================= Dimension numbers ===================

  /**
    The number of diabatic states in the data dimension
    
    Options:
     any non-negative integer number
  */
  int ndia;


  /**
    The number of adiabatic states in the data dimension
    
    Options:
     any non-negative integer number
  */
  int nadi;


  /**
    The number of nuclear degrees of freedom in the data dimension
    
    Options:
     any non-negative integer number
  */
  int ndof;


  /**
    The number of trajectories in the data dimension
    
    Options:
     any non-negative integer number
  */
  int ntraj;


  ///================= Electronic variables, for OOP implementation ===================
  /**
    Status of the electronic vars

    0 - not allocated;
    1 - allocated
  */
  int electronic_vars_status; 

  /**
    SQC window settings recorded at the window-sampled initialization
    (init_type 5 square / 6 triangle): the window used by the default
    compute_average_sqc_pop(rep) binning and its Meyer-Miller gamma
  */
  int sqc_window;
  double sqc_gamma;

  /**
    Electronic amplitudes in diabatic representation
    
    Options:
     CMATRIX(ndia, ntraj)
  */
  CMATRIX* ampl_dia; 


  /**
    Electronic amplitudes in adiabatic representation
    
    Options:
     CMATRIX(nadi, ntraj)
  */
  CMATRIX* ampl_adi; 


  /**
    Electronic Meyer-Miller "coordinate" variables:
    ampl_adi = (q_mm + i * p_mm)/sqrt(2)

    Options:
    MATRIX(nadi, ntraj)
  */
  MATRIX* q_mm;


  /**
    Electronic Meyer-Miller "momentum" variables:
    ampl_adi = (q_mm + i * p_mm)/sqrt(2)

    Options:
    MATRIX(nadi, ntraj)
  */
  MATRIX* p_mm;


  /**
    Cumulative projection matrices for adiabatic states:

    |psi_adi_ordered(t)> = |psi_adi_raw(t)> * proj_adi(t)

    Options:
    vector<ntraj, CMATRIX(nadi, nadi)>
  */
  vector<CMATRIX*> proj_adi;

  /**
    The label permutation of the step under the label twins of the rotation projectors (state_tracking_algo
    -12, 52, 62): proj_perm[traj][i] is the new label of old state i by the Jonker-Volgenant assignment of
    |T|^2, T the step's transform in proj_adi - update_active_states moves the active state by it while
    label_assignment is 1, by the largest weight of its moved unit vector otherwise. Like proj_adi it is NOT
    persisted across restarts.

    Options:
    vector<ntraj, vector<nadi, int>>
  */
  vector< vector<int> > proj_perm;

  /**
    1 while update_active_states moves the active state by proj_perm (the label twins -12, 52, 62), 0 for the
    largest-weight rule - set by update_proj_adi every step from state_tracking_algo
  */
  int label_assignment;

  /**
    The cumulative local-diabatization frame V(t_n) = T_n V(t_n-1),
    V(0) = I (ham_transform_method == 4): ham_dia = V^H ham_adi V is
    the t0-anchored transported basis. Identity until transform 4 runs -
    like proj_adi it is NOT persisted across restarts.
    Options: CMATRIX(nadi, nadi) x ntraj
  */
  vector<CMATRIX*> ld_frame;

  /**
    Nonzero when ham_adi or ld_frame changed since the last transform-4
    rotation - the type-1 hook rotates only then. Any new mutator of
    ham_adi or ld_frame under ham_transform_method == 4 must set it
  */
  int ld_frame_stale;


  /**
    Electronic density matrix in diabatic representation
    
    Options:
     vector<ntraj, CMATRIX(ndia, ndia)>
  */
  vector<CMATRIX*> dm_dia; 


  /**
    Electronic density matrix in adiabatic representation
    
    Options:
     vector<ntraj, CMATRIX(nadi, nadi)>
  */
  vector<CMATRIX*> dm_adi; 


  /**
    Active states for each trajectory
    
    Options:
     vector<int> act_states(ntraj)
  */
  vector<int> act_states;
  

  /**
    Diabatic active states for each trajectory
    
    Options:
     vector<int> act_states_dia(ntraj)
  */
  vector<int> act_states_dia;
  Random image_rnd;              ///< the generator of the active-state image draws (set_active_states_diff_rep) - seeded once from the
                                 ///< main generator's seed, not its stream, so a saved property that needs the image leaves the hop decisions untouched
  int image_rnd_seeded;          ///< 0 until the first image draw seeds image_rnd


  /**
    Projections of adiabatic states onto the diabatic for all trajectories

    Options:
    vector<ntraj, CMATRIX(ndia, nadi)>
  */
  vector<CMATRIX*> basis_transform; // same as in the Hamiltonian class
  vector<CMATRIX*> ovlp_dia; // the diabatic metric, cached beside basis_transform
                             // so the ham-less rep-sync stays exact for S != I
  /**
    Per trajectory: 1 when the cached metric is the identity (the model supplies none, or the identity
    within 1e-12) - the conversions skip their metric products then
  */
  vector<int> ovlp_dia_is_identity;


  ///================= Nuclear variables, for OOP implementation ===================
  /**
    Status of the nuclear vars

    0 - not allocated;
    1 - allocated
  */
  int nuclear_vars_status; 


  /**
    Inverse nuclear masses
    
    Options:
     MATRIX(ndof, 1)
  */
  MATRIX* iM; 


  /**
    Nuclear coordinates 
    
    Options:
     MATRIX(ndof, ntraj)
  */
  MATRIX* q; 


  /**
    Nuclear momenta
    
    Options:
     MATRIX(ndof, ntraj)
  */
  MATRIX* p;


  /**
    Nuclear forces (active)
    
    Options:
      MATRIX(ndof, ntraj)
  */
  MATRIX* f;



  ///================= For A-FSSH ===================
  /**
    Status of the A-FSSH vars

    0 - not allocated;
    1 - allocated
  */
  int afssh_vars_status; 

  /**
    Moments of coordinates in the adiabatic representation for all DOFs and all trajectories
    
    Options:
     CMATRIX(nadi, nadi) x ndof x ntraj, so delta_q[itraj][idof]->get(i,j)

    For Method: A-FSSH
  */
  //CMATRIX*** dR;
  vector< vector<CMATRIX*> > dR;


  /**
    Moments of momenta in the adiabatic representation for all DOFs and all trajectories
    
    Options:
     CMATRIX(nadi, nadi) x ndof x ntraj, so delta_p[itraj][idof]->get(i,j)

    For Method: A-FSSH
    
  */
  //CMATRIX*** dP;
  vector< vector<CMATRIX*> > dP;


  ///================= For BCSH ===================
  /**
    Status of the BCSH vars

    0 - not allocated;
    1 - allocated
  */
  int bcsh_vars_status; 

  /**
    Reversal event matrix
    
    Options:
     MATRIX(nadi, ntraj)

    For Method: BCSH
  */
  MATRIX* reversal_events;
  MATRIX* reversal_events_dia;   ///< MATRIX(ndia, ntraj) - the reflection flags of the diabatic states, the diabatic BCSH (rep_sh 0)

  /**
    Status of the BLLZ (tsh_method 3, rep_lz 4) variables

    0 - not allocated (default)
    1 - allocated
  */
  int bllz_vars_status;

  /**
    Adiabatic state energies one and two steps back - the history for
    the Belyaev-Lebedev 3-point gap-minimum detection

    MATRIX(nadi, ntraj)

    For Method: LZ with rep_lz 4
  */
  MATRIX* bllz_E_prev;
  MATRIX* bllz_E_prev2;

  /**
    MATRIX(nadi, ntraj)

    The at-crossing gap per proposed channel from the last LZ/ZN
    proposal step (-1 where no crossing was detected) - the Boltzmann
    acceptance evaluates upward hops at this gap, the same geometry
    the proposal fires for. Written by every tsh_method 3/4 variant:
    rep_lz 0/1 and ZN store 2|H_ij_dia| interpolated to the diabatic
    crossing, rep_lz 2 the three-point gap parabola minimum, rep_lz 3
    its linearized-passage minimum, rep_lz 4 the BLLZ parabola minimum
  */
  int lz_gap_min_status;
  MATRIX* lz_gap_min;

  /**
    How many history levels are filled so far (0, 1 or 2)
  */
  int bllz_hist_size;

  
  ///================= For DISH ===================
  /**
    Status of the DISH vars

    0 - not allocated;
    1 - allocated
  */
  int dish_vars_status;

  /**
    Coherence times

    Options:
     MATRIX(nadi, ntraj)

    For Method: DISH
  */
  MATRIX* coherence_time;
  MATRIX* coherence_time_dia;   ///< MATRIX(ndia, ntraj) - the coherence counters of the diabatic states, the diabatic DISH (rep_sh 0)
  MATRIX* coherence_budget;     ///< MATRIX(nadi, ntraj) - what is left of each state's number, dish_decoherence_event_option 22
  MATRIX* coherence_budget_dia; ///< MATRIX(ndia, ntraj) - the same for the diabatic states, the diabatic DISH (rep_sh 0)


  ///================= For FSSH2 ===================
  /**
    Status of the FSSH2 vars

    0 - not allocated;
    1 - allocated
  */
  int fssh2_vars_status;

  /**
    Electronic density matrix in diabatic representation, at previos timestep

    Options:
     vector<ntraj, CMATRIX(ndia, ndia)>
  */
  vector<CMATRIX*> dm_dia_prev;

  /**
    Electronic density matrix in adiabatic representation, at previous timestep

    Options:
     vector<ntraj, CMATRIX(nadi, nadi)>
  */
  vector<CMATRIX*> dm_adi_prev;


  /**
    Various kinds of errors in FSSH3 approach
    Dimensions: ntraj vectors of needed maximal size (e.g. 5 is enough for now)
  */
  vector< vector<double> > fssh3_errors;


  ///============ For independent-trajectory XF method such as SHXF ============
  /**
    Status of the SHXF vars

    0 - not allocated;
    1 - allocated
  */
  int shxf_vars_status;
  
  /**
    Status of the MQCXF vars

    0 - not allocated;
    1 - allocated
  */
  int mqcxf_vars_status;

  /**
    Whether an adiabatic state interacts with the others

    Options:
     vector< vector<int> > is_mixed(ntraj, nadi)
  */
  vector<vector<int>> is_mixed;
  
  /**
    Whether the decoherence is turned on first time

    Options:
     vector< vector<int> > is_first(ntraj, nadi)
  */
  vector<vector<int>> is_first;
  
  /**
    Whether to fix an auxiliary trajectory

    Options:
     vector< vector<int> > is_fixed(ntraj, nadi)
  */
  vector<vector<int>> is_fixed;
  
  /**
    Whether to keep the auxiliary momenta

    Options:
     vector< vector<int> > is_keep(ntraj, nadi)
  */
  vector<vector<int>> is_keep;

  /**
    Nuclear coordinates of state-wise auxiliary trajectories

    Options:
     vector<ntraj, MATRIX(nadi, ndof)> 
  */
  vector<MATRIX*> q_aux;

  /**
    Nuclear momenta of state-wise auxiliary trajectories

    Options:
     vector<ntraj, MATRIX(nadi, ndof)> 
  */
  vector<MATRIX*> p_aux;

  /**
    Auxiliary momenta of previous step

    Options:
     vector<ntraj, MATRIX(nadi, ndof)> 
  */
  vector<MATRIX*> p_aux_old;
  
  /**
    Spatial derivative of the phase of coefficients of state-wise auxiliary trajectories

    Options:
     vector<ntraj, MATRIX(nadi, ndof)> 
  */
  vector<MATRIX*> nab_phase;
  
  /**
    Spatial derivative of the phase of coefficients of state-wise auxiliary trajectories

    Options:
     vector<ntraj, MATRIX(nadi, ndof)> 
  */
  vector<MATRIX*> nab_phase_old;
  
  /**
    XF Hamiltonian

    Options:
     vector<ntraj, MATRIX(nadi, nadi)> 
  */
  vector<CMATRIX*> ham_xf;
  
  /**
    Wave packet widths based on the Gaussian approximation

    Options:
     MATRIX(ndof, ntraj) 
  */
  MATRIX* wp_width;

  /**
    Quantum momenta defined as (-1) * \nabla_nuc |\chi| / |\chi|

    Options:
     MATRIX(ndof, ntraj) 
  */
  MATRIX* p_quant;
  
  /**
    Exact vector potential

    Options:
     MATRIX(ndof, ntraj) 
  */
  MATRIX* VP;
  
  /**
    Decoherence force in MQCXF

    Options:
     MATRIX(ndof, ntraj) 
  */
  MATRIX* f_xf;

  ///========= For thermally-corrected NBRA ======================
  /**
    Status of the TCNBRA vars

    0 - not allocated;
    1 - allocated
  */
  int tcnbra_vars_status;
  
  /** 
    The alpha parameters to scale NACs
  */ 
  vector<double> thermal_correction_factors;


  /**
    Auxiliary thermostats for each trajectory
    This is a list of ntraj thermostat objects
  */
  vector<Thermostat> tcnbra_thermostats;


  /**
    Kinetic energies for each trajectory
  */
  vector<double> tcnbra_ekin;
  

  ///================= For QTSH ===================
  /**
    Status of the QTSH vars

    0 - not allocated;
    1 - allocated
  */
  int qtsh_vars_status; 


  /**
    nonclassical force in QTSH

    Options:
     MATRIX(ndof, ntraj) 
  */
  MATRIX* qtsh_f_nc;
  

  ///========= For KC-RPMD ======================
  /**
    Status of the KC-RPMD vars

    0 - not allocated;
    1 - allocated
  */
  int kcrpmd_vars_status;
  
  /** 
    The classical auxiliary electronic variable mass
  */ 
  vector<double> m_aux_var;

  /** 
    The classical auxiliary electronic variable coordinate
  */ 
  vector<double> y_aux_var;

  /** 
    The classical auxiliary electronic variable momentum
  */ 
  vector<double> p_aux_var;

  /** 
    The classical auxiliary electronic variable force
  */ 
  vector<double> f_aux_var;


  ///================= Misc ===================
  /**
    The current MD time step
  */
  int timestep; 


  ///=============== For new decoherence method (let's call it simple_decoherence ) ==============
  /**
    Status of the new decoherence method vars

    0 - not allocated;
    1 - allocated 
  */
  int simple_decoherence_vars_status;

  /**
   Integrated exp( -(dt/tau(t))**2 ) over many timesteps 
   Reset to 1 at every accepted hop, separate for each trajectory
   coherence_factors[itraj][i][j]
  */
  vector< vector< vector<double> > > coherence_factors;


  /**
  Pair-wise coherene clocks for all trajectories
  coherence_clocks[itraj][i][j]
  **/
  vector< vector< vector<double> > > coherence_clocks;

  /**
  Previous and current gaps
  gap_prev[itraj][i][j]
  gap_curr[itraj][i][j]
  */ 
  vector< vector< vector<double> > > gaps_prev;
  vector< vector< vector<double> > > gaps_curr;


  /**
  Is this the first time we evaluate the gaps - for gap running averages
  is_first_gap[itraj][i][j]
  */
  vector< vector< vector<int> > > is_first_gap;

  /**
  Running averages for gaps and their squares
  mean_gap[itraj][i][j]
  mean_gap2[itraj][i][j]
  */
  vector< vector< vector<double> > > mean_gap; 
  vector< vector< vector<double> > > mean_gap2;
 
  /**
  Averaging steps
  */
  vector< vector< vector<double> > > averaging_steps;

  /**
  Gap correlation functions
  gap_fluctuations[itraj][i][j]
  */
  vector< vector< vector<double> > > gap_fluctuations;
  vector< vector< vector<double> > > gap_fluctuations_prev;

  /**
  Gap correlation functions 
  gap_correlations[itraj][i][j]
  */
  vector< vector< vector<double> > > gap_correlations;


  ///====================== For average decoherence rates
  /*
    Stores the decoherence rates between states averaged over all trajectories
  */

  MATRIX* ave_decoherence_rates;

  ///====================== In dyn_variables.cpp =====================

  void allocate_electronic_vars();
  void allocate_nuclear_vars();
  void allocate_afssh();
  void allocate_bcsh();
  void allocate_bllz();
  void allocate_lz_gap_min();
  void allocate_dish();
  void allocate_fssh2();
  void allocate_shxf();
  void allocate_tcnbra();
  void allocate_mqcxf();
  void allocate_qtsh();
  void allocate_kcrpmd();
  void allocate_simple_decoherence();


  dyn_variables(int _ndia, int _nadi, int _ndof, int _ntraj);
  dyn_variables(const dyn_variables& x); 
  ~dyn_variables();

  void set_parameters(bp::dict params);


  void set_q(MATRIX& _q){ *q = _q; }
  void set_p(MATRIX& _p){ *p = _p; }
  void set_f(MATRIX& _f){ *f = _f; }

  CMATRIX get_ampl_adi(){ return *ampl_adi; }
  CMATRIX get_ampl_dia(){ return *ampl_dia; }
  void set_ampl_adi(CMATRIX& x);   ///< the adiabatic amplitudes, nadi x ntraj - a wrong shape is refused
  void set_ampl_dia(CMATRIX& x);   ///< the diabatic amplitudes, ndia x ntraj
  void set_dm_adi(int i, CMATRIX& x);   ///< trajectory i's adiabatic density, nadi x nadi
  void set_dm_dia(int i, CMATRIX& x);   ///< trajectory i's diabatic density, ndia x ndia
  MATRIX get_q_mm(){ return *q_mm; }
  MATRIX get_p_mm(){ return *p_mm; }
  CMATRIX get_proj_adi(int i){ return *proj_adi[i]; } 
  vector<int> get_proj_perm(int i){ return proj_perm[i]; }   ///< the label permutation of trajectory i under the label twins
  int get_label_assignment(){ return label_assignment; }   ///< 1 while update_active_states moves the label by proj_perm
  CMATRIX get_ld_frame(int i){ return *ld_frame[i]; }
  void reset_ld_frame();  ///< re-anchor the transform-4 frame: V = I on every trajectory, rotation marked stale
  CMATRIX get_dm_adi(int i){  return *dm_adi[i]; }
  CMATRIX get_dm_dia(int i){  return *dm_dia[i]; }
  CMATRIX get_dm_adi(int i, int prev_steps);
  CMATRIX get_dm_dia(int i, int prev_steps);
  vector< vector<double> > get_fssh3_errors();
  vector<double> get_fssh3_average_errors();
  CMATRIX get_basis_transform(int itraj){ return *basis_transform[itraj]; }
  CMATRIX get_ovlp_dia(int itraj){ return *ovlp_dia[itraj]; }
  int get_ovlp_dia_is_identity(int itraj){ return ovlp_dia_is_identity[itraj]; }
  MATRIX get_imass(){ return *iM; }
  MATRIX get_coords(){ return *q; }
  MATRIX get_momenta(){ return *p; }
  MATRIX get_forces(){ return *f; }
  MATRIX get_wp_width(){ return *wp_width; }
  MATRIX get_p_quant(){ return *p_quant; }
  MATRIX get_VP(){ return *VP; }
  MATRIX get_f_xf(){ return *f_xf; }
  MATRIX get_coords_aux(int i){ return *q_aux[i]; }
  MATRIX get_momenta_aux(int i){ return *p_aux[i]; }
  MATRIX get_nab_phase(int i){ return *nab_phase[i]; }
  MATRIX get_qtsh_f_nc(){ return *qtsh_f_nc; }
  MATRIX get_ave_decoherence_rates(){ return *ave_decoherence_rates; }

  MATRIX get_energy_gaps(int i);
  MATRIX get_mean_energy_gaps(int i);
  MATRIX get_energy_gaps2(int i);
  MATRIX get_mean_energy_gaps2(int i);
  MATRIX get_energy_gap_fluctuations(int i);
  MATRIX get_energy_gap_correlations(int i);

  vector<double> get_m_aux_var(){ return m_aux_var; }
  vector<double> get_y_aux_var(){ return y_aux_var; }
  vector<double> get_p_aux_var(){ return p_aux_var; }
  vector<double> get_f_aux_var(){ return f_aux_var; }
  
  void get_current_timestep(bp::dict params){
    std::string key;
    for(int i=0;i<len(params.values());i++){
      key = bp::extract<std::string>(params.keys()[i]);
      if(key=="timestep") { timestep = bp::extract<int>(params.values()[i]); }
      else {continue;}
    }
  }
  


  ///====================== In dyn_variables_nuclear.cpp =====================

  void init_nuclear_dyn_var(bp::dict _params, Random& rnd);
  double compute_average_kinetic_energy();
  double compute_average_kinetic_energy(vector<int>& which_dofs);
  double compute_kinetic_energy(int itraj);
  double compute_kinetic_energy(int itraj, vector<int>& which_dofs);
  vector<double> compute_kinetic_energies();
  vector<double> compute_kinetic_energies(vector<int>& which_dofs);


  ///====================== In dyn_variables_electronic.cpp =====================

  void update_mm_variables();  ///< q_mm/p_mm from ampl_adi (ampl_adi = (q_mm + i p_mm)/sqrt2)
  void update_amplitudes(dyn_control_params& dyn_params);
  void adopt_adiabatic(dyn_control_params& dyn_params);   ///< the write-through of a corrected adiabatic variable into the propagated diabatic one (rep_tdse 0 / 2)
  void adopt_diabatic(dyn_control_params& dyn_params);    ///< the write-through of a corrected diabatic variable into the propagated adiabatic one (rep_tdse 1 / 3)
  void derive_adiabatic(dyn_control_params& dyn_params, nHamiltonian& frame);  ///< the adiabatic variable derived from the propagated diabatic one in the basis of the given Hamiltonian (rep_tdse 0 / 2)
  void adopt_adiabatic(dyn_control_params& dyn_params, nHamiltonian& frame);   ///< the write-through of adopt_adiabatic in the basis of the given Hamiltonian
  void update_amplitudes(dyn_control_params& dyn_params, nHamiltonian& ham);
  void update_amplitudes(bp::dict dyn_params, nHamiltonian& ham);
  void update_amplitudes(dyn_control_params& dyn_params, bp::object compute_model, bp::dict model_params);
  void update_amplitudes(bp::dict dyn_params, bp::object compute_model, bp::dict model_params);

  void update_density_matrix(dyn_control_params& dyn_params);
  void update_density_matrix(dyn_control_params& dyn_params, nHamiltonian& ham, int lvl);
  void update_density_matrix(bp::dict dyn_params, nHamiltonian& ham, int lvl);
  void update_density_matrix(dyn_control_params& dyn_params, bp::object compute_model, bp::dict model_params, int lvl);
  void update_density_matrix(bp::dict dyn_params, bp::object compute_model, bp::dict model_params, int lvl);

  void update_active_states(int direction, int property);
  int moved_active_state(int itraj, int direction);   ///< the label update_active_states gives the active state
  void update_active_states();
  void set_active_states_diff_rep(int rep_sh, Random& rnd);

  void update_basis_transform(nHamiltonian& ham);

  void init_amplitudes(bp::dict params, Random& rnd);
  void init_density_matrix(bp::dict _params);
  void init_active_states(bp::dict _params, Random& rnd);
  void init_active_states_dia(bp::dict _params, Random& rnd);
  void init_auxiliary_variables(bp::dict _params, Random& rnd);

  void init_electronic_dyn_var(bp::dict params, Random& rnd);

  CMATRIX compute_average_dm(int rep);
  vector<double> compute_average_se_pop(int rep);
  vector<double> compute_average_sh_pop(int rep);
  vector<double> compute_average_sh_pop_TR(int rep);
  vector<double> compute_average_mash_pop(int rep);
  vector<double> compute_average_sqc_pop(int rep, int window, double gamma);  ///< SQC windowed, renormalized populations
  vector<double> compute_average_sqc_pop(int rep);   ///< with the window/gamma recorded at initialization

  MATRIX compute_coherence_indicator(int rep);

  double compute_tcnbra_ekin();
  double compute_tcnbra_thermostat_energy();

  void save_curr_dm_into_prev();

  double compute_kcrpmd_ekin();



  friend bool operator == (const dyn_variables& n1, const dyn_variables& n2){
    return &n1 == &n2;
  }
  friend bool operator != (const dyn_variables& n1, const dyn_variables& n2){
    return !(n1 == n2);  // only compare addresses
  }


};


//vector<int> update_active_states(vector<int>& act_states, vector<CMATRIX*>& T);
CMATRIX orthogonalized_T(CMATRIX& T);


} // libdyn
}// liblibra

#endif // DYN_VARIABLES_H
