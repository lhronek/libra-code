/*********************************************************************************
* Copyright (C) 2021-2024 Alexey V. Akimov
*
* This file is distributed under the terms of the GNU General Public License
* as published by the Free Software Foundation, either version 3 of
* the License, or (at your option) any later version.
* See the file LICENSE in the root directory of this distribution
* or <http://www.gnu.org/licenses/>.
*
*********************************************************************************/
/**
  \file dyn_variables.cpp
  \brief The file implements the methods to setup dynamical variable
*/

#include "dyn_variables.h"

/// liblibra namespace
namespace liblibra{

using namespace liblinalg;

/// libdyn namespace
namespace libdyn{

namespace bp = boost::python;

void dyn_variables::allocate_electronic_vars(){

  if(electronic_vars_status==0){ 

    ampl_dia = new CMATRIX(ndia, ntraj);
    ampl_adi = new CMATRIX(nadi, ntraj);
    q_mm = new MATRIX(nadi, ntraj);
    p_mm = new MATRIX(nadi, ntraj);
    ave_decoherence_rates = new MATRIX(nadi, nadi);
    proj_adi = vector<CMATRIX*>(ntraj);
    proj_perm = vector< vector<int> >(ntraj, vector<int>(nadi, 0));
    label_assignment = 0;
    ld_frame = vector<CMATRIX*>(ntraj);
    ld_frame_stale = 1;   // the init-call rotation must run
    dm_dia = vector<CMATRIX*>(ntraj);
    dm_adi = vector<CMATRIX*>(ntraj);
    basis_transform = vector<CMATRIX*>(ntraj);
    ovlp_dia = vector<CMATRIX*>(ntraj);
    ovlp_dia_is_identity = vector<int>(ntraj, 1);

    for(int itraj=0; itraj<ntraj; itraj++){
      proj_adi[itraj] = new CMATRIX(nadi, nadi);
      proj_adi[itraj]->load_identity();
      for(int i=0; i<nadi; i++){ proj_perm[itraj][i] = i; }
      ld_frame[itraj] = new CMATRIX(nadi, nadi);
      ld_frame[itraj]->load_identity();
      dm_dia[itraj] = new CMATRIX(ndia, ndia);
      dm_adi[itraj] = new CMATRIX(nadi, nadi);
      basis_transform[itraj] = new CMATRIX(ndia, nadi);
      ovlp_dia[itraj] = new CMATRIX(ndia, ndia);
      ovlp_dia[itraj]->load_identity();
    }

    act_states = vector<int>(ntraj, 0);
    act_states_dia = vector<int>(ntraj, 0);

    electronic_vars_status = 1;
  }

}

void dyn_variables::allocate_nuclear_vars(){

  if(nuclear_vars_status==0){ 

    iM = new MATRIX(ndof, 1);
    q = new MATRIX(ndof, ntraj);
    p = new MATRIX(ndof, ntraj);
    f = new MATRIX(ndof, ntraj);

    nuclear_vars_status = 1;
  }

}




dyn_variables::dyn_variables(int _ndia, int _nadi, int _ndof, int _ntraj){
/**

  This function initializes the default values of control parameters

*/

  ///================= Dimension numbers =============
  ndia = _ndia;
  nadi = _nadi;
  ndof = _ndof;
  ntraj = _ntraj;
  sqc_window = 0;
  sqc_gamma = 0.366;


  ///================= Electronic and nuclear variables, for OOP implementation ================
  electronic_vars_status = 0;
  allocate_electronic_vars();
    
  nuclear_vars_status = 0;
  allocate_nuclear_vars();

  ///================= A-FSSH ====================
  afssh_vars_status = 0;

  ///================= BCSH ====================
  bcsh_vars_status = 0;

  ///================= BLLZ ====================
  bllz_vars_status = 0;
  bllz_hist_size = 0;
  lz_gap_min_status = 0;

  ///================= DISH ====================
  dish_vars_status = 0;
  image_rnd_seeded = 0;

  ///================= FSSH2 ===================
  fssh2_vars_status = 0;
  
  ///================= SHXF ====================
  shxf_vars_status = 0;

  ///================ TCNBRA ===================
  tcnbra_vars_status = 0;
  
  ///================= MQCXF ====================
  mqcxf_vars_status = 0;
  
  ///================= QTSH ====================
  qtsh_vars_status = 0;

  ///================= KC-RPMD ====================
  kcrpmd_vars_status = 0;

  ///================= simple decoherence ====================
  simple_decoherence_vars_status = 0;

}


void dyn_variables::allocate_afssh(){


  if(afssh_vars_status==0){

    dR = vector< vector<CMATRIX*> >(ntraj, vector<CMATRIX*>(ndof, NULL) );
    dP = vector< vector<CMATRIX*> >(ntraj, vector<CMATRIX*>(ndof, NULL) );

    for(int itraj=0; itraj<ntraj; itraj++){
      for(int idof=0; idof<ndof; idof++){

        dR[itraj][idof] = new CMATRIX(nadi, nadi);
        dP[itraj][idof] = new CMATRIX(nadi, nadi);

      }
    }

    afssh_vars_status = 1;

  }

}// allocate_afssh



void dyn_variables::allocate_bcsh(){

  if(bcsh_vars_status==0){

    reversal_events = new MATRIX(nadi, ntraj);
    reversal_events_dia = new MATRIX(ndia, ntraj);
    bcsh_vars_status = 1;

  }

}// allocate_bcsh


void dyn_variables::allocate_bllz(){

  if(bllz_vars_status==0){

    bllz_E_prev = new MATRIX(nadi, ntraj);
    bllz_E_prev2 = new MATRIX(nadi, ntraj);
    bllz_hist_size = 0;
    bllz_vars_status = 1;

  }

}// allocate_bllz


void dyn_variables::allocate_lz_gap_min(){

  if(lz_gap_min_status==0){

    lz_gap_min = new MATRIX(nadi, ntraj);
    for(int st = 0; st < nadi; st++){
      for(int tr = 0; tr < ntraj; tr++){ lz_gap_min->set(st, tr, -1.0); }
    }
    lz_gap_min_status = 1;

  }

}// allocate_lz_gap_min


void dyn_variables::allocate_dish(){

  if(dish_vars_status==0){

    coherence_time = new MATRIX(nadi, ntraj);
    coherence_time_dia = new MATRIX(ndia, ntraj);
    coherence_budget = new MATRIX(nadi, ntraj);
    coherence_budget_dia = new MATRIX(ndia, ntraj);
    dish_vars_status = 1;

  }

}// allocate_dish


void dyn_variables::allocate_fssh2(){

  if(fssh2_vars_status==0){

    dm_dia_prev = vector<CMATRIX*>(ntraj);
    dm_adi_prev = vector<CMATRIX*>(ntraj);

    for(int itraj=0; itraj<ntraj; itraj++){
      dm_dia_prev[itraj] = new CMATRIX(ndia, ndia);
      dm_adi_prev[itraj] = new CMATRIX(nadi, nadi);
    }

    fssh3_errors = vector< vector<double> >(ntraj, vector<double>(5, 0.0) );

    fssh2_vars_status = 1;
  }
}

void dyn_variables::allocate_shxf(){

  if(shxf_vars_status==0){
    for(int itraj=0; itraj<ntraj; itraj++){
      is_mixed.push_back(vector<int>());
      is_first.push_back(vector<int>());
      is_fixed.push_back(vector<int>());
      is_keep.push_back(vector<int>());
      for(int i=0; i<nadi; i++){
        is_mixed[itraj].push_back(0);
        is_first[itraj].push_back(0);
        is_fixed[itraj].push_back(0);
        is_keep[itraj].push_back(0);
      } // i
    } // itraj

    q_aux = vector<MATRIX*>(ntraj); 
    p_aux = vector<MATRIX*>(ntraj);
    p_aux_old = vector<MATRIX*>(ntraj);
    nab_phase = vector<MATRIX*>(ntraj);
    nab_phase_old = vector<MATRIX*>(ntraj);
    ham_xf = vector<CMATRIX*>(ntraj);

    for(int itraj=0; itraj<ntraj; itraj++){
      q_aux[itraj] = new MATRIX(nadi, ndof);
      p_aux[itraj] = new MATRIX(nadi, ndof);
      p_aux_old[itraj] = new MATRIX(nadi, ndof);
      nab_phase[itraj] = new MATRIX(nadi, ndof);
      nab_phase_old[itraj] = new MATRIX(nadi, ndof);
      ham_xf[itraj] = new CMATRIX(nadi, nadi);
    }

    wp_width = new MATRIX(ndof, ntraj);
    p_quant = new MATRIX(ndof, ntraj);
    VP = new MATRIX(ndof, ntraj);
  
    shxf_vars_status = 1;
  }
}// allocate_shxf

void dyn_variables::allocate_mqcxf(){

  if(mqcxf_vars_status==0){
    for(int itraj=0; itraj<ntraj; itraj++){
      is_mixed.push_back(vector<int>());
      is_first.push_back(vector<int>());
      is_fixed.push_back(vector<int>());
      is_keep.push_back(vector<int>());
      for(int i=0; i<nadi; i++){
        is_mixed[itraj].push_back(0);
        is_first[itraj].push_back(0);
        is_fixed[itraj].push_back(0);
        is_keep[itraj].push_back(0);
      } // i
    } // itraj

    q_aux = vector<MATRIX*>(ntraj); 
    p_aux = vector<MATRIX*>(ntraj);
    p_aux_old = vector<MATRIX*>(ntraj);
    nab_phase = vector<MATRIX*>(ntraj);
    //nab_phase_old = vector<MATRIX*>(ntraj);
    ham_xf = vector<CMATRIX*>(ntraj);

    for(int itraj=0; itraj<ntraj; itraj++){
      q_aux[itraj] = new MATRIX(nadi, ndof);
      p_aux[itraj] = new MATRIX(nadi, ndof);
      p_aux_old[itraj] = new MATRIX(nadi, ndof);
      nab_phase[itraj] = new MATRIX(nadi, ndof);
      //nab_phase_old[itraj] = new MATRIX(nadi, ndof);
      ham_xf[itraj] = new CMATRIX(nadi, nadi);
    }

    wp_width = new MATRIX(ndof, ntraj);
    p_quant = new MATRIX(ndof, ntraj);
    VP = new MATRIX(ndof, ntraj);
    f_xf = new MATRIX(ndof, ntraj);
  
    mqcxf_vars_status = 1;
  }
}// allocate_mqcxf


void dyn_variables::allocate_tcnbra(){

  if(tcnbra_vars_status==0){
    thermal_correction_factors = vector<double>(ntraj, 1.0); 

    for(int i=0; i<ntraj; i++){
      Thermostat th;
      th.nu_therm = 0.001; th.thermostat_type = "Nose-Hoover"; th.NHC_size = 1;     
      // by default, thermostat has 1 translational DOF
      th.init_nhc();
      tcnbra_thermostats.push_back(th); 
    }
    tcnbra_ekin = vector<double>(ntraj, -1000.0);

    tcnbra_vars_status = 1;
  }
}// allocate_tcnbra



void dyn_variables::allocate_qtsh(){

  if(qtsh_vars_status==0){
    
    qtsh_f_nc = new MATRIX(ndof, ntraj);

    qtsh_vars_status = 1;
  }
}


void dyn_variables::allocate_kcrpmd(){

  if(kcrpmd_vars_status==0){

    //m_aux_var = vector<double>(1, 10.0);
    //y_aux_var = vector<double>(1, 0.0);
    //p_aux_var = vector<double>(1, 0.05);
    f_aux_var = vector<double>(1, 0.0);

    kcrpmd_vars_status = 1;
  }
}// allocate_kcrpmd


void dyn_variables::allocate_simple_decoherence(){

  if(simple_decoherence_vars_status==0){

    coherence_factors = std::vector< std::vector< std::vector<double> >  >(ntraj, std::vector< std::vector<double> >(nadi, std::vector<double>(nadi, 1.0) ) );
    coherence_clocks = std::vector< std::vector< std::vector<double> >  >(ntraj, std::vector< std::vector<double> >(nadi, std::vector<double>(nadi, 0.0) ) );
    gaps_prev = std::vector< std::vector< std::vector<double> >  >(ntraj, std::vector< std::vector<double> >(nadi, std::vector<double>(nadi, 0.0) ) );
    gaps_curr = std::vector< std::vector< std::vector<double> >  >(ntraj, std::vector< std::vector<double> >(nadi, std::vector<double>(nadi, 0.0) ) );

    is_first_gap = std::vector< std::vector< std::vector<int> >  >(ntraj, std::vector< std::vector<int> >(nadi, std::vector<int>(nadi, 1) ) );
    mean_gap = std::vector< std::vector< std::vector<double> >  >(ntraj, std::vector< std::vector<double> >(nadi, std::vector<double>(nadi, 0.0) ) );
    mean_gap2 = std::vector< std::vector< std::vector<double> >  >(ntraj, std::vector< std::vector<double> >(nadi, std::vector<double>(nadi, 0.0) ) );

    gap_fluctuations = std::vector< std::vector< std::vector<double> >  >(ntraj, std::vector< std::vector<double> >(nadi, std::vector<double>(nadi, 0.0) ) );
    gap_fluctuations_prev = std::vector< std::vector< std::vector<double> >  >(ntraj, std::vector< std::vector<double> >(nadi, std::vector<double>(nadi, 0.0) ) );
    gap_correlations = std::vector< std::vector< std::vector<double> >  >(ntraj, std::vector< std::vector<double> >(nadi, std::vector<double>(nadi, 0.0) ) );

    averaging_steps = std::vector< std::vector< std::vector<double> >  >(ntraj, std::vector< std::vector<double> >(nadi, std::vector<double>(nadi, 0.0) ) );

    simple_decoherence_vars_status = 1;
  }

}



dyn_variables::dyn_variables(const dyn_variables& x){     
  //cout<<"dyn_variables copy constructor\n";
  int itraj, idof;

  ndia = x.ndia;
  nadi = x.nadi;
  ndof = x.ndof;
  ntraj = x.ntraj;
  sqc_window = x.sqc_window;
  sqc_gamma = x.sqc_gamma;

  // the conditional copy blocks below and the destructor key on these
  electronic_vars_status = 0;
  nuclear_vars_status = 0;
  afssh_vars_status = 0;
  bcsh_vars_status = 0;
  bllz_vars_status = 0;
  bllz_hist_size = 0;
  lz_gap_min_status = 0;
  dish_vars_status = 0;
  image_rnd_seeded = 0;
  fssh2_vars_status = 0;
  shxf_vars_status = 0;
  mqcxf_vars_status = 0;
  tcnbra_vars_status = 0;
  qtsh_vars_status = 0;
  kcrpmd_vars_status = 0;
  simple_decoherence_vars_status = 0;

  // copy content of electronic vars, only if initialized 
  if(x.electronic_vars_status==1){

    allocate_electronic_vars();

    *ampl_dia = *x.ampl_dia;
    *ampl_adi = *x.ampl_adi;
    *q_mm = *x.q_mm;
    *p_mm = *x.p_mm;
    *ave_decoherence_rates = *x.ave_decoherence_rates;
    ld_frame_stale = x.ld_frame_stale;
    proj_perm = x.proj_perm;
    label_assignment = x.label_assignment;
    for(itraj=0; itraj<ntraj; itraj++){
      *proj_adi[itraj] = *x.proj_adi[itraj];
      *ld_frame[itraj] = *x.ld_frame[itraj];
      *dm_dia[itraj] = *x.dm_dia[itraj];
      *dm_adi[itraj] = *x.dm_adi[itraj];
      *basis_transform[itraj] = *x.basis_transform[itraj];
      *ovlp_dia[itraj] = *x.ovlp_dia[itraj];
    }
    ovlp_dia_is_identity = x.ovlp_dia_is_identity;
    act_states = x.act_states;
    act_states_dia = x.act_states_dia;

  }

  // copy content of nuclear vars, only if initialized 
  if(x.nuclear_vars_status==1){

    allocate_nuclear_vars();

    *iM = *x.iM;
    *q = *x.q;
    *p = *x.p;
    *f = *x.f;
  }

  // AFSSH vars - only if initialized
  if(x.afssh_vars_status==1){
    allocate_afssh();
    
    // Copy content
    for(itraj=0; itraj<ntraj; itraj++){
      for(idof=0; idof<ndof; idof++){
        *dR[itraj][idof] = *x.dR[itraj][idof];
        *dP[itraj][idof] = *x.dP[itraj][idof];
      }
    }

  }// if AFSSH vars

  // BCSH vars - only if initialized
  if(x.bcsh_vars_status==1){
    allocate_bcsh();

    // Copy content
    *reversal_events = *x.reversal_events;
    *reversal_events_dia = *x.reversal_events_dia;

  }// if BCSH vars

  // BLLZ vars - only if initialized
  if(x.bllz_vars_status==1){
    allocate_bllz();

    // Copy content
    *bllz_E_prev = *x.bllz_E_prev;
    *bllz_E_prev2 = *x.bllz_E_prev2;
    bllz_hist_size = x.bllz_hist_size;

  }// if BLLZ vars

  // The LZ/ZN at-crossing gap channel - only if initialized
  if(x.lz_gap_min_status==1){
    allocate_lz_gap_min();
    *lz_gap_min = *x.lz_gap_min;
  }// if lz_gap_min

  // DISH vars - only if initialized
  if(x.dish_vars_status==1){
    allocate_dish();

    // Copy content
    *coherence_time = *x.coherence_time;
    *coherence_time_dia = *x.coherence_time_dia;
    *coherence_budget = *x.coherence_budget;
    *coherence_budget_dia = *x.coherence_budget_dia;

  }// if DISH vars

  // FSSH2 vars - only if initialized
    if(x.fssh2_vars_status==1){
    allocate_fssh2();
 
    // Copy content
    for(itraj=0; itraj<ntraj; itraj++){
      *dm_dia_prev[itraj] = *x.dm_dia_prev[itraj];
      *dm_adi_prev[itraj] = *x.dm_adi_prev[itraj];
    }
    fssh3_errors = x.fssh3_errors;

  }// if FSSH2 vars
 
  // SHXF vars - only if initialized
  if(x.shxf_vars_status==1){
    allocate_shxf();
    
    // Copy content
    for(int itraj=0; itraj<ntraj; itraj++){
        *q_aux[itraj] = *x.q_aux[itraj];
        *p_aux[itraj] = *x.p_aux[itraj];
        *p_aux_old[itraj] = *x.p_aux_old[itraj];
        *nab_phase[itraj] = *x.nab_phase[itraj];
        *nab_phase_old[itraj] = *x.nab_phase_old[itraj];
        *ham_xf[itraj] = *x.ham_xf[itraj];
    }
    *wp_width = *x.wp_width;
    *p_quant = *x.p_quant;
    *VP = *x.VP;

  }// if SHXF vars
  
  // MQCXF vars - only if initialized
  if(x.mqcxf_vars_status==1){
    allocate_mqcxf();
    
    // Copy content
    for(int itraj=0; itraj<ntraj; itraj++){
        *q_aux[itraj] = *x.q_aux[itraj];
        *p_aux[itraj] = *x.p_aux[itraj];
        *p_aux_old[itraj] = *x.p_aux_old[itraj];
        *nab_phase[itraj] = *x.nab_phase[itraj];
        //*nab_phase_old[itraj] = *x.nab_phase_old[itraj];
        *ham_xf[itraj] = *x.ham_xf[itraj];
    }
    *wp_width = *x.wp_width;
    *p_quant = *x.p_quant;
    *VP = *x.VP;
    *f_xf = *x.f_xf;

  }// if MQCXF vars

 
  // TCNBRA vars - only if initialized
  if(x.tcnbra_vars_status==1){
    allocate_tcnbra();

    // Copy content
    thermal_correction_factors = x.thermal_correction_factors;

    tcnbra_thermostats = x.tcnbra_thermostats;
    tcnbra_ekin = x.tcnbra_ekin; 

  }// if TCNBRA vars
  

  // QTSH vars - only if initialized
  if(x.qtsh_vars_status==1){
    allocate_qtsh();
    
    // Copy content
    *qtsh_f_nc = *x.qtsh_f_nc;

  }// if QTSH vars


  // KC-RPMD vars - only if initialized
  if(x.kcrpmd_vars_status==1){
    allocate_kcrpmd();
    
    // Copy content
    m_aux_var = x.m_aux_var;
    y_aux_var = x.y_aux_var;
    p_aux_var = x.p_aux_var;
    f_aux_var = x.f_aux_var;

  }// if KCRPMD vars

  if(x.simple_decoherence_vars_status == 1 ){
    coherence_factors = x.coherence_factors;
    coherence_clocks = x.coherence_clocks;
    gaps_prev = x.gaps_prev;
    gaps_curr = x.gaps_curr;

    is_first_gap = x.is_first_gap;
    mean_gap = x.mean_gap;
    mean_gap2 = x.mean_gap2;
    gap_fluctuations = x.gap_fluctuations;
    gap_fluctuations_prev = x.gap_fluctuations_prev;
    gap_correlations = x.gap_correlations;

    averaging_steps = x.averaging_steps;

  }

}// dyn_variables cctor



void dyn_variables::reset_ld_frame(){
/**
  Re-anchor the local-diabatization frame at the CURRENT point:
  V = I on every trajectory and the transform-4 rotation marked stale.
  The init-time update_proj_adi call builds its projector from the
  supplied time-overlap at icond, which spans the PREVIOUS interval -
  without the reset the frame starts at V0 = T0 instead of the
  documented V(0) = I
*/
  int ntraj = ld_frame.size();
  for(int itraj = 0; itraj < ntraj; itraj++){
    ld_frame[itraj]->load_identity();
  }
  ld_frame_stale = 1;
}


dyn_variables::~dyn_variables(){  
  //cout<<"dyn_variables destructor!!!\n";

  if(nuclear_vars_status==1){
    delete iM;
    delete q;
    delete p;
    delete f;
    nuclear_vars_status = 0;
  }

  if(electronic_vars_status==1){ 
    for(int itraj=0; itraj<ntraj; itraj++){
      delete proj_adi[itraj];
      delete ld_frame[itraj];
      delete dm_dia[itraj];
      delete dm_adi[itraj];
      delete basis_transform[itraj];
      delete ovlp_dia[itraj];
    }
    proj_adi.clear();
    proj_perm.clear();
    ld_frame.clear();
    dm_dia.clear();
    dm_adi.clear();
    basis_transform.clear();
    ovlp_dia.clear();
    ovlp_dia_is_identity.clear();
    
    delete ampl_dia;
    delete ampl_adi;
    delete q_mm;
    delete p_mm;
    delete ave_decoherence_rates;

    act_states.clear();
    act_states_dia.clear();
    electronic_vars_status = 0;
  }

  if(afssh_vars_status==1){

    for(int itraj=0; itraj<ntraj; itraj++){
      for(int idof=0; idof<ndof; idof++){

        delete dR[itraj][idof];
        delete dP[itraj][idof];
      }// for idof

      dR[itraj].clear();
      dP[itraj].clear();

    }// for itraj

    dR.clear();
    dP.clear();

    afssh_vars_status = 0;

  }// AFSSH variables

  if(bcsh_vars_status==1){
    delete reversal_events;
    delete reversal_events_dia;

    bcsh_vars_status = 0;
  }

  if(bllz_vars_status==1){
    delete bllz_E_prev;
    delete bllz_E_prev2;

    bllz_vars_status = 0;
  }

  if(lz_gap_min_status==1){
    delete lz_gap_min;
    lz_gap_min_status = 0;
  }

  if(dish_vars_status==1){
    delete coherence_time;
    delete coherence_time_dia;
    delete coherence_budget;
    delete coherence_budget_dia;

    dish_vars_status = 0;
  }

  if(fssh2_vars_status==1){

    for(int itraj=0; itraj<ntraj; itraj++){
      delete dm_dia_prev[itraj];
      delete dm_adi_prev[itraj];
      fssh3_errors[itraj].clear();
    }
    dm_dia_prev.clear();
    dm_adi_prev.clear();
    fssh3_errors.clear();

    fssh2_vars_status = 0;
  }

  if(shxf_vars_status==1){
    for(int itraj=0; itraj<ntraj; itraj++){

        delete q_aux[itraj];
        delete p_aux[itraj];
        delete p_aux_old[itraj];
        delete nab_phase[itraj];
        delete nab_phase_old[itraj];
        delete ham_xf[itraj];

    }

    q_aux.clear();
    p_aux.clear();
    p_aux_old.clear();
    nab_phase.clear();
    nab_phase_old.clear();
    ham_xf.clear();

    delete wp_width;
    delete p_quant;
    delete VP;

    shxf_vars_status = 0;
  }

  if(tcnbra_vars_status==1){
    thermal_correction_factors.clear(); 
    tcnbra_thermostats.clear();
    tcnbra_ekin.clear();

    tcnbra_vars_status = 0;

  }

  if(mqcxf_vars_status==1){
    for(int itraj=0; itraj<ntraj; itraj++){

        delete q_aux[itraj];
        delete p_aux[itraj];
        delete p_aux_old[itraj];
        delete nab_phase[itraj];
        //delete nab_phase_old[itraj];
        delete ham_xf[itraj];

    }

    q_aux.clear();
    p_aux.clear();
    p_aux_old.clear();
    nab_phase.clear();
    //nab_phase_old.clear();
    ham_xf.clear();

    delete wp_width;
    delete p_quant;
    delete VP;
    delete f_xf;

    mqcxf_vars_status = 0;
  }
  
  if(qtsh_vars_status==1){

    delete qtsh_f_nc;

    qtsh_vars_status = 0;
  }

  if(kcrpmd_vars_status==1){
    m_aux_var.clear(); 
    y_aux_var.clear(); 
    p_aux_var.clear(); 
    f_aux_var.clear(); 

    kcrpmd_vars_status = 0;
  }

  if(simple_decoherence_vars_status==1){
    coherence_factors.clear();
    coherence_clocks.clear();
    gaps_prev.clear();
    gaps_curr.clear();

    is_first_gap.clear();
    mean_gap.clear();
    mean_gap2.clear();

    gap_fluctuations.clear();
    gap_fluctuations_prev.clear();
    gap_correlations.clear();

    averaging_steps.clear();

    simple_decoherence_vars_status = 0;
  }

}



CMATRIX dyn_variables::get_dm_adi(int i, int prev_steps){
  if(prev_steps==0){ return *dm_adi[i]; }
  else if(prev_steps==1){ return *dm_adi_prev[i]; }
  else{
    std::cout<<"Error in dyn_variables::get_dm_adi(): prev_steps = "<<prev_steps<<" has no branch here (implemented: 0, 1)\n";
    std::cout << std::flush; throw std::runtime_error("libra C++ error - see the message printed above");
  }
}

CMATRIX dyn_variables::get_dm_dia(int i, int prev_steps){
  if(prev_steps==0){ return *dm_dia[i]; }
  else if(prev_steps==1){ return *dm_dia_prev[i]; }
  else{
    std::cout<<"Error in dyn_variables::get_dm_dia(): prev_steps = "<<prev_steps<<" has no branch here (implemented: 0, 1)\n";
    std::cout << std::flush; throw std::runtime_error("libra C++ error - see the message printed above");
  }
}

vector< vector<double> > dyn_variables::get_fssh3_errors(){
  return fssh3_errors;
}

vector<double> dyn_variables::get_fssh3_average_errors(){
  int itraj, k;
  vector<double> res(5,0.0);
  for(itraj=0;itraj<ntraj;itraj++){
    for(k=0;k<5;k++){  res[k] += fssh3_errors[itraj][k];   }
  }
  for(k=0;k<5;k++){ res[k] /= ntraj; }

  return res;
}


MATRIX dyn_variables::get_energy_gaps(int tr){
  MATRIX res(nadi,nadi);
  for(int i = 0; i < nadi; i++){
    for(int j = 0; j < nadi; j++){
      res.set(i,j, gaps_curr[tr][i][j]);
    }
  }
  return res;
}

MATRIX dyn_variables::get_mean_energy_gaps(int tr){
  MATRIX res(nadi,nadi);
  for(int i = 0; i < nadi; i++){
    for(int j = 0; j < nadi; j++){
      res.set(i,j, mean_gap[tr][i][j]);
    }
  }
  return res;
}

MATRIX dyn_variables::get_energy_gaps2(int tr){
  MATRIX res(nadi,nadi);
  for(int i = 0; i < nadi; i++){
    for(int j = 0; j < nadi; j++){
      res.set(i,j, gaps_curr[tr][i][j]*gaps_curr[tr][i][j] );
    }
  }
  return res;
}

MATRIX dyn_variables::get_mean_energy_gaps2(int tr){
  MATRIX res(nadi,nadi);
  for(int i = 0; i < nadi; i++){
    for(int j = 0; j < nadi; j++){
      res.set(i,j, mean_gap2[tr][i][j]);
    }
  }
  return res;
}
 
MATRIX dyn_variables::get_energy_gap_fluctuations(int tr){
  MATRIX res(nadi,nadi);
  for(int i = 0; i < nadi; i++){
    for(int j = 0; j < nadi; j++){
      res.set(i,j, gap_fluctuations[tr][i][j]);
    }
  }
  return res;
}

MATRIX dyn_variables::get_energy_gap_correlations(int tr){
  MATRIX res(nadi,nadi);
  for(int i = 0; i < nadi; i++){
    for(int j = 0; j < nadi; j++){
      res.set(i,j, gap_correlations[tr][i][j]);
    }
  }
  return res;
}



void dyn_variables::set_parameters(bp::dict params){
/**
  Extract the parameters from the input dictionary
*/

  std::string key;
  for(int i=0;i<len(params.values());i++){
    key = bp::extract<std::string>(params.keys()[i]);

    ///================= Computing Hamiltonian-related properties ====================
//    if(key=="rep_tdse") { rep_tdse = bp::extract<int>(params.values()[i]); }
//    else if(key=="rep_ham") { rep_ham = bp::extract<int>(params.values()[i]);   }

  }
}


}// namespace libdyn
}// liblibra

