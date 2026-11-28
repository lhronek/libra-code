/*********************************************************************************
* Copyright (C) 2018-2019 Alexey V. Akimov
*
* This file is distributed under the terms of the GNU General Public License
* as published by the Free Software Foundation, either version 2 of
* the License, or (at your option) any later version.
* See the file LICENSE in the root directory of this distribution
* or <http://www.gnu.org/licenses/>.
*
*********************************************************************************/
/**
  \file dyn_methods_dish.cpp
  \brief The file implements the decoherence-induced surface hopping (DISH) method
    
*/

#include "Surface_Hopping.h"
#include <stdexcept>
#include <limits>
#include "Energy_and_Forces.h"
#include "dyn_decoherence.h"
#include "dyn_hop_acceptance.h"
#include "dyn_hop_proposal.h"
#include "../math_specialfunctions/libspecialfunctions.h"


/// liblibra namespace
namespace liblibra{

using namespace libspecialfunctions;

/// libdyn namespace
namespace libdyn{


vector<int> decoherence_event(MATRIX& coherence_time, MATRIX& coherence_interval, int decoherence_event_option, Random& rnd){
/**
  For each trajectory, check which adiabatic states have evolved longer than decoherence times.
  In the case that multiple states have done this, we select only one randomly.
  
  coherence_time - MATRIX(nst, ntraj) - for each state is how long has that state resided in a coherence evolution
  coherence_interval - MATRIX(1, ntraj) - for each trajectory - what is the longest coherence time in the system
  decoherence_event_option : 0 - compare the coherence time counter with the decoherence time (simplified DISH)
                             1 - compare the coherence time counter with a time drawn anew at every step from the
                                 exponential distribution with the parameter lambda = 1/decoherence time. A state alone
                                 then has its event after about sqrt(pi * decoherence time * dt / 2) on average -
                                 sooner than the decoherence time and dependent on the time step, not the Poisson
                                 statistics the original DISH meant (the option 2 gives those)
  Return:
  For each trajectory:
  The selection of the states which will experience decoherence events (collapse or projection out)
  -1 means that no basis states have experienced the decoherence event for this trajectory

*/

  int i,traj;
  int ntraj = coherence_time.n_cols;
  int nst = coherence_time.n_rows; 
  
  /// By default, set the indices of the states that "experience" decoherence events to -1
  /// In the analysis, if we encounter the index of -1, we'll know that no decoherence has happened
  /// and will simply continue the coherent evolution.
  vector<int> res(ntraj, -1); 

  for(traj=0; traj < ntraj; traj++){

    vector<int> which_decohere; /// which basis states shall experience the decoherence event

    /// Determine all basis states that may decohere at this point
    for(i=0;i<nst;i++){

      /// The state i has evolved coherently for longer than the coherence interval
      /// so it has to experience a decoherence event 
      double tau = 0.0;
      if(decoherence_event_option==0){  tau = coherence_interval.get(i, traj); }
      else if(decoherence_event_option==1){  tau = rnd.exponential(1.0/coherence_interval.get(i, traj)); }
      else{
        std::cout<<"Error in decoherence_event(): decoherence_event_option = "<<decoherence_event_option<<" has no branch here (implemented: 0, 1 - the forms with prms take the options 2, 21 and 22)\n";
        std::cout << std::flush; throw std::runtime_error("libra C++ error - see the message printed above");
      }
        
      if(coherence_time.get(i, traj) >= tau ) {     which_decohere.push_back(i);    }
    }

    if(which_decohere.size()>0){

      /// Select only one of the basis states that will be experience the decoherence event.
      vector<int> selection(1,0);
      //randperm(which_decohere.size(), 1, selection);
      randperm(1, which_decohere.size(), selection, rnd);
      res[traj] = which_decohere[selection[0]];   // the selected member of the elapsed set - selection indexes that set, not the states
    }

  }// for traj

  return res;

}

static vector<int> decoherence_event_no_memory(MATRIX& coherence_interval, int decoherence_event_probability, double dt, Random& rnd){
/**
  The option 2 of decoherence_event - no counter is read. In a step the state i has an event with the probability
  that decoherence_event_probability selects - 0: dt/coherence_interval_i, 1: 1 - exp(-dt/coherence_interval_i) - and
  at most one state of a trajectory has one: where these probabilities sum to more than 1 they are scaled down
  together. As with the options 0 and 1, a state whose interval is not positive is due at once and a state whose
  interval is no number has no event.

  coherence_interval - MATRIX(nst, ntraj) - the coherence interval of each state
  decoherence_event_probability - the probability of an event of a state in a step, 0 or 1
  dt - the time step
  Return: for each trajectory the state that experiences the decoherence event, -1 where none does
*/

  int i,traj;
  int ntraj = coherence_interval.n_cols;
  int nst = coherence_interval.n_rows;

  vector<int> res(ntraj, -1);

  for(traj=0; traj < ntraj; traj++){

    vector<int> due;  /// the states whose interval is not positive
    vector<double> prob(nst, 0.0);  /// the probability of an event of each state in this step
    double total = 0.0;
    for(i=0;i<nst;i++){
      double tau = coherence_interval.get(i, traj);
      if(tau > 0.0){
        if(decoherence_event_probability==0){  prob[i] = dt/tau;  }
        else if(decoherence_event_probability==1){  prob[i] = -expm1(-dt/tau);  }
        else{
          std::cout<<"Error in decoherence_event_no_memory(): decoherence_event_probability = "<<decoherence_event_probability<<" has no branch here (implemented: 0, 1)\n";
          std::cout << std::flush; throw std::runtime_error("libra C++ error - see the message printed above");
        }
        total += prob[i];
      }
      else if(tau <= 0.0){  due.push_back(i);  }
    }

    if(due.size()>0){
      vector<int> selection(1,0);
      randperm(1, due.size(), selection, rnd);
      res[traj] = due[selection[0]];
    }
    else{
      /// One draw decides whether a state has its event in this step and which one
      double ksi = rnd.uniform(0.0, 1.0) * ((total > 1.0) ? total : 1.0);
      double summ = 0.0;
      for(i=0;i<nst;i++){
        summ += prob[i];
        if(ksi < summ){  res[traj] = i;  break;  }
      }
    }

  }// for traj

  return res;

}

static vector<int> decoherence_event_budget(MATRIX& coherence_budget, MATRIX& coherence_interval, double dt, Random& rnd){
/**
  The option 22 of decoherence_event - a number kept per state. A state's number is drawn from the exponential
  distribution of mean 1 and every step uses up dt/coherence_interval_i of it, also while the state waits: the state
  is due when nothing of its number is left. One due state of a trajectory has its event in a step, and its new
  number is added to what the old one went below zero by - a state's events then come at the rate
  1/coherence_interval_i at any time step, as long as the states of a trajectory ask for less than one event a step.
  As with the other options, a state whose interval is not positive is due at once and a state whose interval is no
  number uses nothing up.

  coherence_budget - MATRIX(nst, ntraj) - what is left of each state's number: 0 - to be drawn, negative - due
  coherence_interval - MATRIX(nst, ntraj) - the coherence interval of each state
  dt - the time step
  Return: for each trajectory the state that experiences the decoherence event, -1 where none does
*/

  int i,traj;
  int ntraj = coherence_interval.n_cols;
  int nst = coherence_interval.n_rows;

  const double nothing_left = -std::numeric_limits<double>::min();  /// due with nothing below zero - 0 stands for a number to be drawn

  vector<int> res(ntraj, -1);

  for(traj=0; traj < ntraj; traj++){

    vector<int> due;  /// the states with nothing left of their number
    for(i=0;i<nst;i++){
      double tau = coherence_interval.get(i, traj);
      double left = coherence_budget.get(i, traj);
      if(left == 0.0){  left = rnd.exponential(1.0);  }
      if(tau > 0.0){  left -= dt/tau;  }
      else if(tau <= 0.0 && left > 0.0){  left = nothing_left;  }
      if(left == 0.0){  left = nothing_left;  }
      if(left < 0.0){  due.push_back(i);  }
      coherence_budget.set(i, traj, left);
    }

    if(due.size()>0){
      vector<int> selection(1,0);
      randperm(1, due.size(), selection, rnd);
      res[traj] = due[selection[0]];
      double left = coherence_budget.get(res[traj], traj) + rnd.exponential(1.0);
      if(left == 0.0){  left = nothing_left;  }
      coherence_budget.set(res[traj], traj, left);
    }

  }// for traj

  return res;

}

vector<int> decoherence_event(MATRIX& coherence_time, MATRIX& coherence_budget, MATRIX& coherence_interval, dyn_control_params& prms,
                              Random& rnd){
/**
  The form the DISH steps call. It reads dish_decoherence_event_option, dish_decoherence_event_probability and dt of
  prms: the options 0 and 1 of the form above, and
  dish_decoherence_event_option : 2 - events without a memory: whatever its counter says, a state has an event in a
                                      step with the probability that dish_decoherence_event_probability selects, and
                                      at most one state of a trajectory has one
                                  22 - a number kept per state: it is drawn from the exponential distribution of
                                       mean 1, every step uses up dt/decoherence time of it, and a state with nothing
                                       left has its event - one state of a trajectory in a step - and a new number
                                       added to what the old one went below zero by
  coherence_budget - MATRIX(nst, ntraj) - what is left of each state's number, read and written by the option 22 alone
*/

  if(prms.dish_decoherence_event_option==2){
    return decoherence_event_no_memory(coherence_interval, prms.dish_decoherence_event_probability, prms.dt, rnd);
  }
  else if(prms.dish_decoherence_event_option==22){
    return decoherence_event_budget(coherence_budget, coherence_interval, prms.dt, rnd);
  }

  return decoherence_event(coherence_time, coherence_interval, prms.dish_decoherence_event_option, rnd);

}

vector< vector<int> > decoherence_events(MATRIX& coherence_time, MATRIX& coherence_budget, MATRIX& coherence_interval,
                                         dyn_control_params& prms, Random& rnd){
/**
  For each trajectory the states that experience a decoherence event in this step, in the order in which the DISH
  steps handle them - an empty list where none does. The options 0, 1, 2 and 22 of dish_decoherence_event_option name
  one state at most, by the form of decoherence_event with prms, and
  dish_decoherence_event_option : 21 - events without a memory as with 2, but every state draws on its own with the
                                       probability that dish_decoherence_event_probability selects (dt/decoherence
                                       time above 1 is certain), and all states with an event are named, in a
                                       random order
*/

  int i,traj;
  int ntraj = coherence_interval.n_cols;
  int nst = coherence_interval.n_rows;

  vector< vector<int> > res(ntraj);

  if(prms.dish_decoherence_event_option==21){

    for(traj=0; traj < ntraj; traj++){

      vector<int> fired;  /// the states that have an event in this step
      for(i=0;i<nst;i++){
        double tau = coherence_interval.get(i, traj);
        double prob = 0.0;
        if(tau > 0.0){
          if(prms.dish_decoherence_event_probability==0){  prob = prms.dt/tau;  }
          else if(prms.dish_decoherence_event_probability==1){  prob = -expm1(-prms.dt/tau);  }
          else{
            std::cout<<"Error in decoherence_events(): dish_decoherence_event_probability = "<<prms.dish_decoherence_event_probability<<" has no branch here (implemented: 0, 1)\n";
            std::cout << std::flush; throw std::runtime_error("libra C++ error - see the message printed above");
          }
        }
        else if(tau <= 0.0){  prob = 1.0;  }
        if(rnd.uniform(0.0, 1.0) < prob){  fired.push_back(i);  }
      }

      if(fired.size()>1){
        vector<int> order(fired.size(),0);
        randperm(fired.size(), fired.size(), order, rnd);
        for(i=0;i<(int)fired.size();i++){  res[traj].push_back(fired[order[i]]);  }
      }
      else{  res[traj] = fired;  }

    }// for traj

  }
  else{

    vector<int> one( decoherence_event(coherence_time, coherence_budget, coherence_interval, prms, rnd) );
    for(traj=0; traj < ntraj; traj++){
      if(one[traj]>-1){  res[traj].push_back(one[traj]);  }
    }

  }

  return res;

}

vector<int> decoherence_event(MATRIX& coherence_time, MATRIX& coherence_interval, Random& rnd){

  return decoherence_event(coherence_time, coherence_interval, 0, rnd);

}
static vector<int> dish_core(dyn_variables& dyn_var, nHamiltonian& ham, CMATRIX& Coeff, vector<int>& act_states,
                             MATRIX& coherence_time, MATRIX& coherence_budget, vector<MATRIX>& decoherence_rates, dyn_control_params& prms,
                             Random& rnd){
/**
  The DISH step on the variable of one hopping basis: Coeff (nst x ntraj) the amplitudes, act_states the active states,
  coherence_time (nst x ntraj) the coherence counters and coherence_budget the numbers the event option 22 keeps of that basis,
  decoherence_rates its rates - dish() hands the adiabatic ones, dish_dia() the Lowdin diabatic ones. where_can_we_hop and
  accept_hops read the basis from prms.rep_sh
*/


    //MATRIX& q = *dyn_var.q;
    //MATRIX& p = *dyn_var.p;
    //MATRIX& invM = *dyn_var.iM;

    /// Advance coherence times
    coherence_time.add(-1, -1, prms.dt);

    int collapse_option = prms.collapse_option;   // the phase choice of the collapse, as every decoherence scheme takes it

    int traj;
    int nst = Coeff.n_rows; 
    int ntraj = Coeff.n_cols;

    vector<int> old_states(ntraj,-1);
    vector<int> new_states(ntraj,-1);
    vector<int> proposed_states(ntraj,-1); // working variable
    vector<int> which_trajectories(1,-1);

    /// By default, the proposed states are assumed to be the current ones
    vector<int> final_states(act_states);  // this will be the result


    /// Update coherence intervals 
    MATRIX coherence_interval(nst, ntraj); 
    coherence_interval = coherence_intervals(Coeff, decoherence_rates);

//    cout<<"coherence_interval =\n";
//    coherence_interval.show_matrix();
 
    /// Determine which states experience a decoherence event: decohered_states[traj] lists the states of the
    /// trajectory traj that do, in the order in which they are handled - an empty list for a trajectory
    /// that continues its coherent evolution
    vector< vector<int> > decohered_states( decoherence_events(coherence_time, coherence_budget, coherence_interval, prms, rnd) );

//    cout<<"coherence_time = \n"; coherence_time.show_matrix();
//    cout<<"Decohered states \n";
//    for(int a=0; a<decohered_states.size(); a++){
//      for(int b=0; b<decohered_states[a].size(); b++){ cout<<" "<<decohered_states[a][b]; }
//      cout<<" |";
//    }
//    cout<<endl;
//    cout<<"======= In dish... ==========\n";

    for(traj=0; traj < ntraj; traj++){

      /// The events of a step are handled one after another: while they are, act_states[traj] holds the active
      /// state that the earlier events of the step have left - after the last it gets back the value it came with
      int start_state = act_states[traj];
      for(std::size_t ev=0; ev<decohered_states[traj].size(); ev++){

        int istate = decohered_states[traj][ev];

//      cout<<"   == Trajectory "<<traj<<"  decohered state: "<<istate<<" ===\n";

        /// No matter what happens with the wavefunctions or whether the hops are accepted,
        /// the cohrence interval is reset for the decohered state, since the state 
        /// has experienced a decoherence event
        coherence_time.set(istate, traj, 0.0);


        /// For both situations below, we'll be making some decisions stochastically, so the following
        /// variables will be needed:
        double prob = (std::conj(Coeff.get(istate, traj)) * Coeff.get(istate, traj) ).real();
        double ksi = rnd.uniform(0.0, 1.0);


        /// Now handle 2 situations: if the decohered state is the active one or if it is not
        ///
        /// Situation 1: Decohered state is the active state
        if(istate == act_states[traj]){

//            cout<<"=== Place 1: decohered state is the active one\n";

            if(ksi<=prob){   
//              cout<<" ... collapsing onto state "<<istate<<endl;
              /// Collapse the wavefunction onto the current active state, stay on that state - no hops
              collapse(Coeff, traj, act_states[traj], collapse_option); 
        //      coherence_time.set(istate, traj, 0.0);
            }
            else{

              /// Going to try to project out the current state and try hopping onto 
              /// some other state

              vector<int> possible_outcomes;
              //possible_outcomes = where_can_we_hop(traj, prms, q, p, invM, Coeff, /*projectors,*/ ham, act_states, rnd);
              possible_outcomes  = where_can_we_hop(traj, dyn_var, ham, prms, rnd);
             
              /// Transitions to some of the states are possible: then, we'll just need to determine where
              int num_allowed = possible_outcomes.size();

//              cout<<" ... can collapse onto: ";
//              for(j=0;j<num_allowed;j++){  cout<<possible_outcomes[j]<<"  "; }
//              cout<<endl;

              if(num_allowed > 0){

                /// Hop into one of the allowed states:
                MATRIX hop_probabilities(1, num_allowed);
 
                double norm = 0.0;
                for(int j=0;j<num_allowed;j++){
                    int jstate = possible_outcomes[j];
                    double pj = (std::conj(Coeff.get(jstate, traj)) * Coeff.get(jstate, traj) ).real();
                    norm += pj;
                    hop_probabilities.set(0, j, pj );
                }
                hop_probabilities *= 1.0/norm;


                double ksi2 = rnd.uniform(0.0, 1.0);
                int selected_state_index = hop(0, hop_probabilities, ksi2);

//                cout<<"  selected_state_index = "<<selected_state_index<<"  value = "<<possible_outcomes[selected_state_index]<<endl;

                /// We hop to this state
                final_states[traj] = possible_outcomes[selected_state_index];

                /// We project out the current active state
                project_out(Coeff, traj, istate); 
          //      coherence_time.set(istate, traj, 0.0);

              }/// num_allowed > 0
              /// There are no states to where the transitions are possible => do nothing
              else{ ;; } ///  Do nothing
              //else{ // Collapse onto the current active state
              //  collapse(Coeff, traj, act_states[traj], collapse_option);
            //    coherence_time.set(istate, traj, 0.0);
             // }

            }

        }

        /// Situation 2: Decohered state is an inactive state
        else{
//            cout<<"=== Place 2: decohered state is one of the inactive states\n";

            if(ksi<=prob){  // Try to collapse on the decohered state with the |C_istate|^2 probability
              /// The decohered state becomes the proposed state
              proposed_states[traj] = istate;
              which_trajectories[0] = traj;

              /// Decide if we can accept the transitions, the function below only checks the hopping for a single trajectory `traj`
              /// other elements of the input and output vector<int> variables (old_states, new_states, proposed_states) are irrelevant
              /// the variable `which_trajectories` instructs to handle only the current trajectory
              old_states = act_states;

              new_states = accept_hops(dyn_var, ham, proposed_states, old_states, prms, rnd, which_trajectories);

           
//              cout<<"proposed_state = "<<proposed_states[traj]<<"  accepted hop "<<new_states[traj]<<endl;

              /// The proposed transition can be accepted => collapse onto this state, hop onto this state
              if(new_states[traj] == proposed_states[traj]){

                /// Successfull hop - collapse onto this new state
                collapse(Coeff, traj, new_states[traj], collapse_option); 

                /// Mark the hop
                final_states[traj] = new_states[traj];
                //coherence_time.set(istate, traj, 0.0);
                coherence_time.set(final_states[traj], traj, 0.0);

              }
              else{  ;; }  /// Do nothing
              //else { coherence_time.set(istate, traj, 0.0); }

            }
            else{
              /// Project out the state from the superposition, no hops
              project_out(Coeff, traj, istate); 
              //coherence_time.set(istate, traj, 0.0);
            }

        }/// decohered state is the inactive state

        act_states[traj] = final_states[traj];

      }// for ev
      act_states[traj] = start_state;
    
    }// for traj

//    cout<<"In DISH\n";
//    for(traj=0; traj < ntraj; traj++){
//      cout<<"itraj = "<<traj<<" act_state = "<<act_states[traj]<<" final_state = "<<final_states[traj]<<endl;
//    }
 

    return final_states;

}



vector<int> dish(dyn_variables& dyn_var, nHamiltonian& ham, vector<MATRIX>& decoherence_rates, dyn_control_params& prms, Random& rnd){
/** DISH in the adiabatic basis (rep_sh 1): the amplitudes ampl_adi, the lists act_states, the counters coherence_time
    and the kept numbers coherence_budget */
  return dish_core(dyn_var, ham, *dyn_var.ampl_adi, dyn_var.act_states, *dyn_var.coherence_time, *dyn_var.coherence_budget,
                   decoherence_rates, prms, rnd);
}

vector<int> dish_dia(dyn_variables& dyn_var, nHamiltonian& ham, vector<MATRIX>& decoherence_rates, dyn_control_params& prms, Random& rnd){
/**
  DISH in the diabatic basis (rep_sh 0): the same step on the Lowdin diabatic amplitudes d = Y c of each trajectory (the frame
  the diabatic hop machinery hops in, c itself for an identity metric), the diabatic lists act_states_dia, the counters
  coherence_time_dia, the kept numbers coherence_budget_dia and the rates of the diabatic basis - the trajectories an event
  touched are written back through X, the others keep their amplitudes bit for bit. Returns the new diabatic active states
*/
  vector<CMATRIX> X;
  vector<int> lowdin;
  CMATRIX d(lowdin_ampl(*dyn_var.ampl_dia, ham, X, lowdin));
  CMATRIX before(d);
  vector<int> res(dish_core(dyn_var, ham, d, dyn_var.act_states_dia, *dyn_var.coherence_time_dia, *dyn_var.coherence_budget_dia,
                            decoherence_rates, prms, rnd));
  lowdin_ampl_back(*dyn_var.ampl_dia, d, before, X, lowdin);
  return res;
}

static void dish_rev2023_core(CMATRIX& Coeff, MATRIX& coherence_time, MATRIX& coherence_budget, vector<MATRIX>& decoherence_rates,
                              dyn_control_params& prms, Random& rnd){
/**
  The DISH rev2023 step on the variable of one hopping basis: Coeff (nst x ntraj) the amplitudes, coherence_time (nst x ntraj) the
  counters and coherence_budget the numbers the event option 22 keeps of that basis, decoherence_rates its rates - dish_rev2023()
  hands the adiabatic ones, dish_rev2023_dia() the Lowdin diabatic
*/


  int collapse_option = prms.collapse_option;   // the phase choice of the collapse, as every decoherence scheme takes it

  int traj;
  int nst = Coeff.n_rows;
  int ntraj = Coeff.n_cols;


  /// Advance coherence times
  coherence_time.add(-1, -1, prms.dt);
  /// Update coherence intervals
  MATRIX coherence_interval(nst, ntraj);
  // If it is Schwartz 1
  if(prms.decoherence_times_type==2 || prms.decoherence_times_type==4){
    for(traj=0; traj < ntraj; traj++){
      for(int i=0; i<nst; i++){
        double tt = 1e+10;
        if( fabs(decoherence_rates[traj].get(i,i))>0.0){ tt = 1.0/decoherence_rates[traj].get(i,i); }
        coherence_interval.set(i, traj, tt );
      }//nst
    }//ntraj
  }
  // Otherwise
  else {
    coherence_interval = coherence_intervals(Coeff, decoherence_rates);
  }

  // Determine the if any state may be subject to decoherence event
  vector< vector<int> > decohered_states( decoherence_events(coherence_time, coherence_budget, coherence_interval, prms, rnd) );


  // Handle
  for(traj=0; traj < ntraj; traj++){

    /// The events of a step are handled one after another - an empty list for a trajectory that continues
    /// its coherent evolution
    for(std::size_t ev=0; ev<decohered_states[traj].size(); ev++){

      int istate = decohered_states[traj][ev];

      /// The cohrence interval is reset for the decohered state, since the state
      /// has experienced a decoherence event
      coherence_time.set(istate, traj, 0.0);


      /// Compute the quantum probability of the decohered state
      double prob = (std::conj(Coeff.get(istate, traj)) * Coeff.get(istate, traj) ).real();
      double ksi = rnd.uniform(0.0, 1.0);

      /// with the |c_istate|^2 probability, collapse onto this state
      /// with the 1 - |c_istate|^2 probability project out this state
      if(ksi<=prob){  collapse(Coeff, traj, istate, collapse_option);  }
      else{   project_out(Coeff, traj, istate);    }

    }// for ev
  }// for traj

}// dish_rev2023


void dish_rev2023(dyn_variables& dyn_var, nHamiltonian& ham, vector<MATRIX>& decoherence_rates, dyn_control_params& prms, Random& rnd){
/** DISH rev2023 in the adiabatic basis (rep_sh 1): ampl_adi, coherence_time and coherence_budget */
  dish_rev2023_core(*dyn_var.ampl_adi, *dyn_var.coherence_time, *dyn_var.coherence_budget, decoherence_rates, prms, rnd);
}

void dish_rev2023_dia(dyn_variables& dyn_var, nHamiltonian& ham, vector<MATRIX>& decoherence_rates, dyn_control_params& prms, Random& rnd){
/** DISH rev2023 in the diabatic basis (rep_sh 0): the Lowdin diabatic amplitudes, the counters coherence_time_dia, the kept numbers
    coherence_budget_dia and the diabatic rates, the touched trajectories written back through X */
  vector<CMATRIX> X;
  vector<int> lowdin;
  CMATRIX d(lowdin_ampl(*dyn_var.ampl_dia, ham, X, lowdin));
  CMATRIX before(d);
  dish_rev2023_core(d, *dyn_var.coherence_time_dia, *dyn_var.coherence_budget_dia, decoherence_rates, prms, rnd);
  lowdin_ampl_back(*dyn_var.ampl_dia, d, before, X, lowdin);
}

vector<int> dish_hop_proposal(vector<int>& act_states, CMATRIX& Coeff, 
  MATRIX& coherence_time, vector<MATRIX>& decoherence_rates, Random& rnd){

    int traj;
    int nst = Coeff.n_rows; 
    int ntraj = Coeff.n_cols;


    /// Update coherence intervals 
    MATRIX coherence_interval(nst, ntraj); // for DISH
    coherence_interval = coherence_intervals(Coeff, decoherence_rates);
 
    /// Determine which states may experience decoherence event
    /// If the decohered_states[traj] == -1, this means no basis states on the trajectory traj
    /// have experienced the decoherence event, othervise the variable will contain an index of 
    /// such state for each trajectory
    vector<int> decohered_states( decoherence_event(coherence_time, coherence_interval, rnd) );


    /// By default, the proposed states are assumed to be the current ones
    vector<int> proposed_states(act_states);


    for(traj=0; traj < ntraj; traj++){

      int istate = decohered_states[traj];

      /// Exclude the situation when no decoherence event have occured (-1)
      /// in those cases we of course do not want to preject out those states
      if(istate>-1){

        /// No matter what happens with the wavefunctions, the cohrence interval 
        /// is reset for the decohered state, since the state has experienced decoherence event
        coherence_time.set(decohered_states[traj], traj, 0.0);


        /// Propose new discrete states: if the state that experiences decoherence is selected
        /// with the probability given by its SE population, it is considered a proposed hopping state
        /// If it is not selected - the current active states become the proposed states (hop to the same state)
        /// If no decoherence event has happened for a trajectory, the proposed states are set to be the current ones
        /// (also hop to the same state)
        /// The hops to the same states are generally excluded in the following states - so it would be the
        /// standard coherent evolution without hopping
        double prob = (std::conj(Coeff.get(istate, traj)) * Coeff.get(istate, traj) ).real();
        double ksi = rnd.uniform(0.0, 1.0);

        if(ksi<=prob){   
          proposed_states[traj] = decohered_states[traj];   
        }
        else{   
          /// Project out the decohered states if they aren't selected
          project_out(Coeff, traj, decohered_states[traj]); 
        }

      }// istate > -1
    
    }// for traj

    return proposed_states;

}

void dish_project_out_collapse(vector<int>& old_states, vector<int>& proposed_states, vector<int>& new_states, 
  CMATRIX& Coeff, MATRIX& coherence_time, int collapse_option){
/**
  To handle projections after the attempted hop: 
*/

  int ntraj = old_states.size();

  for(int traj=0; traj < ntraj; traj++){

    if(proposed_states[traj] != old_states[traj]){
      /// Attempted non-trivial hops

      if(new_states[traj] == proposed_states[traj]){
        /// Successfull hop - collapse onto this new state
        collapse(Coeff, traj, new_states[traj], collapse_option); 
      }
      else{
        /// Attempted hop was unsuccessful - project out the proposed state
        project_out(Coeff, traj, proposed_states[traj]); 
      }

    }
    else{  /// proposed_states[traj] == old_states[traj]
      /// Trivial hop = the proposed transition is to the starting state
      /// Just collapse onto that state

      collapse(Coeff, traj, old_states[traj], collapse_option); 

    }

/*
    if(new_states[traj] == old_states[traj]){   
        /// No transition occured

      if(proposed_states[traj] == old_states[traj]){    
        /// No attempted transition
        ; ; 
      }
      else if(proposed_states[traj] != old_states[traj]){    
        /// Attempted the hop, but didn't accept it - project out the proposed_state
        project_out(Coeff, traj, proposed_states[traj]); 
        coherence_time.set(proposed_states[traj], traj, 0.0);
      }

    }

    else if(new_states[traj] != old_states[traj]){   
      /// The transition to a new state has been accepted - collapse wfc
      /// onto this new state
      collapse(Coeff, traj, new_states[traj], collapse_option); 
      coherence_time.set(proposed_states[traj], traj, 0.0);
    }
*/

  }// for traj

}



static vector<int> dish_dm_core(dyn_variables& dyn_var, nHamiltonian& ham, vector<CMATRIX*>& dm, vector<int>& act_states,
                                MATRIX& coherence_time, MATRIX& coherence_budget, vector<MATRIX>& decoherence_rates, dyn_control_params& prms,
                                Random& rnd){
/**
  The density form of dish_core: the density-matrix representations propagate the density alone, so the coherence
  intervals, the collapse probabilities, the collapses and the projections act on the per-trajectory densities dm of the
  hopping basis (dish_dm hands dm_adi, dish_dia_dm the Lowdin diabatic ones) - the same random draws, hop proposals and
  acceptance as the amplitude form
*/
    coherence_time.add(-1, -1, prms.dt);
    int traj;
    int nst = (dm.size() > 0) ? dm[0]->n_rows : 0;
    int ntraj = dyn_var.ntraj;
    vector<int> old_states(ntraj,-1);
    vector<int> new_states(ntraj,-1);
    vector<int> proposed_states(ntraj,-1);
    vector<int> which_trajectories(1,-1);
    vector<int> final_states(act_states);
    MATRIX coherence_interval(nst, ntraj);
    coherence_interval = coherence_intervals_dm(dm, decoherence_rates);
    vector< vector<int> > decohered_states( decoherence_events(coherence_time, coherence_budget, coherence_interval, prms, rnd) );
    for(traj=0; traj < ntraj; traj++){
      int start_state = act_states[traj];   // act_states[traj] holds the active state the earlier events of the step have left
      for(std::size_t ev=0; ev<decohered_states[traj].size(); ev++){
        int istate = decohered_states[traj][ev];
        coherence_time.set(istate, traj, 0.0);
        double prob = dm[traj]->get(istate, istate).real();
        double ksi = rnd.uniform(0.0, 1.0);
        if(istate == act_states[traj]){
            if(ksi<=prob){
              collapse_dm(*dm[traj], act_states[traj]);
            }
            else{
              vector<int> possible_outcomes;
              possible_outcomes  = where_can_we_hop(traj, dyn_var, ham, prms, rnd);
              int num_allowed = possible_outcomes.size();
              if(num_allowed > 0){
                MATRIX hop_probabilities(1, num_allowed);
                double norm = 0.0;
                for(int j=0;j<num_allowed;j++){
                    int jstate = possible_outcomes[j];
                    double pj = dm[traj]->get(jstate, jstate).real();
                    norm += pj;
                    hop_probabilities.set(0, j, pj );
                }
                hop_probabilities *= 1.0/norm;
                double ksi2 = rnd.uniform(0.0, 1.0);
                int selected_state_index = hop(0, hop_probabilities, ksi2);
                final_states[traj] = possible_outcomes[selected_state_index];
                project_out_dm(*dm[traj], istate);
              }
            }
        }
        else{
            if(ksi<=prob){
              proposed_states[traj] = istate;
              which_trajectories[0] = traj;
              old_states = act_states;
              new_states = accept_hops(dyn_var, ham, proposed_states, old_states, prms, rnd, which_trajectories);
              if(new_states[traj] == proposed_states[traj]){
                collapse_dm(*dm[traj], new_states[traj]);
                final_states[traj] = new_states[traj];
                coherence_time.set(final_states[traj], traj, 0.0);
              }
            }
            else{
              project_out_dm(*dm[traj], istate);
            }
        }
        act_states[traj] = final_states[traj];
      }
      act_states[traj] = start_state;
    }
    return final_states;
}

vector<int> dish_dm(dyn_variables& dyn_var, nHamiltonian& ham, vector<MATRIX>& decoherence_rates, dyn_control_params& prms, Random& rnd){
/** The density form of DISH in the adiabatic basis (rep_sh 1) on dyn_var.dm_adi */
  return dish_dm_core(dyn_var, ham, dyn_var.dm_adi, dyn_var.act_states, *dyn_var.coherence_time, *dyn_var.coherence_budget,
                      decoherence_rates, prms, rnd);
}

vector<int> dish_dia_dm(dyn_variables& dyn_var, nHamiltonian& ham, vector<MATRIX>& decoherence_rates, dyn_control_params& prms, Random& rnd){
/** The density form of dish_dia on dyn_var.dm_dia: the Lowdin densities rho_L = Y rho Y^H, the touched ones written back through X */
  vector<CMATRIX> X;
  vector<int> lowdin;
  vector<CMATRIX> rho(lowdin_dm(dyn_var.dm_dia, ham, X, lowdin));
  vector<CMATRIX> before(rho);
  vector<CMATRIX*> ptrs(rho.size());
  for(std::size_t traj = 0; traj < rho.size(); traj++){ ptrs[traj] = &rho[traj]; }
  vector<int> res(dish_dm_core(dyn_var, ham, ptrs, dyn_var.act_states_dia, *dyn_var.coherence_time_dia, *dyn_var.coherence_budget_dia,
                               decoherence_rates, prms, rnd));
  lowdin_dm_back(dyn_var.dm_dia, rho, before, X, lowdin);
  return res;
}

static void dish_rev2023_dm_core(vector<CMATRIX*>& dm, MATRIX& coherence_time, MATRIX& coherence_budget, vector<MATRIX>& decoherence_rates,
                                 dyn_control_params& prms, Random& rnd){
/**
  The density form of dish_rev2023_core on the per-trajectory densities dm of the hopping basis
*/
  int traj;
  int ntraj = dm.size();
  int nst = (ntraj > 0) ? dm[0]->n_rows : 0;
  coherence_time.add(-1, -1, prms.dt);
  MATRIX coherence_interval(nst, ntraj);
  if(prms.decoherence_times_type==2 || prms.decoherence_times_type==4){
    for(traj=0; traj < ntraj; traj++){
      for(int i=0; i<nst; i++){
        double tt = 1e+10;
        if( fabs(decoherence_rates[traj].get(i,i))>0.0){ tt = 1.0/decoherence_rates[traj].get(i,i); }
        coherence_interval.set(i, traj, tt );
      }
    }
  }
  else {
    coherence_interval = coherence_intervals_dm(dm, decoherence_rates);
  }
  vector< vector<int> > decohered_states( decoherence_events(coherence_time, coherence_budget, coherence_interval, prms, rnd) );
  for(traj=0; traj < ntraj; traj++){
    for(std::size_t ev=0; ev<decohered_states[traj].size(); ev++){
      int istate = decohered_states[traj][ev];
      coherence_time.set(istate, traj, 0.0);
      double prob = dm[traj]->get(istate, istate).real();
      double ksi = rnd.uniform(0.0, 1.0);
      if(ksi<=prob){  collapse_dm(*dm[traj], istate);  }
      else{   project_out_dm(*dm[traj], istate);    }
    }
  }
}

void dish_rev2023_dm(dyn_variables& dyn_var, nHamiltonian& ham, vector<MATRIX>& decoherence_rates, dyn_control_params& prms, Random& rnd){
/** The density form of DISH rev2023 in the adiabatic basis (rep_sh 1) on dyn_var.dm_adi */
  dish_rev2023_dm_core(dyn_var.dm_adi, *dyn_var.coherence_time, *dyn_var.coherence_budget, decoherence_rates, prms, rnd);
}

void dish_rev2023_dia_dm(dyn_variables& dyn_var, nHamiltonian& ham, vector<MATRIX>& decoherence_rates, dyn_control_params& prms, Random& rnd){
/** The density form of dish_rev2023_dia on dyn_var.dm_dia - the Lowdin densities, back through X */
  vector<CMATRIX> X;
  vector<int> lowdin;
  vector<CMATRIX> rho(lowdin_dm(dyn_var.dm_dia, ham, X, lowdin));
  vector<CMATRIX> before(rho);
  vector<CMATRIX*> ptrs(rho.size());
  for(std::size_t traj = 0; traj < rho.size(); traj++){ ptrs[traj] = &rho[traj]; }
  dish_rev2023_dm_core(ptrs, *dyn_var.coherence_time_dia, *dyn_var.coherence_budget_dia, decoherence_rates, prms, rnd);
  lowdin_dm_back(dyn_var.dm_dia, rho, before, X, lowdin);
}

}// namespace libdyn
}// liblibra

