#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue May  2 13:10:07 2023

Model code for Stress, Cognition, Memory and group adaptability to changing conditions.

Simple  model to assess how stress arousal, cognition and memory affect ability of groups to solve complex problems and adapt
to changing conditions .

The model is comprised by two, interdependent feedback loops: The SRL (sensemaking-resource loop), and the SAL (sensemaking-arousal loop)


"""

import os
from joblib import Parallel, delayed

import pickle
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import random as rnd
import networkx as nx
from itertools import combinations, groupby
from collections import deque
#for parameeter exploration via sobol sequences
from scipy.stats.qmc import Sobol

#random seed
seed = 7777
np.random.seed(seed)
rnd.seed(seed)

#E-R random graph with no isolates and one connected component (probability of connection is less meaningful for low proabilities)
def er_connected_graph(n, p):
    """
    Parameters
    ----------
    n : number of nodes
    p : probability of two nodes to be connected

    Returns
    -------
    G : Generates a random undirected graph, similarly to an Erdős-Rényi 
    graph, but enforcing that the resulting graph is conneted, 
    starting by adding one edge to each node and then adding the rest of edges with probability p
    """
    edges = combinations(range(n), 2)
    G = nx.Graph()
    G.add_nodes_from(range(n))
    for _, node_edges in groupby(edges, key=lambda x: x[0]):
        node_edges = list(node_edges)
        random_edge = rnd.choice(node_edges)
        G.add_edge(*random_edge)
        for e in node_edges:
            if rnd.random() < p:
                G.add_edge(*e)
    return G

#function representing D (disturbance)
def resource_fluctuations(t, mag):
    """
    Parameters
    ----------
    t : time 

    Returns
    -------
    this function creates disturbances (fluctuations) in the resource. This will be added to the resource intrinsic growth.
    
    """

    # Set parameters to control fluctuations
    amplitude = 0.5
    frequency = 0.1
    magnitude = mag
    # Generate fluctuations using sine and random noise
    fluctuation = amplitude * np.sin(2 * np.pi * frequency * t)
    noise = magnitude * np.random.randn()
    disturb = fluctuation + noise

    return disturb

#group sensemaking based on ec and sc values
def get_sensemaking(net, node):
    """
    Parameters
    ----------
    net     : network 
    node    : node 

    Returns
    -------
    sensemaking : this function calculates a sensemaking threshold by taking the average of the "ec" values and the minimum of the "sc" 
    values within the subgraph of a node and its neighbors. The sensemaking threshold is a measure used to determine 
    the level of similarity or proximity required for sensemaking between nodes in the network.

    """
    # Get the subgraph of the node and its neighbors
    subgraph = net.subgraph(list(net.neighbors(node)) + [node])
    # Get the ec and sc values of the nodes in the subgraph
    ecvals = [subgraph.nodes[n]['ec'] for n in subgraph.nodes()]
    scvals = [subgraph.nodes[n]['sc'] for n in subgraph.nodes()]
    # Calculate the sensemaking threshold as the average of ec values and the minimum of sc values
    sensemaking = (np.mean(ecvals) + min(scvals)) / 2
    return sensemaking

def update_objectives(net, node):
    """
    Parameters
    ----------
    net     : network
    node    : node

    Returns
    -------
    This function updates the objective attributes of the given node and its neighbors based on a sensemaking threshold 
    and ensures that the attribute preferences are properly scaled.
    
    """
    # Get the sensemaking threshold for the node
    sensemaking = get_sensemaking(net, node)
    nx.set_node_attributes(net, {node : sensemaking}, name = 'sense')
    
    # Get the subgraph of the node and its neighbors
    subgraph = net.subgraph(list(net.neighbors(node)) + [node])
    # Get the nodes within the sensemaking threshold
    thdistr = [n for n in subgraph.nodes() if n != node and abs(subgraph.nodes[n]['distr'] - subgraph.nodes[node]['distr']) < sensemaking]
    thfair = [n for n in subgraph.nodes() if n != node and abs(subgraph.nodes[n]['fair'] - subgraph.nodes[node]['fair']) < sensemaking] 
    thsustain = [n for n in subgraph.nodes() if n != node and abs(subgraph.nodes[n]['sustain'] - subgraph.nodes[node]['sustain']) < sensemaking] 
    thprofit = [n for n in subgraph.nodes() if n != node and abs(subgraph.nodes[n]['profit'] - subgraph.nodes[node]['profit']) < sensemaking] 

    #update only the focal node and only when qualifying neighbors exist
    if thdistr:
        distr_nodes = [node] + thdistr
        avg_distr = np.mean([subgraph.nodes[n]['distr'] for n in distr_nodes])
        nx.set_node_attributes(net, {node : avg_distr}, name='distr')
    
    if thfair:
        fair_nodes = [node] + thfair
        avg_fair = np.mean([subgraph.nodes[n]['fair'] for n in fair_nodes])
        nx.set_node_attributes(net, {node : avg_fair}, name='fair')
    
    if thsustain:
        sustain_nodes = [node] + thsustain
        avg_sustain = np.mean([subgraph.nodes[n]['sustain'] for n in sustain_nodes])
        nx.set_node_attributes(net, {node : avg_sustain}, name='sustain')
    
    if thprofit:
        profit_nodes = [node] + thprofit
        avg_profit = np.mean([subgraph.nodes[n]['profit'] for n in profit_nodes])
        nx.set_node_attributes(net, {node : avg_profit}, name='profit')

def rescale_objectives(net):
    for n in net.nodes:
        attrs = net.nodes[n]
        total = attrs['distr'] + attrs['fair'] + attrs['profit'] + attrs['sustain']

        if total > 0:
            attrs['distr'] /= total
            attrs['fair'] /= total
            attrs['profit'] /= total
            attrs['sustain'] /= total
    
def select_objective(net, node, maxonly):
    """
    Parameters
    ----------
    net     : network
    node    : node
    maxonly : if strategy are based on cumulative probability of if select the highest preferred strategy

    Returns
    -------
    This function aims to select an objective based on the attribute values of a node, 
    taking into account the relative strengths of preferences indicated by the differences between attribute values.
    using cumulative probabilities and comparing them with random numbers, the function selects an objective 
    based on the attribute values and their relative strengths of preferences. 
    
    The selection is based on the cumulative probabilities.
    """
    selected_attributes = ['distr', 'fair', 'profit', 'sustain']
    node_attributes = net.nodes[node]
    node_objs = {attr: node_attributes[attr] for attr in selected_attributes}
    sorted_objs = sorted(node_objs.items(), key=lambda x: x[1], reverse=True)

    if maxonly == 1 or sorted_objs[0][1] - sorted_objs[1][1] > 0.25:
        return sorted_objs[0][0]

    attrs = [x[0] for x in sorted_objs]
    probs = np.array([x[1] for x in sorted_objs], dtype=float)
    probs = probs / probs.sum()

    return np.random.choice(attrs, p=probs)
     

def determine_extraction(objmain, grsize, ngroups, needed, min_resource, resource, fair_share, profit_pref, resorig):
    """
    Note:
        distr   : Equal share of resources above the minimum reserve
        fair    : Proportional share of resources above the minimum reserve
        profit  : Preference-weighted claim between an equal share and half of current group resources
        sustain : Equal share only of resources above the initial group allocation
        
    Parameters
    ----------
    objmain     : main objective determining individual extraction
    grsize      : number of individuals in each resource-sharing group
    ngroups     : number of resource-sharing groups in the system
    needed      : minimum resources needed by an individual
    min_resource: proportion of resources required for system functioning
    resource    : current system-level resources
    fair_pref   : preference and effort in proportionality between effort and extraction
    profit_pref : preference  and effort in for maximizing extraction
    resorig     : initial system-level resources

    Returns
    -------
    Individual resource extraction.
    """

    
    minsust = resorig * min_resource
    
    group_resource = resource / ngroups
    group_resorig = resorig / ngroups
    group_minsust = minsust / ngroups
    group_available = max(group_resource - group_minsust, 0)
    group_surplus = max(group_resource - group_resorig, 0)
    
    #no extraction below minimum functioning level
    if group_available <= 0:
        return 0
    
    if objmain == 'distr':
        extr_temp = group_available / grsize
    
    elif objmain == 'fair':
        extr_temp = group_available * fair_share
    
    elif objmain == 'profit':
        equal_fraction = 1 / grsize
        max_profit_fraction = 1 / 2
        profit_fraction = (equal_fraction + profit_pref * (max_profit_fraction - equal_fraction))
        extr_temp = group_resource * profit_fraction
    
    elif objmain == 'sustain':
        if group_available > 0:
            extr_temp = group_surplus / grsize
        else:
            extr_temp = needed
    
    else:
        raise ValueError('Unknown objective: ' + str(objmain))
    
    
    return max(extr_temp, needed)
        
def gini(array):
    """
    Parameters
    ----------
    data : array of node extraction for the whole system
    Returns
    -------
    the gini coefficient of extractions

    """
    # All values are treated equally, arrays must be 1d:
    array = array.flatten()
    if np.amin(array) < 0:
        # Values cannot be negative:
        array -= np.amin(array)
    # Values cannot be 0:
    array = array + 0.0000001
    # Values must be sorted:
    array = np.sort(array)
    # Index per array element:
    index = np.arange(1,array.shape[0]+1)
    # Number of array elements:
    n = array.shape[0]
    # Gini coefficient:
    return ((np.sum((2 * index - n  - 1) * array)) / (n * np.sum(array)))
        
def evaluate_objectives(obext, resource, resorig, resource_min, needed, distr, fair, profit, sustain, node, net):
    
        """
        Parameters
        -------
        obext        : extraction of a specific node/individual 
        resource     : resources available at time t, before extraction starts
        resorig      : resources available at the beginning of the simulation run
        resource_min : proportion of resources needed for the system not to collapse
        needed       : minimum amount of resources needed by a node to function
        distr        : preference for distributional equity strategy
        fair         : preference for fair strategy that implies extraction is proportionate to effort in fair
        profit       : preference for profit strategy that implies that extraction is proportionate to how much i value profit (i.e. profit preference)
        sustain      : preference for the sustain strategy that implies taking resources without reducing them beyond the original resources available, notwithstanding what is needed.
        node         : node calling the function
        subgraphs_id : id of the subgraph the node is part (node + 1st degree neighbors)
        
        Returns
        -------
        evaluation : This function evaluates the objectives based on the provided input parameters and calculates their respective objective values. 
        The objective values are then weighted and combined to obtain an overall evaluation score.
        
        For equality of distribution, one evaluate the objective by calculating gini coefficient of extraction, this implies information on what
        others are extracting, an error could be introduced. Here we introduce an error of max 10% of evaluation of the gini coefficient and bound
        all the evaluation results between between 0 and 1 so that the weighted evaluation will also be between 0 and 1.

        Evaluate the extent to which an individual's objectives were achieved.
        Higher values indicate greater objective attainment.
    
        """
    
        grsize = net.graph['grsize']
        ngroups = len(net.nodes) // grsize
    
        #nominal equal allocation of resources across groups
        group_resource = resource / ngroups
        group_resorig = resorig / ngroups
        group_minsust = (resorig * resource_min) / ngroups
        group_available = group_resource - group_minsust
    
        if obext < needed:
            distr_obj   = 0
            fair_obj    = 0
            profit_obj  = 0
            sustain_obj = 0
    
        else:
            #local extraction information available to the focal individual
            subgrapheval = nx.ego_graph(net, node, radius=1, center=True)
            subgraph_obextall = np.array(list(nx.get_node_attributes(subgrapheval, 'extract').values()))
        
            #equality of appropriation in the local information neighborhood
            distr_obj = np.clip(1 - gini(subgraph_obextall), 0, 1)
        
            #distance between preferred proportionality and actual group-resource share
            groupid = net.nodes[node]['groupid']
            groupnodes = [n for n in net.nodes if net.nodes[n]['groupid'] == groupid]
            group_fair_total = sum(net.nodes[n]['fair'] for n in groupnodes)
        
            if group_fair_total > 0:
                expected_share = fair / group_fair_total
            else:
                expected_share = 1 / grsize
        
            if group_available > 0:
                actual_share = obext / group_available
                fair_obj = np.clip(1 - abs(expected_share - actual_share), 0,1)
            else:
                fair_obj = 0

            #appropriation relative to the highest local appropriation
            max_extract = np.max(subgraph_obextall)
            if max_extract > 0:
                profit_obj = np.clip( 1 - ((max_extract - obext) / max_extract), 0, 1)
            else:
                profit_obj = 0
        
            #resource sustainability relative to initial group allocation
            if group_resorig > 0:
                sustain_obj = np.clip((group_resource - group_resorig) / group_resorig, 0, 1)
            else:
                sustain_obj = 0
    
        evaluation = (
            distr_obj * distr +
            fair_obj * fair +
            profit_obj * profit +
            sustain_obj * sustain
            )
    
        return evaluation
      

#main model loop with parameters, all the action happens in t. Note that the sequence of parameters must match the sequence from the Sobol sampler.
#Given that we are interested only in the long-term dynamics we will store results only for the last 10 time-steps before collapse (resource or social) or max time of the sim reached
def run_simulation(gr, mr, nd, mg, ta, ts, sa, ss, netkey, net, parcomb, nr):
    
    #reproducability seed
    run_seed = 7777 + parcomb * 1000 + nr
    np.random.seed(run_seed)
    rnd.seed(run_seed)
    
    #select last 10 time step for full long-term analysis
    #save trajectories only for randomly selected runs (sustained - intermediate - collapse)
    save_traj = (nr == 1)
    time_series = []
    collapse = 0
    collapse_reason = 'none'
    maxtime = Time - 1
    grsize = net.graph['grsize']
    popsize = len(net.nodes)
    ngroups = popsize // grsize
    net = net.copy()
    
    # Extract the parameters
    for t in range (0, Time, 1):
        if t == 0:
            #to save specific trajectories and long term data
            groupids = np.unique(list(nx.get_node_attributes(net,'groupid').values()))
            last10 = {gid: deque(maxlen=10) for gid in groupids}
            traj_gid = np.random.choice(groupids) if save_traj else None            
            notmet_streak = 0 #this is to take into account how many times 75% of individuals in a row do not meet their needs
            prop_notmet = 0 
            max_notmet_streak = 0
            n_notmet = 0
            #initialization parameters
            res_t = R * popsize
            res_t0 = res_t #initial resources available
            minres = res_t0 * mr #minimum amount of resources needed for the system to work
            nx.set_node_attributes(net, {node_id: node_id for node_id in net.nodes}, name='node_id')
            nx.set_node_attributes(net, parcomb, name='run')
            nx.set_node_attributes(net, nr, name='rep')
            nx.set_node_attributes(net, t, name='time')
            nx.set_node_attributes(net, popsize, name='PoP')
            nx.set_node_attributes(net, ta, name='ToM')
            nx.set_node_attributes(net, ts, name='ToM_sd')
            nx.set_node_attributes(net, sa, name='Sys')
            nx.set_node_attributes(net, ss, name='Sys_sd')
            nx.set_node_attributes(net, netkey, name='Network')
            nx.set_node_attributes(net, res_t, name='Resource')
            nx.set_node_attributes(net, mr, name = 'MinRes')
            nx.set_node_attributes(net, gr, name = 'ResGrowth')
            for ind in net.nodes:
                #starting conditions, tom and sys do not change, during the simulation run.
                tomattr = np.clip(np.random.normal(ta, ts),0,1)
                sysattr = np.clip(np.random.normal(sa, ss), 0,1)
                nx.set_node_attributes(net, {ind: tomattr}, name="tom")
                nx.set_node_attributes(net, {ind: sysattr}, name="sys")
                #arousal at time 0
                arattr = np.clip(np.random.normal(0.5,0.1),0,1)
                nx.set_node_attributes(net, {ind: arattr}, name="arouse")
                #objective preferences at time 0
                #if we want to assess the model with less strategies, we just put the ones we do not want at 0 to start.
                ob1 = np.random.uniform(0, 1)
                ob2 = np.random.uniform(0, 1)
                ob3 = np.random.uniform(0, 1)
                ob4 = np.random.uniform(0, 1)
                #rescael objective preferences so they sum to 1
                tot = ob1 + ob2 + ob3 + ob4
                ob1 = ob1 / tot
                ob2 = ob2 / tot
                ob3 = ob3 / tot
                ob4 = ob4 / tot
                #now sort the keys alphabetically, so all individiual have the same sequence 
                nx.set_node_attributes(net, {ind : ob1}, name = 'profit')
                nx.set_node_attributes(net, {ind : ob2}, name = 'distr')   
                nx.set_node_attributes(net, {ind : ob3}, name = 'sustain')   
                nx.set_node_attributes(net, {ind : ob4}, name = 'fair')
                #select the initial main objective that determines effort/extraction - only recordkeeping as this will change in the next round. Here no interaction between nodes.
                objsel = select_objective(net, ind, maxonly = 1)
                nx.set_node_attributes(net, {ind: objsel}, name = 'strategy')
        else:
            #update resource via growth and disturbance
            dist = resource_fluctuations(t, mg)
            res_t = res_t + (res_t * gr) + dist
            #if the resource, with growth are below the threshold for system functionality, stop the loop and return results.
            if res_t < minres:
                collapse = 1
                maxtime = t 
                collapse_reason = 'resource depletion'
                break
            #first assess env and social cognition of each individual and arousal
            syattr = nx.get_node_attributes(net, 'sys')
            tomattr = nx.get_node_attributes(net, 'tom')
            arousattr = nx.get_node_attributes(net, 'arouse')
            for ind in net.nodes:
                #we start at time T with 
                ec1 = (2 * syattr[ind] * (- 2 * arousattr[ind]**2 + 2 * arousattr[ind]))
                sc1 = (2 * tomattr[ind] * (- 2 * arousattr[ind]**2 + 2 * arousattr[ind]))
                nx.set_node_attributes(net, {ind : ec1}, name = 'ec')
                nx.set_node_attributes(net, {ind : sc1}, name = 'sc')
            #fhuffle for objective selection so that we do not inbuild asymmetries.
            objective_nodes = list(net.nodes)
            rnd.shuffle(objective_nodes)
            for ind in objective_nodes:
                #update objectives based on sensemaking, that depends on arousal as well as social and environmental cognition
                #define function to update objectives based on sensemaking threshold
                update_objectives(net, ind)  
            rescale_objectives(net)   
            #now deterimen fair share:
            group_fair_totals = {}

            for gid in groupids:
                groupnodes = [n for n in net.nodes if net.nodes[n]['groupid'] == gid]
                group_fair_totals[gid] = sum(net.nodes[n]['fair'] for n in groupnodes)                           
            #now with the updated objectives, we check the effort in resource extraction that will depend on preferences and probabilities
            #but shuffle the nodes so that the order is not the same 
            nodelist = list(net.nodes)
            rnd.shuffle(nodelist)
            for ind in nodelist:
                #select the main objective that determines effort/extraction
                objsel = select_objective(net, ind, maxonly=1)
                nx.set_node_attributes(net, {ind: objsel}, name = 'strategy')
                #this is important only if the objective selected is fair or profit.
                fair_i  = nx.get_node_attributes(net, 'fair')[ind]
                prof_i  = nx.get_node_attributes(net, 'profit')[ind]
                gid = net.nodes[ind]['groupid']
                fair_total = group_fair_totals[gid]
    
                if fair_total > 0:
                    fair_share_i = fair_i / fair_total
                else:
                    fair_share_i = 1 / grsize
    
                res_group = res_t / ngroups
                nx.set_node_attributes(net, {ind: res_group}, name='avail_res')
                #determine the effort and the extraction, not that given the function if res_t < minimum resources, than extraction will be 0
                extract = determine_extraction(objmain = objsel, grsize = grsize, ngroups = ngroups, resource = res_t, needed = nd, 
                                       min_resource = mr, fair_share = fair_share_i, 
                                       profit_pref = prof_i, resorig = res_t0) 
                extract = min(extract, max(res_t, 0))
                nx.set_node_attributes(net, {ind : extract}, name = 'extract')
                
                res_t = max(res_t - extract, 0)
            
            #calculate needs met 
            arrayextract = np.array(list(nx.get_node_attributes(net, 'extract').values()))
            n_notmet = np.sum(arrayextract < nd)
            prop_notmet = n_notmet / popsize
            if prop_notmet >= 0.75:
                notmet_streak += 1
            else:
                notmet_streak = 0
            
            max_notmet_streak = max(max_notmet_streak, notmet_streak)


            #now evaluate the objectives and update arousal accordingly, than restart loop
            for ind in net.nodes:
                #get the values we eed, fairness preference, profit preference, extraction of all individuals, resource at time t
                #and personal extraction
                distr_i = nx.get_node_attributes(net, 'distr')[ind]
                fair_i  = nx.get_node_attributes(net, 'fair')[ind]
                prof_i  = nx.get_node_attributes(net, 'profit')[ind]
                sust_i  = nx.get_node_attributes(net, 'sustain')[ind]
                extr_i  = nx.get_node_attributes(net, 'extract')[ind]
                
                evalext = evaluate_objectives(obext=extr_i, resource = res_t, resorig = res_t0,
                                          resource_min = mr, needed = nd, distr = distr_i, 
                                          fair = fair_i, profit = prof_i, sustain = sust_i, node = ind, net = net)
    
                if evalext == 0:
                    arousal = 1
                elif evalext == 1:
                    arousal = 0
                else:
                    evalar = (evalext / (1-evalext))**(2)
                    arousal = 1 / (1 + evalar) #(np.tanh(evalext/(1-evalext))**5) #arousal = 0 when evaluation is maximum, = maximum satisfaction, and 1 when one has minimum satisfaction
                nx.set_node_attributes(net, {ind : arousal}, name = 'arouse')
                   
            for gid in groupids:
                groupnodes = [n for n in net.nodes if net.nodes[n]['groupid'] == gid]

                arouse_vals = [net.nodes[n]['arouse'] for n in groupnodes]
                ec_vals = [net.nodes[n]['ec'] for n in groupnodes]
                sc_vals = [net.nodes[n]['sc'] for n in groupnodes]
                sense_vals = [net.nodes[n]['sense'] for n in groupnodes]
                extract_vals = [net.nodes[n]['extract'] for n in groupnodes]
                tom_vals = [net.nodes[n]['tom'] for n in groupnodes]
                sys_vals = [net.nodes[n]['sys'] for n in groupnodes]
                strategies = [net.nodes[n]['strategy'] for n in groupnodes]
                avail_vals = [net.nodes[n]['avail_res'] for n in groupnodes]
                propext_vals = [extract / avail if avail > 0 else np.nan for extract, avail in zip(extract_vals, avail_vals)]

                summary_row = {
                    'run'       : parcomb,
                    'rep'       : nr,
                    'groupid'   : gid,
                    'time'      : t,
                    'PoP'       : popsize,
                    'GrSize'    : grsize,
                    'NGroups'   : ngroups,
                    'Needs'     : nd,
                    'Var_mag'   : mg,
                    'ToM'       : ta,   
                    'ToM_sd'    : ts,
                    'Sys'       : sa,
                    'Sys_sd'    : ss,
                    'MinRes'    : mr,
                    'ResGrowth' : gr,
                    'Network'   : netkey,
                    'Resource'  : res_t,

                    'tom'       : np.mean(tom_vals),
                    'sys'       : np.mean(sys_vals),
                    'extract'   : np.mean(extract_vals),
                    'sense'     : np.mean(sense_vals),
                    'arouse'    : np.mean(arouse_vals),
                    'ec'        : np.mean(ec_vals),
                    'sc'        : np.min(sc_vals),
                    'n_sust'    : strategies.count('sustain') / len(strategies),
                    'n_profit'  : strategies.count('profit') / len(strategies),
                    'n_distr'   : strategies.count('distr') / len(strategies),
                    'n_fair'    : strategies.count('fair') / len(strategies),
                    'propext'   : np.nanmean(propext_vals),
                    'propres'   : res_t / res_t0,
                    'n_notmet'  : n_notmet,
                    'p_notmet'  : prop_notmet,
                    's_notmet'  : notmet_streak
                }
                # last 10 timesteps for THIS group
                last10[gid].append(summary_row)
                if save_traj and gid == traj_gid:
                    time_series.append(summary_row.copy())
            
    #create long term averages
    long_term = []    
    
    for gid in last10:
        last10_df = pd.DataFrame(last10[gid])
        if last10_df.empty:
            long_term.append({
                'run'               : parcomb,
                'rep'               : nr,
                'groupid'           : gid,
                'PoP'               : popsize,
                'GrSize'            : grsize,
                'NGroups'           : ngroups,
                'Needs'             : nd,
                'Var_mag'           : mg,
                'ToM'               : ta,
                'ToM_sd'            : ts,
                'Sys'               : sa,
                'Sys_sd'            : ss,
                'MinRes'            : mr,
                'ResGrowth'         : gr,
                'Network'           : netkey,
                
                'maxtime'           : maxtime,
                'collapse'          : collapse,
                'collapse_r'        : collapse_reason,
                'Resource'          : res_t,
                'tom'               : np.nan,
                'sys'               : np.nan,
                'extract'           : np.nan,
                'sense'             : np.nan,
                'arouse'            : np.nan,
                'ec'                : np.nan,
                'sc'                : np.nan,
                'n_sust'            : np.nan,
                'n_profit'          : np.nan,
                'n_distr'           : np.nan,
                'n_fair'            : np.nan,
                'propext'           : np.nan,
                'propres'           : res_t / res_t0,
                'n_notmet'          : n_notmet,
                'prop_notmet'       : prop_notmet,
                'crisis_periods'    : float(prop_notmet >= 0.75),
                'terminal_streak'   : notmet_streak,
                'max_notmet_streak' : max_notmet_streak
            })  
            continue
    
        long_term.append({
            'run'               : parcomb,
            'rep'               : nr,
            'groupid'           : gid,
            'PoP'               : popsize,
            'GrSize'            : grsize,
            'NGroups'           : ngroups,
            'Needs'             : nd,
            'Var_mag'           : mg,
            'ToM'               : ta,
            'ToM_sd'            : ts,
            'Sys'               : sa,
            'Sys_sd'            : ss,
            'MinRes'            : mr,
            'ResGrowth'         : gr,
            'Network'           : netkey,
                
            'maxtime'           : maxtime,
            'collapse'          : collapse,
            'collapse_r'        : collapse_reason,
            'Resource'          : last10_df['Resource'].mean(),
            'tom'               : last10_df['tom'].mean(),
            'sys'               : last10_df['sys'].mean(),
            'extract'           : last10_df['extract'].mean(),
            'sense'             : last10_df['sense'].mean(),
            'arouse'            : last10_df['arouse'].mean(),
            'ec'                : last10_df['ec'].mean(),
            'sc'                : last10_df['sc'].mean(),
            'n_sust'            : last10_df['n_sust'].mean(),
            'n_profit'          : last10_df['n_profit'].mean(),
            'n_distr'           : last10_df['n_distr'].mean(),
            'n_fair'            : last10_df['n_fair'].mean(),
            'propext'           : last10_df['propext'].mean(),
            'propres'           : last10_df['propres'].mean(),
            'n_notmet'          : last10_df['n_notmet'].mean(),
            'prop_notmet'       : last10_df['p_notmet'].mean(),
            'crisis_periods'    : (last10_df['p_notmet'] >= 0.75).mean(),
            'terminal_streak'   : notmet_streak,
            'max_notmet_streak' : max_notmet_streak
        })  
        
            
    # Update the counter for each parameter combination and if using salib for sobol indices results are only the time.
    return {'long_term' : pd.DataFrame(long_term),  'trajectory': pd.DataFrame(time_series)}

'''
Create Networks
'''

#parameters used for having individual dataframes based on population size (makes it faster as pd.concat is slow)
grsizes = [4, 8, 16] #individuals in a group
Ngr = [1, 2, 5, 10]   #number of groups used: 1, 2, 5, 10Stress_Cog_Mem_Sobol_CleanDataResults

netdict = {}
pr = 0
for grsize in grsizes:
    Nmax = [ng * grsize for ng in Ngr]
    print(Nmax)

    for nm in Nmax:
        print(nm)
       #generate a cycle based graph where 5 nodes are in cycle and one node of each cycle is connected to another node in another cycle
        gcycle = nx.Graph()
        for i in range(0, nm, grsize):
            cycle = nx.cycle_graph(grsize)
            mapping = dict(zip(cycle.nodes(), range(i, i+grsize)))
            cycle = nx.relabel_nodes(cycle, mapping)
            gcycle.add_edges_from(cycle.edges())
            # Assign unique group IDs to nodes in each cycle
            group_id = i // grsize  # Calculate the group ID based on the current index
            nx.set_node_attributes(gcycle, {node: group_id for node in cycle.nodes()}, name='groupid')
        # Connect one node from each cycle to another cycle
        for i in range(0, nm, grsize):
            gcycle.add_edge(i, (i+grsize)% nm)
        gcycle.remove_edges_from(nx.selfloop_edges(gcycle))
        gcycle.graph['grsize'] = grsize
        netname = 'cycle_' + 'Pop=' + str(nm) + '_GrSize=' + str(grsize)
        netdict[netname] = gcycle
       
       #generate a star based graph where grsize nodes are in star and either the most or the least connected node of each star is connected to another node in another star
       #highest degrees connected
        gstarmax = nx.Graph()
        for i in range(0, nm, grsize):
            star = nx.star_graph(grsize - 1)
            mapping = dict(zip(star.nodes(), range(i, i+ grsize)))
            star = nx.relabel_nodes(star, mapping)
            gstarmax.add_edges_from(star.edges())
            # Assign unique group IDs to nodes in each cycle
            group_id = i // grsize  # Calculate the group ID based on the current index
            nx.set_node_attributes(gstarmax, {node: group_id for node in star.nodes()}, name='groupid')
            if i > 0:
                # choose the node with the highest degree in the previous star graph to connect to this star
                prev_center_node = max(list(gstarmax.nodes())[i-grsize:i], key=lambda n: gstarmax.degree[n])
                center_node = max(star.nodes(), key=lambda n: star.degree[n])
                gstarmax.add_edge(prev_center_node, center_node)
        # Connect the last center node to the center node with i=0
        last_center_node = i
        first_center_node = 0
        gstarmax.add_edge(last_center_node, first_center_node)
        gstarmax.remove_edges_from(nx.selfloop_edges(gstarmax))
        gstarmax.graph['grsize'] = grsize
        netname = 'starmax_' + 'Pop=' + str(nm) + '_GrSize=' + str(grsize)
        netdict[netname] = gstarmax
       
        if nm > grsize:
            #one of the nodes with lowest degree connected
            gstarmin = nx.Graph()
            for i in range(0, nm, grsize):
                star = nx.star_graph(grsize-1)
                mapping = dict(zip(star.nodes(), range(i, i+grsize)))
                star = nx.relabel_nodes(star, mapping)
                gstarmin.add_edges_from(star.edges())
                # Assign unique group IDs to nodes in each cycle
                group_id = i // grsize  # Calculate the group ID based on the current index
                nx.set_node_attributes(gstarmin, {node: group_id for node in star.nodes()}, name='groupid')
                # find the lowest degree node in the current star
                degrees = nx.degree(star)
                sorted_degrees = sorted(degrees, key=lambda x: x[1])
                lowest_degree_node = sorted_degrees[0][0]
                if i > 0:
                # find the lowest degree node in the previous star
                    previous_star = nx.subgraph(gstarmin, range(i-grsize, i))
                    degrees = nx.degree(previous_star)
                    sorted_degrees = sorted(degrees, key=lambda x: x[1])
                    lowest_degree_node_previous_star = sorted_degrees[0][0]
                    # connect the lowest degree nodes in the current and previous stars
                    gstarmin.add_edge(lowest_degree_node, lowest_degree_node_previous_star)
                    # Connect the last center node to the center node with i=0
            last_center_node = i + 1
            first_center_node = 1
            gstarmin.add_edge(last_center_node, first_center_node)
            gstarmin.remove_edges_from(nx.selfloop_edges(gstarmin))
            gstarmin.graph['grsize'] = grsize
            netname = 'starmin_' + 'Pop=' + str(nm) + '_GrSize=' + str(grsize)
            netdict[netname] = (gstarmin)
      
       #generate a wheel based graph where grsize nodes are in wheel and the center node of each wheel is connected to another center node in another wheel
        gwheelmax = nx.Graph()
        for i in range(0, nm, grsize):
            wheel = nx.wheel_graph(grsize)
            mapping = dict(zip(wheel.nodes(), range(i, i+grsize)))
            wheel = nx.relabel_nodes(wheel, mapping)
            gwheelmax.add_edges_from(wheel.edges())
            # Assign unique group IDs to nodes in each cycle
            group_id = i // grsize  # Calculate the group ID based on the current index
            nx.set_node_attributes(gwheelmax, {node: group_id for node in wheel.nodes()}, name='groupid')
            # connect one node from each wheel to one other wheel
            if i > 0:
               # choose the node with the highest degree in the previous star graph to connect to this star
                prev_center_node = max(list(gwheelmax.nodes())[i-grsize:i], key=lambda n: gwheelmax.degree[n])
                center_node = max(wheel.nodes(), key=lambda n: wheel.degree[n])
                gwheelmax.add_edge(prev_center_node, center_node)
        # Connect the last center node to the center node with i=0
        last_center_node = i
        first_center_node = 0
        gwheelmax.add_edge(last_center_node, first_center_node)
        gwheelmax.remove_edges_from(nx.selfloop_edges(gwheelmax))
        gwheelmax.graph['grsize'] = grsize
        netname = 'wheelmax_' + 'Pop=' + str(nm) + '_GrSize=' + str(grsize)
        netdict[netname] = gwheelmax
        
        if nm > grsize:
            #generate a wheel based graph where 5 nodes are in wheel and one of the peripheral nodes of each wheel is connected to another peripheral node in another wheel
            gwheelmin = nx.Graph()
            for i in range(0, nm, grsize):
                wheel = nx.wheel_graph(grsize)
                mapping = dict(zip(wheel.nodes(), range(i, i+grsize)))
                wheel = nx.relabel_nodes(wheel, mapping)
                gwheelmin.add_edges_from(wheel.edges())
                # Assign unique group IDs to nodes in each cycle
                group_id = i // grsize  # Calculate the group ID based on the current index
                nx.set_node_attributes(gwheelmin, {node: group_id for node in wheel.nodes()}, name='groupid')
                # connect one node from each wheel to one other wheel
                degrees = nx.degree(wheel)
                sorted_degrees = sorted(degrees, key=lambda x: x[1])
                lowest_degree_node = sorted_degrees[0][0]
                if i > 0:
                    # find the lowest degree node in the previous star
                    previous_wheel = nx.subgraph(gwheelmin, range(i-grsize, i))
                    degrees = nx.degree(previous_wheel)
                    sorted_degrees = sorted(degrees, key=lambda x: x[1])
                    lowest_degree_node_previous_wheel = sorted_degrees[0][0]
                    # connect the lowest degree nodes in the current and previous wheel
                    gwheelmin.add_edge(lowest_degree_node, lowest_degree_node_previous_wheel)
            # Connect the last center node to the center node with i=0
            last_center_node = i + 1
            first_center_node = 1
            gwheelmin.add_edge(last_center_node, first_center_node)
            gwheelmin.remove_edges_from(nx.selfloop_edges(gwheelmin))
            gwheelmin.graph['grsize'] = grsize
            netname = 'wheelmin_' + 'Pop=' + str(nm) + '_GrSize=' + str(grsize)
            netdict[netname] = gwheelmin
       
        #generate a complete graph where grsize nodes are fully connected and one node of each full graph is connected to another node in another full graph
        gfull = nx.Graph()
        for i in range(0, nm, grsize):
            full = nx.complete_graph(grsize)
            mapping = dict(zip(full.nodes(), range(i, i+grsize)))
            full = nx.relabel_nodes(full, mapping)
            gfull.add_edges_from(full.edges())
            # Assign unique group IDs to nodes in each cycle
            group_id = i // grsize  # Calculate the group ID based on the current index
            nx.set_node_attributes(gfull, {node: group_id for node in full.nodes()}, name='groupid')
        # connect one node from each full graph to one other full graph
        for i in range(1, nm+1, grsize):
            gfull.add_edge(i, (i+grsize)% nm)
        gfull.remove_edges_from(nx.selfloop_edges(gfull))
        gfull.graph['grsize'] = grsize
        netname = 'clique_' + 'Pop=' + str(nm) + '_GrSize=' + str(grsize)
        netdict[netname] = gfull
       
        pr +=1

#draw the networks and save them
os.chdir('/Users/jbaggio/Documents/AAA_Study/AAA_Work/A_StressCog_DRMS/StressCog_Model/Figures/Networks')
for key in netdict:
    print(key)
    print(len(netdict[key].nodes))
    net = netdict[key]
    plt.figure()
    plt.title(key)
    nx.draw_networkx(net, node_size=20, font_size=0)
    figname = key + '.pdf'
    plt.savefig(figname)
    plt.close()

"""
To Sobol or not to Sobol? The effects of sampling schemes in systems biology applications

Sobol sequences are a particularly common example of low- discrepancy sequences.
Low-discrepancy sequences (also known as quasi-random sequences) are deterministic sequences of numbers that converge quickly to a uniform distribution. 
Discrepancy refers to a measure of the deviation of a point set from a uniform distribution [16,17]. 
These sequences have better uniformity properties than ran- dom or pseudo-random samples [10]. 
Further, since these sequences are deterministic, computational experiments are much more easily reproducible. 
Identical Sobol samples can be generated without requiring any knowledge other than sample size, 
whereas generating identical random samples requires knowledge of the random number generator and seed.

[10]  S. Kucherenko, D. Albrecht, A. Saltelli, Exploring multi-dimensional spaces: A comparison of latin hypercube and quasi Monte Carlo sampling techniques, 2015,ArXiv, 1505.02350.
[16] H. Niederreiter, CBMS-NSF Regional conference series in applied mathematics: 63, in: RandOm Number Generation and Quasi-Monte Carlo Methods, Society for Industrial and Applied Mathematics, 1992, http://dx.doi.org/10.1137/1. 9781611970081.
[17] M. Drmota, R.F. Tichy, Discrepancy of sequences, in: M. Drmota, R.F. Tichy (Eds.), Sequences, Discrepancies and Applications, in: Lecture Notes in Mathematics, 1651, Springer, 1997, http://dx.doi.org/10.1007/BFb0093404.

Note: reps = 100 works in a shot for pop = 5 and 10, but when pop = 25 and 50 on a MacOS M1 with 32GB memory, one needs to lower
"""


param_ranges = [
    [0.01, 0.1],    # gr = natural growth of resource
    [0.005, 0.1],   # mr = when the resource is to low and generates collapse
    [5, 50],        # nd = level of resource individuals need for functioning
    [0, 20],        # mg = magintude of the disturbance that may hit the system
    [0, 1],         # ta = mean of normal distribution from which ToM is extracted
    [0.05, 0.5],    # ts = standard deviation of normal distribution from which Systematizing is extracted
    [0, 1],         # sa = mean of normal distribution from which Systematizing is extracted
    [0.05, 0.5],    # ss = standard deviation of normal distribution from which Systematizing is extracted
]

#Fixed parameters across all simulations
reps = 30           #repetition of runs with the same parameter space (not used in pilot)
Time = 101          #max time-steps - 101 given how the for loop works, we will have a time 0 and 100 time-steps after that (101 excluded)
R = 1000            #baseline initial state of the resource 

# Create a Sobol instance
sobol = Sobol(d=len(param_ranges), scramble=True, seed=12345)
nsamples = 512  # Power of 2 for Sobol sequences is better
# Generate Sobol sequences
sobol_samples = sobol.random(nsamples)

# Transform Sobol samples into your parameter space
def transform_sobol_sample(sample, param_space):
    transformed_sample = []
    for i, (param_min, param_max) in enumerate(param_space):
        value = param_min + sample[i] * (param_max - param_min)
        transformed_sample.append(value)
    return transformed_sample

parameter_samples = [transform_sobol_sample(sample, param_ranges) for sample in sobol_samples]



sobol_params = []

parcomb = 0
for sample in parameter_samples:
    # For each Sobol sample, create a set of samples for each network
    for netkey in netdict:
        parcomb += 1
        nr = 0  # Initialize nr for each parcomb
        for rep in range(1, reps+1):
            expanded_sample = list(sample)
            # Append the network key
            expanded_sample.append(netkey)
            net = netdict[netkey]
            # Append a deep copy of the network
            expanded_sample.append(net)
            expanded_sample.append(parcomb)
            nr += 1  # Increment nr for each rep within the same parcomb
            expanded_sample.append(nr)
            sobol_params.append(expanded_sample)

len_samples = len(sobol_params) 
print(len_samples)



#multiprocess routine
num_cores = 8 # or the following to use all cores multiprocessing.cpu_count()
# Run the simulations in parallel
model_result_core = Parallel(n_jobs=num_cores, verbose = 10)(delayed(run_simulation)(*params) for params in sobol_params)

modres_longterm =  pd.concat([x['long_term'] for x in model_result_core], ignore_index=True)
modres_time = pd.concat([x['trajectory'] for x in model_result_core if not x['trajectory'].empty], ignore_index=True)

os.chdir('/Users/jbaggio/Documents/AAA_Study/AAA_Work/A_StressCog_DRMS/StressCog_Model/ModelOutcome')

#pickle and save the resulting model results and theparameters
pickle.dump(modres_longterm, open('Longterm_res'  + '.p', 'wb'))
pickle.dump(modres_time, open('DynamicsExamples'  +'.p', 'wb'))



