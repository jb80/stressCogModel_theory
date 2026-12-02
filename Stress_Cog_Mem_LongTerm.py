#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Nov  4 16:34:31 2023

This scritp analyzes the results from Stress_Cog_Mem_Sobol_CleanDataResults

@author: jbaggio
"""

import os

import pickle
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd


"""

Figures for the combining arousal, cognitive metrics, population, network type 
and outcomes (resources, extraction, time to collapse)

"""
os.chdir('/Users/jbaggio/Documents/AAA_Study/AAA_Work/A_StressCog_DRMS/StressCog_Model/ModelOutcome/')

modlt = pickle.load(open('Longterm_res.p', 'rb'))
moddyn = pickle.load(open('DynamicsExamples.p', 'rb'))

#add maxtime normalized, network name, and proportion of individuals meeting needs
modlt['maxtime_norm'] = modlt['maxtime'] / 100 # so instead of having it in interval 0,100 we have it in interval 0,1
modlt['net'] = modlt['Network'].str.split('_').str[0]
modlt['prop_met'] = (1 - modlt['prop_notmet']).astype(float)


#generate unique id, configuration, system unique and group unique

#unique parameter-network configuration
modlt['config_id'] = modlt['run']

#unique simulated system realization
modlt['system_id'] = (modlt['run'].astype(str) + '_' + modlt['rep'].astype(str))

#unique group within a simulated system
modlt['group_uid'] = (modlt['run'].astype(str) + '_' + modlt['rep'].astype(str) + '_' +  modlt['groupid'].astype(str))

#copy the main dataframe
modlt_orig = modlt.copy()


#choose aggregation function 
aggmet = np.mean

#bin variables of interest as we are interested in overall patterns here.
cutlist = np.linspace(0, 1, 11)  # Generates [0.0, 0.1, 0.2, ..., 0.9, 1.0]
binlabels = [f"{x:.1f}" for x in cutlist[1:]]  # Convert to strings with 1 decimal place

modlt['arousecat'] = pd.cut(modlt.arouse, bins = cutlist, labels=binlabels, include_lowest=True, right = True)
modlt['tomcat'] = pd.cut(modlt.tom, bins = cutlist, labels=binlabels, include_lowest=True, right = True)
modlt['syscat'] = pd.cut(modlt.sys, bins = cutlist,labels=binlabels, include_lowest=True, right = True)
modlt['sensecat'] = pd.cut(modlt.sense, bins = cutlist,labels=binlabels, include_lowest=True, right = True)
modlt['sccat'] = pd.cut(modlt.sc, bins = cutlist,labels=binlabels, include_lowest=True, right = True)
modlt['eccat'] = pd.cut(modlt.ec, bins = cutlist,labels=binlabels, include_lowest=True, right = True)
modlt['sustcat'] = pd.cut(modlt.n_sust, bins = cutlist,labels=binlabels, include_lowest=True, right = True)
modlt['profitcat'] = pd.cut(modlt.n_profit, bins = cutlist,labels=binlabels, include_lowest=True, right = True)
modlt['distrcat'] = pd.cut(modlt.n_distr, bins = cutlist,labels=binlabels, include_lowest=True, right = True)
modlt['faircat'] = pd.cut(modlt.n_fair, bins = cutlist,labels=binlabels, include_lowest=True, right = True)
modlt['extcat'] = pd.cut(modlt.propext, bins = cutlist,labels=binlabels, include_lowest=True, right = True)



'''
Main Figures
'''

# change directory to where figures will be stored
os.chdir('/Users/jbaggio/Documents/AAA_Study/AAA_Work/A_StressCog_DRMS/StressCog_Model/Figures/MainPaper')
sns.set(context='paper', style='white', palette='colorblind', font='Times', font_scale=2)

'''
outcome variable that assumes one of four values: achieving: 
    1) Joint Sustainability
    2) Resource Sustainability (systems reaching resources for normalized time > th)
    3) Social Sustainability (systems having proportion of individual meeting minimum needs > th)
    4) Joint Collapse
'''

letters=['A)','B)','C)','D)']


'''  
    
Figure 1: Sensitivity to social and resource sustainability thresholds

'''
prop_met_th = [0.05,0.10,0.15,0.20,0.25,0.30,0.35,0.40,0.45,0.50,0.55,0.60,0.65,0.70,0.75]
maxtime_th = [0.25,0.30,0.35,0.40,0.45,0.50,0.55,0.60,0.65,0.7, 0.75,0.80,0.85,0.90,0.95,1.00]

outcomes_list = []

for i in prop_met_th:
    for j in maxtime_th:
        print(i)
        print(j)

        outcome_type = np.select(
            [
                ((modlt['maxtime_norm'] >= j) & (modlt['prop_met'] >= i)),
                ((modlt['maxtime_norm'] >= j) & (modlt['prop_met'] < i)),
                ((modlt['maxtime_norm'] < j) & (modlt['prop_met'] >= i)),
                ((modlt['maxtime_norm'] < j) & (modlt['prop_met'] < i))
            ],
            [
                'Joint Sustainability',
                'Resource Sustainability',
                'Social Sustainability',
                'Joint Collapse'
            ],
            default='Other'
        )

        vc = pd.Series(outcome_type).value_counts()

        outcomes_list.append({
            'prop_met_th': i,
            'maxtime_th': j,
            'Joint Sustainability': vc.get('Joint Sustainability',0),
            'Resource Sustainability': vc.get('Resource Sustainability',0),
            'Social Sustainability': vc.get('Social Sustainability',0),
            'Joint Collapse': vc.get('Joint Collapse',0)
        })

outcomes = pd.DataFrame(outcomes_list)
for col in ['Joint Sustainability',
            'Resource Sustainability',
            'Social Sustainability',
            'Joint Collapse']:

    outcomes[col] = outcomes[col] / len(modlt)


fig,axes=plt.subplots(2,2,figsize=(16,14))

for ax,var, letter in zip(axes.flat, ['Joint Sustainability','Resource Sustainability','Social Sustainability','Joint Collapse'], 
     ['A)','B)','C)','D)']):
    heat=outcomes.pivot(index='prop_met_th', columns='maxtime_th', values=var    )
    heat = heat.sort_index(ascending=False)
    sns.heatmap(heat,cmap='coolwarm',ax=ax)
    ax.set_yticklabels(ax.get_yticklabels(),rotation=360,ha='right')

    ax.set_title(var)
    ax.set_xlabel('Resource Persistence Threshold')
    ax.set_ylabel('Minimum Fraction of Individuals \n Meeting Minimum Needs')
    ax.text(-0.12,1.1, letter, transform=ax.transAxes, fontsize=20, fontweight='bold', va='top', ha='left', clip_on = False)

plt.tight_layout()
plt.savefig('Figure1_outcomes_thresholds.pdf')

'''  
    
Figure 2: Cognition and Arousal effect on outcome for systems that:
    1) achieve resource sustainability for the full duration of a model run (maxtime_norm = 1)
    2) achieve social sustainability for at least 25% of the individual within a system (prop_met >= 0.25)

'''
#Define joint sustainability as avoidance of resource collapse and proportion of individual meeting minimum needs = 0.25 (minimum viability threshold for social system)

resource_th = 1.00
propmet_th = 0.25
modlt['outcome_type']=np.select(
    [
 ((modlt['maxtime_norm']>=resource_th) & (modlt['prop_met']>=propmet_th)), 
 ((modlt['maxtime_norm']>=resource_th) & (modlt['prop_met']<propmet_th)), 
 ((modlt['maxtime_norm']<resource_th) & (modlt['prop_met']>=propmet_th)), 
 ((modlt['maxtime_norm']<resource_th) & (modlt['prop_met']<propmet_th))
    ],    
    [
     'Joint Sustainability', 
     'Resource Sustainability', 
     'Social Sustainability', 
     'Joint Collapse'
    ], default = 'Other')

outcome_order=['Joint Sustainability', 'Resource Sustainability', 'Social Sustainability', 'Joint Collapse']

outcome_palette={
    'Joint Sustainability':'forestgreen', 
    'Resource Sustainability':'steelblue', 
    'Social Sustainability':'orange', 
    'Joint Collapse':'firebrick'
    }

plotvars=['ec','sc','sense','arouse']
titles=['Environmental Cognition','Social Cognition','Sensemaking','Arousal']

fig,axes=plt.subplots(2,2,figsize=(14,10))

plotdata=modlt.sample(min(len(modlt),50000),random_state=7777)

for ax,var,title,letter in zip(axes.flat,plotvars,titles,letters):

    sns.violinplot(data=plotdata, x='outcome_type', y=var, order=outcome_order, 
                   palette=outcome_palette, hue = 'outcome_type', inner='box', cut=0, linewidth=1, ax=ax)

    ax.set_title(title,fontsize=16)
    ax.set_xlabel('')
    ax.tick_params(axis='x',labelrotation=25)

    ax.text(-0.12,1.1, letter, transform=ax.transAxes, fontsize=20, fontweight='bold', va='top', ha='left', clip_on = False)

axes[0,0].set_ylabel('Environmental Cognition')
axes[0,1].set_ylabel('Social Cognition')
axes[1,0].set_ylabel('Sensemaking')
axes[1,1].set_ylabel('Arousal')

plt.tight_layout()

plt.savefig(
    'Figure2_CognitionOutcomeTypes.pdf', bbox_inches='tight')

plt.close()


'''
Figure 3 causal mechanisms Arousal - Cognition - Sensemaking

'''
fig,axes=plt.subplots(2,2,figsize=(16,14))

# A. Environmental Cognition
heat_ec=pd.pivot_table(modlt, index='arousecat', columns='syscat', values='ec', aggfunc='mean', observed=False)
heat_ec=heat_ec.sort_index(ascending=False)

sns.heatmap(heat_ec, cmap='coolwarm', vmin=0, vmax=1, annot=True, fmt='.2f', ax=axes[0,0], cbar=False)

axes[0,0].set_title('Environmental Cognition',loc='center',fontweight='bold')
axes[0,0].text(-0.18,1.08,'A)',transform=axes[0,0].transAxes,      fontsize=20,fontweight='bold',clip_on=False)

axes[0,0].set_xlabel('Systematizing')
axes[0,0].set_ylabel('Arousal')

# B. Social Cognition
heat_sc=pd.pivot_table(modlt, index='arousecat', columns='tomcat', values='sc', aggfunc='mean', observed=False)
heat_sc=heat_sc.sort_index(ascending=False)

sns.heatmap(heat_sc, cmap='coolwarm', vmin=0, vmax=1, annot=True, fmt='.2f', ax=axes[0,1], cbar=False)

axes[0,1].set_title('Social Cognition',loc='center',fontweight='bold')
axes[0,1].text(-0.18,1.08,'B)',transform=axes[0,1].transAxes,      fontsize=20,fontweight='bold',clip_on=False)

axes[0,1].set_xlabel('Theory of Mind')
axes[0,1].set_ylabel('Arousal')

# C. Sensemaking
heat_sense=pd.pivot_table(modlt, index='eccat', columns='sccat', values='sense', aggfunc='mean', observed=False)
heat_sense=heat_sense.sort_index(ascending=False)

sns.heatmap(heat_sense, cmap='coolwarm', vmin=0, vmax=1, annot=True, fmt='.2f', ax=axes[1,0], cbar=False)

axes[1,0].set_title('Sensemaking',loc='center',fontweight='bold')
axes[1,0].text(-0.18,1.08,'C)',transform=axes[1,0].transAxes,      fontsize=20,fontweight='bold',clip_on=False)

axes[1,0].set_xlabel('Social Cognition')
axes[1,0].set_ylabel('Environmental Cognition')

# D. Probability of achieving each outcome based on sensemaking
sns.violinplot(data=plotdata, x='outcome_type', y='sense', order=outcome_order, 
               palette=outcome_palette, hue='outcome_type', inner='box', cut=0, linewidth=1, legend=False, ax=axes[1,1])
axes[1,1].tick_params(axis='x',labelrotation=45)
axes[1,1].text(-0.18,1.08, 'D)', transform=axes[1,1].transAxes, fontsize=20, fontweight='bold', clip_on=False)
axes[1,1].set_ylabel('Sensemaking')

plt.tight_layout()
plt.savefig('Figure3_Mechanisms.pdf',bbox_inches='tight')


plt.close()

'''
Figure 4: Strategies and outcome
'''

heat_strat = (modlt.groupby('outcome_type') [['n_sust','n_profit','n_distr','n_fair']].mean()) - 0.25

heat_strat = heat_strat.rename(columns={
    'n_sust':'Sustain',
    'n_profit':'Profit',
    'n_distr':'Equality',
    'n_fair':'Fairness'
})

fig,ax = plt.subplots(figsize=(9,6))

sns.heatmap(heat_strat,center=0,cmap='coolwarm',annot=True,fmt='.3f',linewidths=.5,linecolor='white',
    cbar_kws={'label':'Deviation from Equal Objective Mix'},ax=ax)

ax.set_xlabel('')
ax.set_ylabel('Outcome Regime')

plt.setp(ax.get_xticklabels(),rotation=45,ha='right')

plt.tight_layout()
plt.savefig('Figure4_Strategies.pdf',bbox_inches='tight')


'''

Supplementary Figures - Model Outcomes based on input parameters.  

'''
os.chdir('/Users/jbaggio/Documents/AAA_Study/AAA_Work/A_StressCog_DRMS/StressCog_Model/Figures/Supplementary')


def midpoint_bins(data, column, new_column, bins=10, decimals=2):
    
    cut = pd.cut(data[column], bins=bins, include_lowest=True, duplicates='drop')
    mids = cut.apply(lambda x: round(x.mid, decimals) if pd.notna(x) else np.nan)
    data[new_column] = pd.Categorical(mids, categories=sorted(pd.unique(mids.dropna())), ordered=True)

    return data

#one row per simulated system
#the listed outcomes are identical across groups within each run-rep this is to use only with system level outcomes such as maxtime
#modsys = (modlt.sort_values(['run', 'rep', 'groupid']).drop_duplicates(subset=['run', 'rep']).copy())

modsys = modlt.copy()

#apply GRL bin cuts
modsys = midpoint_bins(modsys, 'Var_mag', 'varcat', bins=10, decimals=1)
modsys = midpoint_bins(modsys, 'Needs', 'needcat', bins=10, decimals=0)
modsys = midpoint_bins(modsys, 'ResGrowth', 'growthcat', bins=10, decimals=3)
modsys = midpoint_bins(modsys, 'MinRes', 'minrescat', bins=10, decimals=3)

outcomes_order = [
    'Joint Sustainability',
    'Resource Sustainability',
    'Social Sustainability',
    'Joint Collapse'
]


'''
GRL Supplementary
'''

grl_panels = [
    ('Var_mag', 'Resource disturbance'),
    ('Needs', 'Minimum individual need'),
    ('ResGrowth', 'Resource growth'),
    ('MinRes', 'Minimum system reserve')
]

letters = ['A)','B)','C)','D)']

fig,axes=plt.subplots(2,2,figsize=(16,12),sharey=False)

for ax,(var,title),letter in zip(axes.flat,grl_panels,letters):

    sns.violinplot(data=modsys, x='outcome_type', y=var, cut = 0, order=outcomes_order, hue='outcome_type', palette=outcome_palette,ax=ax)

    ax.set_title(title)
    ax.set_xlabel('')
    ax.set_ylabel(title)
    
    ax.tick_params(axis='x',rotation=45)

    ax.text( -0.15,1.05,letter, transform=ax.transAxes, fontsize=16, fontweight='bold')

plt.tight_layout()

plt.savefig('S1_GRL_Parameters_ByOutcome.pdf', bbox_inches='tight')

plt.close()


'''
GAL Supplementary
'''

gal_panels = [
    ('sys', 'Systematizing'),
    ('tom', 'ToM'),
    ('arouse', 'Arousal'),
    ('ec', 'Environmental Cognition'),
    ('sc', 'Social Cognition'),
    ('sense', 'Sensemaking')
]

letters6 = ['A)','B)','C)','D)','E)','F)']


fig,axes=plt.subplots(2,3,figsize=(21,15),sharey=False)

for ax, (var, title), letter in zip(axes.flat, gal_panels, letters6):

    sns.violinplot(data=modsys, x='outcome_type', y=var, cut = 0, order=outcomes_order, hue='outcome_type', palette=outcome_palette,ax=ax)

    ax.set_title(title)
    ax.set_xlabel('')
    ax.set_ylabel(title)
    
    ax.tick_params(axis='x',rotation=45)

    ax.text( -0.15,1.05,letter, transform=ax.transAxes, fontsize=16, fontweight='bold')

plt.tight_layout()

plt.savefig('S2_GAL_Parameters_ByOutcome.pdf', bbox_inches='tight')

plt.close()



'''
Strategy Supplementary
'''

strategy_order = [
    'Sustain',
    'Fairness',
    'Equality',
    'Profit'
]

strategy_palette = {
    'Sustain' :'forestgreen',
    'Fairness':'orange',
    'Equality':'steelblue',
    'Profit'  :'firebrick'
}

plotdf = (modsys.melt(id_vars=['outcome_type'],value_vars=['n_sust','n_profit','n_distr','n_fair'],
        var_name='strategy',value_name='prevalence'))

plotdf['strategy'] = plotdf['strategy'].map({
    'n_sust'  : 'Sustain',
    'n_profit': 'Profit',
    'n_distr' : 'Equality',
    'n_fair'  : 'Fairness'
})

fig,axes=plt.subplots(2,2,figsize=(16,12),sharey=False)

for ax, outcome, letter in zip(axes.flat,outcomes_order,letters):
    temp = plotdf[plotdf['outcome_type'] == outcome]
    
    sns.violinplot(data=temp, x='strategy', y='prevalence', cut = 0, order=strategy_order, hue='strategy', palette=strategy_palette,ax=ax)

    ax.set_title(outcome)
    ax.set_xlabel('')
    ax.set_ylabel('Strategy Prevalence')
    ax.tick_params(axis='x',rotation=45)

    ax.text( -0.15,1.05,letter, transform=ax.transAxes, fontsize=16, fontweight='bold')

plt.tight_layout()

plt.savefig('S3_Strat_Parameters_ByOutcome.pdf', bbox_inches='tight')

plt.close()




'''

-------------------- Dynamics Supplementary Figures ------------------------------------

'''

moddyn['arousecat'] = pd.cut(moddyn.arouse, bins = cutlist, labels=binlabels, include_lowest=True, right = True)
moddyn['tomcat'] = pd.cut(moddyn.tom, bins = cutlist, labels=binlabels, include_lowest=True, right = True)
moddyn['syscat'] = pd.cut(moddyn.sys, bins = cutlist,labels=binlabels, include_lowest=True, right = True)
moddyn['sensecat'] = pd.cut(moddyn.sense, bins = cutlist,labels=binlabels, include_lowest=True, right = True)
moddyn['sccat'] = pd.cut(moddyn.sc, bins = cutlist,labels=binlabels, include_lowest=True, right = True)
moddyn['eccat'] = pd.cut(moddyn.ec, bins = cutlist,labels=binlabels, include_lowest=True, right = True)
moddyn['sustcat'] = pd.cut(moddyn.n_sust, bins = cutlist,labels=binlabels, include_lowest=True, right = True)
moddyn['profitcat'] = pd.cut(moddyn.n_profit, bins = cutlist,labels=binlabels, include_lowest=True, right = True)
moddyn['distrcat'] = pd.cut(moddyn.n_distr, bins = cutlist,labels=binlabels, include_lowest=True, right = True)
moddyn['faircat'] = pd.cut(moddyn.n_fair, bins = cutlist,labels=binlabels, include_lowest=True, right = True)
moddyn['extcat'] = pd.cut(moddyn.propext, bins = cutlist,labels=binlabels, include_lowest=True, right = True)
moddyn = midpoint_bins(moddyn, 'Var_mag', 'varcat', bins=10, decimals=1)
moddyn = midpoint_bins(moddyn, 'Needs', 'needcat', bins=10, decimals=0)
moddyn = midpoint_bins(moddyn, 'ResGrowth', 'growthcat', bins=10, decimals=3)
moddyn = midpoint_bins(moddyn, 'MinRes', 'minrescat', bins=10, decimals=3)
moddyn['prop_met'] = (1 - moddyn['p_notmet']).astype(float)


traj = moddyn.copy()
outcomes = (modlt[['run','rep','outcome_type']].drop_duplicates())

traj = pd.merge(traj, outcomes, on = ['run', 'rep'])


outcome_order=['Joint Sustainability', 'Resource Sustainability', 'Social Sustainability', 'Joint Collapse']

outcome_palette={
    'Joint Sustainability':'forestgreen', 
    'Resource Sustainability':'steelblue', 
    'Social Sustainability':'orange', 
    'Joint Collapse':'firebrick'
    }



'''
Resource Dynamics
'''

dyn=(traj.groupby(['time','outcome_type'])['propres'].mean().reset_index())
dyn2=(traj.groupby(['time','outcome_type'])['prop_met'].mean().reset_index())

fig,axes=plt.subplots(1,2, figsize=(12,5), sharex=True)

# Resources
sns.lineplot(data=dyn,x='time', y='propres', hue='outcome_type', hue_order=outcome_order, palette=outcome_palette,ax=axes[0])

axes[0].set_title('Resource Dynamics')
axes[0].set_xlabel('Time')
axes[0].set_ylabel('Relative Resources')

# Needs
sns.lineplot(data=dyn2,x='time', y='prop_met', hue='outcome_type', hue_order=outcome_order, palette=outcome_palette,ax=axes[1])
axes[1].set_title('Well-Being Dynamics')
axes[1].set_xlabel('Time')
axes[1].set_ylabel('Proportion Meeting Needs')

for ax in axes:
    ax.grid(alpha=.2)
    
handles, labels = axes[0].get_legend_handles_labels()

axes[0].legend_.remove()
axes[1].legend_.remove()

fig.legend(handles,labels,loc='center left',bbox_to_anchor=(0.2,1.1), ncol = 2, frameon=True,title='Outcome')

plt.tight_layout(rect=[0,0,0.88,1])

plt.savefig('Dynamics_Resource_WellBeing.pdf', bbox_inches='tight')

plt.close()



'''
Cognition and SenseMaking
'''

dyn=(traj.groupby(['time','outcome_type'])['ec'].mean().reset_index())
dyn2=(traj.groupby(['time','outcome_type'])['sc'].mean().reset_index())
dyn3=(traj.groupby(['time','outcome_type'])['arouse'].mean().reset_index())
dyn4=(traj.groupby(['time','outcome_type'])['sense'].mean().reset_index())

fig,axes=plt.subplots(2,2, figsize=(12,10), sharex=True)
axes = axes.flatten()
# Environmental cognition
sns.lineplot(data=dyn,x='time', y='ec', hue='outcome_type', hue_order=outcome_order, palette=outcome_palette,ax=axes[0])

axes[0].set_title('Environmental Cognition')
axes[0].set_xlabel('Time')
axes[0].set_ylabel('Environmental Cognition')

# Social Cognition
sns.lineplot(data=dyn2,x='time', y='sc', hue='outcome_type', hue_order=outcome_order, palette=outcome_palette,ax=axes[1])
axes[1].set_title('Social Cognition')
axes[1].set_xlabel('Time')
axes[1].set_ylabel('Social Cognition')

#Arousal
sns.lineplot(data=dyn3,x='time', y='arouse', hue='outcome_type', hue_order=outcome_order, palette=outcome_palette,ax=axes[2])
axes[2].set_title('Arousal')
axes[2].set_xlabel('Time')
axes[2].set_ylabel('Arousal')

# Sensemaking
sns.lineplot(data=dyn4,x='time', y='sense', hue='outcome_type', hue_order=outcome_order, palette=outcome_palette,ax=axes[3])
axes[3].set_title('Sensemaking')
axes[3].set_xlabel('Time')
axes[3].set_ylabel('Sensemaking')

for ax in axes:
    ax.grid(alpha=.2)
    
handles, labels = axes[0].get_legend_handles_labels()

axes[0].legend_.remove()
axes[1].legend_.remove()
axes[2].legend_.remove()
axes[3].legend_.remove()

fig.legend(handles,labels,loc='center left',bbox_to_anchor=(0.18,1.05), ncol=2, frameon=True,title='Outcome')

plt.tight_layout(rect=[0,0,0.88,1])

plt.savefig('Dynamics_Cognition.pdf', bbox_inches='tight')

plt.close()


'''
Strategy Dynamics
'''

plotdf = (traj.melt(id_vars=['time','outcome_type'], value_vars=['n_sust','n_profit','n_distr','n_fair'],
        var_name='strategy',value_name='proportion'))

plotdf['strategy'] = plotdf['strategy'].map({
    'n_sust':'Sustain',
    'n_profit':'Profit',
    'n_distr':'Equality',
    'n_fair':'Fairness'
})

#avoid averaging over a minimal number of trajectories at certain time-steps and avoid skewing trajectories (especially true for social sustainabilty)
min_n = 25
nobs = (traj.groupby(['time','outcome_type']).size().reset_index(name='n'))
dyn = (plotdf.groupby(['time','outcome_type','strategy'])['proportion'].mean().reset_index())
dyn = dyn.merge(nobs,on=['time','outcome_type'])
dyn = dyn[dyn['n'] >= min_n]

fig,axes = plt.subplots(2,2,figsize=(14,10),sharex=True,sharey=True)

axes = axes.flatten()

for ax,outcome in zip(axes,outcomes_order):

    temp = dyn[dyn['outcome_type'] == outcome]

    sns.lineplot(data=temp,x='time',y='proportion',hue='strategy',hue_order=strategy_order,palette=strategy_palette,ax=ax, legend=True)

    ax.set_title(outcome)
    ax.set_xlabel('Time')
    ax.set_ylabel('Strategy Prevalence')

    ax.grid(alpha=.2)

handles, labels = axes[0].get_legend_handles_labels()
axes[0].legend_.remove()
axes[1].legend_.remove()
axes[2].legend_.remove()
axes[3].legend_.remove()

fig.legend(handles,labels,loc='center left',bbox_to_anchor=(0.3,1.05), ncol=2, frameon=True,title='Strategy')

plt.tight_layout(rect=[0,0,0.88,1])

plt.savefig('Dynamics_Strategies.pdf', bbox_inches='tight')

'''
Surviving Trajectories
'''

nobs = (traj.groupby(['time','outcome_type']).size().reset_index(name='n'))

fig,ax = plt.subplots(figsize=(8,5))

sns.lineplot(data=nobs,x='time', y='n',hue='outcome_type',hue_order=outcomes_order,palette=outcome_palette, ax=ax)

ax.set_xlabel('Time')
ax.set_ylabel('Number of trajectories')
handles, labels = ax.get_legend_handles_labels()

# remove axis legend
ax.legend_.remove()

# add figure legend outside
fig.legend(handles,labels,loc='center left',bbox_to_anchor=(0.1,1.1), ncol = 2, frameon=True,title='Outcome')


plt.tight_layout()
plt.savefig('Dynamics_SurvivingTrajectories.pdf', bbox_inches='tight')
