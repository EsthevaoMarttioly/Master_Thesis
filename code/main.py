#### Thesis - CCTs as a Stabilization Tool: a HANK Approach ####
## Author:  Esthevao Marttioly  |  EESP-FGV  |  2026
## Advisor: Bernardo Guimarães
#=
# ---------------------------------------------------------------------------
# DESCRIPTION
# This program solves an one-asset HANK model with endogenous informality.
# ---------------------------------------------------------------------------
#=
# Write this in the terminal to install packages
# pip install -r requirements.txt

# ---- Packages -------------------------------------------------------------
from sequence_jacobian import create_model
from code.p1_household import hh, hh_ss
from code.p2_other_blocks import *
from code.p5_calibration import *
from code.p6_solve import *
from code.p8_results import *
from code.p9_robustness import *

figures = 'output/figures/model/'
tables  = 'output/tables/'


# ---------------------------------------------------------------------------
# Steady State
hank_ss = create_model([hh_ss, firm_formal, firm_informal, nkpc_ss, union_ss,
                        equity_ss, monetary, fiscal, mkt_clearing, calibrate_ss])

ss = solve_ss(hank_ss, calibration, flows, cache='output/smm/ss_base.pkl')
calibration.update({k: ss[k] for k in update + ['Pi', 'Qb']})


# Steady State Diagnostics
# print_ss_summary(ss)
tex_macros(ss, calibration, savepath=f'{tables}macros.tex')
transition_table(savepath=f'{tables}transition_table.tex')


# Distribution and Policy Functions
plot_consumption_policy(ss, calibration, savepath=f'{figures}consump_policy.png')
plot_wealth_distribution(ss, savepath=f'{figures}wealth_distribution.png')
plot_income_distribution(ss, savepath=f'{figures}income_distribution.png')
plot_descriptives(ss, savepath=f'{figures}bf_descript.png')
plot_bf_targeting(ss, savepath=f'{figures}bf_distribution.png')



# ---------------------------------------------------------------------------
# Counterfactuals
lab = {'No BF, Same Share': cf_grid['No BF']}
solve_cf  = lambda cal, **kw: solve_ss(hank_ss, cal, **kw)
solve_lab = lambda cal, **kw: solve_ss(hank_ss, cal, flows, **kw)
(ss_nobf, calib_nobf), (ss_compl, calib_compl) = counterfactuals(solve_cf).values()
ss_lab, calib_lab = counterfactuals(solve_lab, grid=lab)['No BF, Same Share']

compare_ss({'No BF': ss_nobf, 'With BF': ss}, savepath=f'{tables}ss_nobf.tex')
compare_ss({'With BF': ss, 'Total Compliance': ss_compl},
           savepath=f'{tables}ss_compl.tex', label='tab:ss_compliance')
plot_bf_comparison(ss, ss_nobf, savepath=f'{figures}bf_comparison.png')



# ---------------------------------------------------------------------------
# Dynamics
T   = 100                                           # Solve horizon
di0 = 1.0 / 400
di  = ar1(di0,  0.50, T)                            # i:       Tightening, +1pps
dZ  = ar1(-0.01, 0.50, T, level=ss['Z'])            # Z:       Formal Productivity,   -1%
dD  = ar1(0.20,  0.50, T, level=ss['delta_F'])      # delta_F: Formal Layoffs,       +20%
dTr = ar1(0.10,  0.90, T, level=ss['Tr'])           # Tr:      +10%, with rho = 0.9
di_ant = {d: ar1(di0, 0.50, T, delay=d) for d in (1, 4, 8)}

hank = create_model([hh.remap({'r': 'ra'}), firm_formal, firm_informal,
                     phillips_curve, arbitrage, finance, monetary, fiscal, mkt_clearing])

dyn       = hank.steady_state(ss)
dyn_nobf  = hank.steady_state(ss_nobf)
dyn_compl = hank.steady_state(ss_compl)
dyn_lab   = hank.steady_state(ss_lab)

G_hh = hh.jacobian(dyn, inputs=['Tr', 'r', 'tau_c', 'w'], T=T)
plot_impc(G_hh, savepath=f'{figures}impc.png')


## Market Clearing Targets
unk_tax = ['tau_c', 'pi', 'w', 'h_F', 'h_I', 'L', 'p_e']
tgt_tax = ['gov_budget', 'nkpc', 'wage_nkpc', 'labor_mkt',  'wage_nkpc_I', 'asset_mkt', 'equity']
var     = ['tau_c', 'C', 'Y', 'Y_I', 'h_I', 'h_F', 'I', 'U', 'BF', 'pi', 'w', 'r']


## Monetary (i) and Productivity (Z) Shocks
build_irfs  = irf_builder(hank, dyn, calibration, unk_tax, tgt_tax, var)
build_nobf  = irf_builder(hank, dyn_nobf, calib_nobf, unk_tax, tgt_tax, var)
build_compl = irf_builder(hank, dyn_compl, calib_compl, unk_tax, tgt_tax, var)
build_lab   = irf_builder(hank, dyn_lab, calib_lab, unk_tax, tgt_tax, var)


cases = {'irfm_bf'    : (build_irfs,  'rstar',   di, dict()),
         'irfm_nobf'  : (build_nobf,  'rstar',   di, dict(split=False)),
         'irfm_compl' : (build_compl, 'rstar',   di, dict(split=False)),
         'irfm_lab'   : (build_lab,   'rstar',   di, dict()),
         'irfz_bf'    : (build_irfs,  'Z',       dZ, dict()),
         'irfz_nobf'  : (build_nobf,  'Z',       dZ, dict(split=False)),
         'irfz_compl' : (build_compl, 'Z',       dZ, dict(split=False)),
         'irfz_lab'   : (build_lab,   'Z',       dZ, dict()),
         'irfD_bf'    : (build_irfs,  'delta_F', dD, dict()),
         'irfD_nobf'  : (build_nobf,  'delta_F', dD, dict(split=False)),
         'irfD_compl' : (build_compl, 'delta_F', dD, dict(split=False)),
         'irfD_lab'   : (build_lab,   'delta_F', dD, dict()),}

irfs = solve_cases(cases, path='output/smm/irfs.pkl')

irfm_bf, irfm_nobf, irfm_compl, irfm_lab, irfz_bf, irfz_nobf, irfz_compl, irfz_lab, \
    irfD_bf, irfD_nobf, irfD_compl, irfD_lab = (irfs[k] for k in cases)



# ---------------------------------------------------------------------------
# Monetary Shock - Graphics
plot_irf({'With BF (Total)': irfm_bf['full'], 'With BF (Benefit)': irfm_bf['benef'],
          'Without BF': irfm_nobf}, savepath=f'{figures}irfm_bf_vs_nobf.png')


plot_irf_decomposition(irfm_bf['benef'], irfm_bf['full'],
                       savepath=f'{figures}irfm_decomposition.png')


plot_irf_decomposition(irfm_lab['full'], irfm_bf['full'], labels=('No BF, Same Share', 'With BF', 'Benefit + Reallocation'),
                       savepath=f'{figures}irfm_same_share.png')


plot_irf({'With BF': irfm_bf['full'], 'Total Compliance': irfm_compl,
          'Without BF': irfm_nobf}, savepath=f'{figures}irfm_compliance.png')


cumulative_response_table(irfm_bf['benef'], irfm_bf['full'], irfm_nobf, irfm_lab,
                          savepath=f'{tables}monetary_cumulative.tex')


# Productivity Shock - Graphics
Z_title = r'Productivity Shock (-1%), $\rho=0.5$'
Z_vars = ('C', 'Y', 'Y_I', 'I', 'U', 'BF', 'pi', 'w')
plot_irf({'With BF (Total)': irfz_bf['full'], 'With BF (Benefit)': irfz_bf['benef'],
          'Without BF': irfz_nobf}, variables=Z_vars, title=Z_title, savepath=f'{figures}irfz_bf_vs_nobf.png')


plot_irf_decomposition(irfz_bf['benef'], irfz_bf['full'], variables=Z_vars,
                       title=Z_title, savepath=f'{figures}irfz_decomposition.png')


plot_irf_decomposition(irfz_lab['full'], irfz_bf['full'], labels=('No BF, Same Share', 'With BF', 'Benefit + Reallocation'),
                       variables=Z_vars, title=Z_title, savepath=f'{figures}irfz_same_share.png')


plot_irf({'With BF': irfz_bf['full'], 'Total Compliance': irfz_compl, 'Without BF': irfz_nobf},
         variables=Z_vars, title=Z_title, savepath=f'{figures}irfz_compliance.png')


cumulative_response_table(irfz_bf['benef'], irfz_bf['full'], irfz_nobf, irfz_lab, shock='Z',
                          savepath=f'{tables}productivity_cumulative.tex',
                          label='tab:productivity_cumulative')


# Unemployment Shock - Graphics
D_title = r'Separation Shock (+20%), $\rho=0.5$'
plot_irf({'With BF (Total)': irfD_bf['full'], 'With BF (Benefit)': irfD_bf['benef'],
          'Without BF': irfD_nobf}, variables=Z_vars, title=D_title, savepath=f'{figures}irfD_bf_vs_nobf.png')


plot_irf_decomposition(irfD_lab['full'], irfD_bf['full'], variables=Z_vars,
                       labels=('No BF, Same Share', 'With BF', 'Benefit + Reallocation'),
                       title=D_title, savepath=f'{figures}irfD_same_share.png')


plot_irf({'With BF': irfD_bf['full'], 'Total Compliance': irfD_compl, 'Without BF': irfD_nobf},
         variables=Z_vars, title=D_title, savepath=f'{figures}irfD_compliance.png')


cumulative_response_table(irfD_bf['benef'], irfD_bf['full'], irfD_nobf, irfD_lab, variables=('C', 'Y', 'U'),
                          shock=r'\delta_F', savepath=f'{tables}separation_cumulative.tex',
                          label='tab:separation_cumulative')



# ---------------------------------------------------------------------------
# Dynamics - Extra Cases
unk_debt  = ['B'] + unk_tax                              # Debt Financed (Fiscal)
tgt_debt  = ['debt_rule'] + tgt_tax
var_debt  = ['B'] + var
debt_dict = dict(unk=unk_debt, targ=tgt_debt, v=var_debt)

unk_G  = ['G' if k == 'tau_c' else k for k in unk_tax]   # G-Financed (Neutral)
var_G  = ['G' if k == 'tau_c' else k for k in var]
G_dict = dict(unk=unk_G, targ=tgt_tax, v=var_G)


cases_others = {
    'irf_tr'      : (build_irfs,  'Tr',    dTr, dict(debt_dict, gpi=0.6, adapt=False)),
    'irf_tax'     : (build_irfs,  'Tr',    dTr, dict(split=False)),
    'irfm_G'      : (build_irfs,  'rstar', di,  dict(G_dict, split=False)),
    'irfm_G_nobf' : (build_nobf,  'rstar', di,  dict(G_dict, split=False)),
    **{f'irfm_ant{d}': (build_irfs, 'rstar', dZ, dict(split=False)) for d, dZ in di_ant.items()}
}

irfs = solve_cases(cases_others, path='output/smm/irfs_others.pkl')

irf_tr, irf_tax, irfm_G, irfm_G_nobf = (irfs[k] for k in list(cases_others)[:4])
irfm_ant = {d: irfs[f'irfm_ant{d}'] for d in di_ant}



# ---------------------------------------------------------------------------
# Graphics
Tr_title = r'Transfer Shock (+10%), $\rho=0.9$'
plot_irf_decomposition(irf_tr['benef'], irf_tr['full'], T_plot=40,
                       title=Tr_title, savepath=f'{figures}irf_decomposition.png')


plot_irf_financing({'Debt-Financed': irf_tr['full'], 'Tax-Financed': irf_tax},
                   T_plot=40, title=Tr_title, savepath=f'{figures}irf_financing.png')


cumulative_response_table(irf_tr['benef'], irf_tr['full'], shock='Tr',
                          savepath=f'{tables}cumulative_response.tex', label='tab:cumulative_response')


plot_irf_financing({'Tax-Financed': irfm_bf['full'], 'Zero-Distortion': irfm_G,
                    'Without BF': irfm_G_nobf}, savepath=f'{figures}irfm_G.png')


plot_irf({'Unanticipated': irfm_bf['full'],
          **{f'{d}q ahead': v for d, v in irfm_ant.items()}}, savepath=f'{figures}irfm_anticipated.png')



# ---------------------------------------------------------------------------
# Robustness Tests
solve = lambda cal, **kw: solve_ss(hank_ss, cal, flows=flows, **kw)
build = lambda cal: irf_builder(hank, SteadyStateDict({**dyn, **cal}, internals=dyn.internals),
                                {**calibration, **cal}, unk_tax, tgt_tax, var)
rob_nobf = lambda cal: irf_builder(hank, SteadyStateDict({**dyn_nobf, **cal}, internals=dyn_nobf.internals),
                                   {**calib_nobf, **cal}, unk_tax, tgt_tax, var)


## Steady State
rob  = robustness(solve, calibration, warm_ss=ss)
rob |= bf_sizes(solve, calibration)
robustness_table(rob, savepath=f'{tables}robustness.tex')
bf_size_table(rob, savepath=f'{tables}robustness_bf.tex')


## Dynamics
dyn_rob = dyn_robustness(build, 'rstar', di, build_nobf=rob_nobf)
dyn_rob_table(dyn_rob, savepath=f'{tables}dyn_robustness.tex')
dyn_gap_table(dyn_rob, savepath=f'{tables}dyn_amplification.tex')
plot_dyn_robustness(dyn_rob, savepath=f'{figures}dyn_robustness.png')



# ---------------------------------------------------------------------------
# Reload p6, p8 and p9 (interactive)
import importlib, code.p6_solve, code.p8_results, code.p9_robustness
importlib.reload(code.p6_solve)
importlib.reload(code.p8_results)
importlib.reload(code.p9_robustness)
for mod in (code.p6_solve, code.p8_results, code.p9_robustness):
    globals().update({k: v for k, v in vars(mod).items() if not k.startswith('_')})

from code.p6_solve import *
from code.p8_results import *
from code.p9_robustness import *

