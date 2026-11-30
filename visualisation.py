import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import CoolProp.CoolProp as CP
from real_gas_property import *
from matplotlib import rcParams
import os


text_font = 'Liberation Sans'
math_font = 'dejavusans'

plt.rcParams['mathtext.fontset'] = math_font
rcParams['font.family'] = text_font

fontsize = 18
numbersize = 16


def save_fig_custom(fig, file_path='', file_name='fig', 
                    format_list=['.eps', '.png'], overwrite=False, dpi = 500):
    
    if (file_path != '') and (file_path[-1] != '/'): 
        file_path = file_path+'/'
        
    if (file_path != '') and (os.path.isdir(file_path) == False):
        os.makedirs(file_path)
        print('Save directory %s is created'%(file_path))
    
    for save_format in format_list:
        if save_format[0] != '.': save_format = '.' + save_format

        file_name_now = file_path+file_name+save_format
        if not overwrite:
            i = 1
            while os.path.exists(file_name_now):
                file_name_now = file_path+file_name + '%i'%(i)+save_format
                i = i+1
        
        if save_format == '.png':
            fig.savefig(file_name_now, facecolor='white', bbox_inches="tight", dpi=dpi)
        else:
            fig.savefig(file_name_now, facecolor='white', bbox_inches="tight")

        
        print(file_name_now, 'is saved.')
    
    return



def plot_downstream_mach_number(path):

    df = pd.read_csv(path)

    failed = df[df['M_2'] == 999]

    M = df.pivot(index='T_1', columns='s_1', values='M_2')
    
    M = M.mask(M == 999)
    M = M.mask(M == 9999)

    S, T = np.meshgrid(M.columns, M.index)

    fig, ax = plt.subplots(figsize=(8, 6))

    contour = ax.contourf(S, T, M.to_numpy(), levels=100, cmap='rainbow')

    ax.scatter(failed['s_1'], failed['T_1'], color='black', marker='x',
                s=30, label='Failed convergence')

    fig.colorbar(contour, ax=ax, label=r'$M_2$')
    
    ax.set_xlabel('$s_1$ (J/kg/K)')
    ax.set_ylabel('$T_1$ (K)')
    

    plt.tight_layout()
    plt.show()



def compare_theory_and_CFD(theory_path, cfd_path):

    theory = pd.read_csv(theory_path)
    cfd = pd.read_csv(cfd_path)

    fig, ax = plt.subplots(figsize = (6,5))

    ax.plot(theory['M_1'], theory['M_2'], color = 'b', label = 'Theory', zorder = 1)
    ax.scatter(cfd['M1'], cfd['M2'], color = 'r', label = 'CFD', zorder = 2)

    ax.legend(fontsize = 14)
    ax.set_xlabel(r'Pre-expansion Mach Number (M$_1$)', fontsize = 14)
    ax.set_ylabel(r'Post-expansion Mach Number (M$_2$)', fontsize = 14)
    ax.tick_params(labelsize = 12)
    ax.grid(ls = ':')

    save_fig_custom(fig, file_path='fig', file_name=f'CFD_validation', 
                            format_list=['.eps', '.png'], overwrite=True, dpi = 500)
    

    plt.show()



def compare_ideal_and_real(path):

    df = pd.read_csv(path)

    M_1 = df['M_1'].iloc[0]
    theta = df['theta'].iloc[0]

    fig, axes = plt.subplots(1,2, figsize = (13,7), sharey=True, constrained_layout=True)

    M_min = min(df['M_2'].min(), df['M_2_model'].min())
    M_max = max(df['M_2'].max(), df['M_2_model'].max())
    levels = np.linspace(M_min, M_max, 20)

    ax1 = axes[0]
    ax2 = axes[1]

    contour1 = ax1.tricontourf(df['s_1'], df['T_1'], df['M_2_model'], levels=levels, cmap='rainbow')
    ax1.set_title(r'Ideal CO$_2$ Calculation', fontsize=fontsize)
    ax1.set_xlabel(r'Entropy (J kg$^{-1}$ K$^{-1}$)', fontsize=fontsize)
    ax1.set_ylabel(r'Temperature (K)', fontsize=fontsize)
    ax1.tick_params(labelsize=numbersize)

    contour2 = ax2.tricontourf(df['s_1'], df['T_1'], df['M_2'], levels=levels, cmap='rainbow')
    ax2.set_title('Analytical Real CO$_2$ Calculation', fontsize=fontsize)
    ax2.set_xlabel(r'Entropy (J kg$^{-1}$ K$^{-1}$)', fontsize=fontsize)
    ax2.tick_params(labelsize=numbersize)

    cbar = fig.colorbar(contour1, ax=axes, label=r'$M_2$', pad=0.02, orientation = 'horizontal', aspect = 40)
    cbar.set_label('Post-expansion Mach Number (M$_2$)', fontsize = fontsize)
    cbar.ax.tick_params(labelsize=numbersize)

    save_fig_custom(fig, file_path='fig', file_name=f'ideal_and_theory_compare_M_{M_1}_theta_{theta}', 
                    format_list=['.eps', '.png'], overwrite=True, dpi = 500)
    
    plt.show()



def plot_ideal_and_model_error_contour(ideal_path, model_path):

    ideal_df = pd.read_csv(ideal_path)
    model_df = pd.read_csv(model_path)

    M_1 = ideal_df['M_1'].iloc[0]
    theta = ideal_df['theta'].iloc[0]
    
    ideal_error = (np.abs(ideal_df['M_2_model'] - ideal_df['M_2'])/ np.abs(ideal_df['M_2']) * 100)
    model_error = (np.abs(model_df['M_2_model'] - model_df['M_2'])/ np.abs(model_df['M_2']) * 100)

    E_min = 0
    E_max = max(ideal_error.max(), model_error.max())
    levels = np.linspace(E_min, E_max, 20)

    fig, axes = plt.subplots(1, 2, figsize=(13, 7), sharey=True, constrained_layout=True)

    ax1 = axes[0]
    ax2 = axes[1]

    contour1 = ax1.tricontourf(ideal_df['s_1'], ideal_df['T_1'], ideal_error, levels=levels, cmap='rainbow')
    ax1.set_title(r'Ideal CO$_2$ Calculation Error', fontsize=fontsize)
    ax1.set_xlabel('Entropy (J kg$^{-1}$ K$^{-1}$)', fontsize=fontsize)
    ax1.set_ylabel('Temperature (K)', fontsize=fontsize)
    ax1.tick_params(labelsize=numbersize)

    contour2 = ax2.tricontourf(model_df['s_1'], model_df['T_1'], model_error, levels=levels, cmap='rainbow')
    ax2.set_title('Fitted Model Error', fontsize=fontsize)
    ax2.set_xlabel('Entropy (J kg$^{-1}$ K$^{-1}$)', fontsize=fontsize)
    ax2.tick_params(labelsize=numbersize)

    cbar = fig.colorbar(contour1, ax=axes, pad=0.02,  orientation='horizontal', aspect = 40)
    cbar.set_label('% Relative Error', fontsize=fontsize)
    cbar.ax.tick_params(labelsize=numbersize)

    save_fig_custom(fig, file_path='fig', file_name=f'ideal_and_model_error_compare_M_{M_1}_theta_{theta}', 
                        format_list=['.eps', '.png'], overwrite=True, dpi = 500)

    plt.show()



def plot_ideal_and_model_linear(ideal_path, model_path):

    ideal_df = pd.read_csv(ideal_path)
    model_df = pd.read_csv(model_path)

    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    
    ax1 = axes[0]
    ax2 = axes[1]

    ax1.plot([1,5], [1,5], color = 'r', label =  '100% Accuracy')
    ax1.scatter([ideal_df['M_2']], ideal_df['M_2_model'], color = 'b', s = 5, label = 'Calculation')

    ax2.plot([1,5], [1,5], color = 'r', label =  '100% Accuracy')
    ax2.scatter(model_df['M_2'], model_df['M_2_model'], color = 'b', s = 5,  label = 'Calculation')

    ax1.set_xlim(1,4)
    ax1.set_ylim(1,4)
    ax1.set_ylabel('Ideal CO$_2$ Calculated M$_2$', fontsize = fontsize)
    ax1.set_xlabel('Real CO$_2$ Analytically Calculated M$_2$', fontsize = fontsize)
    ax1.tick_params(labelsize=numbersize)
    ax1.grid(ls = ':')


    ax2.set_xlim(1,4)
    ax2.set_ylim(1,4)
    ax2.set_xlabel('Real CO$_2$ Analytically Calculated M$_2$', fontsize = fontsize)
    ax2.set_ylabel('Fitted Model Calculated CO$_2$', fontsize = fontsize)
    ax2.tick_params(labelsize=numbersize)
    ax2.grid(ls = ':')
    ax2.legend(fontsize = fontsize)

    plt.show()


    save_fig_custom(fig, file_path='fig', file_name=f'ideal_and_model_error_compare_linear', 
                    format_list=['.eps', '.png'], overwrite=True, dpi = 500)
    



def plot_sensitivity_study(path):

    df = pd.read_csv(path)

    label_map = {
    'Gamma_1': r'$\Gamma_1$',
    'M_1': r'$M_1$',
    'T_1': r'$T_1$',
    's_1': r'$s_1$',
    'theta': r'$\theta$',
    'rho_1': r'$\rho_1$',
    'ns_1': r'$n_{s_1}$',
    'Z_1': r'$Z_1$',
    'c_1': r'$c_1$',
    'P_1': r'$P_1$',
    }
    

    labels = df['variable'].replace(label_map)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(labels, df['forest_importance_percent'], width = 0.4)
    ax.set_ylabel('Relative Importance (%)', fontsize = fontsize)
    ax.set_ylim(bottom=0)
    ax.grid(axis='y', linestyle=':', alpha=0.5)
    ax.tick_params(axis='x', labelsize = fontsize)
    ax.tick_params(axis='y', labelsize = numbersize)
    ax.set_axisbelow(True)

    plt.tight_layout()
    plt.show()

    save_fig_custom(fig, file_path='fig', file_name=f'sensitivity_study', 
                    format_list=['.eps', '.png'], overwrite=True, dpi = 500)
    



def plot_correlation_matrix(path):

    df = pd.read_csv(path, index_col=0).abs()
    df = df.drop(index='theta', columns='theta', errors='ignore')
    
    label_map = {
    'Gamma_1': r'$\Gamma_1$',
    'M_1': r'$M_1$',
    'T_1': r'$T_1$',
    's_1': r'$s_1$',
    'theta': r'$\theta$',
    'rho_1': r'$\rho_1$',
    'ns_1': r'$n_{s_1}$',
    'Z_1': r'$Z_1$',
    'c_1': r'$c_1$',
    'P_1': r'$P_1$',
    }

    df = df.rename(index=label_map, columns=label_map)

    
    
    mask = np.triu(np.ones(df.shape, dtype=bool), k=1)
    values = np.ma.masked_array(df.to_numpy(), mask=mask)

    fig, ax = plt.subplots(figsize=(8, 6))
    heatmap = ax.imshow(values, cmap='Reds', vmin=0, vmax=1)
    ax.set_xticks(range(len(df.columns)))
    ax.set_xticklabels(df.columns, fontsize = fontsize)
    ax.set_yticks(range(len(df.index)))
    ax.set_yticklabels(df.index, fontsize = fontsize)
    

    for i in range(len(df.index)):
        for j in range(i + 1):
            value = df.iloc[i, j]
            if abs(value) > 0.5:
                colour = 'white'
            else:
                colour = 'black'
            ax.text(j, i, f'{value:.2f}', ha='center', va='center', color=colour, fontsize = numbersize)

    cbar = fig.colorbar(heatmap, ax=ax, orientation = 'vertical')
    cbar.ax.tick_params(labelsize=numbersize)
    plt.tight_layout()

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.show()

    save_fig_custom(fig, file_path='fig', file_name=f'correlation_matrix', 
                    format_list=['.eps', '.png'], overwrite=True, dpi = 500)
        




def plot_isentropic_mach_number(s_0, T_0, T_1, points):

    fluid = 'CO2'
    T_list = np.linspace(T_0, T_1, points)
    
    P_list = CP.PropsSI('P', 'S', s_0, 'T', T_list, fluid)
    h_list = CP.PropsSI('H', 'S', s_0, 'T', T_list, fluid)

    rho_list = CP.PropsSI('D', 'S', s_0, 'T', T_list, fluid) / CP.PropsSI('rhocrit', fluid)

    a_list = []
    gamma_list = []
    for T in T_list:
        gamma_list.append(PropsSI_General('fundamental_derivative_of_gas_dynamics', 'S', s_0, 'T', T, fluid))
        a_list.append(PropsSI_General('A', 'S', s_0, 'T', T, fluid))
    a_list = np.array(a_list)
    gamma_list = np.array(gamma_list)

    # for gamma in gamma_list:
    #     if gamma < 1:
    #         print(gamma)

    h_0 = CP.PropsSI('H', 'S', s_0, 'T', T_0, fluid)
    V_list = (2*(h_0 - h_list))**0.5

    M_list = V_list / a_list

    fig, ax = plt.subplots()

    J = 1 - gamma_list - (M_list)**(-2)
    denominator = 1 + (gamma_list - 1) * (M_list)**2
    fraction = (M_list**2 - 1) / denominator

    ax.plot(V_list, M_list, marker = 'o', ms = 2)
    ax.set_xlabel('T')
    ax.set_ylabel('Mach Number')
    ax.grid(ls = ':')

    fig2, ax2 = plt.subplots()
    ax2.plot(T_list, a_list, marker = 'o', ms = 2)#, marker = 'o')
    ax2.grid(ls = ':')
    ax2.set_xlabel('T')
    ax2.set_ylabel('Gamma')
    # ax2.set_ylim(-10,10)
    plt.show()



def plot_nozzle_geometry(path):

    df = pd.read_csv(path)

    fig, ax = plt.subplots()

    x = np.linspace(0,1,len(df))
    ax.plot(df['M'], df['A_ratio'])
    ax.grid(ls = ':')
    ax.set_ylim(0,5)
    plt.show