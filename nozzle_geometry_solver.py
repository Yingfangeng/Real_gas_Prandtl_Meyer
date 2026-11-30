import numpy as np
import pandas as pd
import CoolProp.CoolProp as CP
from real_gas_property import *
from scipy.signal import find_peaks


def inverse_nozzle(P_0, T_0, P_end, points=2000, fluid='CO2'):

    h_0 = CP.PropsSI('H', 'P', P_0, 'T', T_0, fluid)
    s_0 = CP.PropsSI('S', 'P', P_0, 'T', T_0, fluid)

    P_list = np.linspace(P_0 * (1 - 1e-6), P_end, points)

    results = []

    for P in P_list:

        T = CP.PropsSI('T', 'P', P, 'S', s_0, fluid)
        h = CP.PropsSI('H', 'P', P, 'S', s_0, fluid)
        rho = CP.PropsSI('D', 'P', P, 'S', s_0, fluid)
        Q = CP.PropsSI('Q', 'P', P, 'S', s_0, fluid)
        V = np.sqrt(2 * (h_0 - h))
        a = PropsSI_General('A', 'T', T, 'S', s_0, fluid)
        Gamma = PropsSI_General('fundamental_derivative_of_gas_dynamics', 'T', T, 'S', s_0, fluid)

        if Q <= 1:
            two_phase = True

        else:
            two_phase = False

        M = V / a


        G = rho * V

        results.append({
            'P': P,
            'T': T,
            's': s_0,
            'h': h,
            'rho': rho,
            'Q': Q,
            'V': V,
            'a': a,
            'M': M,
            'G': G,
            'two_phase': two_phase,
            'Gamma': Gamma
        })

    df = pd.DataFrame(results)

    G_max = df['G'].max()
    df['A_ratio'] = G_max / df['G']

    minima, _ = find_peaks(-df['A_ratio'].to_numpy())
    maxima, _ = find_peaks(df['A_ratio'].to_numpy())

    print('Local area minima:')
    print(df.iloc[minima][['P', 'T', 'M', 'Q', 'Gamma', 'A_ratio']])

    print('Local area maxima:')
    print(df.iloc[maxima][['P', 'T', 'M', 'Q', 'Gamma', 'A_ratio']])

    return df



if __name__ == '__main__':

    s_0 = 1450
    T_0 = 313.8

    P_0 = CP.PropsSI('P', 'S', s_0, 'T', T_0, 'CO2')

    P_end = 3e6
    df = inverse_nozzle(P_0, T_0, P_end, points=3000, fluid='CO2')
    df.to_csv('inverse_nozzle_result.csv', index=False)