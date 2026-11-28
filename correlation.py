from pathlib import Path

import pandas as pd


if __name__ == '__main__':
    dataset_path = Path(__file__).parent / 'real_gas_PM_dataset'
    datasets = []

    for csv_path in sorted(dataset_path.glob('real_gas_PM_result_*.csv')):
        data = pd.read_csv(csv_path)
        datasets.append(data)

    data = pd.concat(datasets, ignore_index=True)
    data = data[(data['h_2'] != 999) & (data['Q_2'] == -1)]

    features = [
        'T_1', 's_1', 'M_1',
        'ns_1', 'Gamma_1', 'P_1', 'rho_1', 'c_1', 'Z_1',
    ]

    correlation = data[features].corr(method='pearson')
    correlation.to_csv(Path(__file__).parent / 'correlation_matrix.csv', index_label='variable')
