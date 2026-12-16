"""Run after forecast.py to recompute reported scores from saved predictions."""
import csv
import numpy as np

with open('results/metrics.csv') as f:
    scores = list(csv.DictReader(f))
assert len(scores) == 15
for speed in (15, 22.5, 30):
    data = np.loadtxt(f'results/test_{speed}.csv', delimiter=',', skiprows=1)
    assert data.shape == (1500, 14) and np.isfinite(data).all()
    np.testing.assert_array_equal(data[:, 7], data[:, 9])
    for col, name in enumerate(['Last reading', 'Ridge', 'Extra trees', 'LSTM', 'Mixed LSTM'], 9):
        row, = [r for r in scores if float(r['speed_m_s']) == speed and r['model'] == name]
        err = data[:, col] - data[:, 8]
        np.testing.assert_allclose([abs(err).mean(), np.sqrt((err**2).mean())],
                                   [float(row['mae_db']), float(row['rmse_db'])], atol=2e-6)
print('Verified 4,500 forecasts per method and all 30 error metrics.')
