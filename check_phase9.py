"""Verify archived results and the saved seed-200 model without retraining."""
import csv
import numpy as np
import matplotlib.pyplot as plt
from predict import load_model, forecast_one
from phase9 import OUT, SEEDS, SPEEDS, GRID, table

model = load_model()
for bad in ([0]*7, [1]*9, [np.nan]*8, [np.inf]*8):
    try:
        forecast_one(model, bad)
    except ValueError:
        continue
    raise AssertionError("Invalid input accepted")
with (OUT/'scores.csv').open() as f:
    scores = list(csv.DictReader(f))
assert len(scores) == 100
seen = set()
for seed in SEEDS:
    for speed in SPEEDS:
        data = np.load(OUT/f'{seed}_{speed}.npz')['data']
        assert data.shape == (1500,13) and np.isfinite(data).all()
        seen.update(map(tuple,data[:,:8]))
        np.testing.assert_array_equal(data[:,7], data[:,9])
        if seed == 200:
            np.testing.assert_allclose(model.predict(data[:,:8]), data[:,12], atol=1e-4)
            np.testing.assert_allclose(forecast_one(model, data[0,:8]), data[0,12], atol=1e-4)
        for j, name in enumerate(GRID):
            err = data[:,9+j]-data[:,8]
            row, = [r for r in scores if int(r['seed'])==seed and float(r['speed'])==speed and r['model']==name]
            np.testing.assert_allclose([abs(err).mean(),np.sqrt((err**2).mean())],
                                       [float(row['mae']),float(row['rmse'])],atol=1e-5)
assert len(seen) == 37500
print('Verified 200 error metrics, 37500 distinct test histories and 7500 reloaded predictions.')
summary = []
fig, ax = plt.subplots(figsize=(9,4.6), layout='constrained')
for name, color, marker in zip(GRID, ['#596877','#347fb3','#b45618','#007460'], ['s','^','D','o']):
    means, spread = [], []
    for speed in SPEEDS:
        values = [float(r['mae']) for r in scores if float(r['speed'])==speed and r['model']==name]
        means.append(np.mean(values))
        spread.append(np.std(values,ddof=1))
        summary.append(dict(model=name,speed=speed,mean_mae=means[-1],sd_mae=spread[-1]))
    print(name, np.round(means,3),np.round(spread,3))
    ax.errorbar(SPEEDS,means,yerr=spread,marker=marker,color=color,label={'Last':'Last reading','Trees':'Extra trees'}.get(name,name),
                linewidth=2.3,capsize=4)
table('summary.csv',summary)
ax.axvspan(15,30,color='#007460',alpha=.06)
ax.spines[:].set_visible(False)
ax.grid(axis='y',alpha=.22)
ax.set(xticks=SPEEDS, xlabel='Receiver speed (m/s)',ylabel='Mean absolute error (dB)')
ax.set_ylim(bottom=0)
ax.legend(loc='upper left',frameon=False,ncol=2)
ax.set_title('Shading marks the range between training speeds. Bars show ±1 SD across five runs.',loc='left',fontsize=10,pad=12)
fig.suptitle('Forecasting signal quality 0.5 ms ahead',fontsize=16,weight='bold')
fig.savefig(OUT/'comparison.png',dpi=150)
