"""One-step narrowband SNR forecasting with NVIDIA Sionna PHY."""
from pathlib import Path
import csv
import numpy as np
import torch
from model import SequenceModel
from sionna.phy import config
from sionna.phy.channel.tr38901 import TDL
from sklearn.linear_model import Ridge
from sklearn.ensemble import ExtraTreesRegressor
import matplotlib.pyplot as plt

SEED = 42
HISTORY = 8
RATE = 2000  # samples/s
MEAN_DB = 15  # dB of the mean linear SNR


def simulate(n, speed, seed):
    """Each row is a separate channel realization, oldest sample first."""
    config.seed = seed
    torch.manual_seed(seed)
    channel = TDL(model="A", delay_spread=100e-9, carrier_frequency=3.5e9,
                  min_speed=speed, max_speed=speed, device="cpu")
    batches = []
    with torch.no_grad():
        for start in range(0, n, 128):
            size = min(128, n-start)
            gains, _ = channel(size, HISTORY+1, RATE)
            # At zero baseband frequency all delay phase factors are one.
            h = gains[:, 0, 0, 0, 0, :, :].sum(dim=1)
            power = h.abs().square().clamp_min(1e-12)
            batches.append((MEAN_DB + 10*torch.log10(power)).cpu().numpy())
    rows = np.concatenate(batches)
    assert rows.shape == (n, HISTORY+1) and np.isfinite(rows).all()
    return rows


def train_lstm(x, y):
    # Fixed schedule. Neither test set is used for tuning or normalization.
    torch.manual_seed(SEED)
    inputs, targets = (torch.as_tensor(v, dtype=torch.float32) for v in (x, y))
    net = SequenceModel(inputs)
    opt = torch.optim.Adam(net.parameters(), lr=0.005)
    for epoch in range(30):
        for idx in torch.randperm(len(inputs)).split(128):
            loss = (net(inputs[idx]) - targets[idx]).abs().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net


def fit(rows):
    x, y = rows[:, :-1], rows[:, -1]
    return {"Ridge": Ridge(alpha=1).fit(x, y),
            "Extra trees": ExtraTreesRegressor(n_estimators=100, min_samples_leaf=5,
                                               random_state=SEED, n_jobs=1).fit(x, y),
            "LSTM": train_lstm(x, y)}


def evaluate(models, rows):
    x, y = rows[:, :-1], rows[:, -1]
    predictions = {"Last reading": x[:, -1]}
    predictions.update({name: model.predict(x) for name, model in models.items()})
    metrics = {}
    for name, pred in predictions.items():
        error = pred-y
        metrics[name] = (float(np.abs(error).mean()), float(np.sqrt(np.mean(error**2))))
    return predictions, metrics


def chart(results, path):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharex=True, layout="constrained")
    for ax, (speed, scores) in zip(axes, results.items()):
        values = [pair[0] for pair in scores.values()]
        bars = ax.barh(list(scores), values, color=["#64748b", "#197aa2", "#00866b", "#7642b8", "#bc5520"], height=.56)
        ax.bar_label(bars, fmt="%.2f", padding=5)
        ax.set_title(f"Receiver speed   {speed} m/s", loc="left", fontsize=12)
        ax.set_xlabel("Mean absolute error (dB)")
        ax.invert_yaxis()
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
    axes[0].set_xlim(0, 1.26*max(m[0] for scores in results.values() for m in scores.values()))
    fig.suptitle(f"Predicting SNR {1000/RATE:g} ms ahead  ·  Lower error is better", fontsize=15, weight="bold")
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def run():
    out = Path("results")
    out.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    train = simulate(6000, 15, SEED)
    models = fit(train)
    # Same budget and optimizer, but half the training traces are faster.
    mixed = np.vstack([train[:3000], simulate(3000, 30, SEED+1)])
    models["Mixed LSTM"] = train_lstm(mixed[:, :-1], mixed[:, -1])
    results = {}
    with (out/"metrics.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["speed_m_s", "model", "mae_db", "rmse_db"])
        for speed in (15, 22.5, 30):
            test = simulate(1500, speed, SEED+int(speed))
            assert set(map(tuple, train)).isdisjoint(map(tuple, test)), "Repeated training trace"
            assert set(map(tuple, mixed)).isdisjoint(map(tuple, test))
            preds, scores = evaluate(models, test)
            results[speed] = scores
            for name, (mae, rmse) in scores.items():
                writer.writerow([speed, name, mae, rmse])
                print(f"{speed} m/s  {name:14}  MAE {mae:.3f} dB   RMSE {rmse:.3f} dB")
            header = [f"lag_{k}_db" for k in range(HISTORY, 0, -1)]
            np.savetxt(out/f"test_{speed}.csv", np.column_stack([test, *preds.values()]),
                       delimiter=",", fmt="%.6f", comments="",
                       header=",".join(header+["actual_db", "last_db", "ridge_db", "trees_db", "lstm_db", "mixed_db"]))
    chart(results, out/"forecast.png")
    return results


if __name__ == "__main__":
    run()
