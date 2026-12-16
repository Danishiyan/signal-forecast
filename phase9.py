"""Reproducible model selection and fresh-seed evaluation."""
from forecast import simulate, SequenceModel, Ridge, ExtraTreesRegressor, np, torch
from pathlib import Path
import csv, json, time, copy, joblib

OUT = Path("phase9")
SPEEDS = [5, 15, 22.5, 30, 40]
SEEDS = [200, 300, 400, 500, 600]
GRID = {"Last": [0], "Ridge": [1, 100], "Trees": [2, 5], "LSTM": [15, 30]}


def table(name, records):
    with (OUT/name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def training(seed):
    return np.vstack([simulate(3000, speed, seed+i) for i, speed in enumerate([15, 30])])


def traces(rows):
    return set(map(tuple, rows[:, :-1]))


def fit_candidates(name, values, rows, seed):
    x, y = rows[:, :-1], rows[:, -1]
    if name == "LSTM":
        torch.manual_seed(seed)
        x, y = torch.from_numpy(x), torch.from_numpy(y)
        net = SequenceModel(x)
        opt = torch.optim.Adam(net.parameters(), lr=.005)
        for epoch in range(1, max(values)+1):
            for idx in torch.randperm(len(x)).split(128):
                loss = (net(x[idx])-y[idx]).abs().mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            if epoch in values:
                yield epoch, copy.deepcopy(net).eval()
        return
    for v in values:
        if name == "Last":
            yield v, None
        elif name == "Ridge":
            yield v, Ridge(alpha=v).fit(x, y)
        else:
            yield v, ExtraTreesRegressor(n_estimators=100, min_samples_leaf=v,
                                          random_state=seed, n_jobs=1).fit(x, y)


def predict(model, x):
    return x[:, -1] if model is None else model.predict(x)


def errors(model, rows):
    e = predict(model, rows[:, :-1]).astype(float)-rows[:, -1]
    return float(abs(e).mean()), float(np.sqrt(np.mean(e**2)))


def tune(seen):
    train = training(100)
    val = np.vstack([simulate(500, s, 110+i) for i, s in enumerate([15, 20, 30])])
    for split in [train, val]:
        keys = traces(split)
        assert len(keys) == len(split) and seen.isdisjoint(keys)
        seen.update(keys)
    records, settings = [], {}
    for name, grid in GRID.items():
        for v, model in fit_candidates(name, grid, train, 100):
            records.append(dict(model=name, setting=v, train_mae=errors(model, train)[0],
                                validation_mae=errors(model, val)[0]))
        settings[name] = min((r for r in records if r['model']==name),
                             key=lambda r:r['validation_mae'])['setting']
    table('validation.csv', records)
    best = min(records, key=lambda r:r['validation_mae'])['model']
    return settings, best


def main():
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    seen = set()
    settings, best = tune(seen)
    meta = dict(settings=settings, selected=best, saved_seed=SEEDS[0],
                input="8 finite SNR readings in dB, oldest first, spaced 0.5 ms apart",
                output="SNR in dB 0.5 ms after the last input")
    (OUT/'selection.json').write_text(json.dumps(meta, indent=2))
    print(meta, flush=True)
    scores, timings = [], []
    for seed in SEEDS:
        train = training(seed)
        tests = {s:simulate(1500, s, seed+10+i) for i,s in enumerate(SPEEDS)}
        for split in [train, *tests.values()]:
            keys = traces(split)
            assert len(keys)==len(split) and seen.isdisjoint(keys)
            seen.update(keys)
        models = {n: next(fit_candidates(n,[v],train,seed))[1] for n,v in settings.items()}
        if seed == SEEDS[0]:
            if best == 'LSTM':
                torch.save(models[best].state_dict(), OUT/'selected.pt')
            elif best != 'Last':
                joblib.dump(models[best], OUT/'selected.joblib')
        for name, model in models.items():
            x = train[:1,:-1].copy()
            samples = []
            for i in range(110):
                start = time.perf_counter_ns()
                predict(model, x)
                if i >= 10:
                    samples.append((time.perf_counter_ns()-start)/1000)
            timings.append(dict(seed=seed,model=name,median_us=np.median(samples),
                                p95_us=np.percentile(samples,95)))
        for speed, rows in tests.items():
            cols = [rows]
            for name, model in models.items():
                mae, rmse = errors(model, rows)
                scores.append(dict(seed=seed,speed=speed,model=name,mae=mae,rmse=rmse))
                cols.append(predict(model,rows[:,:-1]))
            np.savez_compressed(OUT/f'{seed}_{speed}.npz', data=np.column_stack(cols))
        print(seed, 'complete', flush=True)
    table('scores.csv', scores)
    table('latency.csv', timings)
    print(len(seen), 'distinct input histories')


if __name__ == '__main__':
    main()
