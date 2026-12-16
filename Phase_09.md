# Phase 9 · Testing across receiver speeds

**Decision** — Use the 30-epoch LSTM as a research demo for the simulated 15–30 m/s range. At 40 m/s it missed by 6.63 dB on average, worse than repeating the last reading. Do not assume it works at arbitrary speeds.

![Mean absolute error by speed with variation across five runs](phase9/comparison.png)

## Results

Mean absolute error in dB, averaged over five runs. Lower is better. Each run uses 1,500 independent test traces per speed. The last column shows the sample standard deviation across LSTM runs.

| m/s | Last reading | Ridge | Extra trees | LSTM | LSTM SD |
|---:|---:|---:|---:|---:|---:|
| 5 | 1.067 | 2.160 | 1.095 | **0.382** | 0.065 |
| 15 | 2.814 | 2.761 | 1.587 | **0.819** | 0.050 |
| 22.5 | 3.789 | 3.329 | 2.452 | **1.721** | 0.100 |
| 30 | 4.563 | 3.764 | 3.135 | **2.402** | 0.047 |
| 40 | 5.268 | 4.577 | **4.509** | 6.626 | 0.315 |

At 22.5 m/s the LSTM reduced error by about 55% compared with persistence. The 40 m/s result shows why a speed outside the training range needs its own evaluation. The model succeeded at the slower extreme and failed at the faster one. These five points do not establish a precise cutoff.

## How the experiment was run

1. Every learned method received the same 3,000 histories at 15 m/s and 3,000 at 30 m/s per run. Each target is 0.5 ms ahead. Input histories have eight samples.
2. With a separate training seed, compare ridge penalties 1 and 100, tree minimum leaf sizes 2 and 5, and LSTM training durations 15 and 30 epochs. Use mean absolute error across 500 validation examples each at 15, 20 and 30 m/s. Freeze the settings before testing. See [validation scores](phase9/validation.csv).
3. The chosen LSTM scored 1.449 dB on training and 1.527 dB on validation. Extra trees scored 0.747 and 2.351 dB, a much larger gap consistent with overfitting. The speed mix also differs between training and validation.
4. Refit on five fresh training sets with seeds 200 through 600 in increments of 100. Reuse identical tests across methods within a run. All 75,000 input histories across tuning, training and testing were distinct. This check detects exact duplicates. Simulation seeds and source separation provide additional safeguards.
5. Save the first refit by design, without selecting the luckiest test run. The [checkpoint](phase9/selected.pt) contains the weights and input scaling. Reloading it reproduced all 7,500 predictions for seed 200 to within 0.0001 dB.
6. Local CPU inference used two PyTorch threads, ten warmups and 100 timed calls per model per seed. The median of the five LSTM medians was 69.5 microseconds per single sample. This excludes network transport, input collection and loading. It does not prove real-time deployment performance.

## Reproduce

From this folder, follow the [environment setup](README.md). To check the existing files without retraining, run only the second command. The first command replaces the Phase 9 experiment files.

```sh
python phase9.py
python check_phase9.py
```

[All test MAE and RMSE scores](phase9/scores.csv) · [Summary with standard deviations](phase9/summary.csv) · [Latency measurements](phase9/latency.csv) · [Selection settings](phase9/selection.json)

Each compressed NumPy file uses the key data. Columns are eight SNR inputs, the actual next SNR, then predictions from the last reading, ridge regression, extra trees and the LSTM. The notebook and Signal Lab preserve the earlier single-run lesson.

**Scope** — Simulated 3.5 GHz TDL-A channels, ideal channel knowledge and fixed noise. No hardware measurements or real-world 6G claims. Additional testing should use fresh seeds if the 40 m/s result informs future training.
