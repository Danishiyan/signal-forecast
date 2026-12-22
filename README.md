# Signal Lab · Wireless signal forecasting

[**Try Signal Lab in your browser →**](https://danishiyan.github.io/signal-forecast/) · No installation or sign-in required. [Three-minute walkthrough](Walkthrough.md)

Can a model predict a wireless fade half a millisecond ahead? I tested a PyTorch LSTM against three alternatives on simulated NVIDIA Sionna channels. Each forecast uses eight past signal-to-noise ratio readings.

**Key result** — At an unseen 22.5 m/s, the LSTM reduced mean absolute error by 55% compared with repeating the last reading. At 40 m/s, outside its training range, it was 26% worse than that simple baseline (6.63 vs 5.27 dB, five runs). The result shows why testing outside the training range matters.

![Five-run evaluation at five receiver speeds](phase9/comparison.png)

## Run the demo

Open [docs/index.html](docs/index.html) locally after downloading the project. Try a speed, reveal the ninth reading, then edit any input to test your own sequence. All browser predictions run on the device. The separate FastAPI version uses the original PyTorch checkpoint.

| Component | Implementation |
|---|---|
| Simulation | NVIDIA Sionna PHY, single-antenna TDL-A at 3.5 GHz |
| Models | Last reading, ridge, extra trees, PyTorch LSTM |
| Evaluation | 5 runs, 37,500 held-out histories, MAE and RMSE |
| Local service | FastAPI, Uvicorn, Docker Compose |
| Static demo | JavaScript LSTM, SVG chart and CSV export |

[Deployment guide](Phase_12.md) · [Evaluation and limitations](Phase_09.md) · [API guide](Phase_10.md)

Independent student project by Danishiyan G.J. The results describe simulated channels only.

## Start here

**Phase 11** · [Launch the interactive forecast dashboard](Phase_11.md). Try 60 simulated examples or enter your own readings.

**Phase 10** · [Run the local FastAPI prediction service](Phase_10.md). The API uses the saved Phase 9 model.

1. [Lesson 1](Lesson_01.md) follows a single radio signal from propagation to prediction.
2. [Phase 9](Phase_09.md) compares four methods over five runs and includes a saved PyTorch model. The LSTM performs best at four tested speeds and struggles at 40 m/s.
3. Run the saved model with `python predict.py 10.62 2.01 10.86 15.25 16.69 16.30 14.76 13.67` after local setup.

## Earlier single-run experiment

Open [Signal Lab](Signal_Lab.html) in a browser. It works offline. Guess the next SNR, reveal it, then compare your error with each model. Use the speed selector to see how the ranking changes. Rebuild this page with `python dashboard.py` after running the default experiment.

## Mean absolute error in dB

Earlier single-run experiment (15–30 m/s). The five-run results, including 40 m/s, are in [Phase 9](Phase_09.md).

| Speed | Last reading | Ridge | Extra trees | LSTM | Mixed LSTM |
|---|---:|---:|---:|---:|---:|
| 15 m/s | 2.783 | 2.302 | 1.305 | **0.550** | 0.783 |
| 22.5 m/s | 3.785 | 3.249 | 2.931 | 2.933 | **1.685** |
| 30 m/s | 4.770 | 4.466 | 4.622 | 7.859 | **2.547** |

The single-speed LSTM learned to predict the change from the latest reading. At twice the training speed, repeating the last reading beat it. We then tested the same network with a broader training set. Both used 32 hidden units, 30 epochs, batches of up to 128, Adam with a 0.005 learning rate and mean absolute error loss.

Training at two speeds helped at 30 m/s and at the unseen 22.5 m/s. The tradeoff was a 0.233 dB increase in mean error at 15 m/s. The two networks differ in training data, so this comparison alone cannot tell us whether an LSTM is the best architecture for mixed speeds.

## Run the project

**Colab** — Upload [Signal_Forecast.ipynb](Signal_Forecast.ipynb) to [Google Colab](https://colab.research.google.com/) and run the cells in order in a fresh CPU runtime. No extra files or API keys are required. The setup cell uses the runtime's compatible dependencies, so scores can differ slightly.

**Local** — Tested with Python 3.12 on Apple silicon. From this directory on macOS or Linux run

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python forecast.py
python check_results.py
```

Running the experiment replaces the files in results/. The check script verifies the last-reading baseline and recomputes MAE and RMSE from both prediction tables.

## How the data works

- Generate 6,000 independent training traces at 15 m/s. The mixed model uses the first 3,000 of those traces plus 3,000 at 30 m/s. Use separate seeds for three 1,500-trace tests. No overlapping windows from the same trace enter separate sets.
- Use Sionna PHY's 3GPP TR 38.901 TDL-A model at 3.5 GHz with a 100 ns delay spread, single antennas and a 2 kHz time sampling rate.
- Sum complex path gains at the center frequency. Compute instantaneous SNR in dB as 15 + 10 log10 of the squared magnitude of that sum. The 15 dB reference represents the mean linear SNR expressed in dB for a normalized channel.
- Each test CSV starts with lag_8_db through lag_1_db, oldest first. The next column is the future measurement. The final five columns are predictions. Only the eight lag columns enter the learned models.

## Limits and next experiment

The inputs assume perfect channel observations and fixed background noise. The experiment isolates fading at one frequency. It does not measure real-world 6G performance or include interference, varying path loss or a full radio stack. These are single-seed results.

We chose the mixed training experiment after seeing the 30 m/s result. The follow-up five-run comparison is in [Phase 9](Phase_09.md).

## References

[NVIDIA Sionna installation](https://nvlabs.github.io/sionna/installation.html) · [TDL channel implementation](https://nvlabs.github.io/sionna/_modules/sionna/phy/channel/tr38901/tdl.html)
