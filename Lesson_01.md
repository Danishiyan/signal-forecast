# Lesson 1 · Follow a radio signal

**Goal** — Explain where one row of data comes from, what the model sees, and how you decide whether its prediction helped.

## 1. From antenna to measurement

Imagine a phone moving past a row of buildings. A transmitter sends a radio wave. Several copies can reach the receiver after reflecting off nearby surfaces. Each travels a slightly different distance. At the antenna, the copies can reinforce each other or partly cancel. A temporary drop in received power is called a fade. It can happen even when you are close to the transmitter.

In this simulation, Sionna generates changing contributions from multiple paths. Each has an amplitude and phase. The code adds them together before calculating power. Imagine two equal waves with opposite phases. Their sum is zero. Adding their powers first would miss that cancellation.

The simulator does not know the layout of a specific street. The TDL-A channel provides a statistical model of the paths.

## 2. What the numbers mean

Signal-to-noise ratio (SNR) compares signal power with noise power. Multiply the base-10 logarithm of that ratio by ten to express it in decibels.

| SNR | Signal power relative to noise |
|---|---|
| 0 dB | Equal |
| 10 dB | 10 times |
| 20 dB | 100 times |

Here noise power stays fixed. The simulated signal changes as the paths combine. Look at the first row of [test_15.csv](results/test_15.csv), from the original experiment.

| Time relative to now (ms) | −3.5 | −3 | −2.5 | −2 | −1.5 | −1 | −0.5 | 0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SNR (dB) | 10.62 | 2.01 | 10.86 | 15.25 | 16.69 | 16.30 | 14.76 | 13.67 |

The second reading is a fade. From 10.62 to 2.01 dB, the SNR dropped by 8.61 dB. The signal power fell to roughly 14% of its previous value. We cannot identify a particular obstruction from these readings.

## 3. Make a prediction

Open [Signal Lab](Signal_Lab.html), choose 15 m/s, trace 1, and enter a guess. Imagine covering the ninth reading with your hand. A simple forecast repeats 13.67 dB. What would you predict after three consecutive decreases?

**Reveal** — The signal rebounded to 14.263 dB. Using the original unrounded values, the last-reading prediction missed by 0.598 dB. The saved Phase 9 LSTM, using the rounded inputs above, predicts 14.611 dB and misses by about 0.348 dB. The dashboard compares the earlier models, so its LSTM values differ.

Run this in the project environment to reproduce the new prediction.

```sh
python predict.py 10.62 2.01 10.86 15.25 16.69 16.30 14.76 13.67
```

The model receives only eight measurements, in order. It estimates a change and adds it to the latest reading. It never gets the future answer or a speed label as an input.

## 4. Test your understanding

1. Why do eight readings taken every 0.5 ms cover only 3.5 ms?
2. Does a 0 dB reading mean there is no signal?
3. If the LSTM wins this example, why keep the last-reading baseline?

**Answers** — Eight readings have seven gaps. At 0 dB, signal and noise power are equal. One example cannot establish reliability. At 40 m/s, the simplest forecast actually beat the LSTM on average. See [Phase 9](Phase_09.md).

**Practice** — Change to 30 m/s in the earlier dashboard. Predict three traces and average the absolute errors. Compare your average with the last-reading errors for those same three traces. A comparison against the dashboard's full 1,500-trace mean would use different examples.
