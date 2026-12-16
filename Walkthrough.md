# Signal Lab in three minutes

[Try the live demo](https://danishiyan.github.io/signal-forecast/) · [Review the evaluation](Phase_09.md) · [Run the API](Phase_10.md)

## 1. Make a prediction

Start with trace 1 at 15 m/s. Each blue dot represents a simulated signal-to-noise ratio reading in decibels. The last three readings rise from 10.11 to 13.58 to 16.19 dB. Would you expect another rise?

The orange diamond marks the LSTM prediction of 17.02 dB. Choose **Reveal actual reading**. The ninth measurement is 17.09 dB. For this trace the model beats simply repeating 16.19 dB. One example cannot tell us whether that advantage holds across speeds.

## 2. Compare the methods

I used NVIDIA Sionna to simulate a 3.5 GHz channel. The PyTorch LSTM reads eight measurements and predicts the change from the last one. I trained it at 15 and 30 m/s and kept the same test sequences for all four methods.

![Mean absolute forecast error at five receiver speeds](phase9/comparison.png)

| Receiver speed | Last reading | LSTM | Interpretation |
|---|---:|---:|---|
| 22.5 m/s | 3.79 dB | 1.72 dB | Between the training speeds, mean absolute error fell by 55%. |
| 40 m/s | 5.27 dB | 6.63 dB | At the fastest test speed, the baseline won. |

The full test covered 37,500 sequences over five runs. Select 40 m/s and try several examples. A single forecast may still be close at this speed.

## 3. Follow the implementation

The [training code](phase9.py) selects settings using separate validation data. The [browser implementation](browser_model.js) uses the same weights as the [PyTorch model](model.py). Across 7,500 archived examples, the two implementations differed by less than 0.00003 dB. This checks implementation consistency. Accuracy comes from comparing each prediction with the ninth reading.

The demo runs locally in your browser. Editing any reading clears the original target, because a custom history has no known next value. A separate Dockerized FastAPI service supports programmatic predictions.

## What remains uncertain

The simulation assumes a fixed noise floor and ideal channel observations. Evaluating real network performance would require measured data. A useful next experiment would vary the training speed range while holding the number of sequences fixed, then evaluate on fresh test data.
