# Phase 10 · From eight measurements to a forecast

The API lets an application ask the trained model for a prediction without running a simulation or retraining. It runs locally. The saved model learned from simulated channels at 15 and 30 m/s. At 40 m/s it was less accurate than simply repeating the latest reading.

## Run on your computer

Open a terminal in the extracted signal-forecast folder. For a fresh setup on macOS with Python 3.12, run

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-api.txt
python -m unittest -v test_api
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Keep that terminal open. Visit [interactive documentation](http://127.0.0.1:8000/docs) and expand **POST /predict**. Select **Try it out**, then **Execute**. The documentation page uses external Swagger UI assets. The client below works offline once dependencies are installed.

Alternatively, in a second terminal in the project folder, run

```sh
.venv/bin/python client.py
```

The expected output is `Forecast in 0.5 ms = 14.611 dB`. Press Control+C in the first terminal to stop the service. This demo has no login or rate limiting. Keep it on localhost.

## Follow one request

1. On startup, FastAPI loads the saved weights and normalization values from phase9/selected.pt once per server process. GET /health returns ready after startup.
2. The client sends a JSON object to POST /predict. It contains eight SNR measurements in dB, oldest first, sampled every 0.5 ms.

```json
{"snr_db":[10.62,2.01,10.86,15.25,16.69,16.30,14.76,13.67]}
```

3. The server checks the number and type of readings. It cannot verify the time order or spacing from the numbers alone. Incorrect length or nonnumeric readings produce HTTP 422.
4. The LSTM predicts a change of about +0.94 dB from the last reading. The server returns HTTP 200 and the following fields, shown rounded.

```json
{"predicted_snr_db":14.611,"horizon_ms":0.5,"model":"phase9-lstm"}
```

The 0.5 ms is how far into the simulated future we predict. It is independent of how long the HTTP request takes.

**Practice** — Run `.venv/bin/python client.py 10 12 14` to trigger input validation. Then try eight readings. If the model gives a number, what else would you need to measure its accuracy? You need the actual ninth reading from the same trace.
