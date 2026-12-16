# Phase 11 · Signal Lab web app

The dashboard runs in a browser and uses the local FastAPI service for every forecast. The previous Signal_Lab.html is a separate offline lesson that uses archived results.

## Start the dashboard

Open a terminal in the extracted signal-forecast directory. On macOS with Python 3.12, run the following once to create the environment.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-api.txt
```

Start the service from the same directory.

```sh
.venv/bin/python -m uvicorn api:app --host 127.0.0.1 --port 8765
```

Open [Signal Lab](http://127.0.0.1:8765/) and keep the terminal open. Stop it with Control+C. The service is local and has no access controls for public hosting.

## Try a forecast

1. Start with 15 m/s, trace 1. The first eight observations are blue. The orange diamond marks the model prediction for 0.5 ms later.
2. Click **Reveal actual reading** to compare the forecast with the simulated ninth sample. The app computes absolute error before rounding the displayed numbers.
3. Switch to 40 m/s and try several traces. At that speed the network's average error exceeded the last-reading baseline in [Phase 9](Phase_09.md). Individual traces can still look good.
4. Change a reading and click **Run forecast**. A custom sequence has no known ninth reading. **Reset trace** restores the original example.
5. **Export CSV** downloads the current history and forecast. The file includes the actual ninth reading only after you reveal it.

## Data and tests

The 60 examples are the first 12 held-out traces at each of five speeds from seed 200. Speed selects a trace. Only the eight readings go into the model. To regenerate the example file after a new experiment, use the full research dependencies and run `python build_examples.py`.

Run `.venv/bin/python -m unittest -v test_api` to check the API and all included examples. The browser interface uses HTML, CSS, JavaScript and SVG, served directly by FastAPI. It requires no separate build step.
