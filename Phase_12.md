# Signal Lab deployment

## Docker on your computer

From the extracted project folder, start Docker Desktop and run

```sh
docker compose -p signal-lab-phase12 up --build -d --wait
python3 verify_deployment.py
```

Open [the dashboard](http://127.0.0.1:8766/) or [FastAPI documentation](http://127.0.0.1:8766/docs). The first build downloads Python packages including CPU PyTorch. No GPU is required. The service uses port 7860 inside Docker and 8766 on the loopback interface. Change the host port with SIGNAL_PORT and pass the same number as an argument to verify_deployment.py.

Stop this project with `docker compose -p signal-lab-phase12 down`. The container is non-root with a read-only filesystem. The image excludes training data and notebooks. It was tested on Linux ARM64 through Docker Desktop. HTTP endpoints have no authentication, so keep the local API private.

## Static portfolio version

The docs folder contains a separate client-side build for GitHub Pages. No Docker container, paid API, or hosted Python server is required for that version. The JavaScript implements the same LSTM gate calculations as the saved PyTorch checkpoint. The model weights and 60 demonstration traces are available to anyone with access to the page.

With research dependencies and Node.js installed, regenerate and compare the browser model with the archived reference forecasts.

```sh
python build_examples.py
python build_pages.py
python check_pages.py
```

Serve docs/index.html, docs/style.css and docs/app.js together. For GitHub Pages choose the main branch and /docs directory. If you fork the repo, update the GitHub links in build_pages.py before rebuilding.
