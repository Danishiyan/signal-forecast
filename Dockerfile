FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PORT=7860 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
WORKDIR /app
COPY requirements-api.txt .
RUN set -eu; \
        python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "$(grep '^torch==' requirements-api.txt)"; \
    python -m pip install --no-cache-dir -r requirements-api.txt; \
    python -m pip check
COPY api.py model.py predict.py ./
COPY phase9/selected.pt phase9/selected.pt
COPY web/ web/
USER 1000:1000
RUN python -c "from predict import load_model, forecast_one; assert abs(forecast_one(load_model(),[10.62,2.01,10.86,15.25,16.69,16.30,14.76,13.67])-14.611)<0.002"
EXPOSE 7860
HEALTHCHECK --interval=20s --timeout=5s --start-period=45s --retries=3 CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:'+os.environ['PORT']+'/health',timeout=3).close()"
CMD ["sh","-c","exec python -m uvicorn api:app --host 0.0.0.0 --port \"$PORT\" --limit-concurrency 32 --no-access-log"]
