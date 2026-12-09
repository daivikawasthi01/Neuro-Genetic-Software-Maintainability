# ChangeRadar API + job runner image. Build from the thesis repository root:
#   docker build -f webapp/backend/Dockerfile -t changeradar-api .
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY webapp/backend/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r /tmp/requirements.txt
# the thesis pipeline and its result files (research explorer)
COPY src/ /app/src/
COPY results/lab_v21/ /app/results/lab_v21/
COPY results/lab_v22/ /app/results/lab_v22/
COPY webapp/backend/ /app/webapp/backend/
WORKDIR /app/webapp/backend
ENV CR_STORAGE=/data PYTHONUNBUFFERED=1
VOLUME /data
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
