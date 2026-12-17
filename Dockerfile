# Read-only results dashboard (no training, no torch). Build:  docker build -t demand-dashboard .
# Run:  docker run -p 8501:8501 demand-dashboard      then open http://localhost:8501
# Hugging Face Spaces (Docker SDK): set app_port to 7860 and the PORT env var to 7860.
FROM python:3.11-slim
WORKDIR /app
COPY app/requirements.txt app/requirements.txt
RUN pip install --no-cache-dir -r app/requirements.txt
COPY src ./src
COPY app ./app
COPY configs ./configs
COPY results ./results
ENV PYTHONPATH=/app/src PORT=8501 PYTHONUNBUFFERED=1
EXPOSE 8501
CMD streamlit run app/streamlit_app.py --server.port=${PORT} --server.address=0.0.0.0 --server.headless=true
