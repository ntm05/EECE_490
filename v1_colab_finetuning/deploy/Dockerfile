FROM python:3.11-slim
WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src ./src
COPY app ./app
COPY data ./data
COPY models ./models
ENV HOST=0.0.0.0 PORT=8000 BACKEND=ollama OLLAMA_HOST=http://ollama:11434
EXPOSE 8000
CMD ["python", "app/server.py"]
