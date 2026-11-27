# Cadangan bila Streamlit Community Cloud bermasalah (Flow FGD D6: "cadangan lokal atau Docker").
# Build : docker build -t xray-demo .
# Jalan : docker run -p 8501:8501 xray-demo     lalu buka http://localhost:8501
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
# requirements.txt sudah memakai PyTorch versi CPU dan OpenCV headless (tidak butuh libGL)
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
