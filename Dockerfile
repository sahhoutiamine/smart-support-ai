# ==============================
# Base image
# ==============================

FROM python:3.11-slim AS base

WORKDIR /workspace

ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

RUN pip install --no-cache-dir --upgrade pip


# ==============================
# Jupyter environment
# ==============================

FROM base AS jupyter

COPY requirements.txt .

RUN pip install --no-cache-dir torch \
    --index-url https://download.pytorch.org/whl/cpu

RUN pip install --no-cache-dir -r requirements.txt

EXPOSE 8888

CMD ["jupyter", "lab", \
     "--ip=0.0.0.0", \
     "--port=8888", \
     "--no-browser", \
     "--allow-root"]


# ==============================
# Streamlit application
# ==============================

FROM base AS streamlit

RUN pip install --no-cache-dir streamlit requests openai

RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

RUN pip install --no-cache-dir transformers safetensors

COPY app/ ./app/

EXPOSE 8501

CMD ["streamlit", "run", "app/app.py", \
     "--server.address=0.0.0.0", \
     "--server.port=8501"]