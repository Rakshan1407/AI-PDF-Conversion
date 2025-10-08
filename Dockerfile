# Use a slim Python base
FROM python:3.11-slim

# set a working dir
WORKDIR /app

# system deps for PDF/reportlab etc.
RUN apt-get update && apt-get install -y build-essential libpoppler-cpp-dev poppler-utils && rm -rf /var/lib/apt/lists/*

# copy only needed files
COPY requirements.txt .

# install
RUN pip install --no-cache-dir -r requirements.txt

# copy app
COPY . .

# create data dir (will be mounted)
ENV CHROMA_DIR=/chroma_store
RUN mkdir -p ${CHROMA_DIR}

# choose a non-root user (optional but recommended)
RUN useradd -m appuser
USER appuser

# expose port (for documentation)
EXPOSE 7860

# default command
CMD ["python", "PDF AI Conversion.py"]
