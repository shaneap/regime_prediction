FROM python:3.10-slim

WORKDIR /app

# Install system dependencies required for psycopg2 and numpy
RUN apt-get update && apt-get install -y gcc libpq-dev

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# By default, keep container running
CMD ["tail", "-f", "/dev/null"]