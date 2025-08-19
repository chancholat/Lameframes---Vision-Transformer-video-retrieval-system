# Use an official Python runtime as a base image
FROM python:3.9-slim

# Set the working directory in the container
WORKDIR /app

# Copy the requirements file into the container at /app
COPY requirements.txt /app/

# Install required system dependencies for elasticsearch and other libraries
RUN apt-get update && apt-get install -y \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies from the requirements file
RUN pip install --no-cache-dir -r requirements.txt

# Copy the current directory contents (your Python files) into the container
COPY . /app

# Expose the port that the server will run on
EXPOSE 5000

# Run the Python server
CMD ["python", "server.py", "--config", "/app/config_FAISS_1024.json"]
