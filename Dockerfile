# Use an official Python runtime as a parent image
FROM python:3.12-slim-bookworm

# The installer requires curl (and certificates) to download the release archive
RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates

# Download the latest installer
ADD https://astral.sh/uv/install.sh /uv-installer.sh

# Run the installer then remove it
RUN sh /uv-installer.sh && rm /uv-installer.sh

# Ensure the installed binary is on the `PATH`
ENV PATH="/root/.local/bin/:$PATH"

# Set the working directory
WORKDIR /code
ENV UV_PYTHON=3.12

# Copy the pyproject.toml and uv.lock files
COPY pyproject.toml uv.lock README.md /code/

# Copy the src package required by pyproject.toml
COPY ./src /code/src

# Install dependencies using uv
RUN uv sync --frozen --python 3.12

# Download the spaCy English model
RUN uv run python -m spacy download en_core_web_lg

# Copy the application code
COPY ./app /code/app
COPY main.py /code/
COPY ./CNN /code/CNN
COPY ./GAN /code/GAN
COPY ./EBM /code/EBM
COPY ./Diffusion /code/Diffusion
COPY ./LLM /code/LLM

# Command to run the application
CMD ["uv", "run", "fastapi", "run", "main.py", "--port", "80"]