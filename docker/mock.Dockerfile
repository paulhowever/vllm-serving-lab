# The SSE stub as an image: it takes the place of vLLM on a cluster without a GPU.
FROM python:3.12-slim-trixie@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76
RUN pip install --no-cache-dir --disable-pip-version-check aiohttp==3.14.5
COPY src/vlab/__init__.py src/vlab/mock_server.py /app/vlab/
ENV PYTHONPATH=/app PYTHONUNBUFFERED=1
USER 65534
ENTRYPOINT ["python", "-m", "vlab.mock_server", "--host", "0.0.0.0"]
