FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
ARG INSTALL_TARGET="."
RUN pip install --no-cache-dir "${INSTALL_TARGET}"
COPY configs ./configs
COPY prompts ./prompts
COPY data/demo ./data/demo
RUN useradd --create-home agent && mkdir .runtime && chown -R agent:agent /app
USER agent
EXPOSE 8000
CMD ["uvicorn", "email_agent.api:app", "--host", "0.0.0.0", "--port", "8000"]
