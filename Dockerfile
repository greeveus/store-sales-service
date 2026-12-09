# [К КОДУ] Используем Python той же версии 3.12, что и при обучении модели.
FROM python:3.12-slim

# [К КОДУ] Все пути внутри контейнера отсчитываются от /app.
WORKDIR /app

# [К КОДУ] Логи выводятся сразу; Python не создаёт __pycache__ внутри образа.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    ARTIFACTS_DIR=/app/artifacts

# [К КОДУ] Сначала устанавливаем зафиксированные зависимости отдельным слоем.
COPY requirements.txt ./
RUN python -m pip install --no-cache-dir -r requirements.txt

# [К КОДУ] Кладём код API и уже обученную модель с рабочей историей.
COPY app/ ./app/
COPY artifacts/ ./artifacts/

# [К КОДУ] Внутри контейнера Uvicorn слушает порт 8077.
EXPOSE 8077

# [К КОДУ] Docker периодически проверяет /health. Ошибка HTTP означает неготовность сервиса.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8077/health', timeout=3)"]

# [К КОДУ] Слушаем интерфейсы контейнера, чтобы работал проброс порта на компьютер.
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8077"]
