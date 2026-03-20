"""
Запуск FastAPI сервера.
Использование: python churn_prediction/run_api.py
"""
import sys
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import uvicorn
from configs.config import API_HOST, API_PORT

if __name__ == "__main__":
    port = int(os.environ.get("PORT", API_PORT))
    print(f"Запуск FastAPI сервера на {API_HOST}:{port}")
    print(f"Документация: http://localhost:{port}/docs")
    is_dev = os.environ.get("NODE_ENV") == "development" or os.environ.get("UVICORN_RELOAD") == "1"
    uvicorn.run(
        "src.api.app:app",
        host=API_HOST,
        port=port,
        reload=is_dev,
        app_dir=str(Path(__file__).resolve().parent),
    )
