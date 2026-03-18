"""
Запуск Streamlit UI.
Использование: python churn_prediction/run_streamlit.py
"""
import sys
import os
import subprocess
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from configs.config import STREAMLIT_PORT

streamlit_app = Path(__file__).resolve().parent / "src" / "ui" / "streamlit_app.py"

cmd = [
    sys.executable,
    "-m",
    "streamlit",
    "run",
    str(streamlit_app),
    "--server.port",
    str(int(os.environ.get("PORT", STREAMLIT_PORT))),
    "--server.address",
    "0.0.0.0",
    "--server.headless",
    "true",
]

print(f"Запуск Streamlit UI: {' '.join(cmd)}")
subprocess.run(cmd)
