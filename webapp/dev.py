"""One command for development: the API on :8000 and the Vite dev server on :5173.

    python webapp/dev.py          (Ctrl+C stops both)

Vite proxies /api to the API, so open http://localhost:5173.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> int:
    npm = shutil.which("npm") or shutil.which("npm.cmd")
    if not (HERE / "frontend" / "node_modules").exists():
        subprocess.run([npm, "install"], cwd=HERE / "frontend", check=True)
    api = subprocess.Popen([sys.executable, "-m", "uvicorn", "app.main:app", "--port", "8000"],
                           cwd=HERE / "backend")
    web = subprocess.Popen([npm, "run", "dev"], cwd=HERE / "frontend", shell=os.name == "nt")
    try:
        api.wait()
    except KeyboardInterrupt:
        pass
    finally:
        for p in (web, api):
            if p.poll() is None:
                if os.name == "nt":
                    subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)
                else:
                    p.terminate()
    return 0


if __name__ == "__main__":
    sys.exit(main())
