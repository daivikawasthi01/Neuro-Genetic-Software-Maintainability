"""Write the OpenAPI schema for the frontend's type generator:
    python -m app.export_openapi ../frontend/openapi.json"""
import json
import os
import sys

os.environ.setdefault("CR_EMBEDDED_WORKER", "0")

from app.main import app  # noqa: E402

if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "openapi.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(app.openapi(), f, indent=1)
    print("wrote", out)
