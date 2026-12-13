import importlib.util
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "libs"))
os.environ.setdefault("DATA_PATH", str(ROOT / "data" / "phishing_websites.csv"))


def load_service(name, module="main"):
    """Import services/<name>/app/<module>.py under a unique module name (every service has a main.py)."""
    app_dir = ROOT / "services" / name / "app"
    sys.path.insert(0, str(app_dir))
    try:
        spec = importlib.util.spec_from_file_location(f"svc_{name}_{module}", app_dir / f"{module}.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.path.remove(str(app_dir))
