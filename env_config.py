import os
from pathlib import Path


def load_root_env():
    # Repo-local .env first, then the shared one from a sibling visiobin-infra clone.
    here = Path(__file__).resolve().parent
    env_path = next((p for p in (here / ".env", here.parent / "visiobin-infra" / ".env") if p.exists()), None)
    if env_path is None:
        return

    for line in env_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue

        key, value = stripped.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def require_env(key):
    value = os.environ.get(key)
    if not value:
        raise RuntimeError(f"Missing required environment variable: {key}")
    return value


def env_int(key):
    return int(require_env(key))


def env_float(key):
    return float(require_env(key))

