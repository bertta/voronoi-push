"""Registro de corridas: nombre automático, versión del repo y log JSON por carpeta.

Cada carpeta de salida (simulaciones o renders) tiene un registry.json con una
entrada por archivo generado, para saber con qué parámetros y qué versión del
código se produjo cada uno.
"""

import json
import subprocess
from datetime import datetime
from pathlib import Path

REGISTRY_NAME = "registry.json"


def make_run_name(prefix, output_dir):
    """Nombre con la fecha y hora de la corrida: <prefix>_AAAAMMDD-HHMMSS (sin extensión).

    Si en la carpeta ya hay algo con ese nombre (dos corridas en el mismo segundo,
    o un render en curso) se agrega un sufijo -2, -3...
    """
    name = f"{prefix}_{datetime.now():%Y%m%d-%H%M%S}"
    candidate, suffix = name, 2
    while any(output_dir.glob(f"{candidate}[._]*")):
        candidate, suffix = f"{name}-{suffix}", suffix + 1
    return candidate


def get_repo_version():
    """Commit actual del repo (git describe); termina en -dirty si hay cambios sin commitear."""
    try:
        result = subprocess.run(
            ["git", "describe", "--always", "--dirty", "--abbrev=12"],
            cwd=Path(__file__).parent, capture_output=True, text=True, check=True,
        )
        return result.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "desconocida"  # fuera de un repo git o sin git instalado


def append_to_registry(output_dir, file_name, record):
    """Agrega la entrada `file_name` -> `record` al registry.json de la carpeta."""
    registry_path = output_dir / REGISTRY_NAME
    registry = json.loads(registry_path.read_text()) if registry_path.exists() else {}
    registry[file_name] = {
        "date": datetime.now().isoformat(timespec="seconds"),
        "repo_version": get_repo_version(),
        **record,
    }
    registry_path.write_text(json.dumps(registry, indent=2, ensure_ascii=False) + "\n")


def find_latest(output_dir, extension):
    """Archivo más reciente (por fecha de modificación) de la carpeta."""
    files = list(output_dir.glob(f"*{extension}"))
    if not files:
        raise SystemExit(f"no hay archivos {extension} en {output_dir}")
    return max(files, key=lambda path: path.stat().st_mtime)
