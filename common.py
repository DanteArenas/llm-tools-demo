"""Utilidades compartidas por los módulos de la demo."""
from pathlib import Path

import yaml

# Buscamos config.yaml junto a common.py, incluso si ejecutamos el script desde otra carpeta.
CONFIG_PATH = Path(__file__).with_name("config.yaml")


def load_config(path: Path = CONFIG_PATH) -> dict:
    """Lee una configuración YAML y devuelve un diccionario de parámetros."""
    # Abrimos en modo lectura. El bloque with cierra el archivo incluso si falla la lectura.
    with path.open("r", encoding="utf-8") as archivo:
        # safe_load convierte el YAML en objetos de Python, incluidos los diccionarios anidados.
        config = yaml.safe_load(archivo)

    # Un archivo vacío devuelve None y una lista también es YAML válido.
    # Los módulos necesitan acceder a los parámetros por nombre, por ejemplo config["model"].
    if not isinstance(config, dict):
        raise ValueError(f"Se esperaba un diccionario de parámetros en {path}")

    return config


def extract_answer(text: str) -> str | None:
    """Módulos 4 y 5: extraer el número final de una respuesta."""
    raise NotImplementedError  # se completa en el Módulo 4
