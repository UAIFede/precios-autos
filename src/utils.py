"""Utilidades compartidas por todo el proyecto: excepciones propias, regex y validadores."""
from __future__ import annotations

import re
from typing import Iterable

# ── Excepciones propias ────────────────────────────────────────────────
# [Recurso: Excepciones] excepciones propias, con mensajes pensados para mostrarse en la UI
class DatasetInvalidoError(Exception):
    """Se lanza cuando el CSV cargado no tiene el formato o las columnas mínimas esperadas."""


class ModeloNoEntrenadoError(Exception):
    """Se lanza al intentar predecir, transformar o exportar métricas sin haber entrenado antes."""


# ── Estructuras de datos compartidas ───────────────────────────────────
# [Recurso: Estructuras de datos] set de marcas válidas
MARCAS_VALIDAS: set[str] = {
    "Volkswagen", "Ford", "Chevrolet", "Toyota",
    "Fiat", "Renault", "Peugeot", "Honda",
}

# ── Expresiones regulares ──────────────────────────────────────────────
_PATRON_ANIO = re.compile(r"(19|20)\d{2}")
_PATRON_MOTOR = re.compile(r"(\d+[.,]\d)")
_PATRON_NO_ALFANUMERICO = re.compile(r"[^a-z0-9]+")
_ACENTOS = {"á": "a", "é": "e", "í": "i", "ó": "o", "ú": "u", "ñ": "n"}

# Mapea nombres de columna reales (Kaggle, MercadoLibre, etc.) a la convención
# interna del proyecto, ej. "Año" -> "anio".
# [Recurso: Estructuras de datos] dict de alias de columnas
ALIAS_COLUMNAS: dict[str, str] = {
    "ano": "anio", "anio": "anio", "year": "anio",
    "modelo": "modelo", "model": "modelo",
    "cilindrada": "motor", "motor_l": "motor", "motor": "motor", "cc": "motor",
    "km": "kilometraje_km", "kms": "kilometraje_km", "kilometros": "kilometraje_km",
    "kilometraje": "kilometraje_km", "kilometraje_km": "kilometraje_km",
    "marca": "marca", "brand": "marca",
    "combustible": "combustible", "fuel": "combustible", "tipo_combustible": "combustible",
    "transmision": "transmision", "caja": "transmision", "transmission": "transmision",
    "precio": "precio_usd", "precio_usd": "precio_usd", "price": "precio_usd", "precio_venta": "precio_usd",
    "titulo": "titulo", "aviso": "titulo",
}


def normalizar_nombre_columna(nombre: str) -> str:
    """Normaliza un nombre de columna: minúsculas, sin acentos, sin espacios ni símbolos.

    Ej.: 'Kilometraje (km)' -> 'kilometraje_km'. Traduce alias conocidos
    (ver `ALIAS_COLUMNAS`) a la convención interna del proyecto.
    """
    # [Recurso: Regex] normalización de encabezados de columnas
    nombre = nombre.strip().lower()
    for original, reemplazo in _ACENTOS.items():
        nombre = nombre.replace(original, reemplazo)
    normalizado = _PATRON_NO_ALFANUMERICO.sub("_", nombre).strip("_")
    return ALIAS_COLUMNAS.get(normalizado, normalizado)


def extraer_anio(titulo: str) -> int | None:
    """Extrae el año (4 dígitos, 19xx o 20xx) de un título tipo 'Gol Trend 1.6 2018'."""
    # [Recurso: Regex] extracción de año desde texto libre
    if not isinstance(titulo, str):
        return None
    coincidencia = _PATRON_ANIO.search(titulo)
    return int(coincidencia.group()) if coincidencia else None


def extraer_motor(titulo: str) -> float | None:
    """Extrae la cilindrada (ej. 1.6) de un título, aceptando coma o punto decimal."""
    # [Recurso: Regex] extracción de motorización desde texto libre
    if not isinstance(titulo, str):
        return None
    coincidencia = _PATRON_MOTOR.search(titulo)
    if not coincidencia:
        return None
    return float(coincidencia.group().replace(",", "."))


def extraer_modelo(titulo: str) -> str | None:
    """Extrae el modelo (el texto previo a la cilindrada) de un título de aviso."""
    if not isinstance(titulo, str):
        return None
    motor_match = _PATRON_MOTOR.search(titulo)
    texto = titulo[: motor_match.start()] if motor_match else titulo
    texto = texto.strip()
    return texto if texto else None


_MARCAS_VALIDAS_CASEFOLD: set[str] = {marca.casefold() for marca in MARCAS_VALIDAS}


def es_marca_valida(marca: str) -> bool:
    """Valida que una marca pertenezca al conjunto de marcas soportadas por la app (sin distinguir mayúsculas)."""
    return isinstance(marca, str) and marca.strip().casefold() in _MARCAS_VALIDAS_CASEFOLD


def hay_marca_valida(marcas: Iterable[str]) -> bool:
    """Indica si al menos una marca del dataset coincide con una marca soportada (sin importar mayúsculas)."""
    return any(es_marca_valida(marca) for marca in marcas)
