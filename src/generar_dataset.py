"""Genera un dataset sintético de autos usados del mercado argentino, intencionalmente "sucio"
(columnas con acentos, título que mezcla modelo + motor + año, nulos, duplicados y outliers)
para ejercitar la limpieza de `DataProcessor`.
"""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd

SEMILLA = 42
N_FILAS = 8000
ANIO_ACTUAL = 2026
RUTA_SALIDA = Path(__file__).resolve().parent.parent / "data" / "autos.csv"

# Escala la curva de precio: los usados en Argentina retienen más valor en
# USD que en un mercado "racional" por las restricciones a la importación.
AJUSTE_MERCADO_ARGENTINO = 1.35

random.seed(SEMILLA)
np.random.seed(SEMILLA)

# [Recurso: Estructuras de datos] set de marcas válidas para todo el proyecto
MARCAS_VALIDAS: set[str] = {
    "Volkswagen", "Ford", "Chevrolet", "Toyota",
    "Fiat", "Renault", "Peugeot", "Honda",
}

# Modelos por marca: (nombre, segmento, precio_base_usd)
# [Recurso: Estructuras de datos] dict de listas de tuplas
MODELOS_POR_MARCA: dict[str, list[tuple[str, str, float]]] = {
    "Volkswagen": [
        ("Gol Trend", "hatchback", 13000),
        ("Polo", "hatchback", 16000),
        ("Virtus", "sedan", 19000),
        ("Vento", "sedan", 23000),
        ("Suran", "hatchback", 14000),
        ("Amarok", "pickup", 34000),
    ],
    "Ford": [
        ("Ka", "hatchback", 11500),
        ("Fiesta", "hatchback", 13500),
        ("Focus", "sedan", 17500),
        ("EcoSport", "suv", 18500),
        ("Ranger", "pickup", 33000),
    ],
    "Chevrolet": [
        ("Prisma", "sedan", 13500),
        ("Onix", "hatchback", 14500),
        ("Cruze", "sedan", 19000),
        ("Tracker", "suv", 20500),
        ("S10", "pickup", 33500),
    ],
    "Toyota": [
        ("Etios", "hatchback", 13000),
        ("Yaris", "hatchback", 15500),
        ("Corolla", "sedan", 21000),
        ("SW4", "suv", 42000),
        ("Hilux", "pickup", 38000),
    ],
    "Fiat": [
        ("Mobi", "hatchback", 10000),
        ("Palio", "hatchback", 10500),
        ("Argo", "hatchback", 13500),
        ("Cronos", "sedan", 15500),
        ("Toro", "pickup", 26000),
    ],
    "Renault": [
        ("Kangoo", "utilitario", 14000),
        ("Sandero", "hatchback", 12500),
        ("Logan", "sedan", 13500),
        ("Clio", "hatchback", 11500),
        ("Duster", "suv", 19500),
    ],
    "Peugeot": [
        ("208", "hatchback", 14500),
        ("308", "hatchback", 16500),
        ("2008", "suv", 20500),
        ("3008", "suv", 26500),
        ("Partner", "utilitario", 15000),
    ],
    "Honda": [
        ("Fit", "hatchback", 14000),
        ("City", "sedan", 16500),
        ("Civic", "sedan", 20500),
        ("HR-V", "suv", 24500),
    ],
}

# Cuánto retiene su valor cada marca en el mercado usado (factor sobre el precio base)
FACTOR_RESIDUAL_MARCA: dict[str, float] = {
    "Toyota": 1.18,
    "Honda": 1.12,
    "Volkswagen": 1.05,
    "Ford": 1.00,
    "Peugeot": 0.95,
    "Chevrolet": 0.95,
    "Renault": 0.90,
    "Fiat": 0.85,
}

COMBUSTIBLES: list[str] = ["Nafta", "Diesel", "GNC", "Híbrido"]
TRANSMISIONES: list[str] = ["Manual", "Automática"]


def _elegir_motor(segmento: str) -> float:
    """Devuelve una cilindrada plausible según el segmento del auto."""
    if segmento == "pickup":
        return random.choice([2.2, 2.8, 3.0])
    if segmento == "suv":
        return random.choice([1.6, 1.8, 2.0, 2.2])
    if segmento == "utilitario":
        return random.choice([1.4, 1.6, 1.9])
    return random.choice([1.0, 1.3, 1.4, 1.6])


def _formatear_motor(motor: float) -> str:
    """Formatea la cilindrada con variedad de estilos, como en avisos reales."""
    formatos = [f"{motor}", f"{motor}L", f"{motor} L", f"{motor}".replace(".", ",")]
    return random.choice(formatos)


def _armar_titulo(modelo: str, motor: float, anio: int) -> str:
    """Arma un título estilo aviso clasificado, ej. 'Gol Trend 1.6 2018'."""
    titulo = f"{modelo} {_formatear_motor(motor)} {anio}"
    estilo = random.random()
    if estilo < 0.15:
        titulo = titulo.upper()
    elif estilo < 0.30:
        titulo = f"  {titulo}  "
    return titulo


def _calcular_precio(
    marca: str, precio_base: float, anio: int, km: float, motor: float
) -> float:
    """Calcula un precio no lineal según marca, año, km y motor, con ruido gaussiano.

    Constantes calibradas contra un dato real (Peugeot 208 1.6 2018,
    55.000 km, ronda USD 12.000 en Argentina) en vez de depreciación
    "de manual" tipo EEUU/Europa.
    """
    antiguedad = ANIO_ACTUAL - anio
    factor_edad = max(0.955**antiguedad, 0.35)
    depreciacion = precio_base * FACTOR_RESIDUAL_MARCA[marca] * factor_edad * AJUSTE_MERCADO_ARGENTINO
    penalizacion_km = depreciacion * 0.4 * np.sqrt(min(max(km, 0), 300_000) / 300_000)
    ajuste_motor = motor * 900 * AJUSTE_MERCADO_ARGENTINO
    ruido = np.random.normal(0, depreciacion * 0.10)
    precio = depreciacion - penalizacion_km + ajuste_motor + ruido
    return round(max(precio, 3000), 2)


def generar_filas(n: int) -> list[dict]:
    """Genera n filas de autos usados con precio correlacionado de forma no lineal."""
    marcas = list(MODELOS_POR_MARCA.keys())
    filas = []
    for _ in range(n):
        marca = random.choice(marcas)
        modelo, segmento, precio_base = random.choice(MODELOS_POR_MARCA[marca])
        anio = random.randint(2005, 2024)
        motor = _elegir_motor(segmento)
        antiguedad = ANIO_ACTUAL - anio
        km_promedio_anual = max(np.random.normal(12000, 4000), 3000)
        km = max(round(antiguedad * km_promedio_anual + np.random.normal(0, 8000)), 0)
        precio = _calcular_precio(marca, precio_base, anio, km, motor)

        usa_diesel = segmento in ("pickup", "utilitario") and random.random() < 0.7
        combustible = "Diesel" if usa_diesel else random.choice(COMBUSTIBLES)
        transmision = random.choices(TRANSMISIONES, weights=[0.75, 0.25])[0]

        filas.append(
            {
                "Marca": marca,
                "Título": _armar_titulo(modelo, motor, anio),
                "Kilometraje (km)": km,
                "Combustible": combustible,
                "Transmisión": transmision,
                "Precio (USD)": precio,
            }
        )
    return filas


def _insertar_nulos(df: pd.DataFrame, columnas: list[str], proporcion: float) -> pd.DataFrame:
    """Pisa con NaN una columna al azar (de `columnas`) en ~proporcion de las filas."""
    df = df.copy()
    n_filas_con_nulos = int(len(df) * proporcion)
    indices = np.random.choice(df.index, size=n_filas_con_nulos, replace=False)
    for idx in indices:
        df.loc[idx, random.choice(columnas)] = np.nan
    return df


def _insertar_outliers(df: pd.DataFrame, proporcion: float = 0.01) -> pd.DataFrame:
    """Agrega precios y kilometrajes fuera de rango para ejercitar el filtro IQR."""
    df = df.copy()
    n_outliers = max(int(len(df) * proporcion), 1)
    indices = np.random.choice(df.index, size=n_outliers, replace=False)
    for idx in indices:
        if random.random() < 0.5:
            df.loc[idx, "Precio (USD)"] = round(random.uniform(80000, 150000), 2)
        else:
            df.loc[idx, "Kilometraje (km)"] = random.randint(400000, 700000)
    return df


def _insertar_duplicados(df: pd.DataFrame, proporcion: float = 0.015) -> pd.DataFrame:
    """Duplica una muestra de filas para ejercitar la limpieza de duplicados."""
    n_duplicados = max(int(len(df) * proporcion), 1)
    duplicados = df.sample(n=n_duplicados, random_state=SEMILLA)
    return pd.concat([df, duplicados], ignore_index=True)


def generar_dataset() -> pd.DataFrame:
    """Orquesta la generación completa: filas base + nulos + outliers + duplicados."""
    df = pd.DataFrame(generar_filas(N_FILAS))
    columnas_con_nulos = ["Kilometraje (km)", "Combustible", "Transmisión"]
    df = _insertar_nulos(df, columnas=columnas_con_nulos, proporcion=0.05)
    df = _insertar_outliers(df)
    df = _insertar_duplicados(df)
    return df.sample(frac=1, random_state=SEMILLA).reset_index(drop=True)


if __name__ == "__main__":
    dataset = generar_dataset()
    RUTA_SALIDA.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_csv(RUTA_SALIDA, index=False)
    print(f"Dataset generado: {len(dataset)} filas -> {RUTA_SALIDA}")
