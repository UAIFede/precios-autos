"""Orquestador del pipeline completo: integra `DataProcessor` y `PricePredictor`."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.modelo import MetricasEntrenamiento, PricePredictor
from src.procesador import DataProcessor
from src.utils import ModeloNoEntrenadoError

RUTA_ARTEFACTOS_POR_DEFECTO = Path("models") / "tasador.joblib"


class TasadorPipeline:
    """Integra `DataProcessor` + `PricePredictor` para entrenar y tasar autos."""

    def __init__(self, procesador: DataProcessor | None = None, predictor: PricePredictor | None = None) -> None:
        self.procesador = procesador or DataProcessor()
        self.predictor = predictor or PricePredictor()

    @property
    def listo_para_predecir(self) -> bool:
        """Indica si tanto el procesador como el predictor están ajustados/entrenados."""
        return self.procesador.ajustado and self.predictor.entrenado

    # ── Entrenamiento ────────────────────────────────────────────────
    def entrenar(self, df_limpio: pd.DataFrame, test_size: float = 0.2) -> MetricasEntrenamiento:
        """Flujo completo de entrenamiento: DataProcessor.transformar() → PricePredictor.entrenar()."""
        X, y = self.procesador.transformar(df_limpio)
        return self.predictor.entrenar(X, y, test_size=test_size)

    def comparar_configuraciones(
        self, df_limpio: pd.DataFrame, configuraciones: list[dict[str, Any]], test_size: float = 0.2
    ) -> list[dict[str, Any]]:
        """Ajusta el procesador una vez y compara varias configuraciones de hiperparámetros sobre esas features."""
        X, y = self.procesador.transformar(df_limpio)
        return self.predictor.comparar_configuraciones(X, y, configuraciones, test_size=test_size)

    # ── Predicción ───────────────────────────────────────────────────
    def tasar(self, auto: dict[str, Any]) -> dict[str, float]:
        """Tasa un auto cargado por el usuario: DataProcessor.transformar_uno() → PricePredictor.predecir()."""
        try:
            X = self.procesador.transformar_uno(auto)
            precio, precio_min, precio_max = self.predictor.predecir_con_intervalo(X)
        except ModeloNoEntrenadoError:
            raise
        except KeyError as error:
            raise ModeloNoEntrenadoError(f"Faltan datos del auto para poder tasarlo: {error}") from error
        return {"precio_estimado": precio, "precio_min": precio_min, "precio_max": precio_max}

    # ── Persistencia ─────────────────────────────────────────────────
    def guardar_artefactos(self, ruta: str | Path = RUTA_ARTEFACTOS_POR_DEFECTO) -> Path:
        """Serializa procesador + predictor entrenados en un único archivo .joblib."""
        if not self.listo_para_predecir:
            raise ModeloNoEntrenadoError("No hay un modelo entrenado para guardar todavía.")
        ruta = Path(ruta)
        ruta.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"procesador": self.procesador, "predictor": self.predictor}, ruta)
        return ruta

    @classmethod
    def cargar_artefactos(cls, ruta: str | Path = RUTA_ARTEFACTOS_POR_DEFECTO) -> "TasadorPipeline":
        """Carga procesador + predictor previamente entrenados desde un archivo .joblib."""
        try:
            artefactos = joblib.load(ruta)
        except FileNotFoundError as error:
            raise ModeloNoEntrenadoError(f"No se encontró un modelo guardado en: {ruta}") from error
        return cls(procesador=artefactos["procesador"], predictor=artefactos["predictor"])
