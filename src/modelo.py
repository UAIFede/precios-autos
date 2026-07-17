"""Módulo del modelo: todo lo que toca la red neuronal vive acá."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor

from src.utils import ModeloNoEntrenadoError

# [Recurso: Estructuras de datos] dict de hiperparámetros por defecto
HIPERPARAMETROS_POR_DEFECTO: dict[str, Any] = {
    "hidden_layer_sizes": (64, 32),
    "activation": "relu",
    "learning_rate_init": 0.001,
    "max_iter": 500,
    "random_state": 42,
    "early_stopping": True,
}


@dataclass
class MetricasEntrenamiento:
    """Métricas de un entrenamiento: MAE, RMSE y R² en train y test, más la curva de pérdida."""

    mae_train: float
    rmse_train: float
    r2_train: float
    mae_test: float
    rmse_test: float
    r2_test: float
    hiperparametros: dict[str, Any]
    loss_curve: list[float] = field(default_factory=list)


class PricePredictor:
    """Encapsula el entrenamiento, la evaluación y la predicción con `MLPRegressor`."""

    def __init__(self, hiperparametros: dict[str, Any] | None = None) -> None:
        self._hiperparametros: dict[str, Any] = {**HIPERPARAMETROS_POR_DEFECTO, **(hiperparametros or {})}
        self._modelo: MLPRegressor | None = None
        self._metricas: MetricasEntrenamiento | None = None
        self._entrenado: bool = False

    @property
    def entrenado(self) -> bool:
        """Indica si ya hay un modelo entrenado listo para predecir."""
        return self._entrenado

    @property
    def metricas(self) -> MetricasEntrenamiento:
        """Métricas del último entrenamiento realizado."""
        self._exigir_entrenado()
        assert self._metricas is not None
        return self._metricas

    @property
    def hiperparametros(self) -> dict[str, Any]:
        """Copia del dict de hiperparámetros usado por el modelo actual."""
        return dict(self._hiperparametros)

    def _exigir_entrenado(self) -> None:
        """Lanza `ModeloNoEntrenadoError` si todavía no se entrenó ningún modelo."""
        if not self._entrenado or self._modelo is None:
            raise ModeloNoEntrenadoError("Todavía no se entrenó ningún modelo.")

    # ── Entrenamiento ────────────────────────────────────────────────
    def entrenar(self, X: pd.DataFrame, y: pd.Series, test_size: float = 0.2) -> MetricasEntrenamiento:
        """Entrena la red con los hiperparámetros configurados y calcula sus métricas."""
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=self._hiperparametros.get("random_state", 42)
        )
        modelo = MLPRegressor(**self._hiperparametros)
        modelo.fit(X_train, y_train)

        mae_train, rmse_train, r2_train = self._calcular_metricas(modelo, X_train, y_train)
        mae_test, rmse_test, r2_test = self._calcular_metricas(modelo, X_test, y_test)

        self._modelo = modelo
        self._metricas = MetricasEntrenamiento(
            mae_train=mae_train,
            rmse_train=rmse_train,
            r2_train=r2_train,
            mae_test=mae_test,
            rmse_test=rmse_test,
            r2_test=r2_test,
            hiperparametros=dict(self._hiperparametros),
            loss_curve=list(getattr(modelo, "loss_curve_", [])),
        )
        self._entrenado = True
        return self._metricas

    @staticmethod
    def _calcular_metricas(modelo: MLPRegressor, X: pd.DataFrame, y: pd.Series) -> tuple[float, float, float]:
        """Calcula (MAE, RMSE, R²) de `modelo` sobre el conjunto (X, y)."""
        predicciones = modelo.predict(X)
        mae = float(mean_absolute_error(y, predicciones))
        rmse = float(np.sqrt(mean_squared_error(y, predicciones)))
        r2 = float(r2_score(y, predicciones))
        return mae, rmse, r2

    def comparar_configuraciones(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        configuraciones: list[dict[str, Any]],
        test_size: float = 0.2,
    ) -> list[dict[str, Any]]:
        """Entrena cada configuración y las compara por R² de test; el predictor queda con la ganadora."""
        if not configuraciones:
            raise ValueError("Debe proveerse al menos una configuración de hiperparámetros.")

        resultados: list[dict[str, Any]] = []
        mejor_metricas: MetricasEntrenamiento | None = None
        mejor_modelo: MLPRegressor | None = None
        mejor_hiperparametros: dict[str, Any] = {}

        for config in configuraciones:
            self._hiperparametros = {**HIPERPARAMETROS_POR_DEFECTO, **config}
            metricas = self.entrenar(X, y, test_size=test_size)
            resultados.append(
                {
                    "hiperparametros": dict(self._hiperparametros),
                    "mae_train": metricas.mae_train,
                    "rmse_train": metricas.rmse_train,
                    "r2_train": metricas.r2_train,
                    "mae_test": metricas.mae_test,
                    "rmse_test": metricas.rmse_test,
                    "r2_test": metricas.r2_test,
                }
            )
            if mejor_metricas is None or metricas.r2_test > mejor_metricas.r2_test:
                mejor_metricas, mejor_modelo = metricas, self._modelo
                mejor_hiperparametros = dict(self._hiperparametros)

        # [Recurso: Lambda] ordena las configuraciones comparadas por R² de test, de mejor a peor
        resultados = sorted(resultados, key=lambda r: r["r2_test"], reverse=True)

        self._modelo, self._metricas, self._hiperparametros = mejor_modelo, mejor_metricas, mejor_hiperparametros
        self._entrenado = True
        return resultados

    # ── Predicción ───────────────────────────────────────────────────
    def predecir(self, X: pd.DataFrame) -> np.ndarray:
        """Predice el precio para una o más filas de features ya transformadas."""
        self._exigir_entrenado()
        return self._modelo.predict(X)  # type: ignore[union-attr]

    def predecir_con_intervalo(self, X: pd.DataFrame) -> tuple[float, float, float]:
        """Predice un único auto y devuelve (precio, precio_min, precio_max).

        El margen es aproximado, basado en el RMSE de test del último entrenamiento.
        """
        self._exigir_entrenado()
        precio = float(self.predecir(X)[0])
        margen = 1.64 * self.metricas.rmse_test
        return precio, max(precio - margen, 0.0), precio + margen

    # ── Exportación de resultados ───────────────────────────────────
    def _generar_texto_informe(self) -> str:
        """Arma el texto plano del informe de métricas."""
        m = self.metricas
        lineas = [
            "INFORME DE ENTRENAMIENTO - PREDICTOR DE PRECIOS DE AUTOS USADOS",
            "=" * 60,
            f"Hiperparámetros: {m.hiperparametros}",
            "",
            "Métricas en TRAIN:",
            f"  MAE:  {m.mae_train:.2f} USD",
            f"  RMSE: {m.rmse_train:.2f} USD",
            f"  R2:   {m.r2_train:.4f}",
            "",
            "Métricas en TEST:",
            f"  MAE:  {m.mae_test:.2f} USD",
            f"  RMSE: {m.rmse_test:.2f} USD",
            f"  R2:   {m.r2_test:.4f}",
        ]
        return "\n".join(lineas)

    def informe_metricas(self) -> str:
        """Devuelve el informe de métricas como texto, para un botón de descarga en la UI."""
        return self._generar_texto_informe()

    def exportar_metricas_txt(self, ruta: str | Path) -> None:
        """Exporta el informe de métricas a un archivo .txt en `ruta`."""
        # [Recurso: Manejo de archivos] exportación de informe con context manager
        with open(ruta, "w", encoding="utf-8") as archivo:
            archivo.write(self._generar_texto_informe())
