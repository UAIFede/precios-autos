"""Módulo de datos del pipeline: todo lo que toca Pandas vive acá."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any, Iterator

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.preprocessing import StandardScaler

from src.utils import (
    DatasetInvalidoError,
    ModeloNoEntrenadoError,
    extraer_anio,
    extraer_modelo,
    extraer_motor,
    hay_marca_valida,
    normalizar_nombre_columna,
)

COLUMNAS_NUMERICAS_BASE: list[str] = ["anio", "motor", "kilometraje_km"]
COLUMNAS_CATEGORICAS_BASE: list[str] = ["marca", "modelo", "combustible", "transmision"]


# [Recurso: Clases (dataclass)] estructura simple para el resumen general del dataset
@dataclass
class ResumenDataset:
    """Resumen general de un dataset de autos, usado en la pantalla de EDA."""

    filas: int
    columnas: int
    nulos_totales: int
    duplicados: int
    marcas_presentes: set[str] = field(default_factory=set)


class DataProcessor:
    """Encapsula la limpieza y las transformaciones de Pandas del pipeline.

    Un mismo objeto se ajusta (`transformar`) sobre el dataset de
    entrenamiento y se reutiliza (`transformar_uno`) para convertir el
    auto del usuario al mismo espacio de features.
    """

    def __init__(self) -> None:
        self._ajustado: bool = False
        self._columnas_categoricas: list[str] = []
        self._columnas_numericas: list[str] = []
        self._columnas_dummies: list[str] = []
        self._columnas_features: list[str] = []
        self._escalador: StandardScaler | None = None
        self._motor_por_modelo: dict[tuple[str, str], float] = {}
        self._motor_mediana_global: float = 0.0

    @property
    def ajustado(self) -> bool:
        """Indica si `transformar` ya se ejecutó y el procesador puede transformar autos nuevos."""
        return self._ajustado

    @property
    def columnas_features(self) -> list[str]:
        """Nombres de las columnas del espacio de features, en el orden usado por el modelo."""
        return list(self._columnas_features)

    # ── Carga ────────────────────────────────────────────────────────
    @staticmethod
    def cargar_csv(ruta: str | Path | IO[bytes]) -> pd.DataFrame:
        """Lee el CSV de autos y valida que tenga contenido reconocible.

        Acepta tanto una ruta en disco (str/Path) como un archivo en
        memoria (ej. el objeto de `st.file_uploader`).
        """
        try:
            if isinstance(ruta, (str, Path)):
                # [Recurso: Manejo de archivos] lectura del CSV con context manager
                with open(ruta, encoding="utf-8") as archivo:
                    df = pd.read_csv(archivo)
            else:
                df = pd.read_csv(ruta, encoding="utf-8")
        except FileNotFoundError as error:
            raise DatasetInvalidoError(f"No se encontró el archivo: {ruta}") from error
        except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as error:
            raise DatasetInvalidoError(f"El archivo no es un CSV válido: {error}") from error

        if df.empty:
            raise DatasetInvalidoError("El dataset está vacío.")
        if len(df.columns) < 3:
            raise DatasetInvalidoError("El dataset no tiene las columnas mínimas esperadas.")
        return df

    # ── Limpieza ─────────────────────────────────────────────────────
    def preparar(self, df: pd.DataFrame) -> pd.DataFrame:
        """Deja el dataset en condiciones mínimas para explorarlo (EDA).

        Normaliza los nombres de columna y deriva 'modelo', 'motor' y
        'anio' desde el título vía regex. No toca duplicados, nulos ni
        outliers: eso es responsabilidad de `limpiar()`.
        """
        df = self._normalizar_columnas(df)

        if "marca" not in df.columns:
            raise DatasetInvalidoError("El dataset no tiene una columna de marca reconocible.")
        marcas_presentes = set(df["marca"].dropna().unique())
        if not hay_marca_valida(marcas_presentes):
            raise DatasetInvalidoError(
                "Ninguna marca del dataset coincide con las marcas soportadas por la app."
            )

        return self._extraer_features_titulo(df)

    def limpiar(self, df: pd.DataFrame) -> pd.DataFrame:
        """Limpieza de calidad sobre un dataset ya preparado: duplicados, nulos (mediana/moda) y outliers (IQR)."""
        df = self._eliminar_duplicados(df)
        df = self._imputar_nulos(df)
        df = self._filtrar_outliers_iqr(df)
        return df

    def _normalizar_columnas(self, df: pd.DataFrame) -> pd.DataFrame:
        """Renombra las columnas del DataFrame usando `normalizar_nombre_columna`."""
        # [Recurso: Comprehensions] dict comprehension para armar el mapeo de renombrado
        mapeo = {columna: normalizar_nombre_columna(columna) for columna in df.columns}
        return df.rename(columns=mapeo)

    def _extraer_features_titulo(self, df: pd.DataFrame) -> pd.DataFrame:
        """Deriva 'modelo', 'motor' y 'anio' desde la columna 'titulo' vía regex."""
        if "titulo" not in df.columns:
            return df
        df = df.copy()
        df["anio"] = df["titulo"].apply(extraer_anio)
        df["motor"] = df["titulo"].apply(extraer_motor)
        df["modelo"] = df["titulo"].apply(extraer_modelo)
        df = df.dropna(subset=["anio", "modelo"])
        df["anio"] = df["anio"].astype(int)
        df["modelo"] = self._normalizar_casing_modelo(df["modelo"])
        return df

    def _normalizar_casing_modelo(self, modelos: pd.Series) -> pd.Series:
        """Unifica variantes de mayúsculas/minúsculas del mismo modelo (ej. 'COROLLA' y 'Corolla'), agrupando por grafía más frecuente."""
        clave = modelos.str.lower()
        # [Recurso: Comprehensions] dict comprehension: grafía más frecuente por modelo
        canonico = {minuscula: grupo.mode().iloc[0] for minuscula, grupo in modelos.groupby(clave)}
        return clave.map(canonico)

    def _eliminar_duplicados(self, df: pd.DataFrame) -> pd.DataFrame:
        """Elimina filas exactamente duplicadas."""
        return df.drop_duplicates().reset_index(drop=True)

    def _imputar_nulos(self, df: pd.DataFrame) -> pd.DataFrame:
        """Imputa nulos: mediana en columnas numéricas, moda en columnas categóricas."""
        df = df.copy()
        for columna in self._columnas_numericas_presentes(df):
            df[columna] = df[columna].fillna(df[columna].median())
        for columna in self._columnas_categoricas_presentes(df):
            moda = df[columna].mode(dropna=True)
            if not moda.empty:
                df[columna] = df[columna].fillna(moda.iloc[0])
        return df

    def _filtrar_outliers_iqr(
        self, df: pd.DataFrame, columnas: list[str] | None = None
    ) -> pd.DataFrame:
        """Filtra outliers usando el criterio de rango intercuartílico (IQR) 1.5x."""
        columnas = columnas or [c for c in ("precio_usd", "kilometraje_km") if c in df.columns]
        df = df.copy()
        for columna in columnas:
            q1, q3 = df[columna].quantile([0.25, 0.75])
            iqr = q3 - q1
            limite_inferior, limite_superior = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            # [Recurso: Lambda] máscara de valores dentro de rango vía apply
            dentro_de_rango = df[columna].apply(lambda valor: limite_inferior <= valor <= limite_superior)
            df = df[dentro_de_rango]
        return df.reset_index(drop=True)

    def precio_promedio_similar(
        self, df: pd.DataFrame, marca: str, anio: int, ventana_anios: int = 2
    ) -> tuple[float, int] | None:
        """Precio promedio de autos similares: misma marca y año dentro de +/- `ventana_anios`.

        Devuelve (precio_promedio, cantidad_de_autos) o `None` si no hay
        ningún auto comparable en el dataset limpio.
        """
        similares = df[
            (df["marca"] == marca) & (df["anio"].between(anio - ventana_anios, anio + ventana_anios))
        ]
        if similares.empty:
            return None
        return float(similares["precio_usd"].mean()), len(similares)

    # ── Reportes ─────────────────────────────────────────────────────
    def resumir(self, df: pd.DataFrame) -> ResumenDataset:
        """Arma un `ResumenDataset` con las métricas generales que se muestran en el EDA."""
        marcas = set(df["marca"].dropna().unique()) if "marca" in df.columns else set()
        return ResumenDataset(
            filas=len(df),
            columnas=len(df.columns),
            nulos_totales=int(df.isna().sum().sum()),
            duplicados=int(df.duplicated().sum()),
            marcas_presentes=marcas,
        )

    def reporte_nulos(self, df: pd.DataFrame) -> dict[str, int]:
        """Cantidad de nulos por columna (solo las que tienen al menos uno), de mayor a menor."""
        # [Recurso: Comprehensions] dict comprehension filtrando columnas sin nulos
        conteo = {columna: int(nulos) for columna, nulos in df.isna().sum().items() if nulos > 0}
        # [Recurso: Lambda] orden descendente por cantidad de nulos
        return dict(sorted(conteo.items(), key=lambda item: item[1], reverse=True))

    def resumen_comparativo(self, df_antes: pd.DataFrame, df_despues: pd.DataFrame) -> list[tuple[str, int, int]]:
        """Compara filas/duplicados/nulos antes y después de limpiar: lista de (métrica, antes, después)."""
        # [Recurso: Estructuras de datos] lista de tuplas (métrica, antes, después)
        return [
            ("filas", len(df_antes), len(df_despues)),
            ("duplicados", int(df_antes.duplicated().sum()), int(df_despues.duplicated().sum())),
            ("nulos_totales", int(df_antes.isna().sum().sum()), int(df_despues.isna().sum().sum())),
        ]

    def columnas_numericas(self, df: pd.DataFrame) -> list[str]:
        """Selecciona los nombres de las columnas numéricas del DataFrame."""
        # [Recurso: Comprehensions] list comprehension por tipo de dato
        return [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]

    def columnas_categoricas(self, df: pd.DataFrame) -> list[str]:
        """Selecciona los nombres de las columnas categóricas (texto) del DataFrame."""
        return [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]

    def _columnas_numericas_presentes(self, df: pd.DataFrame) -> list[str]:
        return [c for c in COLUMNAS_NUMERICAS_BASE if c in df.columns]

    def _columnas_categoricas_presentes(self, df: pd.DataFrame) -> list[str]:
        return [c for c in COLUMNAS_CATEGORICAS_BASE if c in df.columns]

    # ── EDA ──────────────────────────────────────────────────────────
    def generador_graficos_eda(self, df: pd.DataFrame) -> Iterator[tuple[str, go.Figure]]:
        """Genera, de a uno, los gráficos del análisis exploratorio (EDA)."""
        # [Recurso: Generadores] yield de a un gráfico por vez
        if "precio_usd" in df.columns:
            yield "Distribución de precios", px.histogram(
                df, x="precio_usd", nbins=50, title="Distribución de precios"
            )
        if {"marca", "precio_usd"} <= set(df.columns):
            precio_por_marca = (
                df.groupby("marca")["precio_usd"].mean().sort_values(ascending=False).head(10)
            )
            yield "Precio promedio por marca (top 10)", px.bar(
                precio_por_marca,
                labels={"value": "Precio promedio (USD)", "marca": "Marca"},
                title="Precio promedio por marca (top 10)",
            )
        if {"kilometraje_km", "precio_usd"} <= set(df.columns):
            yield "Precio vs. kilometraje", px.scatter(
                df, x="kilometraje_km", y="precio_usd", opacity=0.4, title="Precio vs. kilometraje"
            )
        if {"anio", "precio_usd"} <= set(df.columns):
            yield "Precio vs. año", px.scatter(
                df, x="anio", y="precio_usd", opacity=0.4, title="Precio vs. año"
            )
        numericas = self.columnas_numericas(df)
        if len(numericas) > 1:
            correlacion = df[numericas].corr()
            yield "Matriz de correlación", px.imshow(
                correlacion, text_auto=".2f", title="Matriz de correlación (numéricas)"
            )

    # ── Transformación (entrenamiento) ──────────────────────────────
    def transformar(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
        """Ajusta encoders y escalador sobre el dataset limpio y devuelve (X, y) para entrenar."""
        self._columnas_numericas = self._columnas_numericas_presentes(df)
        self._columnas_categoricas = self._columnas_categoricas_presentes(df)
        self._motor_por_modelo, self._motor_mediana_global = self._calcular_medianas_motor(df)

        dummies = pd.get_dummies(df[self._columnas_categoricas], prefix=self._columnas_categoricas)
        self._columnas_dummies = list(dummies.columns)

        self._escalador = StandardScaler()
        numericas = pd.DataFrame(
            self._escalador.fit_transform(df[self._columnas_numericas]),
            columns=self._columnas_numericas,
            index=df.index,
        )

        X = pd.concat([numericas, dummies], axis=1)
        self._columnas_features = list(X.columns)
        self._ajustado = True

        y = df["precio_usd"]
        return X, y

    def _calcular_medianas_motor(self, df: pd.DataFrame) -> tuple[dict[tuple[str, str], float], float]:
        """Mediana de motor por (marca, modelo); sirve para completar el motor que el usuario no carga."""
        mediana_global = float(df["motor"].median())
        grupo = df.groupby(["marca", "modelo"])["motor"].median()
        # [Recurso: Comprehensions] dict comprehension a partir de un groupby
        medianas = {clave: float(valor) for clave, valor in grupo.items()}
        return medianas, mediana_global

    # ── Transformación (predicción de un auto) ──────────────────────
    def transformar_uno(self, auto: dict[str, Any]) -> pd.DataFrame:
        """Aplica las MISMAS transformaciones ya ajustadas a un único auto cargado por el usuario.

        El formulario no pide motor: se completa con la mediana histórica
        para esa (marca, modelo), o la mediana global si no hay datos.
        """
        if not self._ajustado or self._escalador is None:
            raise ModeloNoEntrenadoError(
                "El procesador todavía no fue ajustado: entrená el modelo antes de tasar un auto."
            )

        fila = dict(auto)
        if not fila.get("motor"):
            clave = (fila.get("marca"), fila.get("modelo"))
            fila["motor"] = self._motor_por_modelo.get(clave, self._motor_mediana_global)

        df_fila = pd.DataFrame([fila])
        dummies = pd.get_dummies(df_fila[self._columnas_categoricas], prefix=self._columnas_categoricas)
        dummies = dummies.reindex(columns=self._columnas_dummies, fill_value=0)

        numericas = pd.DataFrame(
            self._escalador.transform(df_fila[self._columnas_numericas]),
            columns=self._columnas_numericas,
        )

        X = pd.concat([numericas, dummies], axis=1)
        return X[self._columnas_features]
