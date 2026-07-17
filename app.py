"""UI Streamlit del Predictor de Precios de Autos Usados.

Solo orquesta: arma la interfaz y delega en las clases de `src/`.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from src.pipeline import TasadorPipeline
from src.procesador import DataProcessor
from src.utils import MARCAS_VALIDAS, DatasetInvalidoError, ModeloNoEntrenadoError

RUTA_DATASET_POR_DEFECTO = Path("data") / "autos.csv"
RUTA_ARTEFACTOS = Path("models") / "tasador.joblib"

st.set_page_config(page_title="Precios Autos", layout="wide")

# Mismo formato "crudo" que data/autos.csv, para usar como plantilla descargable.
_COLUMNAS_PLANTILLA: list[str] = [
    "Marca", "Título", "Kilometraje (km)", "Combustible", "Transmisión", "Precio (USD)",
]
_FILAS_PLANTILLA: list[dict[str, object]] = [
    {"Marca": "Toyota", "Título": "Corolla 1.8 2019", "Kilometraje (km)": 62000,
     "Combustible": "Nafta", "Transmisión": "Automática", "Precio (USD)": 21500},
    {"Marca": "Volkswagen", "Título": "Gol Trend 1.6 2017", "Kilometraje (km)": 88000,
     "Combustible": "Nafta", "Transmisión": "Manual", "Precio (USD)": 13800},
    {"Marca": "Ford", "Título": "Ranger 3.2 2020", "Kilometraje (km)": 45000,
     "Combustible": "Diesel", "Transmisión": "Manual", "Precio (USD)": 34200},
    {"Marca": "Chevrolet", "Título": "Onix 1.4 2021", "Kilometraje (km)": 30000,
     "Combustible": "Nafta", "Transmisión": "Automática", "Precio (USD)": 16900},
]


def _plantilla_csv() -> bytes:
    """Arma, en memoria, un CSV de ejemplo con el formato de columnas que espera la app."""
    df = pd.DataFrame(_FILAS_PLANTILLA, columns=_COLUMNAS_PLANTILLA)
    return df.to_csv(index=False).encode("utf-8")


def _inicializar_estado() -> None:
    """Crea el estado de sesión una sola vez, reusando el modelo ya entrenado si existe."""
    if st.session_state.get("inicializado"):
        return

    pipeline = TasadorPipeline()
    if RUTA_ARTEFACTOS.exists():
        try:
            pipeline = TasadorPipeline.cargar_artefactos(RUTA_ARTEFACTOS)
        except Exception:
            pipeline = TasadorPipeline()

    df_crudo = df_preparado = df_limpio = None
    if RUTA_DATASET_POR_DEFECTO.exists():
        try:
            df_crudo = DataProcessor.cargar_csv(RUTA_DATASET_POR_DEFECTO)
            df_preparado = pipeline.procesador.preparar(df_crudo)
            df_limpio = pipeline.procesador.limpiar(df_preparado)
        except DatasetInvalidoError:
            df_crudo = df_preparado = df_limpio = None

    st.session_state.pipeline = pipeline
    st.session_state.df_crudo = df_crudo
    st.session_state.df_preparado = df_preparado
    st.session_state.df_limpio = df_limpio
    st.session_state.tabla_comparacion = None
    st.session_state.inicializado = True


# ── Pestaña 1: Dataset y EDA ────────────────────────────────────────────
def _tab_dataset_eda() -> None:
    """Renderiza la carga del CSV, la vista previa, las métricas generales y los gráficos del EDA."""
    st.subheader("Cargar el dataset")
    with st.expander("¿Qué formato tiene que tener mi CSV?"):
        st.markdown(
            "La app necesita, como mínimo, estas columnas (se aceptan nombres "
            "alternativos habituales, ej. `year`, `brand`, `km`, `price`):\n\n"
            "- **Marca** — una de: " + ", ".join(sorted(MARCAS_VALIDAS)) + "\n"
            "- **Título** del aviso, con modelo + cilindrada + año juntos "
            "(ej. `Corolla 1.8 2019`); si tu CSV ya trae **Modelo**, **Motor** "
            "y **Año** en columnas separadas, también funciona\n"
            "- **Kilometraje (km)**\n"
            "- **Combustible**\n"
            "- **Transmisión**\n"
            "- **Precio (USD)**\n\n"
            "Descargá el CSV de ejemplo para ver el formato exacto y usarlo como plantilla."
        )
        st.download_button(
            "Descargar CSV de ejemplo",
            data=_plantilla_csv(),
            file_name="plantilla_autos.csv",
            mime="text/csv",
        )

    origen = st.radio(
        "Origen de los datos",
        ["Dataset de ejemplo (incluido en el repo)", "Subir mi propio CSV"],
        horizontal=True,
    )
    archivo_subido = st.file_uploader("CSV de autos", type=["csv"]) if origen.startswith("Subir") else None

    if st.button("Cargar dataset", type="primary"):
        try:
            fuente = archivo_subido if archivo_subido is not None else RUTA_DATASET_POR_DEFECTO
            df_crudo = DataProcessor.cargar_csv(fuente)
            df_preparado = st.session_state.pipeline.procesador.preparar(df_crudo)
        except DatasetInvalidoError as error:
            st.error(f"No se pudo cargar el dataset: {error}")
        else:
            st.session_state.df_crudo = df_crudo
            st.session_state.df_preparado = df_preparado
            st.session_state.df_limpio = None
            st.session_state.tabla_comparacion = None
            st.success(f"Dataset cargado: {len(df_crudo)} filas.")

    df_preparado = st.session_state.df_preparado
    if df_preparado is None:
        st.info("Cargá un dataset para ver el análisis exploratorio.")
        return

    procesador = st.session_state.pipeline.procesador
    resumen = procesador.resumir(df_preparado)

    st.subheader("Vista previa")
    st.dataframe(df_preparado.head(20), use_container_width=True)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Filas", resumen.filas)
    col2.metric("Columnas", resumen.columnas)
    col3.metric("Nulos totales", resumen.nulos_totales)
    col4.metric("Duplicados", resumen.duplicados)

    st.subheader("Tipos de datos")
    tipos = df_preparado.dtypes.astype(str).reset_index()
    tipos.columns = ["columna", "tipo"]
    st.dataframe(tipos, use_container_width=True, hide_index=True)

    st.subheader("Análisis exploratorio")
    for titulo_grafico, figura in procesador.generador_graficos_eda(df_preparado):
        st.plotly_chart(figura, use_container_width=True, key=titulo_grafico)


# ── Pestaña 2: Limpieza y transformación ────────────────────────────────
def _tab_limpieza() -> None:
    """Renderiza la limpieza (duplicados, nulos, outliers) con un resumen antes/después."""
    df_preparado = st.session_state.df_preparado
    if df_preparado is None:
        st.info("Primero cargá el dataset en la pestaña 'Paso 1 · Dataset y EDA'.")
        return

    procesador = st.session_state.pipeline.procesador

    st.subheader("Nulos antes de limpiar")
    reporte_nulos = procesador.reporte_nulos(df_preparado)
    if reporte_nulos:
        st.dataframe(
            pd.DataFrame(list(reporte_nulos.items()), columns=["columna", "nulos"]),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.write("No hay nulos.")

    if st.button("Ejecutar limpieza", type="primary"):
        df_limpio = procesador.limpiar(df_preparado)
        st.session_state.df_limpio = df_limpio
        st.session_state.tabla_comparacion = None
        st.success(f"Limpieza terminada: {len(df_limpio)} filas finales.")

    df_limpio = st.session_state.df_limpio
    if df_limpio is None:
        return

    st.subheader("Resumen antes / después")
    comparacion = procesador.resumen_comparativo(df_preparado, df_limpio)
    st.dataframe(
        pd.DataFrame(comparacion, columns=["métrica", "antes", "después"]),
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("Vista previa del dataset limpio")
    st.dataframe(df_limpio.head(20), use_container_width=True)


# ── Pestaña 3: Entrenamiento ─────────────────────────────────────────────
def _tab_entrenamiento() -> None:
    """Renderiza los controles de hiperparámetros, el entrenamiento y la comparación de configuraciones."""
    df_limpio = st.session_state.df_limpio
    if df_limpio is None:
        st.info("Primero ejecutá la limpieza en la pestaña 'Paso 2 · Limpieza'.")
        return

    st.subheader("Hiperparámetros")
    opciones_lr = [0.0001, 0.001, 0.01, 0.1]
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**Configuración A**")
        capas_a = st.slider("Capas ocultas (A)", 1, 3, 2, key="capas_a")
        neuronas_a = st.slider("Neuronas por capa (A)", 8, 128, 64, step=8, key="neuronas_a")
        lr_a = st.select_slider("Learning rate (A)", opciones_lr, value=0.001, key="lr_a")
        iter_a = st.slider("Máx. iteraciones (A)", 100, 800, 300, step=50, key="iter_a")
    with col_b:
        st.markdown("**Configuración B**")
        capas_b = st.slider("Capas ocultas (B)", 1, 3, 1, key="capas_b")
        neuronas_b = st.slider("Neuronas por capa (B)", 8, 128, 32, step=8, key="neuronas_b")
        lr_b = st.select_slider("Learning rate (B)", opciones_lr, value=0.01, key="lr_b")
        iter_b = st.slider("Máx. iteraciones (B)", 100, 800, 200, step=50, key="iter_b")

    test_size = st.slider("Porcentaje del dataset para test", 10, 40, 20, step=5) / 100

    if st.button("Entrenar y comparar", type="primary"):
        configuraciones = [
            {"hidden_layer_sizes": tuple([neuronas_a] * capas_a), "learning_rate_init": lr_a, "max_iter": iter_a},
            {"hidden_layer_sizes": tuple([neuronas_b] * capas_b), "learning_rate_init": lr_b, "max_iter": iter_b},
        ]
        with st.spinner("Entrenando la red..."):
            tabla = st.session_state.pipeline.comparar_configuraciones(df_limpio, configuraciones, test_size=test_size)
        st.session_state.tabla_comparacion = tabla
        st.success("Entrenamiento terminado.")

    tabla = st.session_state.tabla_comparacion
    if tabla is None:
        return

    st.subheader("Comparación de configuraciones (ordenadas por R² de test)")
    # [Recurso: Comprehensions] list comprehension para aplanar la tabla comparativa
    filas_tabla = [
        {
            "capas ocultas": fila["hiperparametros"]["hidden_layer_sizes"],
            "learning rate": fila["hiperparametros"]["learning_rate_init"],
            "max_iter": fila["hiperparametros"]["max_iter"],
            "MAE train": round(fila["mae_train"], 2),
            "RMSE train": round(fila["rmse_train"], 2),
            "R² train": round(fila["r2_train"], 4),
            "MAE test": round(fila["mae_test"], 2),
            "RMSE test": round(fila["rmse_test"], 2),
            "R² test": round(fila["r2_test"], 4),
        }
        for fila in tabla
    ]
    st.dataframe(pd.DataFrame(filas_tabla), use_container_width=True, hide_index=True)

    predictor = st.session_state.pipeline.predictor
    metricas = predictor.metricas

    st.subheader("Curva de pérdida del mejor modelo")
    st.line_chart(pd.DataFrame({"loss": metricas.loss_curve}))

    m1, m2, m3 = st.columns(3)
    m1.metric("MAE (test)", f"USD {metricas.mae_test:,.0f}")
    m2.metric("RMSE (test)", f"USD {metricas.rmse_test:,.0f}")
    m3.metric("R² (test)", f"{metricas.r2_test:.4f}")

    col_guardar, col_descargar = st.columns(2)
    with col_guardar:
        if st.button("Guardar mejor modelo"):
            try:
                ruta = st.session_state.pipeline.guardar_artefactos()
            except ModeloNoEntrenadoError as error:
                st.error(str(error))
            else:
                st.success(f"Modelo guardado en {ruta}")
    with col_descargar:
        st.download_button(
            "Descargar informe de métricas (.txt)",
            data=predictor.informe_metricas(),
            file_name="informe_metricas.txt",
            mime="text/plain",
        )


# ── Pestaña 4: Tasá tu auto ──────────────────────────────────────────────
def _tab_tasacion() -> None:
    """Renderiza el formulario de tasación y la comparación contra autos similares."""
    pipeline = st.session_state.pipeline
    df_limpio = st.session_state.df_limpio

    if df_limpio is None or not pipeline.listo_para_predecir:
        st.info("Primero entrená (y opcionalmente guardá) un modelo en la pestaña 'Paso 3 · Entrenamiento'.")
        return

    st.subheader("Datos del auto")
    marcas_disponibles = sorted(df_limpio["marca"].unique())
    marca = st.selectbox("Marca", marcas_disponibles)
    modelos_disponibles = sorted(df_limpio.loc[df_limpio["marca"] == marca, "modelo"].unique())
    modelo = st.selectbox("Modelo", modelos_disponibles)
    combustible = st.selectbox("Combustible", sorted(df_limpio["combustible"].unique()))
    transmision = st.selectbox("Transmisión", sorted(df_limpio["transmision"].unique()))

    anio_min, anio_max = int(df_limpio["anio"].min()), int(df_limpio["anio"].max())
    anio = st.slider("Año", anio_min, anio_max, min(anio_max, 2020))
    km_max = int(df_limpio["kilometraje_km"].quantile(0.99))
    km = st.slider("Kilometraje", 0, km_max, min(60000, km_max), step=1000)

    if not st.button("Tasar auto", type="primary"):
        return

    auto = {
        "marca": marca,
        "modelo": modelo,
        "anio": anio,
        "kilometraje_km": km,
        "combustible": combustible,
        "transmision": transmision,
    }
    try:
        resultado = pipeline.tasar(auto)
    except ModeloNoEntrenadoError as error:
        st.error(f"No se pudo tasar el auto: {error}")
        return

    st.metric("Precio estimado", f"USD {resultado['precio_estimado']:,.0f}")
    st.caption(f"Rango aproximado: USD {resultado['precio_min']:,.0f} — USD {resultado['precio_max']:,.0f}")

    comparacion = pipeline.procesador.precio_promedio_similar(df_limpio, marca, anio)
    if comparacion is None:
        st.write("No hay autos similares en el dataset para comparar.")
        return

    precio_promedio, cantidad = comparacion
    diferencia_pct = (resultado["precio_estimado"] / precio_promedio - 1) * 100
    st.write(
        f"Autos similares ({marca}, años {anio - 2}-{anio + 2}): promedio "
        f"USD {precio_promedio:,.0f} sobre {cantidad} autos ({diferencia_pct:+.1f}% respecto a la tasación)."
    )


def main() -> None:
    """Punto de entrada de la app: arma el layout y delega el contenido de cada pestaña."""
    _inicializar_estado()

    st.title("Precios Autos")
    st.caption("TP de Python — Pandas (Eje 1) + Red neuronal de regresión (Eje 2)")

    tab_eda, tab_limpieza, tab_entrenamiento, tab_tasacion = st.tabs(
        ["Paso 1 · Dataset y EDA", "Paso 2 · Limpieza", "Paso 3 · Entrenamiento", "Paso 4 · Tasá tu auto"]
    )
    with tab_eda:
        _tab_dataset_eda()
    with tab_limpieza:
        _tab_limpieza()
    with tab_entrenamiento:
        _tab_entrenamiento()
    with tab_tasacion:
        _tab_tasacion()


if __name__ == "__main__":
    main()
