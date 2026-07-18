## Predictor de Precios de Autos Usados

TP de Python para IA (UAI 2026) — aplicación web que integra **análisis de
datos con Pandas** y una **red neuronal de regresión** en una sola app de
Streamlit: el usuario carga las características de un auto y recibe una
tasación estimada, entrenada con datos reales del mercado de usados.

## Descripción

El usuario completa un formulario con marca, modelo, año, kilometraje,
combustible y transmisión, y obtiene una tasación estimada del precio. La
aplicación también expone el pipeline completo de datos: carga y
validación del dataset, análisis exploratorio, limpieza y entrenamiento
del modelo con sus métricas.

### Funcionalidades

1. **Dataset y EDA** — carga de un CSV de autos (con validación),
   vista previa, métricas generales (filas, nulos, duplicados) y gráficos
   interactivos: distribución de precios, precio promedio por marca,
   precio vs. kilometraje, precio vs. año y matriz de correlación.
2. **Limpieza y transformación** — eliminación de duplicados, imputación
   de nulos (mediana/moda), filtrado de outliers por IQR y normalización
   de columnas, con resumen antes/después.
3. **Entrenamiento** — red neuronal (`MLPRegressor`) con hiperparámetros
   ajustables desde la UI (capas ocultas, learning rate, iteraciones, %
   test), curva de pérdida, métricas MAE/RMSE/R² en train y test, y
   comparación de configuraciones.
4. **Tasá tu auto** — formulario que usa el modelo entrenado para devolver
   un precio estimado, con rango de confianza y comparación contra el
   precio promedio de autos similares del dataset.

## Ejes del curso aplicados

- **Análisis de datos con Pandas:** carga y validación del CSV,
  normalización de columnas con regex, extracción de features desde texto
  libre, imputación de nulos, filtrado de outliers por IQR, agregaciones
  (`groupby`), encoding categórico y escalado numérico.
- **Redes neuronales:** `MLPRegressor` de scikit-learn, entrenamiento con
  hiperparámetros configurables, evaluación con MAE/RMSE/R² en train y
  test, curva de pérdida, comparación de configuraciones y serialización
  del mejor modelo con `joblib`.

## Stack

| Componente | Elección |
|---|---|
| UI | Streamlit |
| Datos | Pandas + Plotly Express |
| Red neuronal | scikit-learn `MLPRegressor` |
| Serialización | joblib |
| Dataset | `data/autos.csv` (sintético, ver `src/generar_dataset.py`); admite reemplazo por un CSV real con columnas equivalentes |

## Estructura del repo

```
precios-autos/
├── app.py                    # UI Streamlit
├── src/
│   ├── utils.py              # excepciones propias, regex, marcas válidas
│   ├── procesador.py         # DataProcessor: carga, limpieza y transformación (Pandas)
│   ├── modelo.py             # PricePredictor: entrenamiento y evaluación (red neuronal)
│   ├── pipeline.py           # TasadorPipeline: integra ambos módulos y persiste el modelo
│   └── generar_dataset.py    # genera data/autos.csv sintético
├── data/autos.csv
├── models/                   # modelo y transformadores serializados (gitignored)
├── requirements.txt
└── README.md
```

## Instalación y ejecución local

```bash
python -m venv .venv
.venv\Scripts\activate      # Windows (usar "source .venv/bin/activate" en Linux/Mac)
pip install -r requirements.txt

# Si data/autos.csv no existe todavía:
python src/generar_dataset.py

streamlit run app.py
```

La app abre en `http://localhost:8501`. Al arrancar carga automáticamente
`data/autos.csv` y, si existe, un modelo ya entrenado en
`models/tasador.joblib`.

## Deploy

**URL:** [precios-autos-uai.streamlit.app](https://precios-autos-uai.streamlit.app/)

Deployado en Streamlit Community Cloud, conectado a este repo (rama
`main`, archivo principal `app.py`).

> El modelo no viene pre-entrenado (`models/*.joblib` está en
> `.gitignore`): al entrar por primera vez hay que ir a "Paso 3 ·
> Entrenamiento" y tocar "Entrenar y comparar" antes de usar "Paso 4 ·
> Tasá tu auto".

Para reproducir el deploy:

1. Subir el repo a GitHub (público).
2. En [share.streamlit.io](https://share.streamlit.io), crear una app
   apuntando a este repo, rama `main`, archivo principal `app.py`.
3. Si el entrenamiento tarda o se queda sin memoria en el free tier,
   bajar `max_iter` desde la pestaña "Entrenamiento".
