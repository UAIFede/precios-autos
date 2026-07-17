# TP Python UAI 2026 — Predictor de Precios de Autos Usados
## Plan del proyecto + Prompt para Claude en VS Code

---

# PARTE 1 — Plan del proyecto (leelo antes de programar)

## Qué vas a construir

Una aplicación web donde el usuario carga las características de un auto (marca, modelo, año, kilometraje, combustible, transmisión, etc.) mediante un formulario y obtiene una **tasación estimada del precio** generada por una red neuronal entrenada con datos reales. Además, la app expone todo el pipeline de datos: análisis exploratorio, limpieza, entrenamiento del modelo con sus curvas y métricas.

## Ejes del curso que aplica

- **Eje 1 — Análisis de datos con Pandas:** carga del dataset, limpieza (nulos, duplicados, outliers), transformación (encoding de categóricas, normalización), agregación y visualización del mercado de autos.
- **Eje 2 — Redes neuronales:** modelo supervisado de **regresión** (red neuronal densa con Keras o `MLPRegressor` de scikit-learn), entrenamiento, evaluación con métricas (MAE, RMSE, R²), curvas de pérdida y ajuste de hiperparámetros desde la propia UI.

## El punto de integración (lo que más evalúan)

El flujo es un pipeline real, no dos módulos sueltos:

```
Dataset crudo → [Pandas: limpieza + feature engineering] → [Red neuronal: entrenamiento]
                                                                    │
Usuario carga su auto → [Pandas: mismas transformaciones] → [Modelo: predicción] → Tasación
```

La clave: las **mismas transformaciones de Pandas** que preparan el dataset de entrenamiento se aplican al auto que carga el usuario. Sin el módulo de Pandas, la red no puede ni entrenarse ni predecir. Eso es integración, no yuxtaposición.

## Stack

| Componente | Elección | Motivo |
|---|---|---|
| Framework web | Streamlit | Deploy gratis en 1 click, formularios y gráficos nativos |
| Datos | Pandas + Plotly | Eje 1 + gráficos interactivos |
| Red neuronal | **scikit-learn (`MLPRegressor`)** como primera opción | Liviano para el free tier. Alternativa: Keras con un modelo chico si querés mostrar curvas de loss por época |
| Dataset | CSV de autos (Kaggle: "used cars dataset", o scrapeado de MercadoLibre) | ~5.000–50.000 filas es ideal |
| Deploy | Streamlit Community Cloud | Gratis, conecta con GitHub |

**Decisión importante sobre RAM:** entrenar EN el servidor gratuito cada vez que alguien entra puede ser lento. La estrategia correcta es: la app entrena una vez y **guarda el modelo entrenado** (`joblib`/`pickle`) junto con los transformadores; las predicciones usan el modelo guardado. Pero la UI debe ofrecer un botón "reentrenar" con hiperparámetros ajustables para demostrar el eje 2 en vivo.

## Estructura del repo

```
predictor-autos/
├── app.py                    # UI Streamlit (orquestador)
├── src/
│   ├── __init__.py
│   ├── procesador.py         # clase DataProcessor (todo Pandas)
│   ├── modelo.py             # clase PricePredictor (red neuronal)
│   ├── pipeline.py           # clase que integra ambos
│   └── utils.py              # regex, validadores, generadores
├── data/
│   └── autos.csv             # dataset
├── models/                   # modelo y transformadores serializados
│   └── .gitkeep
├── requirements.txt
├── .gitignore
└── README.md
```

## Recursos del lenguaje que evalúan y dónde van

| Recurso | Dónde |
|---|---|
| Clases (POO) | `DataProcessor`, `PricePredictor`, `Pipeline`; herencia opcional (ej. `BaseModel` → `KerasModel` / `SklearnModel`) |
| Módulos | `src/` con imports desde `app.py` |
| Regex | Normalizar nombres de columnas; extraer año/motor de strings tipo "Gol Trend 1.6 2018"; validar patente/formato |
| Lambdas | `df['precio'].apply(lambda x: ...)`, sorting de features por importancia |
| Excepciones | Excepciones propias (`DatasetInvalidoError`, `ModeloNoEntrenadoError`); try/except al cargar CSV y al predecir |
| Estructuras de datos | dict de hiperparámetros, lista de tuplas (métrica, valor), set de marcas válidas |
| Comprehensions | Selección de columnas numéricas/categóricas, dict comprehension del reporte de nulos |
| Generadores | Generador que produce los gráficos EDA uno a uno con `yield` |
| Manejo de archivos | Lectura del CSV, serialización del modelo, exportar informe de métricas a `.txt` descargable |

## Plan de trabajo (~15-18 hs)

1. Setup repo + dataset + entorno (1-2 hs)
2. `DataProcessor`: EDA + limpieza + transformaciones (4-5 hs)
3. `PricePredictor`: entrenamiento + métricas + serialización (3-4 hs)
4. `app.py`: 4 pantallas + integración (3-4 hs)
5. Deploy + README (1-2 hs)
6. Video 5 min (1-2 hs)

---

# PARTE 2 — Prompt para Claude en VS Code

> **Cómo usarlo:** abrí VS Code en una carpeta vacía llamada `predictor-autos`, abrí el chat de Claude y pegá el prompt completo de abajo. Después andá pidiéndole los módulos de a uno (te conviene más que pedirle todo junto: revisás y entendés cada parte, que es lo que vas a tener que explicar en el video).

---

```
Actuá como mi asistente de desarrollo para un trabajo práctico universitario de Python.

# CONTEXTO
Debo entregar una aplicación web funcional que integre técnicas de DOS clases de un curso de Python para IA:
1. Análisis de datos con Pandas (carga, limpieza, transformación, agregación, visualización)
2. Redes neuronales (modelo supervisado, entrenamiento, evaluación, ajuste de hiperparámetros)

El proyecto es un PREDICTOR DE PRECIOS DE AUTOS USADOS: el usuario completa un formulario
con las características de un auto y una red neuronal de regresión le devuelve la tasación
estimada. La app también muestra el análisis exploratorio del dataset y permite reentrenar
el modelo ajustando hiperparámetros desde la interfaz.

# STACK OBLIGATORIO
- Python 3.11, Streamlit para la UI, Pandas para datos, Plotly Express para gráficos
- scikit-learn MLPRegressor para la red neuronal (liviano para deploy gratuito)
- joblib para serializar modelo y transformadores en /models
- El deploy final será en Streamlit Community Cloud, así que todo debe ser liviano en RAM

# ARQUITECTURA REQUERIDA
predictor-autos/
├── app.py                 # UI Streamlit, solo orquesta, sin lógica de negocio
├── src/
│   ├── __init__.py
│   ├── procesador.py      # clase DataProcessor: TODO lo de Pandas
│   ├── modelo.py          # clase PricePredictor: TODO lo de la red neuronal
│   ├── pipeline.py        # clase TasadorPipeline: integra DataProcessor + PricePredictor
│   └── utils.py           # regex, validadores, helpers, generadores
├── data/autos.csv
├── models/                # artefactos serializados (en .gitignore)
├── requirements.txt
├── .gitignore
└── README.md

# INTEGRACIÓN CLAVE (criterio principal de evaluación)
Las transformaciones de Pandas (encoding, escalado, imputación) deben encapsularse en
DataProcessor y aplicarse IGUAL al dataset de entrenamiento y al auto individual que
carga el usuario. El flujo: CSV crudo → DataProcessor.limpiar() →
DataProcessor.transformar() → PricePredictor.entrenar() → guardar artefactos.
Predicción: formulario → DataProcessor.transformar_uno() → PricePredictor.predecir().
La clase TasadorPipeline orquesta esto. Nunca duplicar lógica de transformación.

# REQUISITOS DE CÓDIGO (el profesor evalúa el uso de estos recursos del lenguaje)
Incorporá de forma NATURAL (no forzada) los siguientes recursos, y agregá un comentario
breve `# [Recurso: X]` la primera vez que aparezca cada uno, para que pueda ubicarlos:
- Clases con __init__, propiedades, métodos privados con _, y al menos un ejemplo de
  herencia o dataclass
- Excepciones personalizadas (DatasetInvalidoError, ModeloNoEntrenadoError) y bloques
  try/except con mensajes útiles en la UI
- Expresiones regulares: normalizar nombres de columnas y extraer el año o la motorización
  desde strings tipo "Gol Trend 1.6 2018"
- Funciones lambda en operaciones de Pandas (.apply, sorted con key)
- List/dict comprehensions para seleccionar columnas por tipo y armar reportes de nulos
- Al menos un generador (yield), por ejemplo para producir los gráficos del EDA uno a uno
- Estructuras: dict de hiperparámetros, lista de tuplas para métricas, set de marcas válidas
- Manejo de archivos con context managers (with): lectura del CSV, export de un informe
  de métricas a .txt descargable
- Type hints y docstrings en español en todas las funciones y métodos públicos

# FUNCIONALIDADES DE LA APP (4 secciones con st.tabs o sidebar)
1. "Dataset y EDA": carga del CSV (con validación y excepciones), vista previa, métricas
   generales (filas, nulos, duplicados), tabla de tipos, y gráficos Plotly: distribución
   de precios, precio promedio por marca (top 10), precio vs. kilometraje (scatter),
   precio vs. año, matriz de correlación de numéricas.
2. "Limpieza y transformación": botón que ejecuta la limpieza (duplicados, imputación de
   nulos con mediana/moda, filtrado de outliers por IQR, normalización de nombres de
   columnas con regex) mostrando un resumen ANTES/DESPUÉS de cada paso.
3. "Entrenamiento": controles para hiperparámetros (capas ocultas, neuronas, learning rate,
   epochs/max_iter, % test), botón entrenar, y al finalizar: curva de pérdida (loss_curve_
   de MLPRegressor), métricas MAE / RMSE / R² en train y test, y comparación de al menos
   2 configuraciones de hiperparámetros en una tabla. Guardar el mejor modelo con joblib.
4. "Tasá tu auto": formulario (selectbox de marca/modelo/combustible/transmisión, sliders
   de año y km) que usa el pipeline completo para devolver el precio estimado, con un
   rango de confianza aproximado y una comparación contra el precio promedio de autos
   similares calculada con Pandas (groupby de marca+rango de año).

# DATASET
Todavía no tengo el CSV definitivo. Generá primero un script src/generar_dataset.py que
cree un dataset sintético REALISTA de ~8000 autos usados del mercado argentino (marcas:
Volkswagen, Ford, Chevrolet, Toyota, Fiat, Renault, Peugeot, Honda; con precio correlacionado
de forma no lineal con año, km, marca y motor, más ruido, nulos intencionales en ~5% de
las filas y algunos duplicados y outliers) para poder desarrollar y testear todo el flujo.
La app debe funcionar igual si después reemplazo autos.csv por un dataset real de Kaggle
con columnas similares.

# RESTRICCIONES
- Sin TensorFlow ni PyTorch (el free tier de Streamlit Cloud no lo aguanta bien)
- requirements.txt con versiones fijadas
- Nada de credenciales ni datos sensibles en el código
- Código y comentarios en español, nombres de variables descriptivos
- README.md con: descripción, clases del curso aplicadas, stack, instrucciones de
  instalación y ejecución local, y sección explicando la arquitectura y la integración

# FORMA DE TRABAJO
No generes todo el proyecto de una sola vez. Trabajemos por etapas y esperá mi OK entre
cada una:
Etapa 1: estructura de carpetas + requirements.txt + .gitignore + generar_dataset.py
Etapa 2: src/utils.py y src/procesador.py (DataProcessor completo)
Etapa 3: src/modelo.py (PricePredictor) y src/pipeline.py
Etapa 4: app.py con las 4 secciones
Etapa 5: README.md + revisión final de que todos los recursos del lenguaje requeridos
estén presentes (listame dónde quedó cada uno)
En cada etapa, explicame brevemente las decisiones de diseño que tomaste, porque tengo
que defender este código en un video de 5 minutos.

Empezá con la Etapa 1.
```

---

# PARTE 3 — Después de programar (no te olvides)

1. **Probá el flujo completo local:** `streamlit run app.py` → cargar dataset → limpiar → entrenar → tasar un auto.
2. **Subí a GitHub** (repo público) y deployá en share.streamlit.io apuntando a `app.py`.
3. **Verificá en el deploy** que el entrenamiento no se quede sin memoria; si tarda mucho, bajá `max_iter` por defecto o entrená local y commiteá el modelo serializado.
4. **Pedile a Claude en VS Code** al final: *"Listame en qué archivo y línea quedó cada recurso del lenguaje requerido (clases, regex, lambdas, comprehensions, generadores, excepciones, manejo de archivos)"* — esa lista es tu guion para la parte de código del video.
5. **Video de 5 min:** demo de la URL en vivo (EDA → limpieza → entrenamiento con 2 configs de hiperparámetros → tasación) + recorrido rápido del código mostrando la integración.
