# Clasificación de sentimientos en tweets sobre aerolíneas

## Objetivo

Construir y documentar un perceptrón multicapa (MLP) en PyTorch que clasifique tweets sobre aerolíneas estadounidenses en las categorías `negative`, `neutral` y `positive`. Las decisiones de preparación de datos, arquitectura, ajuste de parámetros y evaluación se registrarán conforme se acuerden y validen.

## 1. Decisiones sobre los datos

### 1.1 Estado inicial

El archivo disponible es [`Data/Tweets.csv`](Data/Tweets.csv). La auditoría inicial encontró:

| Propiedad | Resultado |
|---|---:|
| Filas | 14.640 |
| Columnas | 15 |
| Texto vacío | 0 |
| Etiqueta vacía | 0 |
| Clases | negativa, neutral y positiva |
| Identificadores `tweet_id` repetidos | 155 grupos (310 filas involucradas) |

Distribución de etiquetas:

| Etiqueta original | Tweets | Proporción |
|---|---:|---:|
| Negative | 9.178 | 62,7 % |
| Neutral | 3.099 | 21,2 % |
| Positive | 2.363 | 16,1 % |

El conjunto está desbalanceado. Hay campos con muchos valores vacíos (por ejemplo, ubicación y coordenadas), mientras que `text` y `airline_sentiment` están completos. Los 155 grupos de identificadores repetidos deben revisarse antes de decidir si se eliminan filas: repetir el identificador no prueba por sí solo que el texto y la etiqueta sean duplicados.

### Comparación de texto y etiqueta en IDs repetidos

Se compararon exclusivamente `tweet_id`, `text` y `airline_sentiment`. Los 155 IDs repetidos aparecen dos veces cada uno:

| Resultado de la comparación | Grupos de IDs | Filas |
|---|---:|---:|
| Texto y etiqueta idénticos | 137 | 274 |
| Mismo texto con etiquetas distintas | 18 | 36 |
| Mismo ID con textos distintos | 0 | 0 |

Los 18 conflictos de etiqueta son todos tweets idénticos asociados con dos etiquetas diferentes. Las combinaciones observadas son `negative`/`neutral` en 4 IDs, `negative`/`positive` en 4 IDs y `neutral`/`positive` en 10 IDs. No apareció ningún caso de texto distinto para el mismo ID.

IDs con conflicto de etiqueta:

| ID | Etiquetas |
|---|---|
| 570268326250745856 | negative / neutral |
| 570268875872473088 | negative / positive |
| 570270435478122497 | neutral / positive |
| 570271574462369793 | neutral / positive |
| 570271896887017472 | neutral / positive |
| 570274148364242947 | neutral / positive |
| 570275314036649984 | negative / positive |
| 570275726483542016 | negative / neutral |
| 570280641771790336 | neutral / positive |
| 570282469791911936 | neutral / positive |
| 570282555057909760 | negative / positive |
| 570284482588246016 | negative / neutral |
| 570290552169734144 | neutral / positive |
| 570296616688750592 | negative / neutral |
| 570298285350629376 | neutral / positive |
| 570300262302289920 | neutral / positive |
| 570300355843661824 | neutral / positive |
| 570307312675651585 | negative / positive |

**Tratamiento acordado:** se conserva una fila por cada `tweet_id` repetido. Para los 18 conflictos se asigna la etiqueta indicada por el responsable del proyecto. Al escoger la fila original que ya contiene esa etiqueta, también se conservan sus metadatos y confianza asociados. El CSV original queda intacto y el resultado se guarda en `Data/Tweets_preparados.csv`.

El archivo procesado contiene **14.485 filas**, todas con `tweet_id` único. Se conservaron 137 filas de los 137 grupos exactos y una fila adjudicada por cada uno de los 18 grupos conflictivos. Se verificó que las 18 etiquetas resultantes coinciden con las indicadas. Este archivo también convierte el texto a minúsculas y será el **conjunto base/original para los experimentos**; la deduplicación, adjudicación y conversión a minúsculas no se evaluarán como tratamientos independientes. El archivo fuente `Tweets.csv` se conserva intacto.

### 1.2 Columnas para el modelo

El archivo de trabajo [`Data/Tweets_preparados.csv`](Data/Tweets_preparados.csv) conserva solo estas dos columnas:

- `text`: entrada textual del modelo.
- `airline_sentiment`: etiqueta objetivo.

Se retiraron `tweet_id` y los otros 12 metadatos: confianza de sentimiento, razón y confianza de la razón, aerolínea, etiquetas gold, nombre de usuario, retweets, coordenadas, fecha, ubicación y zona horaria. No se usarán como entradas del MLP porque el objetivo es clasificar el contenido del tweet, y parte de esos campos puede filtrar información o no estar disponible en el uso previsto. `tweet_id` se utilizó para auditar duplicados antes de reducir las columnas.

El archivo base mantiene **14.485 filas**, sin texto ni etiqueta vacíos. Después de la deduplicación y adjudicación, las etiquetas son: negative 9.088, neutral 3.068 y positive 2.329. El texto de este CSV está en minúsculas. Para el estudio, este conjunto es el punto de partida llamado “original”; el `Tweets.csv` fuente permanece intacto.

**Versión balanceada:** se genera además [`Data/Tweets_preparados_balanceado.csv`](Data/Tweets_preparados_balanceado.csv), manteniendo todos los 2.329 tweets positivos y submuestreando sin reemplazo 2.329 negativos y 2.329 neutrales. El resultado contiene **6.987 filas**, 2.329 por clase. La selección usa la semilla fija 42 y conserva el orden original de las filas seleccionadas. Se excluyen 6.759 negativos y 739 neutrales; no se crean ejemplos sintéticos. El CSV base original permanece sin submuestrear. Esta versión sirve para comparar el efecto del balanceo durante el entrenamiento.

El proceso completo es reproducible con [`preparar_datos.py`](preparar_datos.py), que valida los IDs en conflicto, aplica las etiquetas acordadas, ejecuta cada limpieza y exporta un conjunto acumulativo por etapa.

**Nota de conteo:** el archivo contiene exactamente 14.640 registros de datos (más la fila de encabezado); este conteo se verificó leyendo el CSV.

### 1.3 Limpieza y tratamiento

**Decisiones aceptadas:** el CSV fuente se conserva sin modificar. El conjunto preparado tiene una sola fila por ID, las etiquetas conflictivas fueron adjudicadas según las indicaciones del responsable y se conservaron solo el texto y la etiqueta para modelado.

**Protocolo experimental:** el conjunto base es `Tweets_preparados.csv`, que ya contiene deduplicación, adjudicación de etiquetas y texto en minúsculas. Estas operaciones no se consideran procesos experimentales. Para medir las limpiezas restantes, el pipeline exporta una versión acumulativa después de cada una; cada etapa tiene una rama con emojis y otra sin emojis. La comparación entre etapas consecutivas estima el efecto de añadir ese proceso al tratamiento anterior. El entrenamiento y la comparación de variantes usan validación cruzada estratificada de cinco pliegues. En cada pliegue, el vocabulario TF-IDF se aprende exclusivamente de las filas de entrenamiento.

**URLs:** se eliminan los enlaces que comienzan con `http://`, `https://` o `www.`; cada URL se sustituye por un espacio y se normalizan espacios repetidos en las filas afectadas para evitar concatenar palabras. En el conjunto de 14.485 tweets se detectaron y quitaron **1.201 URLs de 1.163 tweets**. El archivo base `Tweets_preparados.csv` conserva las URLs; esta limpieza se aplica al generar las variantes experimentales.

**Hashtags:** se eliminan tanto `#` como el contenido del hashtag (patrón `#\w+`), reemplazando cada coincidencia por un espacio. Se quitaron **3.467 hashtags en 2.351 tweets**.

**Minúsculas en el conjunto base:** todo el texto se convierte a minúsculas al crear `Tweets_preparados.csv`. Esta normalización forma parte del conjunto original para los experimentos y no tendrá una etapa de salida separada.

**Menciones de aerolíneas:** las referencias se obtienen de los valores únicos de `airline` en el CSV original: American, Delta, Southwest, US Airways, United y Virgin America. Se eliminan las menciones exactas de esas cuentas precedidas por `@`, sin distinguir mayúsculas. Para coincidir con los handles reales del archivo, `American` también contempla `@AmericanAir` y `Southwest` contempla `@SouthwestAir`. En total se quitaron **12.737 menciones en 12.282 tweets**. `JetBlue` no figura entre los valores únicos de la columna y por eso `@JetBlue` no se elimina con esta regla.

**Contracciones:** se usa `sane-contractions` 0.3.2 mediante `contractions.expand()`. La expansión se ejecuta antes de retirar puntuación, para que apóstrofos como los de `don't` no se pierdan antes del reconocimiento. Luego se eliminan los signos de puntuación Unicode. Los apóstrofos internos de posesivos se quitan sin separar el posesivo (`airline's` pasa a `airlines`).

**Lematización:** se usa spaCy 3.8.16 con el modelo inglés `en_core_web_sm` 3.8.0. Se reemplazan los lemas de tokens clasificados como verbo o auxiliar (`VERB` o `AUX`); los demás tokens se conservan. En inglés esto lleva formas flexionadas a su lema/base (`flying` → `fly`, `was` → `be`), sin añadir `to`. El procesamiento lematizó **55.473 tokens verbales y auxiliares**. Las dos variantes comparten la misma salida lematizada; después se quitan los emojis de una de ellas para que el texto restante sea idéntico.

Las dependencias de Python están declaradas en [`requirements.txt`](requirements.txt). Se pueden instalar en el entorno activo con `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`. El modelo inglés se instaló con `python -m spacy download en_core_web_sm`.

### 1.4 Tokenización y representación

La representación inicial usa `TfidfVectorizer` con unigramas y bigramas, hasta 30.000 características, `min_df=2` y `sublinear_tf=True`. En cada pliegue, el vectorizador se ajusta exclusivamente con los textos de entrenamiento y transforma la partición de validación correspondiente. Antes de vectorizar se aplica `emoji.demojize(language="en")`; por ejemplo, un emoji se convierte en un nombre como `:red_heart:`, que el vectorizador puede representar como token. Las matrices permanecen dispersas en memoria y se densifica únicamente cada lote justo antes de pasarlo a la red.

### 1.5 Identificación y variantes con/sin emojis

Se usó `emoji.emoji_list()` de la biblioteca Python `emoji` para detectar secuencias completas, incluidas las compuestas por varios puntos de código Unicode, después de limpiar URLs, hashtags y menciones y convertir el texto a minúsculas. Se encontraron **984 ocurrencias**, **123 secuencias distintas**, y **487 tweets** con al menos un emoji. Doce de las secuencias detectadas contienen más de un punto de código.

Se exportan variantes emparejadas de **14.485 filas** y con las mismas etiquetas y orden. Cada archivo se guarda en `Data/Experimentos_limpieza/`, con sufijo `_con_emojis.csv` o `_sin_emojis.csv`. El punto de partida común es `Data/Tweets_preparados.csv`, con duplicados consolidados, etiquetas adjudicadas y texto en minúsculas. Las seis etapas experimentales son:

| Prefijo | Proceso aplicado en esta etapa |
|---|---|
| `01_sin_urls` | Elimina URLs. |
| `02_sin_hashtags` | Elimina hashtags. |
| `03_sin_menciones_aerolineas` | Elimina menciones de las aerolíneas de referencia. |
| `04_contracciones_expandidas` | Expande contracciones. |
| `05_sin_puntuacion` | Elimina signos de puntuación. |
| `06_verbos_lematizados` | Lematiza verbos y auxiliares. |

Las dos ramas se mantienen en cada etapa para aislar el efecto de incluir emojis. En la rama sin emojis se elimina cada secuencia detectada con `emoji.emoji_list()` y se normalizan los espacios. El inventario se guarda en [`Data/Emojis_detectados.csv`](Data/Emojis_detectados.csv). El pipeline completo, incluida la generación del inventario, está en [`preparar_datos.py`](preparar_datos.py); ya no se requiere un script separado para emojis. `entrenar_mlp.py` fija la misma semilla y usa las mismas filas para las variantes emparejadas.

## 2. Construcción del modelo

La implementación está en [`entrenar_mlp.py`](entrenar_mlp.py). El script lee los CSV con `text` y `airline_sentiment`, incluidos el conjunto base y las variantes experimentales.

- **Entrada:** vector TF-IDF; dimensión igual al vocabulario aprendido en entrenamiento (máximo 30.000 unigramas y bigramas). Las secuencias emoji se pasan a nombres en inglés antes de la vectorización.
- **Capas seleccionadas:** una capa oculta `Linear` con 128 unidades, ReLU y dropout de 0,3; la salida tiene tres unidades, una por sentimiento. Esta configuración fue elegida por pérdida de validación en el conjunto balanceado. `entrenar_mlp.py` permite cambiar las capas con `--hidden-layers`.
- **Pérdida, balanceo y optimizador:** `CrossEntropyLoss` ponderada por frecuencia inversa de las clases y SGD con momentum 0,9, tasa de aprendizaje 0,01 y `weight_decay=1e-4`. Los pesos se calculan solo con las etiquetas del subconjunto de entrenamiento de cada pliegue (y con todo el conjunto para el reajuste final); así las clases menos frecuentes contribuyen más a la pérdida sin usar las etiquetas de validación para estimarlos.
- **Particiones:** cinco pliegues estratificados y reproducibles con semilla 42. Cada fila se valida una vez y se predice mediante un modelo que no la vio durante el ajuste. Al mantener el orden del corpus, las variantes usan los mismos índices de pliegue.
- **Selección por validación:** hasta 60 épocas en cada pliegue; se registra la época con menor pérdida de validación y la parada temprana termina tras ocho épocas consecutivas sin mejora. Las métricas agregadas se calculan sobre las predicciones out-of-fold (OOF).
- **Modelo para inferencia:** después de evaluar los folds, se reajustan el vectorizador y el MLP con todo el CSV durante la mediana de las mejores épocas de los folds. Este modelo final no se usa para calcular las métricas OOF.
- **Memoria:** TF-IDF se conserva disperso y solo se densifica el lote que se procesa en cada paso.
- **Artefactos:** cada ejecución guarda `mlp_5fold_refit.pt`, `tfidf_vectorizer.joblib`, `resultados_folds.csv`, `predicciones_oof.csv` y `resultados.json` en `Modelos/<nombre-del-CSV>_5fold/`. El JSON registra métricas por pliegue, métricas OOF agregadas y matriz de confusión OOF. El modo holdout se conserva con `--folds 1`.
- **Configuración de ejecución:** el lanzador pregunta si se usan cinco pliegues, si se ponderan las clases y qué optimizador elegir (`sgd` o `adam`). Las mismas opciones pueden indicarse directamente con `--folds`, `--balance-classes`/`--no-balance-classes` y `--optimizer`.
- **Comparación de balanceo:** el script acepta `Data/Tweets_preparados_balanceado.csv` mediante `--csv`; su directorio de resultados será separado y no sobrescribe el modelo entrenado sobre el CSV base.

Ejemplos de ejecución desde la raíz del proyecto:

```powershell
.\.venv\Scripts\python.exe entrenar_mlp.py --csv Data/Tweets_preparados.csv
.\.venv\Scripts\python.exe entrenar_mlp.py --csv Data/Tweets_preparados_balanceado.csv
.\.venv\Scripts\python.exe entrenar_mlp.py --csv Data/Experimentos_limpieza/06_verbos_lematizados_con_emojis.csv
.\.venv\Scripts\python.exe entrenar_mlp.py --csv Data/Experimentos_limpieza/06_verbos_lematizados_sin_emojis.csv
```

Las dependencias para entrenamiento se añadieron a [`requirements.txt`](requirements.txt). El entorno actual usa PyTorch 2.7.1+cu118 y se comprobó que la GPU CUDA está disponible.

La búsqueda iterativa de arquitectura se implementó en [`buscar_arquitectura.py`](buscar_arquitectura.py) y se ejecutó sobre `Tweets_preparados_balanceado.csv`. Primero comparó una, dos y tres capas con 128 neuronas por capa (más la arquitectura de referencia `[256, 64]`); luego probó anchuras menores/mayores y vecinos que agregan o quitan una capa. Se mantuvieron fijos SGD (`lr=0,01`, momentum `0,9`), TF-IDF, semilla, particiones y regularización. La decisión se tomó por menor pérdida de validación, sin consultar el test para ordenar candidatos. Esta búsqueda inicial de arquitectura usó el protocolo de partición de sus resultados; el pipeline de entrenamiento y comparación experimental ahora aplica cinco pliegues.

La búsqueda se puede repetir desde la raíz del proyecto con:

```powershell
.\.venv\Scripts\python.exe buscar_arquitectura.py
```

La mejor arquitectura entre **8 candidatos** fue **`[128]`**: una capa oculta de 128 neuronas, en la época 48, con `val_loss=0,60658`, exactitud de validación 76,53 % y F1 macro de validación 76,54 %. El segundo candidato por pérdida fue `[64]` con `val_loss=0,60735`; la diferencia es pequeña y sus métricas de exactitud y F1 macro de validación son marginalmente mayores. Se conserva `[128]` porque el criterio definido para elegir fue la pérdida de validación. El checkpoint, vectorizador, resultados de candidatos y métricas finales están en `Modelos/busqueda_sgd_balanceado/`.

La evaluación final guardada para `[128]` obtuvo `test_loss=0,61622`, exactitud de prueba 74,54 % y F1 macro 74,66 %. Como referencia, el modelo anterior con Adam sobre el mismo CSV balanceado reportó 74,18 % de exactitud y 74,02 % de F1 macro. La mejora observada es pequeña; además, como se inspeccionó el conjunto de prueba durante una primera corrida preliminar de búsqueda, estas métricas deben considerarse exploratorias, no una estimación final completamente independiente.

### Ajuste de tasa de aprendizaje y momentum para la arquitectura `[512]`

Se añadió [`ajustar_hiperparametros.py`](ajustar_hiperparametros.py) para refinar SGD manteniendo fija la arquitectura `[512]`, el CSV `01_sin_urls_con_emojis.csv` y cinco pliegues estratificados. Esta arquitectura parte del resultado preliminar indicado para ese conjunto (`validation_loss=0,50369`, exactitud 80,53 % y F1 macro 73,93 %). El ajuste hace una ronda gruesa con tasas `0,001`, `0,01`, `0,1` y momentum `0`, `0,9`, `0,99`; luego explora un vecindario alrededor del candidato con menor pérdida media de validación. El criterio de selección es `mean_fold_validation_loss` OOF, no la métrica de una sola partición.

Para que la comparación se concentre en tasa y momentum, la ponderación de clases queda desactivada por defecto, igual que en el buscador preliminar de arquitectura. Se puede activar explícitamente con `--balance-classes`, pero ese resultado corresponde a otra condición experimental. Cada candidato conserva sus métricas OOF y un modelo reajustado en una subcarpeta. El resumen queda en `Modelos/ajuste_sgd_hiperparametros/resultados_ajuste.csv` y la mejor combinación en `mejor_configuracion.json`.

```powershell
.\.venv\Scripts\python.exe ajustar_hiperparametros.py
```

La búsqueda está implementada, pero debe ejecutarse para conocer qué combinación de tasa de aprendizaje y momentum resulta ganadora.

El lanzador interactivo está en [`ejecutar_experimentos.py`](ejecutar_experimentos.py). Desde la raíz del proyecto, ejecuta:

```powershell
.\.venv\Scripts\python.exe ejecutar_experimentos.py
```

El menú permite entrenar un CSV seleccionado (base, balanceado o cualquiera de las variantes) o los **12 CSV experimentales** de `Data/Experimentos_limpieza/`. La opción de todos los experimentos los ejecuta secuencialmente, cada uno con una carpeta de modelo propia. Al finalizar crea `Modelos/resumen_experimentos.csv` con las ejecuciones completadas y sus pérdidas, exactitud y F1 en prueba. El balanceado y el conjunto base quedan fuera de la opción “todos” porque son conjuntos de referencia, pero se pueden seleccionar individualmente.
- **Entorno de cómputo verificado:** PyTorch 2.7.1+cu118 en `.venv`; `torch.cuda.is_available()` devuelve `True`. PyTorch reporta CUDA 11.8 y una GPU NVIDIA GeForce GTX 1080 Ti.

## 3. Resultados y confiabilidad

Los resultados estan detallados en el informe tecnico
