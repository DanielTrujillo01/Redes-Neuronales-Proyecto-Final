"""Prepara el corpus base y exporta una versión por cada limpieza experimental."""

import csv
import random
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import contractions
import emoji
import spacy


BASE = Path(__file__).parent
ORIGINAL_CSV = BASE / "Data" / "Tweets.csv"
PREPARADOS_CSV = BASE / "Data" / "Tweets_preparados.csv"
BALANCEADOS_CSV = BASE / "Data" / "Tweets_preparados_balanceado.csv"
SALIDA_DIR = BASE / "Data" / "Experimentos_limpieza"
INVENTARIO_CSV = BASE / "Data" / "Emojis_detectados.csv"
COLUMNAS = ["text", "airline_sentiment"]
SEMILLA_BALANCEO = 42

# Etiquetas acordadas para los 18 tweet_id cuyo texto aparecía con etiquetas
# diferentes en el CSV de origen.
ETIQUETAS_ADJUDICADAS = {
    "570268326250745856": "neutral",
    "570268875872473088": "negative",
    "570270435478122497": "positive",
    "570271574462369793": "neutral",
    "570271896887017472": "neutral",
    "570274148364242947": "positive",
    "570275314036649984": "negative",
    "570275726483542016": "negative",
    "570280641771790336": "neutral",
    "570282469791911936": "neutral",
    "570282555057909760": "negative",
    "570284482588246016": "negative",
    "570290552169734144": "neutral",
    "570296616688750592": "negative",
    "570298285350629376": "neutral",
    "570300262302289920": "positive",
    "570300355843661824": "neutral",
    "570307312675651585": "negative",
}

URL_PATTERN = re.compile(r"(?i)\b(?:https?://|www\.)\S+")
HASHTAG_PATTERN = re.compile(r"#\w+", re.UNICODE)
ALIAS_HANDLES = {"american": {"americanair"}, "southwest": {"southwestair"}}


def leer_csv(ruta: Path) -> tuple[list[str], list[dict[str, str]]]:
    with ruta.open("r", encoding="utf-8-sig", newline="") as archivo:
        lector = csv.DictReader(archivo)
        if not lector.fieldnames:
            raise ValueError(f"No se encontraron encabezados en {ruta}")
        return lector.fieldnames, list(lector)


def escribir_csv(ruta: Path, filas: list[dict[str, str]]) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with ruta.open("w", encoding="utf-8-sig", newline="") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=COLUMNAS)
        escritor.writeheader()
        escritor.writerows(filas)


def deduplicar(filas: list[dict[str, str]]) -> tuple[list[dict[str, str]], int]:
    por_id: dict[str, list[dict[str, str]]] = defaultdict(list)
    orden_ids = []
    for fila in filas:
        tweet_id = (fila.get("tweet_id") or "").strip()
        if tweet_id not in por_id:
            orden_ids.append(tweet_id)
        por_id[tweet_id].append(fila)

    conflictos = {
        tweet_id
        for tweet_id, grupo in por_id.items()
        if len({fila.get("text") or "" for fila in grupo}) == 1
        and len({(fila.get("airline_sentiment") or "").strip() for fila in grupo}) > 1
    }
    if conflictos != set(ETIQUETAS_ADJUDICADAS):
        raise ValueError(
            "Los IDs en conflicto no coinciden con las adjudicaciones acordadas. "
            f"Faltan: {sorted(conflictos - set(ETIQUETAS_ADJUDICADAS))}; "
            f"sobran: {sorted(set(ETIQUETAS_ADJUDICADAS) - conflictos)}"
        )

    resultado = []
    for tweet_id in orden_ids:
        grupo = por_id[tweet_id]
        if tweet_id in ETIQUETAS_ADJUDICADAS:
            etiqueta = ETIQUETAS_ADJUDICADAS[tweet_id]
            elegida = next(
                (fila for fila in grupo if fila.get("airline_sentiment", "").strip() == etiqueta),
                None,
            )
            if elegida is None:
                raise ValueError(f"No se encontró la etiqueta {etiqueta} para {tweet_id}")
            resultado.append(elegida)
        else:
            resultado.append(grupo[0])
    return [
        {columna: fila.get(columna, "") for columna in COLUMNAS}
        for fila in resultado
    ], sum(len(grupo) > 1 for grupo in por_id.values())


def construir_patron_aerolineas(filas_originales: list[dict[str, str]]):
    aerolineas = sorted({(fila.get("airline") or "").strip() for fila in filas_originales} - {""})
    nombres = {re.sub(r"[^a-z0-9]", "", nombre.lower()) for nombre in aerolineas}
    handles = set(nombres)
    for nombre in nombres:
        handles.update(ALIAS_HANDLES.get(nombre, set()))
    alternativas = "|".join(re.escape(x) for x in sorted(handles, key=len, reverse=True))
    return re.compile(r"(?<![\w@])@(?:" + alternativas + r")(?!\w)"), aerolineas


def crear_conjunto_balanceado(filas: list[dict[str, str]]) -> list[dict[str, str]]:
    """Conserva todos los positivos y submuestrea las otras clases al mismo tamaño."""
    indices_por_clase: dict[str, list[int]] = defaultdict(list)
    for indice, fila in enumerate(filas):
        etiqueta = fila["airline_sentiment"].strip().lower()
        indices_por_clase[etiqueta].append(indice)

    if set(indices_por_clase) != {"negative", "neutral", "positive"}:
        raise ValueError(f"Clases inesperadas para balancear: {sorted(indices_por_clase)}")
    referencia = len(indices_por_clase["positive"])
    if any(len(indices_por_clase[clase]) < referencia for clase in ("negative", "neutral")):
        raise ValueError("No hay suficientes filas en una clase para submuestrear al nivel positivo.")

    rng = random.Random(SEMILLA_BALANCEO)
    indices_seleccionados = list(indices_por_clase["positive"])
    for clase in ("negative", "neutral"):
        indices_seleccionados.extend(rng.sample(indices_por_clase[clase], referencia))

    # Orden original intercalado; el muestreo aleatorio elige las filas, no su orden.
    indices_seleccionados.sort()
    balanceadas = [filas[indice] for indice in indices_seleccionados]
    conteo_final = Counter(fila["airline_sentiment"] for fila in balanceadas)
    if len(set(conteo_final.values())) != 1:
        raise AssertionError(f"El muestreo no quedó balanceado: {conteo_final}")
    return balanceadas


def reemplazar_y_contar(texto: str, patron: re.Pattern[str]) -> tuple[str, int]:
    coincidencias = patron.findall(texto)
    return re.sub(r"\s+", " ", patron.sub(" ", texto)).strip(), len(coincidencias)


def quitar_emojis(texto: str) -> tuple[str, list[str]]:
    coincidencias = emoji.emoji_list(texto)
    limpio = texto
    for item in reversed(coincidencias):
        limpio = limpio[: item["match_start"]] + " " + limpio[item["match_end"] :]
    return re.sub(r"\s+", " ", limpio).strip(), [item["emoji"] for item in coincidencias]


def quitar_puntuacion(texto: str) -> str:
    salida = []
    for indice, caracter in enumerate(texto):
        if unicodedata.category(caracter).startswith("P"):
            apostrofo_interno = (
                caracter in {"'", "’", "‘"}
                and indice > 0
                and indice + 1 < len(texto)
                and texto[indice - 1].isalnum()
                and texto[indice + 1].isalnum()
            )
            if not apostrofo_interno:
                salida.append(" ")
            continue
        salida.append(caracter)
    return re.sub(r"\s+", " ", "".join(salida)).strip()


def quitar_puntuacion_preservando_emojis(texto: str) -> str:
    coincidencias = emoji.emoji_list(texto)
    partes = []
    inicio = 0
    for item in coincidencias:
        partes.append(quitar_puntuacion(texto[inicio : item["match_start"]]))
        partes.append(item["emoji"])
        inicio = item["match_end"]
    partes.append(quitar_puntuacion(texto[inicio:]))
    return re.sub(r"\s+", " ", "".join(partes)).strip()


def lematizar_doc(doc) -> tuple[str, int]:
    tokens = []
    cantidad = 0
    for token in doc:
        if token.is_space:
            continue
        if token.pos_ in {"VERB", "AUX"} and token.lemma_:
            tokens.append(token.lemma_.lower())
            cantidad += 1
        else:
            tokens.append(token.text.lower())
    return " ".join(tokens), cantidad


def guardar_etapa(nombre: str, textos: list[str], etiquetas: list[str]) -> None:
    filas_con = [
        {"text": texto, "airline_sentiment": etiqueta}
        for texto, etiqueta in zip(textos, etiquetas)
    ]
    filas_sin = []
    for fila in filas_con:
        texto_sin, _ = quitar_emojis(fila["text"])
        filas_sin.append({"text": texto_sin, "airline_sentiment": fila["airline_sentiment"]})
    escribir_csv(SALIDA_DIR / f"{nombre}_con_emojis.csv", filas_con)
    escribir_csv(SALIDA_DIR / f"{nombre}_sin_emojis.csv", filas_sin)


def main() -> None:
    _, originales = leer_csv(ORIGINAL_CSV)
    preparados, grupos_duplicados = deduplicar(originales)
    # La deduplicación, adjudicación y conversión a minúsculas definen el corpus
    # base del experimento; no se exportan como tratamientos independientes.
    preparados = [
        {**fila, "text": fila["text"].lower()}
        for fila in preparados
    ]
    escribir_csv(PREPARADOS_CSV, preparados)
    balanceados = crear_conjunto_balanceado(preparados)
    escribir_csv(BALANCEADOS_CSV, balanceados)

    textos = [fila["text"] for fila in preparados]
    etiquetas = [fila["airline_sentiment"] for fila in preparados]
    contador_emojis = Counter()
    conteos = Counter()

    # Limpia salidas de ejecuciones anteriores de este mismo generador para que
    # no queden etapas experimentales obsoletas en el directorio.
    nombres_antiguos = (
        "00_base_deduplicada", "01_sin_urls", "02_sin_hashtags", "03_minusculas",
        "04_sin_menciones_aerolineas", "05_contracciones_expandidas",
        "06_sin_puntuacion", "07_verbos_lematizados",
    )
    for nombre in nombres_antiguos:
        for variante in ("con_emojis", "sin_emojis"):
            (SALIDA_DIR / f"{nombre}_{variante}.csv").unlink(missing_ok=True)

    # El corpus base ya tiene deduplicación, adjudicación y minúsculas.
    # Las siguientes salidas son tratamientos acumulativos de limpieza.

    textos_nuevos = []
    for texto in textos:
        texto, cantidad = reemplazar_y_contar(texto, URL_PATTERN)
        conteos["urls"] += cantidad
        conteos["filas_url"] += bool(cantidad)
        textos_nuevos.append(texto)
    textos = textos_nuevos
    guardar_etapa("01_sin_urls", textos, etiquetas)

    textos_nuevos = []
    for texto in textos:
        texto, cantidad = reemplazar_y_contar(texto, HASHTAG_PATTERN)
        conteos["hashtags"] += cantidad
        conteos["filas_hashtag"] += bool(cantidad)
        textos_nuevos.append(texto)
    textos = textos_nuevos
    guardar_etapa("02_sin_hashtags", textos, etiquetas)

    patron_aerolineas, aerolineas = construir_patron_aerolineas(originales)
    textos_nuevos = []
    for texto in textos:
        texto, cantidad = reemplazar_y_contar(texto, patron_aerolineas)
        conteos["menciones"] += cantidad
        conteos["filas_mencion"] += bool(cantidad)
        textos_nuevos.append(texto)
    textos = textos_nuevos
    guardar_etapa("03_sin_menciones_aerolineas", textos, etiquetas)

    for texto in textos:
        _, detectados = quitar_emojis(texto)
        contador_emojis.update(detectados)
        conteos["tweets_emoji"] += bool(detectados)

    textos = [contractions.expand(texto) for texto in textos]
    guardar_etapa("04_contracciones_expandidas", textos, etiquetas)

    textos = [quitar_puntuacion_preservando_emojis(texto) for texto in textos]
    guardar_etapa("05_sin_puntuacion", textos, etiquetas)

    try:
        nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])
    except OSError as error:
        raise RuntimeError(
            "Falta el modelo inglés de spaCy. Instálalo con: "
            "python -m spacy download en_core_web_sm"
        ) from error

    textos_lematizados = []
    verbos_lematizados = 0
    for doc in nlp.pipe(textos, batch_size=256):
        texto, cantidad = lematizar_doc(doc)
        textos_lematizados.append(texto)
        verbos_lematizados += cantidad
    guardar_etapa("06_verbos_lematizados", textos_lematizados, etiquetas)

    SALIDA_DIR.mkdir(parents=True, exist_ok=True)
    with INVENTARIO_CSV.open("w", encoding="utf-8-sig", newline="") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=["emoji", "codepoints", "ocurrencias"])
        escritor.writeheader()
        for simbolo, cantidad in sorted(contador_emojis.items(), key=lambda par: (-par[1], par[0])):
            puntos = " ".join(f"U+{ord(caracter):04X}" for caracter in simbolo)
            escritor.writerow({"emoji": simbolo, "codepoints": puntos, "ocurrencias": cantidad})

    print(f"Filas originales: {len(originales)}")
    print(f"Grupos de IDs repetidos consolidados: {grupos_duplicados}")
    print(f"Conflictos adjudicados: {len(ETIQUETAS_ADJUDICADAS)}")
    print(f"Filas preparadas: {len(preparados)}")
    conteos_balanceados = Counter(fila["airline_sentiment"] for fila in balanceados)
    print(f"Filas en conjunto balanceado: {len(balanceados)}")
    print(f"Distribución balanceada: {dict(sorted(conteos_balanceados.items()))}")
    print(f"Conjunto balanceado: {BALANCEADOS_CSV}")
    print(f"URLs: {conteos['urls']} en {conteos['filas_url']} tweets")
    print(f"Hashtags: {conteos['hashtags']} en {conteos['filas_hashtag']} tweets")
    print(f"Menciones de aerolíneas: {conteos['menciones']} en {conteos['filas_mencion']} tweets")
    print(f"Aerolíneas de referencia: {', '.join(aerolineas)}")
    print(f"Tweets con emojis: {conteos['tweets_emoji']}")
    print(f"Ocurrencias de emojis: {sum(contador_emojis.values())}; secuencias únicas: {len(contador_emojis)}")
    print(f"Verbos y auxiliares lematizados: {verbos_lematizados}")
    print(f"Seis etapas experimentales, cada una con versión con/sin emojis: {SALIDA_DIR}")
    print(f"Inventario emoji: {INVENTARIO_CSV}")


if __name__ == "__main__":
    main()
