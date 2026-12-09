"""Entrena y evalúa una red GRU (PyTorch) sobre uno de los CSV preparados del proyecto.

DOCUMENTACIÓN
=============
Misma estructura que el script del MLP (leer_corpus, ponderación de clases,
optimizador, ejecutar_epoca, entrenar_5_folds, modo holdout), pero cambia la
representación del texto y el modelo:

* MLP: TF-IDF disperso -> capas Linear.
* GRU: texto -> tokens -> índices -> nn.Embedding -> nn.GRU -> nn.Linear.
  Una GRU procesa el texto como secuencia, así que conserva el orden de las
  palabras (p. ej. "not good" vs "good"), algo que TF-IDF pierde.

Pipeline
--------
1. Lectura/validación del CSV y emoji.demojize (idéntico al MLP).
2. Tokenización con regex: nombres de emoji (:red_heart:), palabras y signos.
3. Vocabulario construido SOLO con el train de cada partición (sin fuga de
   datos). Índices especiales: 0=<pad>, 1=<unk>.
4. Secuencias truncadas/rellenadas a --max-len. Se usa pack_padded_sequence
   para que la GRU ignore el relleno.
5. Modelo: Embedding -> Dropout -> GRU (bidireccional) -> concatenación del
   último estado oculto de ambas direcciones -> Dropout -> Linear(3 clases).
6. Pérdida CrossEntropyLoss con pesos por frecuencia inversa de clase.
   Recorte de gradiente (clip_grad_norm_) para estabilizar la GRU.
7. Parada temprana por pérdida de validación.

Estrategias de evaluación
-------------------------
* --folds 5 (por defecto): StratifiedKFold; predicciones out-of-fold (OOF)
  agregadas; reentrenamiento final con todos los datos durante la mediana de
  las mejores épocas de los folds.
* --folds 1: holdout estratificado 65 % train / 15 % val / 20 % test; el mejor
  checkpoint por val_loss se evalúa en test.

SALIDAS: Modelo_gru/Resultados/<CSV>_5fold o <CSV>_holdout

HIPERPARÁMETROS (valores por defecto)
-------------------------------------
Datos/texto : max_vocab=30000, min_freq=2, max_len=40 tokens
Modelo      : embedding_dim=128, hidden_size=128, num_layers=1,
              bidireccional=True, dropout=0.3 (embedding y salida; entre capas
              GRU solo si num_layers>1)
Optimización: Adam, lr=0.001, weight_decay=1e-4, batch_size=64,
              grad_clip=1.0 (SGD opcional con momentum=0.9)
Entrenamiento: epochs=30, patience=5, semilla=42, balance de clases=activado
"""

import argparse
import csv
import json
import random
import re
import statistics
from collections import Counter
from pathlib import Path

import emoji
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch.nn.utils.rnn import pack_padded_sequence
from torch.utils.data import DataLoader, TensorDataset


DIR_GRU = Path(__file__).resolve().parent      # carpeta Modelo_gru
BASE = DIR_GRU.parent                          # raíz del proyecto (donde está Data/)
DIR_RESULTADOS = DIR_GRU / "Resultados"
DEFAULT_CSV = BASE / "Data" / "Tweets_preparados.csv"
CLASES = ["negative", "neutral", "positive"]
MAPA_ETIQUETAS = {nombre: indice for indice, nombre in enumerate(CLASES)}
PAD, UNK = "<pad>", "<unk>"
PAD_IDX, UNK_IDX = 0, 1
PATRON_TOKEN = re.compile(r":[a-z0-9_+\-]+:|[a-z0-9_']+|[^\w\s]")


# --------------------------------------------------------------------------
# Modelo
# --------------------------------------------------------------------------
class GRUClassifier(nn.Module):
    """Clasificador de secuencias: Embedding -> GRU -> Linear."""

    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        embedding_dim: int = 128,
        hidden_size: int = 128,
        num_layers: int = 1,
        bidirectional: bool = True,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.bidirectional = bidirectional
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=PAD_IDX)
        self.emb_dropout = nn.Dropout(dropout)
        self.gru = nn.GRU(
            input_size=embedding_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.out_dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size * (2 if bidirectional else 1), num_classes)

    def forward(self, x: torch.Tensor, longitudes: torch.Tensor) -> torch.Tensor:
        emb = self.emb_dropout(self.embedding(x))
        empaquetado = pack_padded_sequence(
            emb, longitudes.cpu(), batch_first=True, enforce_sorted=False
        )
        _, h_n = self.gru(empaquetado)  # h_n: (capas*direcciones, batch, hidden)
        if self.bidirectional:
            features = torch.cat((h_n[-2], h_n[-1]), dim=1)
        else:
            features = h_n[-1]
        return self.fc(self.out_dropout(features))


# --------------------------------------------------------------------------
# Argumentos
# --------------------------------------------------------------------------
def crear_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Entrena una GRU sobre el CSV del proyecto.")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV,
                        help="CSV con columnas text y airline_sentiment.")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--folds", type=int, default=5,
                        help="Pliegues estratificados; usa 1 para holdout 65/15/20.")
    parser.add_argument("--balance-classes", action=argparse.BooleanOptionalAction, default=True,
                        help="Pondera la pérdida por frecuencia inversa de clase.")
    # Texto
    parser.add_argument("--max-vocab", type=int, default=30000)
    parser.add_argument("--min-freq", type=int, default=2)
    parser.add_argument("--max-len", type=int, default=40)
    # Modelo
    parser.add_argument("--embedding-dim", type=int, default=128)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=1)
    parser.add_argument("--bidirectional", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dropout", type=float, default=0.3)
    # Optimización
    parser.add_argument("--optimizer", choices=("sgd", "adam"), default="adam")
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="Por defecto Modelo_gru/Resultados/<CSV>_5fold o <CSV>_holdout.")
    return parser


def argumentos(lista=None) -> argparse.Namespace:
    return crear_parser().parse_args(lista)


def construir_args(**cambios) -> argparse.Namespace:
    """Namespace con los valores por defecto, sobrescribiendo lo indicado."""
    args = crear_parser().parse_args([])
    for clave, valor in cambios.items():
        setattr(args, clave, valor)
    return args


def hiperparametros_cli(args: argparse.Namespace) -> list[str]:
    """Hiperparámetros de modelo/optimización como flags de línea de comandos."""
    return [
        "--embedding-dim", str(args.embedding_dim),
        "--hidden-size", str(args.hidden_size),
        "--num-layers", str(args.num_layers),
        "--bidirectional" if args.bidirectional else "--no-bidirectional",
        "--dropout", str(args.dropout),
        "--learning-rate", str(args.learning_rate),
        "--weight-decay", str(args.weight_decay),
    ]


# --------------------------------------------------------------------------
# Datos
# --------------------------------------------------------------------------
def leer_corpus(ruta_csv: Path) -> tuple[list[str], np.ndarray]:
    """Lee y valida el CSV, y transforma emojis a nombres reconocibles."""
    if not ruta_csv.is_absolute():
        ruta_csv = BASE / ruta_csv
    if not ruta_csv.exists():
        raise FileNotFoundError(f"No se encontró el CSV: {ruta_csv}")

    df = pd.read_csv(ruta_csv)
    faltantes = {"text", "airline_sentiment"} - set(df.columns)
    if faltantes:
        raise ValueError(
            "El CSV debe tener las columnas text y airline_sentiment. "
            f"Faltan: {sorted(faltantes)}; presentes: {list(df.columns)}"
        )
    df = df.dropna(subset=["text", "airline_sentiment"]).copy()
    df["text"] = df["text"].astype(str).str.strip()
    df["airline_sentiment"] = df["airline_sentiment"].astype(str).str.lower().str.strip()
    df = df[df["text"] != ""].reset_index(drop=True)
    desconocidas = sorted(set(df["airline_sentiment"]) - set(CLASES))
    if desconocidas:
        raise ValueError(f"Etiquetas no reconocidas: {desconocidas}")
    if df.empty:
        raise ValueError("El CSV no contiene filas con texto y etiqueta válidos.")

    textos = [emoji.demojize(t, language="en") for t in df["text"].tolist()]
    etiquetas = df["airline_sentiment"].map(MAPA_ETIQUETAS).to_numpy(dtype=np.int64)
    return textos, etiquetas


def tokenizar(texto: str) -> list[str]:
    return PATRON_TOKEN.findall(texto.lower())


def construir_vocabulario(textos: list[str], max_vocab: int, min_freq: int) -> dict[str, int]:
    """Vocabulario a partir de textos de entrenamiento únicamente."""
    contador = Counter(tok for texto in textos for tok in tokenizar(texto))
    vocab = {PAD: PAD_IDX, UNK: UNK_IDX}
    for token, freq in contador.most_common(max_vocab - len(vocab)):
        if freq < min_freq:
            break
        vocab[token] = len(vocab)
    return vocab


def codificar(textos: list[str], vocab: dict[str, int], max_len: int):
    """Devuelve (ids [N, max_len], longitudes [N]) con truncado y relleno."""
    ids = np.full((len(textos), max_len), PAD_IDX, dtype=np.int64)
    longitudes = np.ones(len(textos), dtype=np.int64)  # mínimo 1 para pack_padded
    for i, texto in enumerate(textos):
        secuencia = [vocab.get(tok, UNK_IDX) for tok in tokenizar(texto)][:max_len]
        if secuencia:
            ids[i, : len(secuencia)] = secuencia
            longitudes[i] = len(secuencia)
        else:
            ids[i, 0] = UNK_IDX
    return torch.from_numpy(ids), torch.from_numpy(longitudes)


def preparar_particion(textos_train, textos_eval, vocab_args):
    """Construye el vocabulario con train y codifica train y evaluación."""
    max_vocab, min_freq, max_len = vocab_args
    vocab = construir_vocabulario(textos_train, max_vocab, min_freq)
    return vocab, codificar(textos_train, vocab, max_len), codificar(textos_eval, vocab, max_len)


def crear_loader(ids, longitudes, y, batch_size: int, shuffle: bool, semilla: int):
    dataset = TensorDataset(ids, longitudes, torch.from_numpy(np.asarray(y)).long())
    generador = torch.Generator()
    generador.manual_seed(semilla)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      generator=generador if shuffle else None, num_workers=0)


# --------------------------------------------------------------------------
# Utilidades de entrenamiento
# --------------------------------------------------------------------------
def fijar_semillas(semilla: int) -> None:
    random.seed(semilla)
    np.random.seed(semilla)
    torch.manual_seed(semilla)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(semilla)


def crear_modelo(vocab_size: int, args: argparse.Namespace, dispositivo) -> GRUClassifier:
    return GRUClassifier(
        vocab_size=vocab_size,
        num_classes=len(CLASES),
        embedding_dim=args.embedding_dim,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        bidirectional=args.bidirectional,
        dropout=args.dropout,
    ).to(dispositivo)


def crear_optimizador(modelo: nn.Module, args: argparse.Namespace):
    if args.optimizer == "sgd":
        return torch.optim.SGD(modelo.parameters(), lr=args.learning_rate,
                               momentum=args.momentum, weight_decay=args.weight_decay)
    return torch.optim.Adam(modelo.parameters(), lr=args.learning_rate,
                            weight_decay=args.weight_decay)


def crear_ponderacion_clases(y: np.ndarray, dispositivo: torch.device) -> torch.Tensor:
    """Pesos inversamente proporcionales a la frecuencia de cada clase."""
    frecuencias = np.bincount(y, minlength=len(CLASES)).astype(np.float64)
    if np.any(frecuencias == 0):
        ausentes = [CLASES[i] for i, c in enumerate(frecuencias) if c == 0]
        raise ValueError(f"No se puede ponderar; faltan clases en entrenamiento: {ausentes}")
    pesos = len(y) / (len(CLASES) * frecuencias)
    return torch.tensor(pesos, dtype=torch.float32, device=dispositivo)


def pesos_a_dict(pesos):
    if pesos is None:
        return None
    return {CLASES[i]: float(p) for i, p in enumerate(pesos.detach().cpu())}


def ejecutar_epoca(datos, y, modelo, criterio, dispositivo, batch_size, entrenamiento,
                   semilla, optimizador=None, grad_clip=0.0):
    """Una pasada completa. datos = (ids, longitudes). Devuelve (loss, objetivos, predicciones)."""
    modelo.train(entrenamiento)
    loader = crear_loader(datos[0], datos[1], y, batch_size, entrenamiento, semilla)
    perdida_total, predicciones, objetivos = 0.0, [], []

    with torch.enable_grad() if entrenamiento else torch.no_grad():
        for ids, longitudes, etiquetas in loader:
            ids, etiquetas = ids.to(dispositivo), etiquetas.to(dispositivo)
            if entrenamiento:
                if optimizador is None:
                    raise ValueError("Se requiere optimizador durante el entrenamiento.")
                optimizador.zero_grad(set_to_none=True)

            logits = modelo(ids, longitudes)
            perdida = criterio(logits, etiquetas)

            if entrenamiento:
                perdida.backward()
                if grad_clip > 0:
                    nn.utils.clip_grad_norm_(modelo.parameters(), grad_clip)
                optimizador.step()

            perdida_total += perdida.item() * len(etiquetas)
            predicciones.extend(logits.argmax(dim=1).detach().cpu().tolist())
            objetivos.extend(etiquetas.detach().cpu().tolist())

    return perdida_total / len(y), objetivos, predicciones


def hiperparametros(args: argparse.Namespace) -> dict:
    return {
        "max_vocab": args.max_vocab, "min_freq": args.min_freq, "max_len": args.max_len,
        "embedding_dim": args.embedding_dim, "hidden_size": args.hidden_size,
        "num_layers": args.num_layers, "bidirectional": args.bidirectional,
        "dropout": args.dropout, "optimizer": args.optimizer.upper(),
        "learning_rate": args.learning_rate,
        "momentum": args.momentum if args.optimizer == "sgd" else None,
        "weight_decay": args.weight_decay, "grad_clip": args.grad_clip,
        "batch_size": args.batch_size, "epochs": args.epochs, "patience": args.patience,
        "seed": args.seed, "balance_classes": args.balance_classes,
    }


# --------------------------------------------------------------------------
# Utilidades compartidas con los scripts de búsqueda (holdout)
# --------------------------------------------------------------------------
def dividir_holdout(etiquetas: np.ndarray, semilla: int):
    """65 % entrenamiento, 15 % validación, 20 % prueba (estratificado)."""
    indices = np.arange(len(etiquetas))
    idx_tv, idx_test = train_test_split(indices, test_size=0.20, random_state=semilla,
                                        stratify=etiquetas)
    idx_train, idx_val = train_test_split(idx_tv, test_size=0.1875, random_state=semilla,
                                          stratify=etiquetas[idx_tv])
    return idx_train, idx_val, idx_test


def preparar_holdout(args, ruta_csv: Path) -> dict:
    """Lee el CSV, divide 65/15/20 y codifica. El vocabulario sale solo del train."""
    textos, etiquetas = leer_corpus(ruta_csv)
    idx_train, idx_val, idx_test = dividir_holdout(etiquetas, args.seed)
    vocab = construir_vocabulario([textos[i] for i in idx_train], args.max_vocab, args.min_freq)
    particiones = {"vocab": vocab}
    for nombre, idx in (("train", idx_train), ("val", idx_val), ("test", idx_test)):
        datos = codificar([textos[i] for i in idx], vocab, args.max_len)
        particiones[nombre] = (datos, etiquetas[idx])
    return particiones


def entrenar_candidato(args, vocab_size, datos_train, y_train, datos_val, y_val, dispositivo) -> dict:
    """Entrena una configuración con parada temprana y devuelve su mejor época."""
    fijar_semillas(args.seed)  # mismos pesos iniciales y lotes: candidatos comparables
    modelo = crear_modelo(vocab_size, args, dispositivo)
    pesos = crear_ponderacion_clases(y_train, dispositivo) if args.balance_classes else None
    criterio = nn.CrossEntropyLoss(weight=pesos)
    optimizador = crear_optimizador(modelo, args)

    mejor = {"validation_loss": float("inf"), "best_epoch": 0, "state_dict": None,
             "validation_accuracy": 0.0, "validation_macro_f1": 0.0}
    sin_mejora = 0
    for epoca in range(1, args.epochs + 1):
        ejecutar_epoca(datos_train, y_train, modelo, criterio, dispositivo, args.batch_size,
                       True, args.seed + epoca, optimizador, args.grad_clip)
        perdida_val, obj, pred = ejecutar_epoca(datos_val, y_val, modelo, criterio, dispositivo,
                                                args.batch_size, False, args.seed)
        if perdida_val < mejor["validation_loss"] - 1e-6:
            sin_mejora = 0
            mejor = {
                "validation_loss": perdida_val,
                "best_epoch": epoca,
                "validation_accuracy": float(accuracy_score(obj, pred)),
                "validation_macro_f1": float(f1_score(
                    obj, pred, labels=list(range(len(CLASES))), average="macro", zero_division=0)),
                "state_dict": {k: v.detach().cpu().clone() for k, v in modelo.state_dict().items()},
            }
        else:
            sin_mejora += 1
            if sin_mejora >= args.patience:
                break
    mejor["criterion"] = criterio
    return mejor


def evaluar_en_test(args, estado, vocab_size, datos_test, y_test, criterio, dispositivo) -> dict:
    """Evalúa un state_dict en el conjunto de prueba (usar una sola vez)."""
    modelo = crear_modelo(vocab_size, args, dispositivo)
    modelo.load_state_dict(estado)
    perdida, obj, pred = ejecutar_epoca(datos_test, y_test, modelo, criterio, dispositivo,
                                        args.batch_size, False, args.seed)
    return {
        "test_loss": perdida,
        "test_accuracy": float(accuracy_score(obj, pred)),
        "test_macro_f1": float(f1_score(
            obj, pred, labels=list(range(len(CLASES))), average="macro", zero_division=0)),
    }


# --------------------------------------------------------------------------
# Estrategia 5 folds
# --------------------------------------------------------------------------
def entrenar_5_folds(args, ruta_csv: Path, directorio_salida: Path) -> int:
    textos, etiquetas = leer_corpus(ruta_csv)
    menor_clase = min(np.bincount(etiquetas))
    if menor_clase < args.folds:
        raise ValueError(f"La clase menos frecuente tiene {menor_clase} filas; "
                         f"no alcanza para {args.folds} pliegues.")

    directorio_salida.mkdir(parents=True, exist_ok=True)
    dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    vocab_args = (args.max_vocab, args.min_freq, args.max_len)
    predicciones_oof = np.full(len(etiquetas), -1, dtype=np.int64)
    resultados_folds, epocas_optimas = [], []

    print(f"CSV: {ruta_csv}")
    print(f"Filas: {len(textos)}; folds: {args.folds}; dispositivo: {dispositivo}")

    for numero_fold, (idx_train, idx_val) in enumerate(
        skf.split(np.zeros(len(etiquetas)), etiquetas), start=1
    ):
        textos_train = [textos[i] for i in idx_train]
        textos_val = [textos[i] for i in idx_val]
        y_train, y_val = etiquetas[idx_train], etiquetas[idx_val]
        # El vocabulario se construye solo con el train del fold.
        vocab, datos_train, datos_val = preparar_particion(textos_train, textos_val, vocab_args)

        pesos_clase = crear_ponderacion_clases(y_train, dispositivo) if args.balance_classes else None
        criterio = nn.CrossEntropyLoss(weight=pesos_clase)

        semilla_fold = args.seed + numero_fold
        fijar_semillas(semilla_fold)
        modelo = crear_modelo(len(vocab), args, dispositivo)
        optimizador = crear_optimizador(modelo, args)

        mejor_perdida, mejor_epoca, sin_mejora = float("inf"), 0, 0
        mejores_objetivos = mejores_predicciones = None

        for epoca in range(1, args.epochs + 1):
            ejecutar_epoca(datos_train, y_train, modelo, criterio, dispositivo, args.batch_size,
                           True, semilla_fold + epoca, optimizador, args.grad_clip)
            perdida_val, obj_val, pred_val = ejecutar_epoca(
                datos_val, y_val, modelo, criterio, dispositivo, args.batch_size, False, semilla_fold
            )
            if perdida_val < mejor_perdida - 1e-6:
                mejor_perdida, mejor_epoca, sin_mejora = perdida_val, epoca, 0
                mejores_objetivos, mejores_predicciones = obj_val, pred_val
            else:
                sin_mejora += 1
                if sin_mejora >= args.patience:
                    break

        predicciones_oof[idx_val] = np.asarray(mejores_predicciones, dtype=np.int64)
        epocas_optimas.append(mejor_epoca)
        resultado_fold = {
            "fold": numero_fold,
            "train_rows": len(idx_train),
            "validation_rows": len(idx_val),
            "vocab_size": len(vocab),
            "class_weights": json.dumps(pesos_a_dict(pesos_clase)),
            "best_epoch": mejor_epoca,
            "validation_loss": mejor_perdida,
            "validation_accuracy": float(accuracy_score(mejores_objetivos, mejores_predicciones)),
            "validation_macro_f1": float(f1_score(
                mejores_objetivos, mejores_predicciones,
                labels=list(range(len(CLASES))), average="macro", zero_division=0)),
        }
        resultados_folds.append(resultado_fold)
        print(f"Fold {numero_fold}/{args.folds}: best_epoch={mejor_epoca}, "
              f"val_loss={mejor_perdida:.5f}, val_macro_f1={resultado_fold['validation_macro_f1']:.4f}")

    if np.any(predicciones_oof < 0):
        raise RuntimeError("No se generaron predicciones out-of-fold para todas las filas.")

    etiquetas_idx = list(range(len(CLASES)))
    reporte_oof = classification_report(etiquetas, predicciones_oof, labels=etiquetas_idx,
                                        target_names=CLASES, output_dict=True, zero_division=0)
    matriz_oof = confusion_matrix(etiquetas, predicciones_oof, labels=etiquetas_idx).tolist()
    media_loss_folds = float(np.mean([r["validation_loss"] for r in resultados_folds]))
    mediana_epocas = max(1, int(round(statistics.median(epocas_optimas))))

    # Reentrenamiento final con todas las filas durante la mediana de épocas.
    vocab_final = construir_vocabulario(textos, args.max_vocab, args.min_freq)
    datos_todo = codificar(textos, vocab_final, args.max_len)
    pesos_finales = crear_ponderacion_clases(etiquetas, dispositivo) if args.balance_classes else None
    criterio_final = nn.CrossEntropyLoss(weight=pesos_finales)
    semilla_final = args.seed + 1000
    fijar_semillas(semilla_final)
    modelo_final = crear_modelo(len(vocab_final), args, dispositivo)
    optimizador_final = crear_optimizador(modelo_final, args)
    for epoca in range(1, mediana_epocas + 1):
        perdida_final, _, _ = ejecutar_epoca(
            datos_todo, etiquetas, modelo_final, criterio_final, dispositivo, args.batch_size,
            True, semilla_final + epoca, optimizador_final, args.grad_clip)
        print(f"Reentrenamiento completo {epoca}/{mediana_epocas}: loss={perdida_final:.5f}")

    joblib.dump(vocab_final, directorio_salida / "vocabulario.joblib")
    torch.save({
        "model_state_dict": modelo_final.state_dict(),
        "vocab_size": len(vocab_final),
        "classes": CLASES,
        "hyperparameters": hiperparametros(args),
        "class_weights": pesos_a_dict(pesos_finales),
        "refit_epochs": mediana_epocas,
        "dataset": str(ruta_csv.resolve()),
    }, directorio_salida / "gru_5fold_refit.pt")

    with (directorio_salida / "resultados_folds.csv").open("w", encoding="utf-8-sig", newline="") as f:
        escritor = csv.DictWriter(f, fieldnames=list(resultados_folds[0]))
        escritor.writeheader()
        escritor.writerows(resultados_folds)
    with (directorio_salida / "predicciones_oof.csv").open("w", encoding="utf-8-sig", newline="") as f:
        escritor = csv.DictWriter(f, fieldnames=["airline_sentiment_real", "airline_sentiment_predicho"])
        escritor.writeheader()
        escritor.writerows(
            {"airline_sentiment_real": CLASES[int(r)], "airline_sentiment_predicho": CLASES[int(p)]}
            for r, p in zip(etiquetas, predicciones_oof))

    resultados = {
        "dataset": str(ruta_csv.resolve()),
        "model": "GRU",
        "evaluation": "stratified_5_fold_oof",
        "folds": args.folds,
        "class_weighting": "inverse_frequency_balanced" if args.balance_classes else "disabled",
        "final_class_weights": pesos_a_dict(pesos_finales),
        "rows": len(etiquetas),
        "hyperparameters": hiperparametros(args),
        "fold_results": resultados_folds,
        "mean_fold_validation_loss": media_loss_folds,
        "median_best_epoch": mediana_epocas,
        "oof_classification_report": reporte_oof,
        "oof_confusion_matrix": matriz_oof,
        "refit_training_loss": perdida_final,
        "model_checkpoint": "gru_5fold_refit.pt",
        "vocabulary": "vocabulario.joblib",
    }
    (directorio_salida / "resultados.json").write_text(
        json.dumps(resultados, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\nPérdida media de validación ({args.folds} folds): {media_loss_folds:.5f}")
    print(f"Mediana de épocas para reentrenamiento: {mediana_epocas}")
    print("Métricas OOF agregadas:")
    print(classification_report(etiquetas, predicciones_oof, labels=etiquetas_idx,
                                target_names=CLASES, zero_division=0))
    print(f"Matriz de confusión OOF: {matriz_oof}")
    print(f"Modelo final y métricas guardados en: {directorio_salida}")
    return 0


# --------------------------------------------------------------------------
# Estrategia holdout (1 fold)
# --------------------------------------------------------------------------
def entrenar_holdout(args, ruta_csv: Path, directorio_salida: Path) -> int:
    textos, etiquetas = leer_corpus(ruta_csv)
    directorio_salida.mkdir(parents=True, exist_ok=True)
    idx_train, idx_val, idx_test = dividir_holdout(etiquetas, args.seed)

    textos_train = [textos[i] for i in idx_train]
    vocab = construir_vocabulario(textos_train, args.max_vocab, args.min_freq)
    datos_train = codificar(textos_train, vocab, args.max_len)
    datos_val = codificar([textos[i] for i in idx_val], vocab, args.max_len)
    datos_test = codificar([textos[i] for i in idx_test], vocab, args.max_len)
    y_train, y_val, y_test = etiquetas[idx_train], etiquetas[idx_val], etiquetas[idx_test]
    joblib.dump(vocab, directorio_salida / "vocabulario.joblib")

    dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fijar_semillas(args.seed)
    modelo = crear_modelo(len(vocab), args, dispositivo)
    pesos_clase = crear_ponderacion_clases(y_train, dispositivo) if args.balance_classes else None
    criterio = nn.CrossEntropyLoss(weight=pesos_clase)
    optimizador = crear_optimizador(modelo, args)

    ruta_checkpoint = directorio_salida / "gru_mejor_validacion.pt"
    mejor_perdida_val, mejor_epoca, sin_mejora = float("inf"), 0, 0

    print(f"CSV: {ruta_csv}")
    print(f"Filas: train={len(y_train)}, val={len(y_val)}, test={len(y_test)}")
    print(f"Vocabulario: {len(vocab)}; dispositivo: {dispositivo}")

    for epoca in range(1, args.epochs + 1):
        perdida_train, _, _ = ejecutar_epoca(datos_train, y_train, modelo, criterio, dispositivo,
                                             args.batch_size, True, args.seed + epoca,
                                             optimizador, args.grad_clip)
        perdida_val, _, _ = ejecutar_epoca(datos_val, y_val, modelo, criterio, dispositivo,
                                           args.batch_size, False, args.seed)
        print(f"Época {epoca:02d}: train_loss={perdida_train:.4f}, val_loss={perdida_val:.4f}")

        if perdida_val < mejor_perdida_val - 1e-6:
            mejor_perdida_val, mejor_epoca, sin_mejora = perdida_val, epoca, 0
            torch.save({
                "model_state_dict": modelo.state_dict(),
                "vocab_size": len(vocab),
                "classes": CLASES,
                "best_epoch": mejor_epoca,
                "best_validation_loss": mejor_perdida_val,
                "hyperparameters": hiperparametros(args),
                "class_weights": pesos_a_dict(pesos_clase),
                "dataset": str(ruta_csv.resolve()),
            }, ruta_checkpoint)
        else:
            sin_mejora += 1
            if sin_mejora >= args.patience:
                print(f"Parada temprana: sin mejora de validación por {args.patience} épocas.")
                break

    checkpoint = torch.load(ruta_checkpoint, map_location=dispositivo, weights_only=True)
    modelo.load_state_dict(checkpoint["model_state_dict"])
    perdida_test, obj_test, pred_test = ejecutar_epoca(
        datos_test, y_test, modelo, criterio, dispositivo, args.batch_size, False, args.seed)
    etiquetas_idx = list(range(len(CLASES)))
    reporte = classification_report(obj_test, pred_test, labels=etiquetas_idx,
                                    target_names=CLASES, output_dict=True, zero_division=0)
    matriz = confusion_matrix(obj_test, pred_test, labels=etiquetas_idx).tolist()

    metadatos = {
        "dataset": str(ruta_csv.resolve()),
        "model": "GRU",
        "clases": CLASES,
        "proporciones": {"train": 0.65, "validation": 0.15, "test": 0.20},
        "filas": {"train": len(y_train), "validation": len(y_val), "test": len(y_test)},
        "vocab_size": len(vocab),
        "hyperparameters": hiperparametros(args),
        "demojize": "emoji.demojize(language='en')",
        "best_epoch": mejor_epoca,
        "best_validation_loss": mejor_perdida_val,
        "class_weighting": "inverse_frequency_balanced" if args.balance_classes else "disabled",
        "class_weights": pesos_a_dict(pesos_clase),
        "test_loss": perdida_test,
        "test_report": reporte,
        "test_confusion_matrix": matriz,
        "model_checkpoint": ruta_checkpoint.name,
        "vocabulary": "vocabulario.joblib",
    }
    (directorio_salida / "resultados.json").write_text(
        json.dumps(metadatos, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Mejor época: {mejor_epoca} (val_loss={mejor_perdida_val:.4f})")
    print(f"test_loss={perdida_test:.4f}")
    print(classification_report(obj_test, pred_test, labels=etiquetas_idx,
                                target_names=CLASES, zero_division=0))
    print(f"Matriz de confusión (filas=real, columnas=predicción): {matriz}")
    print(f"Artefactos guardados en: {directorio_salida}")
    return 0


# --------------------------------------------------------------------------
def main() -> int:
    args = argumentos()
    if (
        args.folds < 1 or args.epochs < 1 or args.batch_size < 1 or args.patience < 1
        or args.max_vocab < 3 or args.min_freq < 1 or args.max_len < 1
        or args.embedding_dim < 1 or args.hidden_size < 1 or args.num_layers < 1
        or not 0 <= args.dropout < 1 or args.learning_rate <= 0
        or not 0 <= args.momentum < 1 or args.grad_clip < 0
    ):
        raise ValueError("Verifica los hiperparámetros: alguno está fuera de rango.")

    fijar_semillas(args.seed)
    ruta_csv = args.csv if args.csv.is_absolute() else BASE / args.csv
    sufijo = "_5fold" if args.folds >= 2 else "_holdout"
    directorio_salida = args.output_dir or (DIR_RESULTADOS / f"{ruta_csv.stem}{sufijo}")
    if not directorio_salida.is_absolute():
        directorio_salida = BASE / directorio_salida

    if args.folds >= 2:
        return entrenar_5_folds(args, ruta_csv, directorio_salida)
    return entrenar_holdout(args, ruta_csv, directorio_salida)


if __name__ == "__main__":
    raise SystemExit(main())
