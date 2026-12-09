"""Entrena y evalúa un MLP sobre uno de los CSV preparados del proyecto."""

import argparse
import csv
import json
import random
import statistics
from pathlib import Path

import emoji
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch.utils.data import DataLoader, TensorDataset


BASE = Path(__file__).parent
DEFAULT_CSV = BASE / "Data" / "Tweets_preparados.csv"
CLASES = ["negative", "neutral", "positive"]
MAPA_ETIQUETAS = {nombre: indice for indice, nombre in enumerate(CLASES)}


class MLP(nn.Module):
    """Perceptrón multicapa para vectores TF-IDF densificados por lote."""

    def __init__(
        self,
        input_size: int,
        num_classes: int,
        hidden_layers: tuple[int, ...] = (256, 64),
    ) -> None:
        super().__init__()
        capas: list[nn.Module] = []
        entrada = input_size
        for indice, neuronas in enumerate(hidden_layers):
            capas.extend(
                [
                    nn.Linear(entrada, neuronas),
                    nn.ReLU(),
                    nn.Dropout(0.3 if indice == 0 else 0.2),
                ]
            )
            entrada = neuronas
        capas.append(nn.Linear(entrada, num_classes))
        self.network = nn.Sequential(*capas)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


def argumentos() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Entrena el MLP sobre el conjunto base o una etapa de limpieza."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=DEFAULT_CSV,
        help="CSV con columnas text y airline_sentiment (por defecto, Tweets_preparados.csv).",
    )
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-features", type=int, default=30000)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--folds",
        type=int,
        default=5,
        help="Número de pliegues estratificados; usa 1 para el modo holdout legado.",
    )
    parser.add_argument(
        "--balance-classes",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Pondera la pérdida por frecuencia inversa de clase (usa --no-balance-classes para desactivarlo).",
    )
    parser.add_argument("--hidden-layers", default="128")
    parser.add_argument("--optimizer", choices=("sgd", "adam"), default="adam")
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directorio de resultados; por defecto, Modelos/<CSV>_5fold (o <CSV>_holdout con --folds 1).",
    )
    return parser.parse_args()


def preparar_datos(ruta_csv: Path, semilla: int, max_features: int):
    if not ruta_csv.is_absolute():
        ruta_csv = BASE / ruta_csv
    if not ruta_csv.exists():
        raise FileNotFoundError(f"No se encontró el CSV: {ruta_csv}")

    df = pd.read_csv(ruta_csv)
    columnas_requeridas = {"text", "airline_sentiment"}
    faltantes = columnas_requeridas - set(df.columns)
    if faltantes:
        raise ValueError(
            "El CSV debe tener las columnas text y airline_sentiment. "
            f"Faltan: {sorted(faltantes)}; presentes: {list(df.columns)}"
        )

    df = df.dropna(subset=["text", "airline_sentiment"]).copy()
    df["text"] = df["text"].astype(str).str.strip()
    df["airline_sentiment"] = df["airline_sentiment"].astype(str).str.lower().str.strip()
    df = df[df["text"] != ""].reset_index(drop=True)

    etiquetas_desconocidas = sorted(set(df["airline_sentiment"]) - set(CLASES))
    if etiquetas_desconocidas:
        raise ValueError(f"Etiquetas no reconocidas: {etiquetas_desconocidas}")
    if df.empty:
        raise ValueError("El CSV no contiene filas con texto y etiqueta válidos.")

    # emoji.demojize transforma, por ejemplo, ❤️ en :red_heart:. El vectorizador
    # convierte el nombre en un token léxico, para que el MLP pueda aprenderlo.
    textos = [emoji.demojize(texto, language="en") for texto in df["text"].tolist()]
    y = df["airline_sentiment"].map(MAPA_ETIQUETAS).to_numpy(dtype=np.int64)
    indices = np.arange(len(df))

    # Particiones estratificadas: 65 % entrenamiento, 15 % validación y 20 % prueba.
    indices_train_val, indices_test = train_test_split(
        indices,
        test_size=0.20,
        random_state=semilla,
        stratify=y,
    )
    indices_train, indices_val = train_test_split(
        indices_train_val,
        test_size=0.1875,
        random_state=semilla,
        stratify=y[indices_train_val],
    )

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=max_features,
        min_df=2,
        sublinear_tf=True,
        dtype=np.float32,
    )
    X_train = vectorizer.fit_transform([textos[i] for i in indices_train]).tocsr()
    X_val = vectorizer.transform([textos[i] for i in indices_val]).tocsr()
    X_test = vectorizer.transform([textos[i] for i in indices_test]).tocsr()

    particiones = {
        "train": (X_train, y[indices_train]),
        "val": (X_val, y[indices_val]),
        "test": (X_test, y[indices_test]),
    }
    for nombre, (matriz, _) in particiones.items():
        if not sparse.issparse(matriz):
            raise TypeError(f"La matriz {nombre} debería permanecer dispersa.")

    return particiones, vectorizer


def loader_indices(y: np.ndarray, batch_size: int, shuffle: bool, semilla: int):
    dataset = TensorDataset(
        torch.arange(len(y), dtype=torch.long),
        torch.from_numpy(y.copy()).long(),
    )
    generador = torch.Generator()
    generador.manual_seed(semilla)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generador if shuffle else None,
        num_workers=0,
    )


def leer_corpus(ruta_csv: Path) -> tuple[list[str], np.ndarray]:
    """Lee y valida el CSV, y transforma emojis a nombres reconocibles."""
    if not ruta_csv.is_absolute():
        ruta_csv = BASE / ruta_csv
    if not ruta_csv.exists():
        raise FileNotFoundError(f"No se encontró el CSV: {ruta_csv}")

    df = pd.read_csv(ruta_csv)
    columnas_requeridas = {"text", "airline_sentiment"}
    faltantes = columnas_requeridas - set(df.columns)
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

    textos = [emoji.demojize(texto, language="en") for texto in df["text"].tolist()]
    etiquetas = df["airline_sentiment"].map(MAPA_ETIQUETAS).to_numpy(dtype=np.int64)
    return textos, etiquetas


def crear_optimizador(modelo: MLP, args: argparse.Namespace):
    if args.optimizer == "sgd":
        return torch.optim.SGD(
            modelo.parameters(),
            lr=args.learning_rate,
            momentum=args.momentum,
            weight_decay=1e-4,
        )
    return torch.optim.Adam(
        modelo.parameters(), lr=args.learning_rate, weight_decay=1e-4
    )


def crear_ponderacion_clases(y: np.ndarray, dispositivo: torch.device) -> torch.Tensor:
    """Calcula pesos inversamente proporcionales a la frecuencia de cada clase."""
    frecuencias = np.bincount(y, minlength=len(CLASES)).astype(np.float64)
    if np.any(frecuencias == 0):
        ausentes = [CLASES[i] for i, cantidad in enumerate(frecuencias) if cantidad == 0]
        raise ValueError(f"No se puede ponderar; faltan clases en entrenamiento: {ausentes}")
    pesos = len(y) / (len(CLASES) * frecuencias)
    return torch.tensor(pesos, dtype=torch.float32, device=dispositivo)


def entrenar_5_folds(
    args: argparse.Namespace,
    hidden_layers: tuple[int, ...],
    ruta_csv: Path,
    directorio_salida: Path,
) -> int:
    textos, etiquetas = leer_corpus(ruta_csv)
    menor_clase = min(np.bincount(etiquetas))
    if menor_clase < args.folds:
        raise ValueError(
            f"La clase menos frecuente tiene {menor_clase} filas; "
            f"no alcanza para {args.folds} pliegues."
        )

    directorio_salida.mkdir(parents=True, exist_ok=True)
    dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    predicciones_oof = np.full(len(etiquetas), -1, dtype=np.int64)
    resultados_folds = []
    epocas_optimas = []

    print(f"CSV: {ruta_csv}")
    print(f"Filas: {len(textos)}; folds: {args.folds}; dispositivo: {dispositivo}")
    print(f"Arquitectura: {list(hidden_layers)}; optimizador: {args.optimizer}")

    for numero_fold, (indices_train, indices_val) in enumerate(
        skf.split(np.zeros(len(etiquetas)), etiquetas), start=1
    ):
        # El vocabulario y los IDF se ajustan desde cero solo con el train de este fold.
        vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=args.max_features,
            min_df=2,
            sublinear_tf=True,
            dtype=np.float32,
        )
        X_train = vectorizer.fit_transform([textos[i] for i in indices_train]).tocsr()
        X_val = vectorizer.transform([textos[i] for i in indices_val]).tocsr()
        y_train = etiquetas[indices_train]
        y_val = etiquetas[indices_val]
        pesos_clase = (
            crear_ponderacion_clases(y_train, dispositivo)
            if args.balance_classes
            else None
        )
        criterio = nn.CrossEntropyLoss(weight=pesos_clase)

        semilla_fold = args.seed + numero_fold
        random.seed(semilla_fold)
        np.random.seed(semilla_fold)
        torch.manual_seed(semilla_fold)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(semilla_fold)

        modelo = MLP(
            input_size=X_train.shape[1],
            num_classes=len(CLASES),
            hidden_layers=hidden_layers,
        ).to(dispositivo)
        optimizador = crear_optimizador(modelo, args)
        mejor_perdida = float("inf")
        mejor_epoca = 0
        epocas_sin_mejora = 0
        mejor_estado = None
        mejores_objetivos = None
        mejores_predicciones = None

        for epoca in range(1, args.epochs + 1):
            ejecutar_epoca(
                X_train,
                y_train,
                modelo,
                criterio,
                dispositivo,
                args.batch_size,
                True,
                semilla_fold + epoca,
                optimizador,
            )
            perdida_val, objetivos_val, predicciones_val = ejecutar_epoca(
                X_val,
                y_val,
                modelo,
                criterio,
                dispositivo,
                args.batch_size,
                False,
                semilla_fold,
            )
            if perdida_val < mejor_perdida - 1e-6:
                mejor_perdida = perdida_val
                mejor_epoca = epoca
                epocas_sin_mejora = 0
                mejor_estado = {
                    nombre: tensor.detach().cpu().clone()
                    for nombre, tensor in modelo.state_dict().items()
                }
                mejores_objetivos = objetivos_val
                mejores_predicciones = predicciones_val
            else:
                epocas_sin_mejora += 1
                if epocas_sin_mejora >= args.patience:
                    break

        predicciones_oof[indices_val] = np.asarray(mejores_predicciones, dtype=np.int64)
        epocas_optimas.append(mejor_epoca)
        resultado_fold = {
            "fold": numero_fold,
            "train_rows": len(indices_train),
            "validation_rows": len(indices_val),
            "features": X_train.shape[1],
            "class_weights": json.dumps(
                {CLASES[i]: float(peso) for i, peso in enumerate(pesos_clase.cpu())}
                if pesos_clase is not None
                else None
            ),
            "best_epoch": mejor_epoca,
            "validation_loss": mejor_perdida,
            "validation_accuracy": float(
                accuracy_score(mejores_objetivos, mejores_predicciones)
            ),
            "validation_macro_f1": float(
                f1_score(
                    mejores_objetivos,
                    mejores_predicciones,
                    labels=list(range(len(CLASES))),
                    average="macro",
                    zero_division=0,
                )
            ),
        }
        resultados_folds.append(resultado_fold)
        print(
            f"Fold {numero_fold}/{args.folds}: best_epoch={mejor_epoca}, "
            f"val_loss={mejor_perdida:.5f}, "
            f"val_macro_f1={resultado_fold['validation_macro_f1']:.4f}"
        )

    if np.any(predicciones_oof < 0):
        raise RuntimeError("No se generaron predicciones out-of-fold para todas las filas.")

    # Métricas OOF agregadas: cada fila se predice con un modelo que no la vio.
    reporte_oof = classification_report(
        etiquetas,
        predicciones_oof,
        labels=list(range(len(CLASES))),
        target_names=CLASES,
        output_dict=True,
        zero_division=0,
    )
    matriz_oof = confusion_matrix(
        etiquetas, predicciones_oof, labels=list(range(len(CLASES)))
    ).tolist()
    media_loss_folds = float(np.mean([r["validation_loss"] for r in resultados_folds]))
    mediana_epocas = max(1, int(round(statistics.median(epocas_optimas))))

    # Reajusta el vectorizador y la red con todas las filas. La duración se fija
    # con la mediana de las épocas seleccionadas en los folds, sin usar una prueba aparte.
    vectorizer_final = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=args.max_features,
        min_df=2,
        sublinear_tf=True,
        dtype=np.float32,
    )
    X_todo = vectorizer_final.fit_transform(textos).tocsr()
    pesos_finales = (
        crear_ponderacion_clases(etiquetas, dispositivo)
        if args.balance_classes
        else None
    )
    criterio_final = nn.CrossEntropyLoss(weight=pesos_finales)
    semilla_final = args.seed + 1000
    random.seed(semilla_final)
    np.random.seed(semilla_final)
    torch.manual_seed(semilla_final)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(semilla_final)
    modelo_final = MLP(
        input_size=X_todo.shape[1],
        num_classes=len(CLASES),
        hidden_layers=hidden_layers,
    ).to(dispositivo)
    optimizador_final = crear_optimizador(modelo_final, args)
    y_todo = etiquetas
    for epoca in range(1, mediana_epocas + 1):
        perdida_final, _, _ = ejecutar_epoca(
            X_todo,
            y_todo,
            modelo_final,
            criterio_final,
            dispositivo,
            args.batch_size,
            True,
            semilla_final + epoca,
            optimizador_final,
        )
        print(f"Reentrenamiento completo {epoca}/{mediana_epocas}: loss={perdida_final:.5f}")

    joblib.dump(vectorizer_final, directorio_salida / "tfidf_vectorizer.joblib")
    torch.save(
        {
            "model_state_dict": modelo_final.state_dict(),
            "input_size": X_todo.shape[1],
            "num_classes": len(CLASES),
            "classes": CLASES,
            "hidden_layers": list(hidden_layers),
            "optimizer": args.optimizer.upper(),
            "learning_rate": args.learning_rate,
            "momentum": args.momentum if args.optimizer == "sgd" else None,
            "folds": args.folds,
            "class_weights": {
                CLASES[i]: float(peso) for i, peso in enumerate(pesos_finales.cpu())
            } if pesos_finales is not None else None,
            "refit_epochs": mediana_epocas,
            "dataset": str(ruta_csv.resolve()),
            "seed": args.seed,
        },
        directorio_salida / "mlp_5fold_refit.pt",
    )

    with (directorio_salida / "resultados_folds.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=list(resultados_folds[0]))
        escritor.writeheader()
        escritor.writerows(resultados_folds)
    with (directorio_salida / "predicciones_oof.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as archivo:
        escritor = csv.DictWriter(
            archivo, fieldnames=["airline_sentiment_real", "airline_sentiment_predicho"]
        )
        escritor.writeheader()
        escritor.writerows(
            {
                "airline_sentiment_real": CLASES[int(real)],
                "airline_sentiment_predicho": CLASES[int(predicho)],
            }
            for real, predicho in zip(etiquetas, predicciones_oof)
        )

    resultados = {
        "dataset": str(ruta_csv.resolve()),
        "evaluation": "stratified_5_fold_oof",
        "folds": args.folds,
        "class_weighting": "inverse_frequency_balanced" if args.balance_classes else "disabled",
        "final_class_weights": {
            CLASES[i]: float(peso) for i, peso in enumerate(pesos_finales.cpu())
        } if pesos_finales is not None else None,
        "rows": len(etiquetas),
        "architecture": list(hidden_layers),
        "optimizer": args.optimizer.upper(),
        "learning_rate": args.learning_rate,
        "momentum": args.momentum if args.optimizer == "sgd" else None,
        "seed": args.seed,
        "fold_results": resultados_folds,
        "mean_fold_validation_loss": media_loss_folds,
        "median_best_epoch": mediana_epocas,
        "oof_classification_report": reporte_oof,
        "oof_confusion_matrix": matriz_oof,
        "refit_training_loss": perdida_final,
        "model_checkpoint": "mlp_5fold_refit.pt",
        "vectorizer": "tfidf_vectorizer.joblib",
    }
    (directorio_salida / "resultados.json").write_text(
        json.dumps(resultados, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nPérdida media de validación ({args.folds} folds): {media_loss_folds:.5f}")
    print(f"Mediana de épocas para reentrenamiento: {mediana_epocas}")
    print("Métricas OOF agregadas:")
    print(
        classification_report(
            etiquetas,
            predicciones_oof,
            labels=list(range(len(CLASES))),
            target_names=CLASES,
            zero_division=0,
        )
    )
    print(f"Matriz de confusión OOF: {matriz_oof}")
    print(f"Modelo final y métricas guardados en: {directorio_salida}")
    return 0


def ejecutar_epoca(
    matriz,
    y: np.ndarray,
    modelo: MLP,
    criterio: nn.Module,
    dispositivo: torch.device,
    batch_size: int,
    entrenamiento: bool,
    semilla: int,
    optimizador: torch.optim.Optimizer | None = None,
) -> tuple[float, list[int], list[int]]:
    modelo.train(entrenamiento)
    loader = loader_indices(y, batch_size, entrenamiento, semilla)
    perdida_total = 0.0
    predicciones = []
    objetivos = []

    contexto = torch.enable_grad() if entrenamiento else torch.no_grad()
    with contexto:
        for indices_lote, etiquetas_lote in loader:
            # Solo se densifica el lote actual, no la matriz TF-IDF completa.
            filas = matriz[indices_lote.numpy()].toarray()
            entradas = torch.from_numpy(filas).to(device=dispositivo, dtype=torch.float32)
            etiquetas_lote = etiquetas_lote.to(dispositivo)

            if entrenamiento:
                if optimizador is None:
                    raise ValueError("Se requiere optimizador durante el entrenamiento.")
                optimizador.zero_grad(set_to_none=True)

            logits = modelo(entradas)
            perdida = criterio(logits, etiquetas_lote)

            if entrenamiento:
                perdida.backward()
                optimizador.step()

            cantidad = len(etiquetas_lote)
            perdida_total += perdida.item() * cantidad
            predicciones.extend(logits.argmax(dim=1).detach().cpu().tolist())
            objetivos.extend(etiquetas_lote.detach().cpu().tolist())

    return perdida_total / len(y), objetivos, predicciones


def main() -> int:
    args = argumentos()
    try:
        hidden_layers = tuple(int(valor.strip()) for valor in args.hidden_layers.split(","))
    except ValueError as error:
        raise ValueError("--hidden-layers debe ser una lista como 256,64.") from error
    if not hidden_layers or any(valor < 1 for valor in hidden_layers):
        raise ValueError("Cada capa oculta debe tener al menos una neurona.")
    if (
        args.folds < 1
        or
        args.epochs < 1
        or args.batch_size < 1
        or args.patience < 1
        or args.max_features < 1
        or args.learning_rate <= 0
        or not 0 <= args.momentum < 1
    ):
        raise ValueError("Verifica epochs, batch-size, patience, max-features, lr y momentum.")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    ruta_csv = args.csv if args.csv.is_absolute() else BASE / args.csv
    sufijo_salida = "_5fold" if args.folds >= 2 else "_holdout"
    directorio_salida = args.output_dir or (
        BASE / "Modelos" / f"{ruta_csv.stem}{sufijo_salida}"
    )
    if not directorio_salida.is_absolute():
        directorio_salida = BASE / directorio_salida
    directorio_salida.mkdir(parents=True, exist_ok=True)

    if args.folds >= 2:
        return entrenar_5_folds(args, hidden_layers, ruta_csv, directorio_salida)

    particiones, vectorizer = preparar_datos(ruta_csv, args.seed, args.max_features)
    joblib.dump(vectorizer, directorio_salida / "tfidf_vectorizer.joblib")

    X_train, y_train = particiones["train"]
    X_val, y_val = particiones["val"]
    X_test, y_test = particiones["test"]
    dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    modelo = MLP(
        input_size=X_train.shape[1],
        num_classes=len(CLASES),
        hidden_layers=hidden_layers,
    ).to(dispositivo)
    pesos_clase = (
        crear_ponderacion_clases(y_train, dispositivo)
        if args.balance_classes
        else None
    )
    criterio = nn.CrossEntropyLoss(weight=pesos_clase)
    if args.optimizer == "sgd":
        optimizador = torch.optim.SGD(
            modelo.parameters(),
            lr=args.learning_rate,
            momentum=args.momentum,
            weight_decay=1e-4,
        )
    else:
        optimizador = torch.optim.Adam(
            modelo.parameters(), lr=args.learning_rate, weight_decay=1e-4
        )

    ruta_checkpoint = directorio_salida / "mlp_mejor_validacion.pt"
    mejor_perdida_val = float("inf")
    mejor_epoca = 0
    epocas_sin_mejora = 0

    print(f"CSV: {ruta_csv}")
    print(f"Filas: train={len(y_train)}, val={len(y_val)}, test={len(y_test)}")
    print(f"Características TF-IDF: {X_train.shape[1]}")
    print(f"Dispositivo: {dispositivo}")

    for epoca in range(1, args.epochs + 1):
        perdida_train, _, _ = ejecutar_epoca(
            X_train,
            y_train,
            modelo,
            criterio,
            dispositivo,
            args.batch_size,
            True,
            args.seed + epoca,
            optimizador,
        )
        perdida_val, _, _ = ejecutar_epoca(
            X_val,
            y_val,
            modelo,
            criterio,
            dispositivo,
            args.batch_size,
            False,
            args.seed,
        )

        print(
            f"Época {epoca:02d}: train_loss={perdida_train:.4f}, "
            f"val_loss={perdida_val:.4f}"
        )

        if perdida_val < mejor_perdida_val - 1e-6:
            mejor_perdida_val = perdida_val
            mejor_epoca = epoca
            epocas_sin_mejora = 0
            torch.save(
                {
                    "model_state_dict": modelo.state_dict(),
                    "input_size": X_train.shape[1],
                    "num_classes": len(CLASES),
                    "classes": CLASES,
                    "best_epoch": mejor_epoca,
                    "best_validation_loss": mejor_perdida_val,
                    "dataset": str(ruta_csv.resolve()),
                    "seed": args.seed,
                    "architecture": {
                        "hidden_layers": list(hidden_layers),
                        "activation": "ReLU",
                        "dropout": [0.3] + [0.2] * (len(hidden_layers) - 1),
                        "loss": "CrossEntropyLoss",
                        "optimizer": args.optimizer,
                        "learning_rate": args.learning_rate,
                        "momentum": args.momentum if args.optimizer == "sgd" else None,
                        "weight_decay": 1e-4,
                    },
                    "class_weights": {
                        CLASES[i]: float(peso)
                        for i, peso in enumerate(pesos_clase.detach().cpu())
                    } if pesos_clase is not None else None,
                },
                ruta_checkpoint,
            )
        else:
            epocas_sin_mejora += 1
            if epocas_sin_mejora >= args.patience:
                print(f"Parada temprana: sin mejora de validación por {args.patience} épocas.")
                break

    checkpoint = torch.load(ruta_checkpoint, map_location=dispositivo, weights_only=True)
    modelo.load_state_dict(checkpoint["model_state_dict"])
    perdida_test, objetivos_test, predicciones_test = ejecutar_epoca(
        X_test,
        y_test,
        modelo,
        criterio,
        dispositivo,
        args.batch_size,
        False,
        args.seed,
    )
    reporte = classification_report(
        objetivos_test,
        predicciones_test,
        labels=list(range(len(CLASES))),
        target_names=CLASES,
        output_dict=True,
        zero_division=0,
    )
    matriz_confusion = confusion_matrix(
        objetivos_test, predicciones_test, labels=list(range(len(CLASES)))
    ).tolist()

    metadatos = {
        "dataset": str(ruta_csv.resolve()),
        "clases": CLASES,
        "semilla": args.seed,
        "proporciones": {"train": 0.65, "validation": 0.15, "test": 0.20},
        "filas": {"train": len(y_train), "validation": len(y_val), "test": len(y_test)},
        "features_tfidf": X_train.shape[1],
        "demojize": "emoji.demojize(language='en')",
        "best_epoch": mejor_epoca,
        "best_validation_loss": mejor_perdida_val,
        "class_weighting": "inverse_frequency_balanced" if args.balance_classes else "disabled",
        "class_weights": {
            CLASES[i]: float(peso)
            for i, peso in enumerate(pesos_clase.detach().cpu())
        } if pesos_clase is not None else None,
        "test_loss": perdida_test,
        "test_report": reporte,
        "test_confusion_matrix": matriz_confusion,
        "model_checkpoint": ruta_checkpoint.name,
        "vectorizer": "tfidf_vectorizer.joblib",
    }
    (directorio_salida / "resultados.json").write_text(
        json.dumps(metadatos, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"Mejor época: {mejor_epoca} (val_loss={mejor_perdida_val:.4f})")
    print(f"test_loss={perdida_test:.4f}")
    print(classification_report(
        objetivos_test,
        predicciones_test,
        labels=list(range(len(CLASES))),
        target_names=CLASES,
        zero_division=0,
    ))
    print(f"Matriz de confusión (filas=real, columnas=predicción): {matriz_confusion}")
    print(f"Artefactos guardados en: {directorio_salida}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
