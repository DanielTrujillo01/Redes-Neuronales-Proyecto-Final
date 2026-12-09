"""Búsqueda iterativa de capas y neuronas con SGD y validación balanceada."""

import argparse
import csv
import json
import random
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score

from entrenar_mlp import (
    BASE,
    CLASES,
    MLP,
    ejecutar_epoca,
    preparar_datos,
)


CSV_BALANCEADO = BASE / "Data" / "Experimentos_limpieza" / "01_sin_urls_con_emojis.csv"
DIR_SALIDA = BASE / "Modelos" / "busqueda_sgd_balanceado"


def argumentos() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Selecciona profundidad y anchura del MLP usando validación."
    )
    parser.add_argument("--csv", type=Path, default=CSV_BALANCEADO)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-features", type=int, default=30000)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def vecinos(arquitectura: tuple[int, ...]) -> set[tuple[int, ...]]:
    opciones = set()
    profundidad = len(arquitectura)

    # Ajusta el ancho de cada capa, una por vez, para identificar cuál cambio
    # disminuye la pérdida de validación.
    for indice, neuronas in enumerate(arquitectura):
        for nuevo_ancho in {max(32, neuronas // 2), min(512, neuronas * 2)}:
            if nuevo_ancho != neuronas:
                propuesta = list(arquitectura)
                propuesta[indice] = nuevo_ancho
                opciones.add(tuple(propuesta))

    if profundidad > 1:
        opciones.add(arquitectura[:-1])
    if profundidad < 3:
        opciones.add(arquitectura + (max(32, arquitectura[-1] // 2),))

    opciones.discard(arquitectura)
    return opciones


def entrenar_candidato(
    arquitectura: tuple[int, ...],
    X_train,
    y_train: np.ndarray,
    X_val,
    y_val: np.ndarray,
    dispositivo: torch.device,
    args: argparse.Namespace,
) -> dict:
    # Restablecer la semilla hace comparables la inicialización y los lotes.
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    modelo = MLP(
        input_size=X_train.shape[1],
        num_classes=len(CLASES),
        hidden_layers=arquitectura,
    ).to(dispositivo)
    criterio = nn.CrossEntropyLoss()
    optimizador = torch.optim.SGD(
        modelo.parameters(),
        lr=args.learning_rate,
        momentum=args.momentum,
        weight_decay=1e-4,
    )

    mejor_perdida = float("inf")
    mejor_epoca = 0
    sin_mejora = 0
    mejor_estado = None

    for epoca in range(1, args.epochs + 1):
        ejecutar_epoca(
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
        perdida_val, objetivos_val, predicciones_val = ejecutar_epoca(
            X_val,
            y_val,
            modelo,
            criterio,
            dispositivo,
            args.batch_size,
            False,
            args.seed,
        )
        f1_macro = f1_score(
            objetivos_val,
            predicciones_val,
            labels=list(range(len(CLASES))),
            average="macro",
            zero_division=0,
        )

        if perdida_val < mejor_perdida - 1e-6:
            mejor_perdida = perdida_val
            mejor_epoca = epoca
            sin_mejora = 0
            mejor_estado = {
                nombre: tensor.detach().cpu().clone()
                for nombre, tensor in modelo.state_dict().items()
            }
            mejor_f1_macro = f1_macro
            mejor_accuracy = accuracy_score(objetivos_val, predicciones_val)
        else:
            sin_mejora += 1
            if sin_mejora >= args.patience:
                break

    return {
        "architecture": arquitectura,
        "best_epoch": mejor_epoca,
        "validation_loss": mejor_perdida,
        "validation_macro_f1": mejor_f1_macro,
        "validation_accuracy": mejor_accuracy,
        "state_dict": mejor_estado,
    }


def main() -> int:
    args = argumentos()
    if (
        args.epochs < 1
        or args.patience < 1
        or args.batch_size < 1
        or args.max_features < 1
        or args.learning_rate <= 0
        or not 0 <= args.momentum < 1
    ):
        raise ValueError("Verifica epochs, patience, batch-size, max-features, lr y momentum.")

    ruta_csv = args.csv if args.csv.is_absolute() else BASE / args.csv
    if ruta_csv.resolve() != CSV_BALANCEADO.resolve():
        raise ValueError(
            "La búsqueda de arquitectura está diseñada para "
            f"{CSV_BALANCEADO.relative_to(BASE)}; recibido: {ruta_csv}"
        )

    particiones, vectorizer = preparar_datos(ruta_csv, args.seed, args.max_features)
    X_train, y_train = particiones["train"]
    X_val, y_val = particiones["val"]
    X_test, y_test = particiones["test"]
    dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Fase inicial: compara profundidad manteniendo 128 neuronas por capa.
    arquitecturas = [(128,), (128, 128), (128, 128, 128), (256, 64)]
    evaluadas: dict[tuple[int, ...], dict] = {}

    def evaluar(arquitectura: tuple[int, ...], fase: str) -> None:
        if arquitectura in evaluadas:
            return
        print(
            f"\n[{fase}] Arquitectura {list(arquitectura)}; "
            f"{sum(arquitectura)} neuronas ocultas en total",
            flush=True,
        )
        resultado = entrenar_candidato(
            arquitectura,
            X_train,
            y_train,
            X_val,
            y_val,
            dispositivo,
            args,
        )
        evaluadas[arquitectura] = resultado
        print(
            f"best_epoch={resultado['best_epoch']}, "
            f"val_loss={resultado['validation_loss']:.5f}, "
            f"val_macro_f1={resultado['validation_macro_f1']:.4f}"
        )

    print(f"CSV balanceado: {ruta_csv}")
    print(f"Particiones: train={len(y_train)}, val={len(y_val)}, test={len(y_test)}")
    print(f"TF-IDF features={X_train.shape[1]}; dispositivo={dispositivo}")
    for arquitectura in arquitecturas:
        evaluar(arquitectura, "profundidad inicial")

    ganador = min(evaluadas.values(), key=lambda item: item["validation_loss"])
    arquitectura_ganadora = ganador["architecture"]

    # Fase de anchura: prueba tamaños menores/mayores y redes progresivamente
    # decrecientes para la profundidad que tuvo menor error de validación.
    if len(arquitectura_ganadora) == 1:
        candidatos_anchura = [(64,), (256,), (512,)]
    elif len(arquitectura_ganadora) == 2:
        candidatos_anchura = [
            (64, 32), (128, 64), (256, 128), (256, 64), (512, 256)
        ]
    else:
        candidatos_anchura = [
            (64, 32, 16), (128, 64, 32), (256, 128, 64), (512, 256, 128)
        ]
    for arquitectura in candidatos_anchura:
        if len(arquitectura) == len(arquitectura_ganadora):
            evaluar(arquitectura, "ajuste de neuronas")

    # Búsqueda local iterativa: si subir/bajar neuronas o añadir/quitar una
    # capa reduce val_loss, esa arquitectura pasa a ser el nuevo punto de partida.
    mejor_global = min(evaluadas.values(), key=lambda item: item["validation_loss"])
    for ronda in range(1, 4):
        arquitectura_actual = mejor_global["architecture"]
        propuestas = sorted(vecinos(arquitectura_actual))
        pendientes = [propuesta for propuesta in propuestas if propuesta not in evaluadas]
        if not pendientes:
            break
        anterior = mejor_global["validation_loss"]
        for propuesta in pendientes:
            evaluar(propuesta, f"ajuste iterativo {ronda}")
        mejor_global = min(evaluadas.values(), key=lambda item: item["validation_loss"])
        mejora = anterior - mejor_global["validation_loss"]
        print(f"\nRonda {ronda}: cambio en val_loss={-mejora:+.5f}")
        if mejora <= 1e-6:
            break

    DIR_SALIDA.mkdir(parents=True, exist_ok=True)
    joblib.dump(vectorizer, DIR_SALIDA / "tfidf_vectorizer.joblib")

    filas_busqueda = []
    for resultado in sorted(evaluadas.values(), key=lambda item: item["validation_loss"]):
        filas_busqueda.append(
            {
                "hidden_layers": ",".join(map(str, resultado["architecture"])),
                "depth": len(resultado["architecture"]),
                "neurons_total": sum(resultado["architecture"]),
                "best_epoch": resultado["best_epoch"],
                "validation_loss": resultado["validation_loss"],
                "validation_accuracy": resultado["validation_accuracy"],
                "validation_macro_f1": resultado["validation_macro_f1"],
            }
        )
    with (DIR_SALIDA / "resultados_busqueda.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=list(filas_busqueda[0]))
        escritor.writeheader()
        escritor.writerows(filas_busqueda)

    modelo_final = MLP(
        X_train.shape[1], len(CLASES), mejor_global["architecture"]
    ).to(dispositivo)
    modelo_final.load_state_dict(mejor_global["state_dict"])
    criterio = nn.CrossEntropyLoss()
    # El test se usa una sola vez, después de que validación seleccionó arquitectura y época.
    perdida_test, objetivos_test, predicciones_test = ejecutar_epoca(
        X_test,
        y_test,
        modelo_final,
        criterio,
        dispositivo,
        args.batch_size,
        False,
        args.seed,
    )
    reporte_test = {
        "accuracy": float(accuracy_score(objetivos_test, predicciones_test)),
        "macro_f1": float(
            f1_score(
                objetivos_test,
                predicciones_test,
                labels=list(range(len(CLASES))),
                average="macro",
                zero_division=0,
            )
        ),
    }

    mejor_checkpoint = {
        "model_state_dict": mejor_global["state_dict"],
        "input_size": X_train.shape[1],
        "num_classes": len(CLASES),
        "classes": CLASES,
        "hidden_layers": list(mejor_global["architecture"]),
        "best_epoch": mejor_global["best_epoch"],
        "best_validation_loss": mejor_global["validation_loss"],
        "optimizer": "SGD",
        "learning_rate": args.learning_rate,
        "momentum": args.momentum,
        "dataset": str(ruta_csv.resolve()),
        "seed": args.seed,
    }
    torch.save(mejor_checkpoint, DIR_SALIDA / "mlp_sgd_mejor_validacion.pt")

    metadatos = {
        "dataset": str(ruta_csv.resolve()),
        "optimizer": "SGD",
        "learning_rate": args.learning_rate,
        "momentum": args.momentum,
        "weight_decay": 1e-4,
        "selection_metric": "validation_loss",
        "best_hidden_layers": list(mejor_global["architecture"]),
        "best_epoch": mejor_global["best_epoch"],
        "best_validation_loss": mejor_global["validation_loss"],
        "validation_accuracy": mejor_global["validation_accuracy"],
        "validation_macro_f1": mejor_global["validation_macro_f1"],
        "test_loss": perdida_test,
        "test_metrics": reporte_test,
        "candidate_count": len(evaluadas),
        "features_tfidf": X_train.shape[1],
        "seed": args.seed,
    }
    (DIR_SALIDA / "resultados.json").write_text(
        json.dumps(metadatos, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\n=== Arquitectura seleccionada por validación ===")
    print(f"Capas ocultas: {list(mejor_global['architecture'])}")
    print(f"Época seleccionada: {mejor_global['best_epoch']}")
    print(f"Validation loss: {mejor_global['validation_loss']:.5f}")
    print(f"Test loss (una sola evaluación): {perdida_test:.5f}")
    print(f"Métricas test: {reporte_test}")
    print(f"Candidatos evaluados: {len(evaluadas)}")
    print(f"Resultados: {DIR_SALIDA}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
