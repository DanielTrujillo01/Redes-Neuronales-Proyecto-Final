"""Búsqueda iterativa de tasa de aprendizaje y momentum para arquitectura [512]."""

import argparse
import csv
import json
import math
from pathlib import Path

import torch

from entrenar_mlp import BASE, entrenar_5_folds


CSV_PRELIMINAR = (
    BASE / "Data" / "Experimentos_limpieza" / "01_sin_urls_con_emojis.csv"
)
DIR_SALIDA = BASE / "Modelos" / "ajuste_sgd_hiperparametros"


def lista_floats(valor: str) -> list[float]:
    try:
        valores = [float(parte.strip()) for parte in valor.split(",")]
    except ValueError as error:
        raise argparse.ArgumentTypeError("Usa números separados por comas.") from error
    if not valores or any(not math.isfinite(x) for x in valores):
        raise argparse.ArgumentTypeError("La lista debe contener números finitos.")
    return valores


def argumentos() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Ajusta iterativamente la tasa de aprendizaje y momentum con SGD, "
            "manteniendo arquitectura [512] y validación cruzada de 5 folds."
        )
    )
    parser.add_argument("--csv", type=Path, default=CSV_PRELIMINAR)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-features", type=int, default=30000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--balance-classes",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Pondera clases; por defecto se mantiene la pérdida sin pesos del análisis preliminar.",
    )
    parser.add_argument(
        "--coarse-learning-rates",
        type=lista_floats,
        default=[0.001, 0.01, 0.1],
        help="Tasas iniciales separadas por comas.",
    )
    parser.add_argument(
        "--coarse-momentums",
        type=lista_floats,
        default=[0.0, 0.9, 0.99],
        help="Momentums iniciales separados por comas.",
    )
    parser.add_argument("--output-dir", type=Path, default=DIR_SALIDA)
    return parser.parse_args()


def candidatos_refinamiento(
    learning_rate: float, momentum: float
) -> tuple[list[float], list[float]]:
    """Explora tasas logarítmicas vecinas y un vecindario local de momentum."""
    tasas = sorted({learning_rate / 3.0, learning_rate, learning_rate * 3.0})
    momentos = sorted(
        {
            max(0.0, momentum - 0.1),
            momentum,
            min(0.999, momentum + 0.05),
        }
    )
    return tasas, momentos


def main() -> int:
    args = argumentos()
    if (
        args.epochs < 1
        or args.patience < 1
        or args.batch_size < 1
        or args.max_features < 1
        or any(lr <= 0 for lr in args.coarse_learning_rates)
        or any(not 0 <= momentum < 1 for momentum in args.coarse_momentums)
    ):
        raise ValueError("Verifica epochs, patience, batch-size, features, learning rates y momentums.")

    ruta_csv = args.csv if args.csv.is_absolute() else BASE / args.csv
    if not ruta_csv.exists():
        raise FileNotFoundError(f"No se encontró el CSV: {ruta_csv}")
    salida = args.output_dir if args.output_dir.is_absolute() else BASE / args.output_dir
    salida.mkdir(parents=True, exist_ok=True)

    # La ronda gruesa cubre órdenes de magnitud y valores de momentum bajos,
    # intermedios y altos. La segunda ronda refina alrededor del mejor candidato.
    evaluados: dict[tuple[float, float], dict] = {}
    filas = []

    def evaluar(lr: float, momentum: float, ronda: str) -> dict:
        clave = (float(lr), float(momentum))
        if clave in evaluados:
            return evaluados[clave]
        nombre = f"lr_{lr:.6g}_momentum_{momentum:.4f}".replace(".", "p")
        args_run = argparse.Namespace(
            csv=ruta_csv,
            epochs=args.epochs,
            batch_size=args.batch_size,
            max_features=args.max_features,
            patience=args.patience,
            seed=args.seed,
            folds=5,
            balance_classes=args.balance_classes,
            hidden_layers="512",
            optimizer="sgd",
            learning_rate=lr,
            momentum=momentum,
            output_dir=salida / nombre,
        )
        print(
            f"\n[{ronda}] SGD lr={lr:g}, momentum={momentum:g}; "
            "arquitectura=[512], folds=5",
            flush=True,
        )
        entrenar_5_folds(args_run, (512,), ruta_csv, args_run.output_dir)
        resultados = json.loads(
            (args_run.output_dir / "resultados.json").read_text(encoding="utf-8")
        )
        reporte = resultados["oof_classification_report"]
        fila = {
            "round": ronda,
            "learning_rate": lr,
            "momentum": momentum,
            "architecture": "512",
            "folds": 5,
            "balance_classes": args.balance_classes,
            "mean_fold_validation_loss": resultados["mean_fold_validation_loss"],
            "oof_accuracy": reporte["accuracy"],
            "oof_macro_f1": reporte["macro avg"]["f1-score"],
            "median_best_epoch": resultados["median_best_epoch"],
            "output_dir": str(args_run.output_dir),
        }
        evaluados[clave] = fila
        filas.append(fila)
        del resultados
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return fila

    print(f"CSV: {ruta_csv}")
    print(f"Balanceo ponderado: {args.balance_classes}")
    for lr in args.coarse_learning_rates:
        for momentum in args.coarse_momentums:
            evaluar(lr, momentum, "coarse")

    mejor = min(evaluados.values(), key=lambda fila: fila["mean_fold_validation_loss"])
    tasas_refinadas, momentos_refinados = candidatos_refinamiento(
        mejor["learning_rate"], mejor["momentum"]
    )
    for lr in tasas_refinadas:
        for momentum in momentos_refinados:
            evaluar(lr, momentum, "refinement")

    mejor = min(evaluados.values(), key=lambda fila: fila["mean_fold_validation_loss"])
    filas_ordenadas = sorted(filas, key=lambda fila: fila["mean_fold_validation_loss"])
    with (salida / "resultados_ajuste.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=list(filas_ordenadas[0]))
        escritor.writeheader()
        escritor.writerows(filas_ordenadas)

    informe = {
        "dataset": str(ruta_csv.resolve()),
        "architecture": [512],
        "optimizer": "SGD",
        "folds": 5,
        "class_weighting": args.balance_classes,
        "selection_metric": "mean_fold_validation_loss",
        "coarse_learning_rates": args.coarse_learning_rates,
        "coarse_momentums": args.coarse_momentums,
        "candidate_count": len(filas),
        "best_configuration": mejor,
        "all_results_csv": "resultados_ajuste.csv",
    }
    (salida / "mejor_configuracion.json").write_text(
        json.dumps(informe, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n=== Mejor configuración según pérdida media de validación ===")
    print(json.dumps(mejor, ensure_ascii=False, indent=2))
    print(f"Resultados del ajuste: {salida}")
    print(f"Modelo final del candidato ganador: {mejor['output_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
