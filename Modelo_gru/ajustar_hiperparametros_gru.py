"""Ajuste modesto de hiperparámetros de optimización para la GRU (holdout 65/15/20).

Mantiene fija la arquitectura (la de mejor_arquitectura.json si existe; si no, los
valores por defecto de entrenar_gru.py) y ajusta por coordenadas con Adam:

  Fase 1  learning_rate in {0.0003, 0.001, 0.003}
  Fase 2  dropout       in {0.2, 0.5}            (con el mejor learning_rate)

Son 5 candidatos como máximo, cada uno con parada temprana. Se selecciona por
pérdida de validación y el conjunto de prueba se evalúa UNA sola vez.
Salidas (Modelo_gru/ajuste_hiperparametros/): resultados_ajuste.csv,
mejor_configuracion.json (con "cli_args" reutilizable por el ejecutor).
"""

import argparse
import csv
import json
from pathlib import Path

import torch

from entrenar_gru import (
    BASE,
    DIR_GRU,
    construir_args,
    entrenar_candidato,
    evaluar_en_test,
    hiperparametros_cli,
    preparar_holdout,
)

CSV_PRELIMINAR = BASE / "Data" / "Experimentos_limpieza" / "01_sin_urls_con_emojis.csv"
JSON_ARQUITECTURA = DIR_GRU / "busqueda_arquitectura" / "mejor_arquitectura.json"
DIR_SALIDA = DIR_GRU / "ajuste_hiperparametros"


def argumentos() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ajuste modesto de lr y dropout para la GRU.")
    parser.add_argument("--csv", type=Path, default=CSV_PRELIMINAR)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-len", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--balance-classes", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--architecture-json", type=Path, default=JSON_ARQUITECTURA,
                        help="Resultado de buscar_arquitectura_gru.py (opcional).")
    parser.add_argument("--output-dir", type=Path, default=DIR_SALIDA)
    return parser.parse_args()


def main() -> int:
    cli = argumentos()
    if cli.epochs < 1 or cli.patience < 1 or cli.batch_size < 1:
        raise ValueError("Verifica epochs, patience y batch-size.")

    ruta_csv = cli.csv if cli.csv.is_absolute() else BASE / cli.csv
    salida = cli.output_dir if cli.output_dir.is_absolute() else BASE / cli.output_dir
    salida.mkdir(parents=True, exist_ok=True)

    arquitectura = {}
    ruta_arq = cli.architecture_json if cli.architecture_json.is_absolute() else BASE / cli.architecture_json
    if ruta_arq.exists():
        arquitectura = json.loads(ruta_arq.read_text(encoding="utf-8"))["architecture"]
        print(f"Arquitectura tomada de {ruta_arq}: {arquitectura}")
    else:
        print("Sin mejor_arquitectura.json: se usa la arquitectura por defecto de entrenar_gru.py.")

    base = construir_args(
        csv=ruta_csv, epochs=cli.epochs, patience=cli.patience, batch_size=cli.batch_size,
        max_len=cli.max_len, seed=cli.seed, balance_classes=cli.balance_classes, folds=1,
        **arquitectura,
    )
    datos = preparar_holdout(base, ruta_csv)
    vocab = datos["vocab"]
    (d_train, y_train), (d_val, y_val), (d_test, y_test) = datos["train"], datos["val"], datos["test"]
    dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"CSV: {ruta_csv}")
    print(f"Particiones: train={len(y_train)}, val={len(y_val)}, test={len(y_test)}; "
          f"dispositivo={dispositivo}")

    evaluados: dict[tuple, dict] = {}

    def evaluar(fase: str, learning_rate: float, dropout: float) -> None:
        clave = (learning_rate, dropout)
        if clave in evaluados:
            return
        print(f"\n[{fase}] lr={learning_rate:g}, dropout={dropout:g}", flush=True)
        args = construir_args(**{**vars(base), "learning_rate": learning_rate, "dropout": dropout})
        resultado = entrenar_candidato(args, len(vocab), d_train, y_train, d_val, y_val, dispositivo)
        resultado.update(learning_rate=learning_rate, dropout=dropout, args=args)
        evaluados[clave] = resultado
        print(f"best_epoch={resultado['best_epoch']}, val_loss={resultado['validation_loss']:.5f}, "
              f"val_macro_f1={resultado['validation_macro_f1']:.4f}")

    def mejor_actual() -> dict:
        return min(evaluados.values(), key=lambda r: r["validation_loss"])

    # Fase 1: tasa de aprendizaje (escala logarítmica) con el dropout por defecto.
    for lr in (0.0003, 0.001, 0.003):
        evaluar("fase 1: learning_rate", lr, base.dropout)
    # Fase 2: dropout con la mejor tasa de aprendizaje.
    lr_mejor = mejor_actual()["learning_rate"]
    for dropout in (0.2, 0.5):
        evaluar("fase 2: dropout", lr_mejor, dropout)

    ganador = mejor_actual()
    metricas_test = evaluar_en_test(ganador["args"], ganador["state_dict"], len(vocab),
                                    d_test, y_test, ganador["criterion"], dispositivo)

    filas = [
        {"learning_rate": r["learning_rate"], "dropout": r["dropout"],
         "best_epoch": r["best_epoch"], "validation_loss": r["validation_loss"],
         "validation_accuracy": r["validation_accuracy"],
         "validation_macro_f1": r["validation_macro_f1"]}
        for r in sorted(evaluados.values(), key=lambda r: r["validation_loss"])
    ]
    with (salida / "resultados_ajuste.csv").open("w", encoding="utf-8-sig", newline="") as f:
        escritor = csv.DictWriter(f, fieldnames=list(filas[0]))
        escritor.writeheader()
        escritor.writerows(filas)

    informe = {
        "dataset": str(ruta_csv.resolve()),
        "optimizer": "ADAM",
        "selection_metric": "validation_loss",
        "candidate_count": len(evaluados),
        "architecture": arquitectura or "defaults de entrenar_gru.py",
        "best_configuration": {k: ganador[k] for k in
                               ("learning_rate", "dropout", "best_epoch", "validation_loss",
                                "validation_accuracy", "validation_macro_f1")},
        "test_metrics": metricas_test,
        "cli_args": hiperparametros_cli(ganador["args"]),
        "all_results_csv": "resultados_ajuste.csv",
    }
    (salida / "mejor_configuracion.json").write_text(
        json.dumps(informe, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== Mejor configuración según pérdida de validación ===")
    print(json.dumps(informe["best_configuration"], ensure_ascii=False, indent=2))
    print(f"Test (una sola evaluación): {metricas_test}")
    print(f"Flags para entrenar_gru.py: {' '.join(informe['cli_args'])}")
    print(f"Resultados: {salida}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
