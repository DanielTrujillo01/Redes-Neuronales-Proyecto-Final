"""Búsqueda modesta de arquitectura para la GRU (holdout 65/15/20).

Estrategia: búsqueda por coordenadas, un hiperparámetro estructural a la vez,
conservando el mejor valor según la pérdida de validación. Son 7 candidatos como
máximo, cada uno con parada temprana:

  Fase 1  hidden_size   in {64, 128, 256}   (1 capa, bidireccional, emb=128)
  Fase 2  num_layers    in {2}              (con el mejor hidden_size)
  Fase 3  bidireccional in {False}          (con lo mejor hasta ahora)
  Fase 4  embedding_dim in {64, 256}        (con lo mejor hasta ahora)

El conjunto de prueba se evalúa UNA sola vez, con la arquitectura ganadora.
Salidas (Modelo_gru/busqueda_arquitectura/): resultados_busqueda.csv,
mejor_arquitectura.json, gru_mejor_arquitectura.pt, vocabulario.joblib.
mejor_arquitectura.json incluye "cli_args", que el ejecutor puede reutilizar.
"""

import argparse
import csv
import json
from pathlib import Path

import joblib
import torch

from entrenar_gru import (
    BASE,
    DIR_GRU,
    CLASES,
    construir_args,
    entrenar_candidato,
    evaluar_en_test,
    hiperparametros_cli,
    preparar_holdout,
)

CSV_PRELIMINAR = BASE / "Data" / "Experimentos_limpieza" / "01_sin_urls_con_emojis.csv"
DIR_SALIDA = DIR_GRU / "busqueda_arquitectura"


def argumentos() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Búsqueda modesta de arquitectura GRU.")
    parser.add_argument("--csv", type=Path, default=CSV_PRELIMINAR)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--max-len", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--balance-classes", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--output-dir", type=Path, default=DIR_SALIDA)
    return parser.parse_args()


def main() -> int:
    cli = argumentos()
    if cli.epochs < 1 or cli.patience < 1 or cli.batch_size < 1 or cli.learning_rate <= 0:
        raise ValueError("Verifica epochs, patience, batch-size y learning-rate.")

    ruta_csv = cli.csv if cli.csv.is_absolute() else BASE / cli.csv
    salida = cli.output_dir if cli.output_dir.is_absolute() else BASE / cli.output_dir
    salida.mkdir(parents=True, exist_ok=True)

    base = construir_args(
        csv=ruta_csv, epochs=cli.epochs, patience=cli.patience, batch_size=cli.batch_size,
        learning_rate=cli.learning_rate, max_len=cli.max_len, seed=cli.seed,
        balance_classes=cli.balance_classes, folds=1,
        hidden_size=128, num_layers=1, bidirectional=True, embedding_dim=128,
    )
    datos = preparar_holdout(base, ruta_csv)
    vocab = datos["vocab"]
    (d_train, y_train), (d_val, y_val), (d_test, y_test) = datos["train"], datos["val"], datos["test"]
    dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"CSV: {ruta_csv}")
    print(f"Particiones: train={len(y_train)}, val={len(y_val)}, test={len(y_test)}")
    print(f"Vocabulario={len(vocab)}; dispositivo={dispositivo}")

    evaluados: dict[tuple, dict] = {}

    def evaluar(fase: str, **cambios) -> dict:
        config = {"hidden_size": base.hidden_size, "num_layers": base.num_layers,
                  "bidirectional": base.bidirectional, "embedding_dim": base.embedding_dim}
        config.update(cambios)
        clave = tuple(config.values())
        if clave not in evaluados:
            print(f"\n[{fase}] {config}", flush=True)
            args = construir_args(**{**vars(base), **config})
            resultado = entrenar_candidato(args, len(vocab), d_train, y_train, d_val, y_val, dispositivo)
            resultado.update(config=config, args=args)
            evaluados[clave] = resultado
            print(f"best_epoch={resultado['best_epoch']}, val_loss={resultado['validation_loss']:.5f}, "
                  f"val_macro_f1={resultado['validation_macro_f1']:.4f}")
        return evaluados[clave]

    def mejor_actual() -> dict:
        return min(evaluados.values(), key=lambda r: r["validation_loss"])

    # Fase 1: ancho de la capa recurrente.
    for hidden in (64, 128, 256):
        evaluar("fase 1: hidden_size", hidden_size=hidden)
    # Fase 2: profundidad.
    mejor = mejor_actual()["config"]
    evaluar("fase 2: num_layers", **{**mejor, "num_layers": 2})
    # Fase 3: direccionalidad.
    mejor = mejor_actual()["config"]
    evaluar("fase 3: bidireccional", **{**mejor, "bidirectional": False})
    # Fase 4: dimensión del embedding.
    mejor = mejor_actual()["config"]
    for emb in (64, 256):
        evaluar("fase 4: embedding_dim", **{**mejor, "embedding_dim": emb})

    ganador = mejor_actual()
    args_ganador = ganador["args"]

    # Test: una sola evaluación, con el ganador seleccionado por validación.
    metricas_test = evaluar_en_test(args_ganador, ganador["state_dict"], len(vocab),
                                    d_test, y_test, ganador["criterion"], dispositivo)

    filas = [
        {**r["config"], "best_epoch": r["best_epoch"], "validation_loss": r["validation_loss"],
         "validation_accuracy": r["validation_accuracy"],
         "validation_macro_f1": r["validation_macro_f1"]}
        for r in sorted(evaluados.values(), key=lambda r: r["validation_loss"])
    ]
    with (salida / "resultados_busqueda.csv").open("w", encoding="utf-8-sig", newline="") as f:
        escritor = csv.DictWriter(f, fieldnames=list(filas[0]))
        escritor.writeheader()
        escritor.writerows(filas)

    joblib.dump(vocab, salida / "vocabulario.joblib")
    torch.save({"model_state_dict": ganador["state_dict"], "vocab_size": len(vocab),
                "classes": CLASES, "architecture": ganador["config"],
                "best_epoch": ganador["best_epoch"]}, salida / "gru_mejor_arquitectura.pt")

    informe = {
        "dataset": str(ruta_csv.resolve()),
        "selection_metric": "validation_loss",
        "candidate_count": len(evaluados),
        "search_settings": {"epochs": cli.epochs, "patience": cli.patience,
                            "batch_size": cli.batch_size, "learning_rate": cli.learning_rate,
                            "max_len": cli.max_len, "seed": cli.seed,
                            "balance_classes": cli.balance_classes},
        "architecture": ganador["config"],
        "best_epoch": ganador["best_epoch"],
        "validation_loss": ganador["validation_loss"],
        "validation_accuracy": ganador["validation_accuracy"],
        "validation_macro_f1": ganador["validation_macro_f1"],
        "test_metrics": metricas_test,
        "cli_args": hiperparametros_cli(args_ganador),
    }
    (salida / "mejor_arquitectura.json").write_text(
        json.dumps(informe, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== Arquitectura seleccionada por validación ===")
    print(json.dumps(ganador["config"]))
    print(f"Época: {ganador['best_epoch']}; val_loss={ganador['validation_loss']:.5f}")
    print(f"Test (una sola evaluación): {metricas_test}")
    print(f"Candidatos evaluados: {len(evaluados)}")
    print(f"Resultados: {salida}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
