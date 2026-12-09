"""Lanzador interactivo para entrenar una variante o todas las experimentales."""

import csv
import json
import subprocess
import sys
from pathlib import Path


BASE = Path(__file__).parent
SCRIPT_ENTRENAMIENTO = BASE / "entrenar_mlp.py"
CSV_BASE = BASE / "Data" / "Tweets_preparados.csv"
CSV_BALANCEADO = BASE / "Data" / "Tweets_preparados_balanceado.csv"
DIR_EXPERIMENTOS = BASE / "Data" / "Experimentos_limpieza"
DIR_MODELOS = BASE / "Modelos"


def listar_csv_disponibles() -> list[Path]:
    rutas = [CSV_BASE, CSV_BALANCEADO]
    rutas.extend(sorted(DIR_EXPERIMENTOS.glob("*.csv")))
    return [ruta for ruta in rutas if ruta.exists()]


def elegir_si_no(pregunta: str, predeterminado: bool = True) -> bool:
    sugerido = "S/n" if predeterminado else "s/N"
    while True:
        respuesta = input(f"{pregunta} ({sugerido}): ").strip().lower()
        if not respuesta:
            return predeterminado
        if respuesta in {"s", "si", "sí", "y", "yes"}:
            return True
        if respuesta in {"n", "no"}:
            return False
        print("Responde s o n.")


def elegir_configuracion() -> dict[str, object]:
    usar_folds = elegir_si_no("¿Usar validación cruzada de 5 pliegues?", True)
    balancear = elegir_si_no("¿Ponderar las clases minoritarias?", True)
    while True:
        optimizador = input("Optimizador (sgd/adam) [adam]: ").strip().lower() or "adam"
        if optimizador in {"sgd", "adam"}:
            break
        print("Elige sgd o adam.")
    return {
        "folds": 5 if usar_folds else 1,
        "balance_classes": balancear,
        "optimizer": optimizador,
    }


def entrenar_csv(ruta_csv: Path, configuracion: dict[str, object]) -> int:
    ruta_relativa = ruta_csv.relative_to(BASE)
    print(f"\n=== Entrenando {ruta_relativa} ===", flush=True)
    resultado = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_ENTRENAMIENTO),
            "--csv",
            str(ruta_relativa),
            "--folds",
            str(configuracion["folds"]),
            "--optimizer",
            str(configuracion["optimizer"]),
            "--balance-classes" if configuracion["balance_classes"] else "--no-balance-classes",
        ],
        cwd=BASE,
        check=False,
    )
    if resultado.returncode == 0:
        print(f"Terminado: {ruta_relativa}")
    else:
        print(f"Falló con código {resultado.returncode}: {ruta_relativa}")
    return resultado.returncode


def elegir_un_csv() -> Path | None:
    disponibles = listar_csv_disponibles()
    if not disponibles:
        print("No se encontraron CSV preparados.")
        return None

    print("\nSelecciona un conjunto:")
    for numero, ruta in enumerate(disponibles, start=1):
        if ruta == CSV_BASE:
            categoria = "base"
        elif ruta == CSV_BALANCEADO:
            categoria = "balanceado"
        else:
            categoria = "experimental"
        print(f"  {numero}. [{categoria}] {ruta.relative_to(BASE)}")

    while True:
        seleccion = input("Número del CSV (o Enter para volver): ").strip()
        if not seleccion:
            return None
        if seleccion.isdigit() and 1 <= int(seleccion) <= len(disponibles):
            return disponibles[int(seleccion) - 1]
        print(f"Ingresa un número entre 1 y {len(disponibles)}.")


def guardar_resumen(rutas: list[Path], configuracion: dict[str, object]) -> Path | None:
    filas = []
    for ruta_csv in rutas:
        sufijo = "_5fold" if configuracion["folds"] >= 2 else "_holdout"
        ruta_json = DIR_MODELOS / f"{ruta_csv.stem}{sufijo}" / "resultados.json"
        if not ruta_json.exists():
            continue
        with ruta_json.open("r", encoding="utf-8") as archivo:
            resultados = json.load(archivo)
        if resultados.get("evaluation") == "stratified_5_fold_oof":
            reporte = resultados.get("oof_classification_report", {})
            filas.append({
                "csv": str(ruta_csv.relative_to(BASE)),
                "evaluation": "5-fold OOF",
                "folds": resultados.get("folds"),
                "rows": resultados.get("rows"),
                "validation_loss": resultados.get("mean_fold_validation_loss"),
                "accuracy": reporte.get("accuracy"),
                "macro_f1": reporte.get("macro avg", {}).get("f1-score"),
                "weighted_f1": reporte.get("weighted avg", {}).get("f1-score"),
                "optimizer": resultados.get("optimizer"),
                "class_weighting": resultados.get("class_weighting"),
            })
        else:
            reporte = resultados.get("test_report", {})
            filas.append({
                "csv": str(ruta_csv.relative_to(BASE)),
                "evaluation": "holdout",
                "folds": 1,
                "rows": sum(resultados.get("filas", {}).values()),
                "validation_loss": resultados.get("best_validation_loss"),
                "accuracy": reporte.get("accuracy"),
                "macro_f1": reporte.get("macro avg", {}).get("f1-score"),
                "weighted_f1": reporte.get("weighted avg", {}).get("f1-score"),
                "optimizer": resultados.get("optimizer"),
                "class_weighting": resultados.get("class_weighting"),
            })

    if not filas:
        return None

    DIR_MODELOS.mkdir(parents=True, exist_ok=True)
    ruta_resumen = DIR_MODELOS / "resumen_experimentos.csv"
    with ruta_resumen.open("w", encoding="utf-8-sig", newline="") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=list(filas[0]))
        escritor.writeheader()
        escritor.writerows(filas)
    return ruta_resumen


def main() -> int:
    print("Pipeline de entrenamiento del MLP")
    print("  1. Entrenar un CSV")
    print("  2. Entrenar todos los CSV experimentales")
    print("  0. Salir")

    while True:
        opcion = input("Elige una opción: ").strip()
        if opcion == "0":
            print("Sin ejecuciones.")
            return 0
        if opcion == "1":
            ruta = elegir_un_csv()
            if ruta is None:
                return 0
            configuracion = elegir_configuracion()
            return entrenar_csv(ruta, configuracion)
        if opcion == "2":
            rutas = sorted(DIR_EXPERIMENTOS.glob("*.csv"))
            if not rutas:
                print(f"No se encontraron CSV experimentales en {DIR_EXPERIMENTOS}.")
                return 1
            configuracion = elegir_configuracion()
            metodo = "5-folds" if configuracion["folds"] >= 2 else "holdout"
            print(f"Se ejecutarán {len(rutas)} CSV experimentales ({metodo}, balanceo={configuracion['balance_classes']}, optimizador={configuracion['optimizer']}).")
            fallos = []
            completadas = []
            for ruta in rutas:
                if entrenar_csv(ruta, configuracion) != 0:
                    fallos.append(ruta)
                else:
                    completadas.append(ruta)
            ruta_resumen = guardar_resumen(completadas, configuracion)
            if ruta_resumen:
                print(f"\nResumen comparativo guardado en: {ruta_resumen}")
            if fallos:
                print(f"Ejecuciones fallidas: {len(fallos)} de {len(rutas)}")
                return 1
            print(f"\nSe completaron las {len(rutas)} ejecuciones.")
            return 0
        print("Opción inválida. Elige 1, 2 o 0.")


if __name__ == "__main__":
    raise SystemExit(main())
