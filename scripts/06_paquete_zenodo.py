#!/usr/bin/env python3
"""
06_paquete_zenodo.py
====================
Arma el paquete de datos para la version v1.2 de Zenodo (respuesta al comentario 2 del
dictamen): predicciones por imagen de cada corrida, identificadores de evaluacion alineados,
manifiesto completo, caracteristicas extraidas (opcional), sumas SHA-256, versiones de
software y un inventario. Opcionalmente verifica que el paquete reproduce la tabla de
comparaciones pareadas publicada ("clean-room run").

Que produce en --salida:
  predictions_main.zip      preds/<run_id>.npy (float32, un puntaje por imagen en el orden
                            de eval_ids.csv) + eval_ids.csv + resumen_corridas.csv
  eval_ids.csv              image_id, lesion_id, conjunto, dx, label (mismo orden que preds)
  predictions_manifest.csv  una fila por archivo .npy: backbone, cabeza, d, k, semilla,
                            n_puntajes, sha256
  image_manifest.csv        manifiesto de TODAS las imagenes (train/val/test/cohorte/isic2018)
                            sin la columna de ruta local
  features.zip              feats_<backbone>.npz (solo con --incluir-features)
  requirements_lock.txt     pip freeze del entorno usado
  INVENTORY.csv             archivo, tamano en bytes, sha256
  SHA256SUMS.txt            formato estandar de sha256sum

Uso (PowerShell, una linea; cambia las rutas):
  python 06_paquete_zenodo.py --cabezas "C:\\proyecto_cuantico\\cabezas" --features "C:\\proyecto_cuantico\\features" --salida "C:\\proyecto_cuantico\\zenodo_v12" --incluir-features --verificar "C:\\ruta\\al\\repo\\scripts\\03_analizar.py" --publicado "C:\\ruta\\al\\repo\\results\\main\\comparaciones_pareadas.csv"

--verificar copia el paquete a una carpeta temporal, corre 03_analizar.py con B = 2000 sobre
esa copia y compara delta, intervalos y p con el archivo publicado. Tarda lo mismo que el
bootstrap original.
"""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd


def sha256(ruta, bloque=1 << 20):
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for b in iter(lambda: f.read(bloque), b""):
            h.update(b)
    return h.hexdigest()


def parsear_run(nombre):
    # <backbone>_<cabeza>_d<d>_k<k>_s<semilla>; la cabeza puede tener guiones bajos
    partes = nombre.split("_")
    bb = partes[0]
    s = partes[-1]
    k = partes[-2]
    d = partes[-3]
    cab = "_".join(partes[1:-3])
    return dict(backbone=bb, head=cab, d=int(d[1:]), k=k[1:], seed=int(s[1:]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cabezas", required=True, help="carpeta de salida de 02 para el diseno principal (runs/main)")
    ap.add_argument("--features", required=True, help="carpeta de salida de 01 (manifiesto.csv, feats_*.npz)")
    ap.add_argument("--salida", required=True)
    ap.add_argument("--incluir-features", action="store_true")
    ap.add_argument("--verificar", default="", help="ruta a 03_analizar.py para la prueba de reproduccion")
    ap.add_argument("--publicado", default="", help="comparaciones_pareadas.csv publicado, para comparar")
    a = ap.parse_args()

    cab, fea, sal = Path(a.cabezas), Path(a.features), Path(a.salida)
    sal.mkdir(parents=True, exist_ok=True)

    # 1) identificadores de evaluacion y predicciones
    ev = pd.read_csv(cab / "eval_ids.csv")
    n_ev = len(ev)
    print(f"eval_ids.csv: {n_ev} imagenes")
    print(ev.groupby("conjunto").agg(imagenes=("image_id", "size"), lesiones=("lesion_id", "nunique")).to_string())
    preds = sorted((cab / "preds").glob("*.npy"))
    assert preds, "No hay archivos en preds/"
    filas = []
    for p in preds:
        x = np.load(p)
        assert x.ndim == 1 and len(x) == n_ev, f"{p.name}: {x.shape} no coincide con eval_ids ({n_ev})"
        assert np.isfinite(x).all(), f"{p.name}: tiene valores no finitos"
        filas.append(dict(file=f"preds/{p.name}", **parsear_run(p.stem), n_scores=len(x), sha256=sha256(p)))
    man_pred = pd.DataFrame(filas)
    rc = pd.read_csv(cab / "resumen_corridas.csv")
    print(f"preds: {len(preds)} archivos; resumen_corridas: {len(rc)} filas")
    if len(preds) != len(rc):
        print("  AVISO: el numero de predicciones no coincide con el de corridas; revisa antes de subir.")
    man_pred.to_csv(sal / "predictions_manifest.csv", index=False)
    ev.to_csv(sal / "eval_ids.csv", index=False)

    with zipfile.ZipFile(sal / "predictions_main.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for p in preds:
            z.write(p, f"runs/main/preds/{p.name}")
        z.write(cab / "eval_ids.csv", "runs/main/eval_ids.csv")
        z.write(cab / "resumen_corridas.csv", "runs/main/resumen_corridas.csv")
        z.write(sal / "predictions_manifest.csv", "runs/main/predictions_manifest.csv")
        for extra in ("verificacion.json",):
            if (cab / extra).exists():
                z.write(cab / extra, f"runs/main/{extra}")

    # 2) manifiesto completo sin rutas locales
    man = pd.read_csv(fea / "manifiesto.csv")
    man.drop(columns=[c for c in man.columns if c.lower() in ("ruta", "path", "filepath")]).to_csv(
        sal / "image_manifest.csv", index=False)

    # 3) caracteristicas
    if a.incluir_features:
        with zipfile.ZipFile(sal / "features.zip", "w", zipfile.ZIP_DEFLATED) as z:
            for f in sorted(fea.glob("feats_*.npz")):
                z.write(f, f"features/{f.name}")
            z.write(sal / "image_manifest.csv", "features/image_manifest.csv")
            if (fea / "resumen_extraccion.json").exists():
                z.write(fea / "resumen_extraccion.json", "features/resumen_extraccion.json")

    # 4) versiones de software
    frz = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
    (sal / "requirements_lock.txt").write_text(f"# Python {sys.version.split()[0]}\n" + frz, encoding="utf-8")

    # 5) prueba de reproduccion desde el paquete
    if a.verificar:
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            with zipfile.ZipFile(sal / "predictions_main.zip") as z:
                z.extractall(tmp)
            out = tmp / "check"
            cmd = [sys.executable, a.verificar, "--cabezas", str(tmp / "runs" / "main"), "--salida", str(out), "--B", "2000"]
            print("Verificando:", " ".join(cmd))
            subprocess.run(cmd, check=True)
            nuevo = pd.read_csv(out / "comparaciones_pareadas.csv")
            res = {"filas": len(nuevo)}
            if a.publicado:
                pub = pd.read_csv(a.publicado)
                key = ["backbone", "qubits_d", "k", "comparacion", "conjunto"]
                for t in (pub, nuevo):
                    t["k"] = t["k"].astype(str)
                m = pub.merge(nuevo, on=key, suffixes=("_pub", "_nuevo"))
                for col in ("delta_auc", "ic95_inf", "ic95_sup", "p_bootstrap", "p_holm"):
                    res[f"max_dif_{col}"] = float((m[f"{col}_pub"] - m[f"{col}_nuevo"]).abs().max())
                res["filas_emparejadas"] = len(m)
            (sal / "reproduction_check.json").write_text(json.dumps(res, indent=2))
            print(json.dumps(res, indent=2))

    # 6) inventario y sumas
    archivos = sorted(f for f in sal.iterdir() if f.is_file() and f.name not in ("INVENTORY.csv", "SHA256SUMS.txt"))
    inv = pd.DataFrame([dict(file=f.name, bytes=f.stat().st_size, sha256=sha256(f)) for f in archivos])
    inv.to_csv(sal / "INVENTORY.csv", index=False)
    (sal / "SHA256SUMS.txt").write_text("".join(f"{r.sha256}  {r.file}\n" for r in inv.itertuples()))
    print("\nPaquete listo en", sal)
    print(inv.to_string(index=False))


if __name__ == "__main__":
    main()
