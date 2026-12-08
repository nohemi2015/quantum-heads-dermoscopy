#!/usr/bin/env python3
"""
07_auditoria_duplicados.py
==========================
Auditoria de duplicados entre conjuntos (respuesta al comentario 3 del dictamen).
Para cada imagen del manifiesto (train, val, test, cohorte, isic2018) calcula:
  - SHA-256 del archivo (duplicados exactos byte a byte);
  - pHash de 64 bits (DCT de la imagen en grises 32x32) y dHash de 64 bits, que detectan
    la misma imagen re-codificada, redimensionada o con pequenos cambios de color.
Despues busca pares de imagenes de CONJUNTOS DISTINTOS (o de lesiones distintas dentro del
mismo conjunto) cuya distancia de Hamming sea <= --umbral en ambos hashes.

Que produce en --salida:
  hashes.csv                 image_id, conjunto, lesion_id, sha256, phash, dhash
  pares_exactos.csv          pares con el mismo SHA-256 y distinto lesion_id
  pares_candidatos.csv       pares perceptualmente cercanos (con distancias)
  resumen_duplicados.json    conteos por par de conjuntos
  hoja_candidatos_NN.jpg     hojas de contacto (par lado a lado) para revisar a ojo

Que puede y que no puede descartar (para el texto del articulo):
  - SHA-256 descarta copias identicas del archivo.
  - pHash/dHash detectan la misma foto re-guardada o redimensionada; NO detectan otra foto
    distinta de la misma lesion o del mismo paciente (otro angulo, otro dia).
  - Ninguna comprobacion por imagen establece independencia a nivel de paciente.

Uso (PowerShell, una linea):
  python 07_auditoria_duplicados.py --manifiesto "C:\\proyecto_cuantico\\features\\manifiesto.csv" --salida "C:\\proyecto_cuantico\\auditoria_duplicados"

El manifiesto de 01 ya trae la columna 'ruta' de cada imagen. Requisitos: numpy, pandas,
pillow, scipy.
"""
import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy.fft import dctn

POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def sha256(ruta):
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def hashes(ruta):
    im = Image.open(ruta).convert("L")
    a = np.asarray(im.resize((32, 32), Image.LANCZOS), dtype=np.float64)
    c = dctn(a, norm="ortho")[:8, :8].ravel()
    ph = c > np.median(c[1:])
    b = np.asarray(im.resize((9, 8), Image.LANCZOS), dtype=np.float64)
    dh = (b[:, 1:] > b[:, :-1]).ravel()
    return np.packbits(ph), np.packbits(dh)


def hamming(A, B):
    # A: (n,8) uint8, B: (m,8) uint8 -> (n,m)
    return POP[np.bitwise_xor(A[:, None, :], B[None, :, :])].sum(-1, dtype=np.uint16)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifiesto", required=True)
    ap.add_argument("--salida", required=True)
    ap.add_argument("--umbral", type=int, default=6, help="distancia de Hamming maxima (de 64 bits) en pHash y dHash")
    ap.add_argument("--bloque", type=int, default=1000)
    a = ap.parse_args()
    sal = Path(a.salida)
    sal.mkdir(parents=True, exist_ok=True)

    man = pd.read_csv(a.manifiesto)
    assert "ruta" in man.columns, "El manifiesto no trae la columna 'ruta'"
    n = len(man)
    P = np.zeros((n, 8), np.uint8)
    D = np.zeros((n, 8), np.uint8)
    sh = []
    for i, r in enumerate(man.itertuples()):
        sh.append(sha256(r.ruta))
        P[i], D[i] = hashes(r.ruta)
        if i % 500 == 0:
            print(f"  hashes {i}/{n}", end="\r", flush=True)
    print()
    man["sha256"] = sh
    man["phash"] = [p.tobytes().hex() for p in P]
    man["dhash"] = [d.tobytes().hex() for d in D]
    man.drop(columns=["ruta"]).to_csv(sal / "hashes.csv", index=False)

    # duplicados exactos con distinta lesion
    ex = []
    for _, g in man.groupby("sha256"):
        if g["lesion_id"].nunique() > 1:
            for (i, x), (j, y) in combinations(g.iterrows(), 2):
                if x.lesion_id != y.lesion_id:
                    ex.append(dict(image_a=x.image_id, set_a=x.conjunto, lesion_a=x.lesion_id,
                                   image_b=y.image_id, set_b=y.conjunto, lesion_b=y.lesion_id))
    pd.DataFrame(ex).to_csv(sal / "pares_exactos.csv", index=False)

    # candidatos perceptuales: distinta lesion, ambos hashes cerca
    les = man["lesion_id"].to_numpy()
    cand = []
    for i0 in range(0, n, a.bloque):
        i1 = min(n, i0 + a.bloque)
        dp = hamming(P[i0:i1], P)
        dd = hamming(D[i0:i1], D)
        ii, jj = np.nonzero((dp <= a.umbral) & (dd <= a.umbral))
        for i, j in zip(ii + i0, jj):
            if j > i and les[i] != les[j]:
                cand.append((i, j, int(dp[i - i0, j]), int(dd[i - i0, j])))
        print(f"  comparando {i1}/{n}", end="\r", flush=True)
    print()
    cp = pd.DataFrame([dict(image_a=man.image_id[i], set_a=man.conjunto[i], lesion_a=les[i], dx_a=man.dx[i],
                            image_b=man.image_id[j], set_b=man.conjunto[j], lesion_b=les[j], dx_b=man.dx[j],
                            phash_dist=p, dhash_dist=d) for i, j, p, d in cand])
    if len(cp):
        cp = cp.sort_values(["phash_dist", "dhash_dist"])
    cp.to_csv(sal / "pares_candidatos.csv", index=False)

    def par(x, y):
        return " vs ".join(sorted([x, y]))
    res = {"imagenes": n, "umbral_hamming": a.umbral,
           "exactos_distinta_lesion": len(ex),
           "exactos_por_par_de_conjuntos": pd.Series([par(e["set_a"], e["set_b"]) for e in ex]).value_counts().to_dict() if ex else {},
           "candidatos_perceptuales": int(len(cp)),
           "candidatos_por_par_de_conjuntos": (cp.apply(lambda r: par(r.set_a, r.set_b), axis=1).value_counts().to_dict()
                                               if len(cp) else {})}
    (sal / "resumen_duplicados.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(json.dumps(res, indent=2, ensure_ascii=False))

    # hojas de contacto para revision visual (hasta 120 pares, 12 por hoja)
    ruta = dict(zip(man.image_id, man.ruta))
    for h in range(0, min(len(cp), 120), 12):
        sub = cp.iloc[h:h + 12]
        hoja = Image.new("RGB", (2 * 220 + 30, 240 * len(sub)), "white")
        dr = ImageDraw.Draw(hoja)
        for k, r in enumerate(sub.itertuples()):
            for c, img in enumerate((r.image_a, r.image_b)):
                hoja.paste(Image.open(ruta[img]).convert("RGB").resize((220, 165)), (10 + c * 230, 240 * k + 30))
            dr.text((10, 240 * k + 5), f"{r.image_a} ({r.set_a}, {r.dx_a})  vs  {r.image_b} ({r.set_b}, {r.dx_b})  "
                                       f"pH={r.phash_dist} dH={r.dhash_dist}", fill="black")
        hoja.save(sal / f"hoja_candidatos_{h // 12 + 1:02d}.jpg", quality=85)


if __name__ == "__main__":
    main()
