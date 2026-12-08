#!/usr/bin/env python3
"""
07b_hojas_restantes.py
Genera las hojas de contacto de los pares candidatos que 07 no dibujo (07 se detenia en 120).
No recalcula hashes: solo lee pares_candidatos.csv y las rutas del manifiesto.

Uso (una linea):
  python 07b_hojas_restantes.py --manifiesto "C:\\proyecto_cuantico\\features\\manifiesto.csv" --dir "C:\\proyecto_cuantico\\auditoria_duplicados" --desde 120
"""
import argparse
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw

ap = argparse.ArgumentParser()
ap.add_argument("--manifiesto", required=True)
ap.add_argument("--dir", required=True)
ap.add_argument("--desde", type=int, default=120)
a = ap.parse_args()
d = Path(a.dir)
man = pd.read_csv(a.manifiesto)
ruta = dict(zip(man.image_id, man.ruta))
cp = pd.read_csv(d / "pares_candidatos.csv")
for h in range(a.desde, len(cp), 12):
    sub = cp.iloc[h:h + 12]
    hoja = Image.new("RGB", (2 * 220 + 30, 240 * len(sub)), "white")
    dr = ImageDraw.Draw(hoja)
    for k, r in enumerate(sub.itertuples()):
        for c, img in enumerate((r.image_a, r.image_b)):
            hoja.paste(Image.open(ruta[img]).convert("RGB").resize((220, 165)), (10 + c * 230, 240 * k + 30))
        dr.text((10, 240 * k + 5), f"{r.image_a} ({r.set_a}, {r.dx_a})  vs  {r.image_b} ({r.set_b}, {r.dx_b})  "
                                   f"pH={r.phash_dist} dH={r.dhash_dist}", fill="black")
    f = d / f"hoja_candidatos_{h // 12 + 1:02d}.jpg"
    hoja.save(f, quality=85)
    print("guardada", f)
