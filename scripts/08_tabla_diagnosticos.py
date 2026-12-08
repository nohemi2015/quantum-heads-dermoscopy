#!/usr/bin/env python3
"""
08_tabla_diagnosticos.py
========================
Conteos por diagnostico y por tipo de confirmacion diagnostica en cada conjunto
(respuesta al comentario 6 del dictamen). Produce dos tablas para el Online Resource 1.

Entradas:
  --manifiesto   manifiesto.csv de 01 (image_id, lesion_id, dx, conjunto, label)
  --ham-meta     HAM10000_metadata.csv (columna dx_type: histo, follow_up, consensus, confocal)
  --isic-meta    opcional: ISIC2018_Task3_Test_LesionGroupings.csv (columna diagnosis_confirm_type)

Salidas en --salida:
  diagnosticos_por_conjunto.csv / tab_S7_dx.tex          imagenes y lesiones por diagnostico
  confirmacion_por_conjunto.csv / tab_S8_dxtype.tex      imagenes por tipo de confirmacion

Uso (PowerShell, una linea):
  python 08_tabla_diagnosticos.py --manifiesto "C:\\proyecto_cuantico\\features\\manifiesto.csv" --ham-meta "C:\\...\\HAM10000_metadata.csv" --isic-meta "C:\\...\\ISIC2018_Task3_Test_LesionGroupings.csv" --salida "C:\\proyecto_cuantico\\tablas_dx"
"""
import argparse
from pathlib import Path

import pandas as pd

ORDEN_CONJ = ["train", "val", "test", "cohorte", "isic2018"]
NOMBRE = {"train": "Training", "val": "Validation", "test": "Internal test", "cohorte": "Reserved cohort",
          "isic2018": "ISIC 2018 test"}
ORDEN_DX = ["mel", "bcc", "akiec", "nv", "bkl", "df", "vasc"]
TIPOS = {"histo": "Histopathology", "follow_up": "Follow-up", "consensus": "Expert consensus",
         "confocal": "Confocal microscopy", "single image expert consensus": "Expert consensus",
         "serial imaging showing no change": "Follow-up", "confocal microscopy with consensus dermoscopy": "Confocal microscopy"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifiesto", required=True)
    ap.add_argument("--ham-meta", required=True)
    ap.add_argument("--isic-meta", default="")
    ap.add_argument("--salida", required=True)
    a = ap.parse_args()
    sal = Path(a.salida)
    sal.mkdir(parents=True, exist_ok=True)

    man = pd.read_csv(a.manifiesto)
    man["image_id"] = man["image_id"].str.upper()
    ham = pd.read_csv(a.ham_meta)[["image_id", "dx_type"]]
    ham["image_id"] = ham["image_id"].str.upper()
    tipo = dict(zip(ham.image_id, ham.dx_type))
    if a.isic_meta:
        im = pd.read_csv(a.isic_meta)
        col_id = [c for c in im.columns if c.lower() in ("image", "image_id", "isic_id")][0]
        col_t = [c for c in im.columns if "confirm" in c.lower() or c.lower() == "dx_type"][0]
        tipo.update(dict(zip(im[col_id].str.upper(), im[col_t])))
    man["dx_type"] = man["image_id"].map(tipo).fillna("not available")
    man["dx_type_en"] = man["dx_type"].map(lambda t: TIPOS.get(str(t).lower(), "Not available"))

    conj = [c for c in ORDEN_CONJ if c in set(man.conjunto)]
    # Tabla 1: diagnosticos
    filas = []
    for dx in ORDEN_DX:
        f = {"dx": dx}
        for c in conj:
            g = man[(man.conjunto == c) & (man.dx == dx)]
            f[f"{c}_img"], f[f"{c}_les"] = len(g), g.lesion_id.nunique()
        filas.append(f)
    t1 = pd.DataFrame(filas)
    t1.to_csv(sal / "diagnosticos_por_conjunto.csv", index=False)
    with open(sal / "tab_S7_dx.tex", "w", encoding="utf-8") as fh:
        fh.write("\\begin{tabular}{l" + "rr" * len(conj) + "}\n\\toprule\n")
        fh.write(" & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{NOMBRE[c]}}}" for c in conj) + " \\\\\n")
        fh.write("Diagnosis & " + " & ".join("Images & Lesions" for _ in conj) + " \\\\\n\\midrule\n")
        for r in t1.itertuples(index=False):
            r = r._asdict()
            fh.write(f"\\texttt{{{r['dx']}}} & " + " & ".join(f"{r[f'{c}_img']:,} & {r[f'{c}_les']:,}" for c in conj) + " \\\\\n")
        fh.write("\\midrule\nTotal & " + " & ".join(
            f"{(man.conjunto == c).sum():,} & {man[man.conjunto == c].lesion_id.nunique():,}" for c in conj) + " \\\\\n")
        fh.write("\\bottomrule\n\\end{tabular}\n")

    # Tabla 2: tipo de confirmacion (imagenes), separado por clase
    t2 = (man.assign(clase=man.label.map({1: "malignant", 0: "benign"}))
          .groupby(["conjunto", "clase", "dx_type_en"]).size().unstack("dx_type_en", fill_value=0))
    t2.to_csv(sal / "confirmacion_por_conjunto.csv")
    tipos = [t for t in ["Histopathology", "Follow-up", "Expert consensus", "Confocal microscopy", "Not available"]
             if t in t2.columns]
    with open(sal / "tab_S8_dxtype.tex", "w", encoding="utf-8") as fh:
        fh.write("\\begin{tabular}{ll" + "r" * len(tipos) + "}\n\\toprule\n")
        fh.write("Set & Class & " + " & ".join(tipos) + " \\\\\n\\midrule\n")
        for c in conj:
            for cl in ("malignant", "benign"):
                if (c, cl) in t2.index:
                    fh.write(f"{NOMBRE[c]} & {cl} & " + " & ".join(f"{int(t2.loc[(c, cl), t]):,}" for t in tipos) + " \\\\\n")
        fh.write("\\bottomrule\n\\end{tabular}\n")
    print(t1.to_string(index=False))
    print()
    print(t2.to_string())
    print("\nTablas en", sal)


if __name__ == "__main__":
    main()
