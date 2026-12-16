#!/usr/bin/env python3
"""
09_revision2.py
===============
Analisis pedidos en la segunda revision interna (Elicit, comentarios 1 y 2).

A) Precision Monte Carlo del bootstrap.
   Repite el bootstrap por lesion con muchas mas replicas (--B, 20,000 por defecto) y con
   una semilla aleatoria distinta de la publicada (--semilla, 7 por defecto), en bloques
   para no llenar la memoria. De las MISMAS replicas salen:
     - el bootstrap condicional (promedio sobre semillas; analisis primario), y
     - el bootstrap jerarquico (remuestrea semillas en cada replica).
   Despues compara las decisiones de Holm con las publicadas (B = 2,000).

B) Sensibilidad al casi-duplicado validacion / cohorte reservada.
   Quita de la cohorte reservada la imagen --excluir (ISIC_0027636 por defecto), deja fijos
   todos los modelos y puntajes, y recalcula: (1) el AUC de cada corrida, (2) la diferencia
   pareada promediada sobre semillas y (3) el bootstrap condicional por lesion con B = 2,000
   y la semilla publicada, con sus decisiones de Holm.

Salidas en --salida:
  A_condicional_B<B>.csv, A_jerarquico_B<B>.csv, A_decisiones.csv
  B_auc_por_corrida.csv, B_diferencias.csv, B_bootstrap_sin_duplicado.csv
  resumen_revision2.json   (todo lo que hay que reportar en el articulo)

Uso (PowerShell, una linea):
  python 09_revision2.py --cabezas "C:\\proyecto_cuantico\\cabezas" --publicado "C:\\proyecto_cuantico\\analisis\\comparaciones_pareadas.csv" --jerarquico "C:\\proyecto_cuantico\\revision\\B_jerarquico.csv" --salida "C:\\proyecto_cuantico\\revision2"

Tarda aproximadamente diez veces lo que tardo el bootstrap original (B = 2,000): deja la
computadora encendida. Con --B 2000 se puede hacer una prueba rapida.
"""
import argparse
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("an", AQUI / "03_analizar.py")
an = importlib.util.module_from_spec(spec)
spec.loader.exec_module(an)

CONJ = an.CONJUNTOS
PARES = an.PARES


def holm_por_familia(df, col):
    return df.groupby(["comparacion", "conjunto"])[col].transform(an.holm)


def preparar(cab):
    r = an.cargar(cab)
    ids = pd.read_csv(Path(cab) / "eval_ids.csv")
    cache = {}

    def preds(run_id):
        if run_id not in cache:
            cache[run_id] = np.load(Path(cab) / "preds" / f"{run_id.replace('|', '_')}.npy").astype(np.float64)
        return cache[run_id]

    combos = r[["backbone", "qubits_d", "k"]].drop_duplicates()
    combos = combos[combos["qubits_d"] > 0]
    lista = []
    for _, cb in combos.iterrows():
        sub = r[(r["backbone"] == cb.backbone) & (r["qubits_d"] == cb.qubits_d) & (r["k"] == cb.k)]
        for a, b in PARES:
            A = sub[sub["cabeza"] == a].set_index("semilla")["run_id"]
            Bm = sub[sub["cabeza"] == b].set_index("semilla")["run_id"]
            sem = sorted(set(A.index) & set(Bm.index))
            if sem:
                lista.append((cb.backbone, int(cb.qubits_d), str(cb.k), f"{a} - {b}", [(A[s], Bm[s]) for s in sem]))
    return r, ids, preds, lista


def bootstrap(ids, preds, lista, B, semilla, bloque, mascara_extra=None):
    """Devuelve dos DataFrames (condicional, jerarquico) con delta, IC y p para cada comparacion y conjunto."""
    rng = np.random.default_rng(semilla)
    y = ids["label"].to_numpy()
    masc = {}
    for c in CONJ:
        m = (ids["conjunto"] == c).to_numpy()
        if mascara_extra is not None:
            m = m & mascara_extra
        masc[c] = m
    # observados
    obs = {}
    for (bb, d, k, comp, pares) in lista:
        for c in CONJ:
            m, yc = masc[c], y[masc[c]]
            uno = np.ones((1, m.sum()), dtype=np.int32)
            obs[(bb, d, k, comp, c)] = np.array([an.auc_ponderada(preds(pa)[m], yc, uno)[0] - an.auc_ponderada(preds(pb)[m], yc, uno)[0]
                                                 for pa, pb in pares])
    # replicas por semilla, en bloques
    boot = {key: [] for key in obs}
    hechos = 0
    t0 = time.time()
    while hechos < B:
        nb = min(bloque, B - hechos)
        W = {c: an.pesos_lesion(ids.loc[masc[c], "lesion_id"].to_numpy(), nb, rng) for c in CONJ}
        for (bb, d, k, comp, pares) in lista:
            for c in CONJ:
                m, yc = masc[c], y[masc[c]]
                boot[(bb, d, k, comp, c)].append(np.stack([an.auc_ponderada(preds(pa)[m], yc, W[c]) - an.auc_ponderada(preds(pb)[m], yc, W[c])
                                                           for pa, pb in pares]))
        hechos += nb
        print(f"  replicas {hechos}/{B}  ({(time.time() - t0) / 60:.1f} min)", flush=True)
    rng_j = np.random.default_rng(semilla + 1)
    fil_c, fil_j = [], []
    for key, partes in boot.items():
        M = np.concatenate(partes, axis=1)  # semillas x B
        ns = M.shape[0]
        cond = M.mean(0)
        elige = rng_j.integers(0, ns, size=(B, ns))
        jer = M[elige, np.arange(B)[:, None]].mean(1)
        bb, d, k, comp, c = key
        base = {"backbone": bb, "qubits_d": d, "k": k, "comparacion": comp, "conjunto": c, "delta": float(obs[key].mean())}
        for dist, fil in ((cond, fil_c), (jer, fil_j)):
            lo, hi = (dist <= 0).mean(), (dist >= 0).mean()
            fil.append({**base, "ic_inf": np.percentile(dist, 2.5), "ic_sup": np.percentile(dist, 97.5),
                        "p": max(min(1.0, 2 * min(lo, hi)), 1 / B), "replicas_que_cruzan": int(min((dist <= 0).sum(), (dist >= 0).sum()))})
    out = []
    for fil in (fil_c, fil_j):
        df = pd.DataFrame(fil)
        df["p_holm"] = holm_por_familia(df, "p")
        out.append(df)
    return out[0], out[1]


def conteos(df, col="p_holm"):
    g = df.assign(sig=(df[col] < 0.05) & (df["delta"] < 0), sigq=(df[col] < 0.05) & (df["delta"] > 0))
    return g.groupby(["comparacion", "conjunto"]).agg(a_favor_clasico=("sig", "sum"), a_favor_cuantico=("sigq", "sum")).reset_index()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cabezas", required=True)
    ap.add_argument("--publicado", required=True, help="comparaciones_pareadas.csv publicado (B = 2000)")
    ap.add_argument("--jerarquico", required=True, help="B_jerarquico.csv publicado (B = 2000)")
    ap.add_argument("--salida", required=True)
    ap.add_argument("--B", type=int, default=20000)
    ap.add_argument("--semilla", type=int, default=7)
    ap.add_argument("--bloque", type=int, default=1000)
    ap.add_argument("--excluir", default="ISIC_0027636")
    a = ap.parse_args()
    sal = Path(a.salida)
    sal.mkdir(parents=True, exist_ok=True)
    r, ids, preds, lista = preparar(a.cabezas)
    print(f"{len(lista)} combinaciones x {len(CONJ)} conjuntos = {len(lista) * len(CONJ)} comparaciones")
    res = {"B": a.B, "semilla": a.semilla}
    key = ["backbone", "qubits_d", "k", "comparacion", "conjunto"]

    # ---------------- B) casi-duplicado (rapido: va primero)
    print(f"B) sin {a.excluir} en la cohorte reservada")
    assert a.excluir in set(ids["image_id"]), f"{a.excluir} no esta en eval_ids.csv"
    assert ids.loc[ids["image_id"] == a.excluir, "conjunto"].iloc[0] == "cohorte"
    keep = (ids["image_id"] != a.excluir).to_numpy()
    y = ids["label"].to_numpy()
    mc = (ids["conjunto"] == "cohorte").to_numpy()
    filas = []
    for rid in r["run_id"]:
        p = preds(rid)
        uno = np.ones((1, mc.sum()), dtype=np.int32)
        uno2 = np.ones((1, (mc & keep).sum()), dtype=np.int32)
        a1 = an.auc_ponderada(p[mc], y[mc], uno)[0]
        a2 = an.auc_ponderada(p[mc & keep], y[mc & keep], uno2)[0]
        filas.append({"run_id": rid, "auc_cohorte": a1, "auc_sin_duplicado": a2, "cambio": a2 - a1})
    auc = pd.DataFrame(filas)
    auc.to_csv(sal / "B_auc_por_corrida.csv", index=False, float_format="%.8g")
    c0, _ = bootstrap(ids, preds, lista, 1, 0, 1)                      # observados con todo
    c1, _ = bootstrap(ids, preds, lista, 1, 0, 1, mascara_extra=keep)  # observados sin el duplicado
    dif = c0[key + ["delta"]].merge(c1[key + ["delta"]], on=key, suffixes=("", "_sin"))
    dif = dif[dif["conjunto"] == "cohorte"]
    dif["cambio"] = dif["delta_sin"] - dif["delta"]
    dif.to_csv(sal / "B_diferencias.csv", index=False, float_format="%.8g")
    bs, _ = bootstrap(ids, preds, lista, 2000, 2026, 1000, mascara_extra=keep)
    bs.to_csv(sal / "B_bootstrap_sin_duplicado.csv", index=False, float_format="%.6g")
    pub = pd.read_csv(a.publicado)
    pub["k"] = pub["k"].astype(str)
    pubc = pub[pub["conjunto"] == "cohorte"]
    cmpb = pubc[key + ["p_holm", "delta_auc"]].merge(bs[bs["conjunto"] == "cohorte"][key + ["p_holm", "delta"]], on=key)
    res["duplicado"] = {
        "imagen_excluida": a.excluir,
        "max_cambio_auc_por_corrida": float(auc["cambio"].abs().max()),
        "max_cambio_diferencia_pareada": float(dif["cambio"].abs().max()),
        "decisiones_holm_cohorte_cambiadas": int(((cmpb["p_holm_x"] < 0.05) != (cmpb["p_holm_y"] < 0.05)).sum()),
        "conteos_cohorte_sin_duplicado": conteos(bs[bs["conjunto"] == "cohorte"]).to_dict("records"),
    }
    print(json.dumps(res["duplicado"], indent=2, default=str))

    # ---------------- A) bootstrap con mas replicas y otra semilla
    print(f"A) bootstrap con B = {a.B}, semilla {a.semilla}")
    cond, jer = bootstrap(ids, preds, lista, a.B, a.semilla, a.bloque)
    cond.to_csv(sal / f"A_condicional_B{a.B}.csv", index=False, float_format="%.6g")
    jer.to_csv(sal / f"A_jerarquico_B{a.B}.csv", index=False, float_format="%.6g")
    hj = pd.read_csv(a.jerarquico)
    hj["k"] = hj["k"].astype(str)
    dc = pub[key + ["p_holm", "ic95_inf", "ic95_sup"]].merge(cond[key + ["p_holm", "ic_inf", "ic_sup", "p", "delta"]], on=key)
    dj = hj[key + ["p_holm", "ic_inf", "ic_sup"]].merge(jer[key + ["p_holm", "ic_inf", "ic_sup", "p", "delta"]], on=key, suffixes=("_pub", ""))
    dec = []
    for nombre, d, pp, pn in (("condicional", dc, "p_holm_x", "p_holm_y"), ("jerarquico", dj, "p_holm_pub", "p_holm")):
        cambio = (d[pp] < 0.05) != (d[pn] < 0.05)
        dec.append({"analisis": nombre, "comparaciones": len(d), "decisiones_holm_cambiadas": int(cambio.sum()),
                    "detalle": d.loc[cambio, key + [pp, pn]].to_dict("records")})
    pd.DataFrame([{k: v for k, v in x.items() if k != "detalle"} for x in dec]).to_csv(sal / "A_decisiones.csv", index=False)
    res["bootstrap_grande"] = {
        "decisiones": dec,
        "conteos_condicional": conteos(cond).to_dict("records"),
        "conteos_jerarquico": conteos(jer).to_dict("records"),
        "p_en_el_piso_condicional": int((cond["p"] <= 1 / a.B + 1e-15).sum()),
        "max_dif_ic_condicional": float(max((dc["ic95_inf"] - dc["ic_inf"]).abs().max(), (dc["ic95_sup"] - dc["ic_sup"]).abs().max())),
        "max_dif_ic_jerarquico": float(max((dj["ic_inf_pub"] - dj["ic_inf"]).abs().max(), (dj["ic_sup_pub"] - dj["ic_sup"]).abs().max())),
        "positivas_significativas": int(((cond["p_holm"] < 0.05) & (cond["delta"] > 0)).sum() + ((jer["p_holm"] < 0.05) & (jer["delta"] > 0)).sum()),
    }
    (sal / "resumen_revision2.json").write_text(json.dumps(res, indent=2, default=str, ensure_ascii=False))
    print(json.dumps({k: v for k, v in res["bootstrap_grande"].items() if not k.startswith("conteos")}, indent=2, default=str))
    print("\nListo. Manda la carpeta", sal)


if __name__ == "__main__":
    main()
