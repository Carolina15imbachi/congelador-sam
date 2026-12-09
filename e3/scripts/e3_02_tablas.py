"""Tabla única de comparación (métodos × escenarios) y métricas auxiliares. Uso: python scripts/e3_02_tablas.py dev|prueba"""
import sys, pathlib, pickle, json
import numpy as np
E3 = pathlib.Path(__file__).resolve().parents[1]
CONJ = sys.argv[1] if len(sys.argv) > 1 else "dev"
D = pickle.load(open(E3 / "resultados" / f"e3_{CONJ}.pkl", "rb"))["resumen"]
ESC = ("nominal", "puerta_oculta", "perdida", "falla")
METODOS = list(dict.fromkeys(k[2] for k in D))


def agg(esc, met, cond):
    rs = [v for (e, s, m), v in D.items() if e == esc and m == met and cond in v]
    if not rs: return None
    n = sum(r[cond]["n"] for r in rs)
    return dict(n=n, rmse=np.sqrt(sum(r[cond]["se2"] for r in rs) / n), sesgo=sum(r[cond]["se"] for r in rs) / n,
                ancho=sum(r[cond]["ancho"] for r in rs) / n, cob=sum(r[cond]["cub"] for r in rs) / n,
                meta=sum(r[cond]["meta"] for r in rs) / n)


tabla = []
for esc in ESC:
    for met in METODOS:
        rs = [v for (e, s, m), v in D.items() if e == esc and m == met]
        if not rs: continue
        fila = dict(escenario=esc, metodo=met)
        for cond in ("todo", "estable", "perturbacion", "falla", "perdida"):
            a = agg(esc, met, cond)
            if a: fila[cond] = a
        fila["costo_us"] = float(np.mean([r["costo_us_muestra"] for r in rs]))
        fila["fallas"] = int(sum(r["fallas"] for r in rs))
        fila["alarma"] = {k: int(sum(r["alarma"][k] for r in rs)) for k in rs[0]["alarma"]}
        ua = [r["umbral_aux"] for r in rs]
        fila["umbral_aux"] = dict(cruces=sum(u["cruza"] for u in ua), omisiones=sum(u["omision"] for u in ua),
                                  demora_s=[u["demora_s"] for u in ua if u["demora_s"] is not None],
                                  muestras_falsas=sum(u["muestras_falsas"] for u in ua))
        if "pf" in rs[0]:
            fila["pf"] = dict(neff_medio=float(np.mean([r["pf"]["neff_medio"] for r in rs])), neff_min=float(np.min([r["pf"]["neff_min"] for r in rs])),
                              remuestreos=float(np.mean([r["pf"]["remuestreos"] for r in rs])), degeneracion=float(np.mean([r["pf"]["degeneracion"] for r in rs])),
                              sd_sesgo_fin=np.mean([r["pf"]["sd_sesgo_fin"] for r in rs], 0).tolist())
        if "kf" in rs[0]:
            fila["kf"] = dict(nis_medio=float(np.mean([r["kf"]["nis_medio"] for r in rs])), sd_Tp_fin=float(np.mean([r["kf"]["sd_Tp_fin"] for r in rs])))
        tabla.append(fila)
json.dump(tabla, open(E3 / "resultados" / f"e3_tabla_{CONJ}.json", "w"), indent=1)

print(f"=== {CONJ} ===  (RMSE, sesgo, ancho medio, cobertura en °C sobre todas las muestras; cob_est = estable)")
for f in tabla:
    t = f["todo"]; es = f.get("estable", {})
    extra = ""
    if "pf" in f: extra = f"Neff {f['pf']['neff_medio']:.0f} rem {f['pf']['remuestreos']:.0f} deg {f['pf']['degeneracion']:.0f} sdb {np.round(f['pf']['sd_sesgo_fin'],3)}"
    if "kf" in f: extra = f"NIS {f['kf']['nis_medio']:.2f}"
    ua = f["umbral_aux"]
    print(f"{f['escenario']:13s} {f['metodo']:22s} rmse {t['rmse']:.3f} sesgo {t['sesgo']:+.3f} ancho {t['ancho']:.3f} cob {t['cob']:.3f} cob_est {es.get('cob', np.nan):.3f} meta {t['meta']:.2f} "
          f"costo {f['costo_us']:.0f}us fallas {f['fallas']} alarm(f/i) {f['alarma']['fuera']}/{f['alarma']['indet']} aux(cr {ua['cruces']} om {ua['omisiones']} dem {ua['demora_s']} fals {ua['muestras_falsas']}) {extra}")
