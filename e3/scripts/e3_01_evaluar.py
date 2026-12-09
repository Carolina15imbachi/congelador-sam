"""Evaluación de estimadores de Tp sobre el Simulador de referencia.
Uso: python scripts/e3_01_evaluar.py dev|prueba
Los filtros SOLO leen *_mediciones.csv; *_verdad.csv se lee aquí, después, para evaluar."""
import sys, pathlib, pickle, time
RAIZ = pathlib.Path(__file__).resolve().parents[2]
E3 = RAIZ / "e3"
sys.path.insert(0, str(RAIZ)); sys.path.insert(0, str(E3))
import numpy as np
from estimadores.modelo_filtro import Modelo, cargar_mediciones, cargar_verdad
from estimadores.kalman import kalman
from estimadores.particulas import particulas
from estimadores import configuracion as cfg

CONJ = sys.argv[1] if len(sys.argv) > 1 else "dev"
SEMILLAS = {"dev": [101, 102, 103, 104, 105], "prueba": [201, 202, 203, 204, 205]}[CONJ]
ESCENARIOS = ("nominal", "puerta_oculta", "perdida", "falla")
OUT = E3 / "resultados"; OUT.mkdir(exist_ok=True)
LIM = (-50.0, -15.0)
UMBRAL_PRUEBA = -24.0       # umbral auxiliar (no normativo) para medir demora de detección
mod3, mod7 = Modelo(False), Modelo(True)


def metodos(med, esc, semilla):
    puerta = "conocida" if esc == "nominal" else "oculta"
    usar = esc == "nominal"
    res = {}
    # Ingenuo: lectura RTD del aire como Tp (magnitudes distintas), intervalo ±1.96·u_RTD
    z = med["z"][:, 0].copy()
    for k in range(1, len(z)):              # sin dato: el registrador conserva la última lectura
        if np.isnan(z[k]): z[k] = z[k - 1]
    res["Aire RTD (ingenuo)"] = dict(Tp=z, L=z - 1.96 * cfg.SD_TOTAL[0], U=z + 1.96 * cfg.SD_TOTAL[0], costo_us_muestra=0.0, fallas=0)
    Q, R, P0 = cfg.matrices(False, puerta)
    res["KF base (3 estados)"] = kalman(med, mod3, cfg.inicial(med["z"][0], False), P0, Q, R, usar)
    Q, R, P0 = cfg.matrices(True, puerta)
    x0 = cfg.inicial(med["z"][0], True)
    res["KF aumentado"] = kalman(med, mod7, x0, P0, Q, R, usar)
    for N in (200, 1000, 5000):
        res[f"PF {N}"] = particulas(med, mod7, x0, P0, Q, R, N=N, semilla=semilla, usar_puerta=usar)
    if not usar:
        res["PF 1000 + modo puerta"] = particulas(med, mod7, x0, P0, Q, R, N=1000, semilla=semilla, usar_puerta=False, modo_puerta=True)
    return res


def condiciones(v, esc):
    t = v["t_s"]; d = v["puerta_real"] > 0
    tsc = np.zeros_like(t); ult = -np.inf
    for k in range(len(t)):
        if d[k]: ult = t[k]
        tsc[k] = 0 if d[k] else t[k] - ult
    falla = (esc == "falla") & (t >= 4 * 3600) & (t < 6 * 3600)
    perd = (esc == "perdida") & (t >= 6 * 3600) & (t < 6 * 3600 + 600)
    pert = (tsc < 600) & ~falla & ~perd
    est = ~pert & ~falla & ~perd
    return dict(estable=est, perturbacion=pert, falla=falla, perdida=perd, todo=np.ones_like(est))


def clasificar(L, U):
    fuera = (L > LIM[1]) | (U < LIM[0])
    dentro = (L >= LIM[0]) & (U <= LIM[1])
    return np.where(fuera, 2, np.where(dentro, 0, 1))


def evaluar(o, v, cond):
    T = v["T_producto_C"]; e = o["Tp"] - T
    cub = (o["L"] <= T) & (T <= o["U"]); ancho = o["U"] - o["L"]
    r = {"costo_us_muestra": o["costo_us_muestra"], "fallas": o.get("fallas", 0)}
    for c, m in cond.items():
        if m.sum() == 0: continue
        r[c] = dict(n=int(m.sum()), se=float(e[m].sum()), se2=float((e[m] ** 2).sum()), cub=int(cub[m].sum()),
                    ancho=float(ancho[m].sum()), meta=int((ancho[m] <= 2.0).sum()))
    cl = clasificar(o["L"], o["U"])
    verd_fuera = (T < LIM[0]) | (T > LIM[1])
    r["alarma"] = dict(fuera=int((cl == 2).sum()), indet=int((cl == 1).sum()), verdad_fuera=int(verd_fuera.sum()),
                       falsas=int(((cl == 2) & ~verd_fuera).sum()), omisiones=int((verd_fuera & (cl != 2)).sum()))
    # Umbral auxiliar: demora de detección confirmada (L > umbral) frente al cruce verdadero
    t = v["t_s"]; kv = np.nonzero(T > UMBRAL_PRUEBA)[0]; kd = np.nonzero(o["L"] > UMBRAL_PRUEBA)[0]
    kfa = np.nonzero((o["L"] > UMBRAL_PRUEBA) & (T <= UMBRAL_PRUEBA))[0]
    r["umbral_aux"] = dict(cruza=bool(kv.size), t_verdad=float(t[kv[0]]) if kv.size else None,
                           t_det=float(t[kd[0]]) if kd.size else None, muestras_falsas=int(kfa.size),
                           demora_s=float(t[kd[0]] - t[kv[0]]) if (kv.size and kd.size and kd[0] >= kv[0]) else None,
                           omision=bool(kv.size and not np.any(o["L"][kv[0]:] > UMBRAL_PRUEBA)))
    if "neff" in o:
        r["pf"] = dict(neff_medio=float(o["neff"].mean()), neff_min=float(o["neff"].min()), remuestreos=int(o["remuestreos"].sum()),
                       degeneracion=int(o["degeneracion"]), sd_sesgo_fin=o["sd_sesgo"][-1].tolist())
    if "nis" in o:
        nis = o["nis"][~np.isnan(o["nis"])]
        r["kf"] = dict(nis_medio=float(nis.mean()), sd_Tp_fin=float(np.sqrt(o["P"][-1, 1, 1])))
    return r


if __name__ == "__main__":
    resumen, series = {}, {}
    for esc in ESCENARIOS:
        for s in SEMILLAS:
            t0 = time.time()
            med = cargar_mediciones(E3 / "datos" / f"{esc}_{s}_mediciones.csv")
            res = metodos(med, esc, s)
            v = cargar_verdad(E3 / "datos" / f"{esc}_{s}_verdad.csv")      # solo después de filtrar
            cond = condiciones(v, esc)
            for nom, o in res.items():
                resumen[(esc, s, nom)] = evaluar(o, v, cond)
            if s == SEMILLAS[0]:
                keep = ("Tp", "L", "U", "x", "neff", "remuestreos", "nis", "e", "S_diag", "sd_sesgo", "p_abierta")
                series[esc] = dict(verdad=v, med=med, **{nom: {k: o[k] for k in keep if k in o} for nom, o in res.items()})
                if "KF aumentado" in res:
                    series[esc]["KF aumentado"]["P_diag"] = np.diagonal(res["KF aumentado"]["P"], axis1=1, axis2=2)
            print(CONJ, esc, s, f"{time.time() - t0:.0f} s", flush=True)
    pickle.dump(dict(resumen=resumen, series=series), open(OUT / f"e3_{CONJ}.pkl", "wb"))
