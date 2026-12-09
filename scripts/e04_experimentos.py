"""Pasos 5 y 6: experimentos Monte Carlo con números aleatorios comunes, convergencia y validación.

Conjuntos: desarrollo = semillas 101-105, prueba = 201-205 (160 trayectorias por semilla => 800).
Escenarios de proceso: sellante nominal / fuga duplicada (Gs x2), sin falla / falla 2 h desde la hora 4.
Métodos de medición de aire: RTD, NTC, fusión RTD+NTC (mejora A), promedio móvil RTD 3 muestras (mejora B).
Pared: canal de pared contra Tw.
Uso:  python scripts/e04_experimentos.py dev|prueba
"""
import sys, pathlib, json, pickle
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
from gemelo import medicion as m
from gemelo.realizacion import sortear_realizacion
from gemelo.simulacion import simular

OUT = pathlib.Path(__file__).resolve().parents[1] / "resultados"
CONJ = sys.argv[1] if len(sys.argv) > 1 else "dev"
SEMILLAS = {"dev": [101, 102, 103, 104, 105], "prueba": [201, 202, 203, 204, 205]}[CONJ]
NPS = 160
FALLA = (4 * 3600.0, 6 * 3600.0)
LIM = (-50.0, -15.0)
META_ANCHO = 2.0

# Incertidumbres estándar del presupuesto calibrado (e03, fijadas con desarrollo antes de prueba)
U = json.load(open(OUT / "e03_incertidumbre.json"))
u_c = {r["canal"]: r["u_lineal"] for r in U["casos"] if r["calibrado"]}
u_ruido_rtd = m.SIGMA["rtd"]
u_resto_rtd = np.sqrt(u_c["rtd"] ** 2 - u_ruido_rtd ** 2)
U_MET = {
    "rtd": u_c["rtd"], "ntc": u_c["ntc"], "pared": u_c["pared"],
    "fusion": 1 / np.sqrt(1 / u_c["rtd"] ** 2 + 1 / u_c["ntc"] ** 2),
    "rtd_mm3": np.sqrt(u_ruido_rtd ** 2 / 3 + u_resto_rtd ** 2),
}
W_RTD = u_c["ntc"] ** 2 / (u_c["rtd"] ** 2 + u_c["ntc"] ** 2)

ESCENARIOS = {
    "nominal": dict(Gs=1.0, falla=None), "nominal_falla": dict(Gs=1.0, falla=FALLA),
    "fuga2x": dict(Gs=2.0, falla=None), "fuga2x_falla": dict(Gs=2.0, falla=FALLA),
}
CONDS = ("estable", "perturbacion", "falla")


def mascaras(sim, falla):
    t = sim["t"]; d = sim["d"]
    N, M = d.shape
    tsc = np.full((N, M), np.inf)  # tiempo desde el último cierre
    ultimo = np.full(N, -np.inf)
    for j in range(M):
        abierta = d[:, j] > 0
        ultimo = np.where(abierta, t[j], ultimo)
        tsc[:, j] = np.where(abierta, 0.0, t[j] - ultimo)
    en_falla = np.zeros((N, M), bool)
    if falla is not None:
        en_falla[:, (t >= falla[0]) & (t < falla[1])] = True
    pert = (tsc < 600.0) & ~en_falla
    est = ~pert & ~en_falla
    return dict(estable=est, perturbacion=pert, falla=en_falla)


def mm3(x):
    y = x.copy()
    y[:, 2:] = (x[:, 2:] + x[:, 1:-1] + x[:, :-2]) / 3
    return y


def estadisticas(err, u, masc):
    """Por trayectoria: n, suma e, suma e^2, cubiertos (|e| <= 1.96u)."""
    cub = np.abs(err) <= 1.96 * u
    out = {}
    for c, mk in masc.items():
        out[c] = np.stack([mk.sum(1), np.where(mk, err, 0).sum(1), np.where(mk, err ** 2, 0).sum(1),
                           (cub & mk).sum(1)], axis=1)
    return out


def clasificar(L, Uu):
    fuera = (L > LIM[1]) | (Uu < LIM[0])
    dentro = (L >= LIM[0]) & (Uu <= LIM[1])
    return np.where(fuera, 2, np.where(dentro, 0, 1))  # 0 dentro, 1 indeterminado, 2 fuera confirmado


def correr():
    reg = {e: {"traj": [], "stats": {}} for e in ESCENARIOS}
    ejemplo = None
    for s in SEMILLAS:
        R = sortear_realizacion(s, NPS)
        # ruido de medición común a todos los escenarios
        rr = R["rng_ruido"]
        M = int(12 * 3600 / 10) + 1
        ruido = {c: rr.normal(0, m.SIGMA[c], (NPS, M)) for c in ("rtd", "ntc", "pared")}
        for nombre, esc in ESCENARIOS.items():
            P = dict(R["P"]); P["Gs"] = R["P"]["Gs"] * esc["Gs"]
            sim = simular(P, R["puertas"], falla=esc["falla"])
            z = {}
            for c in ("rtd", "ntc"):
                n = m.codigos(sim["Ta"], R["inst"], c, ruido[c])
                z[c], sat = m.invertir(n, R["cal"], c)
                assert not sat.any()
            z["pared"] = m.medir_pared(sim["Tw"], R["inst"], ruido["pared"], R["cal"])
            z["fusion"] = W_RTD * z["rtd"] + (1 - W_RTD) * z["ntc"]
            z["rtd_mm3"] = mm3(z["rtd"])
            masc = mascaras(sim, esc["falla"])
            for met in U_MET:
                ref = sim["Tw"] if met == "pared" else sim["Ta"]
                st = estadisticas(z[met] - ref, U_MET[met], masc)
                for c in CONDS:
                    reg[nombre]["stats"].setdefault((met, c), []).append(st[c])
            # Producto y recuperación
            t = sim["t"]; Tp = sim["Tp"]; Ta = sim["Ta"]
            fuera_p = (Tp < LIM[0]) | (Tp > LIM[1])
            info = dict(Tp_max=Tp.max(1), Ta_max=Ta.max(1), t_fuera_Tp=fuera_p.sum(1) * 10.0,
                        exc_Tp=fuera_p.any(1), ciclo_trabajo=(sim['qc'] > 0).mean(1), Te=R["P"]["Te"], n_aperturas=np.array([len(e) for e in R["puertas"]]))
            # Alarma basada en el aire medido (fusión ±U95) frente a la verdad del producto
            Uf = 1.96 * U_MET["fusion"]
            cl = clasificar(z["fusion"] - Uf, z["fusion"] + Uf)
            info["alarma_aire"] = (cl == 2).any(1)
            info["t_alarma_aire"] = (cl == 2).sum(1) * 10.0
            info["indeterminado_aire"] = (cl == 1).any(1)
            info["Ta_fuera_real"] = ((Ta > LIM[1]) | (Ta < LIM[0])).any(1)
            if esc["falla"] is not None:
                k6 = np.searchsorted(t, FALLA[1])
                pre = Tp[:, (t >= 3.5 * 3600) & (t < 4 * 3600)].mean(1)
                rec_a, rec_p = np.full(NPS, np.nan), np.full(NPS, np.nan)
                for i in range(NPS):
                    ia = np.nonzero(Ta[i, k6:] <= -24.0)[0]
                    ip = np.nonzero(Tp[i, k6:] <= pre[i] + 0.5)[0]
                    rec_a[i] = t[k6 + ia[0]] - t[k6] if ia.size else np.nan
                    rec_p[i] = t[k6 + ip[0]] - t[k6] if ip.size else np.nan
                info.update(rec_Ta_s=rec_a, rec_Tp_s=rec_p, dTp_falla=Tp.max(1) - pre, dTp_12h=Tp[:, -1] - pre)
            reg[nombre]["traj"].append(info)
            if s == SEMILLAS[0] and nombre == "fuga2x_falla":
                ejemplo = {k: v[:3] for k, v in sim.items() if k != "t"}; ejemplo["t"] = sim["t"]
                ejemplo.update({k: z[k][:3] for k in ("rtd", "ntc", "fusion", "pared")})
        print("semilla", s, "lista", flush=True)
    for e in reg:
        reg[e]["traj"] = {k: np.concatenate([d[k] for d in reg[e]["traj"]]) for k in reg[e]["traj"][0]}
        reg[e]["stats"] = {k: np.concatenate(v) for k, v in reg[e]["stats"].items()}
    return reg, ejemplo


if __name__ == "__main__":
    reg, ej = correr()
    pickle.dump(dict(reg=reg, ejemplo=ej, U_MET=U_MET, W_RTD=W_RTD), open(OUT / f"e04_{CONJ}.pkl", "wb"))
    print("guardado")
