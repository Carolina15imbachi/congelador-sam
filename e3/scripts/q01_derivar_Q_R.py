"""Justificación de Q y R por propagación (sin usar las semillas de desarrollo ni de prueba).

Q: con el gemelo del examen 2 se sortean 400 realizaciones con las distribuciones de la separata
   (C y G ±10 %, Te ∈ [23, 27] °C, aperturas aleatorias) y se mide el error de predicción a un paso
   del modelo NOMINAL: w_k = x_{k+1} - F(d_k) x_k - B(d_k) u_k, con qc y puerta muestreados cada 10 s
   (como los entrega el simulador). Se calcula para puerta conocida y para puerta oculta (modo cerrado).
R: presupuesto del examen 2 para reconstrucción con parámetros NOMINALES (sin calibrar), que es lo
   que entrega el simulador de referencia: ruido + sesgo de canal + R0/α (RTD) o R25/β (NTC).
"""
import sys, pathlib, json
RAIZ = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ)); sys.path.insert(0, str(RAIZ / "e3"))
import numpy as np
from gemelo.simulacion import simular, puertas_aleatorias
from gemelo.modelo import Parametros
from estimadores.modelo_filtro import Modelo
F, B = Modelo(False).F, Modelo(False).B

OUT = RAIZ / "e3" / "resultados"; OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(9001)  # semilla de diseño, distinta de 101-105 y 201-205
N = 400
p = Parametros()
P = {k: np.full(N, float(v)) for k, v in p.dict().items()}
for k in ("Ca", "Cp", "Cw", "Gaw", "Gap", "Gwe", "Gs", "Gd"):
    P[k] = getattr(p, k) * rng.uniform(0.9, 1.1, N)
P["Te"] = rng.uniform(23, 27, N)
puertas = [puertas_aleatorias(rng) for _ in range(N)]
res = {}
for nombre, falla in (("sin_falla", None), ("falla", (4 * 3600.0, 6 * 3600.0))):
    s = simular(P, puertas, falla=falla)
    X = np.stack([s["Ta"], s["Tp"], s["Tw"]], -1)          # (N, M, 3)
    q, d, Te = s["qc"], s["d"].astype(int), P["Te"][:, None] * np.ones_like(s["qc"])
    U = np.stack([q, Te], -1)
    W = {}
    for modo in ("conocida", "oculta"):
        dd = d if modo == "conocida" else 0 * d
        pred = np.empty_like(X[:, :-1])
        for m_ in (0, 1):
            k = dd[:, :-1] == m_
            pred[k] = X[:, :-1][k] @ F[m_].T + U[:, :-1][k] @ B[m_].T
        W[modo] = (X[:, 1:] - pred).reshape(-1, 3)
        cerr = (d[:, :-1] == 0).reshape(-1)
        res[f"{nombre}_{modo}"] = dict(
            Q_todos=np.cov(W[modo].T).tolist(),
            sd_todos=np.sqrt(np.diag(np.cov(W[modo].T))).tolist(),
            sd_puerta_cerrada=np.sqrt(np.diag(np.cov(W[modo][cerr].T))).tolist(),
            sd_puerta_abierta=np.sqrt(np.diag(np.cov(W[modo][~cerr].T))).tolist() if (~cerr).any() else None,
            p99_abs=np.percentile(np.abs(W[modo]), 99, axis=0).tolist(),
            max_abs=np.abs(W[modo]).max(0).tolist(),
            corr=np.corrcoef(W[modo].T).tolist())
    # autocorrelación a 1 paso del error de Tp (mide si el ruido es blanco)
    w = W["conocida"].reshape(N, -1, 3)
    res[f"{nombre}_autocorr_lag1"] = [float(np.mean([np.corrcoef(w[i, :-1, j], w[i, 1:, j])[0, 1] for i in range(50)])) for j in range(3)]

# R: presupuesto E2 sin calibrar (σ total y componente de sesgo fijo por trayectoria)
U2 = json.load(open(RAIZ / "resultados" / "e03_incertidumbre.json"))
for r in U2["casos"]:
    if not r["calibrado"]:
        c = r["contribuciones"]
        fijo = np.sqrt(sum(v ** 2 for k, v in c.items() if k != "ruido"))
        res[f"R_{r['canal']}"] = dict(u_total=r["u_lineal"], u_ruido=c["ruido"], u_fijo=float(fijo))
json.dump(res, open(OUT / "q01_Q_R.json", "w"), indent=2)
for k, v in res.items():
    if isinstance(v, dict) and "sd_todos" in v:
        print(k, "sd", np.round(v["sd_todos"], 4), "cerrada", np.round(v["sd_puerta_cerrada"], 4), "abierta", None if v["sd_puerta_abierta"] is None else np.round(v["sd_puerta_abierta"], 4), "max", np.round(v["max_abs"], 3))
    else:
        print(k, v)
