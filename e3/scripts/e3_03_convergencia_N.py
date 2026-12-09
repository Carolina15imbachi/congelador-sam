"""Convergencia del PF con el número de partículas (semillas de prueba, escenario nominal y falla)."""
import sys, pathlib, json
RAIZ = pathlib.Path(__file__).resolve().parents[2]; E3 = RAIZ / "e3"
sys.path.insert(0, str(RAIZ)); sys.path.insert(0, str(E3))
import numpy as np
from estimadores.modelo_filtro import Modelo, cargar_mediciones, cargar_verdad
from estimadores.kalman import kalman
from estimadores.particulas import particulas
from estimadores import configuracion as cfg
mod = Modelo(True); res = {}
for esc in ("nominal", "falla"):
    pu = "conocida" if esc == "nominal" else "oculta"
    Q, R, P0 = cfg.matrices(True, pu)
    for N in (200, 1000, 5000, 20000, "KF"):
        E, C, W, cost = [], [], [], []
        for s in (201, 202, 203, 204, 205):
            m = cargar_mediciones(E3 / "datos" / f"{esc}_{s}_mediciones.csv")
            x0 = cfg.inicial(m["z"][0], True)
            o = kalman(m, mod, x0, P0, Q, R, esc == "nominal") if N == "KF" else particulas(m, mod, x0, P0, Q, R, N=N, semilla=s, usar_puerta=esc == "nominal")
            T = cargar_verdad(E3 / "datos" / f"{esc}_{s}_verdad.csv")["T_producto_C"]
            E.append(o["Tp"] - T); C.append((o["L"] <= T) & (T <= o["U"])); W.append(o["U"] - o["L"]); cost.append(o["costo_us_muestra"])
        E, C, W = map(np.concatenate, (E, C, W))
        res[f"{esc}_{N}"] = dict(rmse=float(np.sqrt(np.mean(E ** 2))), cob=float(C.mean()), ancho=float(W.mean()), costo_us=float(np.mean(cost)))
        print(esc, N, res[f"{esc}_{N}"], flush=True)
json.dump(res, open(E3 / "resultados" / "e3_convergencia_N.json", "w"), indent=1)
