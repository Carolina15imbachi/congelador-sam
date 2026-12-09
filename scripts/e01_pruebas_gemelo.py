"""Pasos 1 y 2: gemelo sin sensores, pruebas físicas mínimas, termostato y puerta."""
import sys, pathlib, json
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from gemelo.modelo import Parametros, discretizar, matrices
from gemelo.simulacion import simular_nominal, puerta_manual, puertas_aleatorias

OUT = pathlib.Path(__file__).resolve().parents[1] / "resultados"
OUT.mkdir(exist_ok=True)
p = Parametros()
res = {}
H = 12 * 3600.0

# 1) Equilibrio: todo a Te y qc = 0
A, B = matrices(p, 0)
x_eq = np.full(3, p.Te)
res["equilibrio_derivada_max"] = float(np.abs(A @ x_eq + B @ np.array([0.0, p.Te])).max())
s = simular_nominal(x0=[p.Te] * 3, qc_fijo=0.0, horizonte=3600.0)
res["equilibrio_desvio_max_1h"] = float(max(np.abs(s[k] - p.Te).max() for k in ("Ta", "Tp", "Tw")))

# 2) Calentamiento sin refrigeración
s0 = simular_nominal(qc_fijo=0.0, horizonte=H)
res["calentamiento_Ta_12h"] = float(s0["Ta"][0, -1])
res["calentamiento_Tp_12h"] = float(s0["Tp"][0, -1])

# 3) Mayor extracción => más enfriamiento (lazo abierto 1 h)
fin = {}
for q in (50.0, 100.0, 250.0):
    sq = simular_nominal(qc_fijo=q, horizonte=3600.0)
    fin[q] = float(sq["Ta"][0, -1])
res["Ta_1h_vs_qc"] = fin

# 4) Puerta con ambiente caliente (lazo abierto, qc constante = 44 W para separar efectos)
sc = simular_nominal(qc_fijo=0.0, horizonte=3 * 3600.0)
sa = simular_nominal(qc_fijo=0.0, horizonte=3 * 3600.0, eventos=puerta_manual())
i2 = int(2 * 3600 / 10)
res["puerta_lazo_abierto_dTa_fin_apertura"] = float(sa["Ta"][0, i2 + 6] - sc["Ta"][0, i2 + 6])
res["puerta_lazo_abierto_dTp_3h"] = float(sa["Tp"][0, -1] - sc["Tp"][0, -1])

# 5) Convergencia del paso y contraste con discretización exacta
s1 = simular_nominal(dt=1.0, qc_fijo=250.0, horizonte=H)
s05 = simular_nominal(dt=0.5, qc_fijo=250.0, horizonte=H)
F, G = discretizar(p, 0, 10.0)
x = np.array([-25.0, -25.0, -20.45]); xs = [x]
for _ in range(len(s1["t"]) - 1):
    x = F @ x + G @ np.array([250.0, p.Te]); xs.append(x)
xs = np.array(xs)
res["rk4_dt1_vs_exacta_max"] = float(np.abs(s1["Ta"][0] - xs[:, 0]).max())
res["rk4_dt1_vs_dt05_max_lazo_abierto"] = float(np.abs(s1["Ta"][0] - s05["Ta"][0]).max())
e1 = simular_nominal(dt=1.0, qc_fijo=250.0, horizonte=H, metodo="euler")
res["euler_dt1_vs_exacta_max"] = float(np.abs(e1["Ta"][0] - xs[:, 0]).max())

# Lazo cerrado con termostato: dt 1 vs 0.5
c1 = simular_nominal(dt=1.0)
c05 = simular_nominal(dt=0.5)
res["termostato_dt1_vs_dt05"] = {k: float(np.abs(c1[k][0] - c05[k][0]).max()) for k in ("Ta", "Tp", "Tw")}
res["termostato_ciclo_trabajo"] = float((c1["qc"][0] > 0).mean())
res["termostato_Ta_min_max"] = [float(c1["Ta"][0].min()), float(c1["Ta"][0].max())]
res["termostato_Tp_min_max"] = [float(c1["Tp"][0].min()), float(c1["Tp"][0].max())]

# Polos / constantes de tiempo
for d in (0, 1):
    ev = np.linalg.eigvals(matrices(p, d)[0])
    res[f"constantes_tiempo_s_puerta{d}"] = sorted(float(-1 / e.real) for e in ev)

# 6) Apertura manual 60 s a la hora 2 con termostato vs cerrada
cm = simular_nominal(eventos=puerta_manual())
w = slice(i2 - 30, i2 + 120)
res["puerta_manual_Ta_max"] = float(cm["Ta"][0, w].max())
res["puerta_manual_Tp_cambio_max"] = float(np.abs(cm["Tp"][0] - c1["Tp"][0]).max())

# 7) Falla 4-6 h: retraso del producto
cf = simular_nominal(falla=(4 * 3600, 6 * 3600))
t = cf["t"] / 3600
res["falla_Ta_max"] = float(cf["Ta"][0].max()); res["falla_Tp_max"] = float(cf["Tp"][0].max())
res["falla_t_pico_Ta_h"] = float(t[cf["Ta"][0].argmax()]); res["falla_t_pico_Tp_h"] = float(t[cf["Tp"][0].argmax()])

json.dump(res, open(OUT / "e01_pruebas.json", "w"), indent=2)
print(json.dumps(res, indent=2))

# ---------- Figuras ----------
fig, ax = plt.subplots(2, 2, figsize=(11, 7))
ax[0, 0].plot(s0["t"] / 3600, s0["Ta"][0], label="Ta"); ax[0, 0].plot(s0["t"] / 3600, s0["Tp"][0], label="Tp")
ax[0, 0].plot(s0["t"] / 3600, s0["Tw"][0], label="Tw"); ax[0, 0].set_title("Sin refrigeración (qc = 0)")
ax[0, 1].plot(c1["t"] / 3600, c1["Ta"][0], lw=0.6, label="Ta"); ax[0, 1].plot(c1["t"] / 3600, c1["Tp"][0], label="Tp")
ax[0, 1].axhspan(-26, -24, color="g", alpha=0.1); ax[0, 1].set_title("Termostato ideal, puerta cerrada")
tt = cm["t"][w] / 3600
ax[1, 0].plot(tt, c1["Ta"][0, w], label="Ta cerrada"); ax[1, 0].plot(tt, cm["Ta"][0, w], label="Ta apertura 60 s")
ax[1, 0].axvspan(2, 2 + 60 / 3600, color="r", alpha=0.2); ax[1, 0].set_title("Apertura manual a la hora 2")
ax[1, 1].plot(t, cf["Ta"][0], lw=0.6, label="Ta"); ax[1, 1].plot(t, cf["Tp"][0], label="Tp")
ax[1, 1].axvspan(4, 6, color="gray", alpha=0.2); ax[1, 1].set_title("Falla de refrigeración 4–6 h")
for a in ax.flat:
    a.set_xlabel("Tiempo (h)"); a.set_ylabel("°C"); a.legend(fontsize=8); a.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(OUT / "fig01_gemelo.png", dpi=150)
