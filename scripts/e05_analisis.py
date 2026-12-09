"""Tablas, convergencia y figuras a partir de e04_<conjunto>.pkl.  Uso: python scripts/e05_analisis.py dev|prueba"""
import sys, pathlib, json, pickle
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
import warnings; warnings.filterwarnings("ignore")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import beta as Beta

OUT = pathlib.Path(__file__).resolve().parents[1] / "resultados"
CONJ = sys.argv[1] if len(sys.argv) > 1 else "dev"
D = pickle.load(open(OUT / f"e04_{CONJ}.pkl", "rb"))
reg, U_MET = D["reg"], D["U_MET"]
rng = np.random.default_rng(0)


def cp(k, n):  # Clopper-Pearson 95 %
    lo = 0.0 if k == 0 else Beta.ppf(0.025, k, n - k + 1)
    hi = 1.0 if k == n else Beta.ppf(0.975, k + 1, n - k)
    return float(lo), float(hi)


res = {"tabla_medicion": [], "producto": {}, "convergencia": {}}
for esc, R in reg.items():
    for (met, cond), S in R["stats"].items():
        n = S[:, 0].sum()
        if n == 0:
            continue
        res["tabla_medicion"].append(dict(escenario=esc, metodo=met, condicion=cond, n=int(n),
            sesgo=float(S[:, 1].sum() / n), rmse=float(np.sqrt(S[:, 2].sum() / n)),
            ancho95=float(2 * 1.96 * U_MET[met]), cobertura=float(S[:, 3].sum() / n),
            cumple_meta=bool(2 * 1.96 * U_MET[met] <= 2.0),
            cobertura_p5_tray=float(np.percentile(S[:, 3] / np.maximum(S[:, 0], 1), 5))))
    T = R["traj"]; N = len(T["Tp_max"])
    k = int(T["exc_Tp"].sum())
    bs = [np.percentile(rng.choice(T["Tp_max"], N), 95) for _ in range(500)]
    pr = dict(N=N, exc_Tp=k, P_exc=k / N, IC95_P_exc=cp(k, N),
              Tp_max_p50=float(np.percentile(T["Tp_max"], 50)), Tp_max_p95=float(np.percentile(T["Tp_max"], 95)),
              Tp_max_p95_ee_boot=float(np.std(bs)), Tp_max_max=float(T["Tp_max"].max()),
              margen_min_a_menos15=float(-15 - T["Tp_max"].max()), t_fuera_Tp_medio_s=float(T["t_fuera_Tp"].mean()),
              ciclo_trabajo_medio=float(T["ciclo_trabajo"].mean()),
              Ta_max_p95=float(np.percentile(T["Ta_max"], 95)),
              P_Ta_fuera_real=float(T["Ta_fuera_real"].mean()),
              P_alarma_aire=float(T["alarma_aire"].mean()), IC95_alarma_aire=cp(int(T["alarma_aire"].sum()), N),
              t_alarma_aire_medio_s=float(T["t_alarma_aire"][T["alarma_aire"]].mean()) if T["alarma_aire"].any() else 0.0,
              P_indeterminado_aire=float(T["indeterminado_aire"].mean()),
              falsas_alarmas_producto=int((T["alarma_aire"] & ~T["exc_Tp"]).sum()),
              omisiones_producto=int((~T["alarma_aire"] & T["exc_Tp"]).sum()))
    if "rec_Ta_s" in T:
        pr.update(rec_Ta_min_p50=float(np.nanpercentile(T["rec_Ta_s"], 50) / 60), rec_Ta_min_p95=float(np.nanpercentile(T["rec_Ta_s"], 95) / 60),
                  rec_Tp_min_p50=float(np.nanpercentile(T["rec_Tp_s"], 50) / 60), rec_Tp_min_p95=float(np.nanpercentile(T["rec_Tp_s"], 95) / 60),
                  rec_Tp_no_recupera=int(np.isnan(T["rec_Tp_s"]).sum()),
                  dTp_12h_p50=float(np.percentile(T["dTp_12h"], 50)), dTp_12h_p95=float(np.percentile(T["dTp_12h"], 95)),
                  dTp_falla_p50=float(np.percentile(T["dTp_falla"], 50)), dTp_falla_p95=float(np.percentile(T["dTp_falla"], 95)))
    res["producto"][esc] = pr
    # Convergencia: subconjuntos anidados 100, 200, 400, 800
    conv = []
    for n in (100, 200, 400, 800):
        x = T["Tp_max"][:n]; a = T["alarma_aire"][:n]; e = T["exc_Tp"][:n]
        bsn = [np.percentile(rng.choice(x, n), 95) for _ in range(500)]
        conv.append(dict(N=n, P_exc=float(e.mean()), P_exc_sup95=cp(int(e.sum()), n)[1],
                         p95_Tpmax=float(np.percentile(x, 95)), ee_p95=float(np.std(bsn)),
                         P_alarma_aire=float(a.mean()), ee_alarma=float(np.sqrt(a.mean() * (1 - a.mean()) / n))))
    res["convergencia"][esc] = conv

json.dump(res, open(OUT / f"e05_{CONJ}.json", "w"), indent=2)
print(f"== {CONJ} ==")
for r in res["tabla_medicion"]:
    if r["escenario"] in ("nominal", "fuga2x_falla"):
        print(f"{r['escenario']:13s} {r['metodo']:8s} {r['condicion']:12s} sesgo={r['sesgo']:+.3f} rmse={r['rmse']:.3f} ancho={r['ancho95']:.2f} cob={r['cobertura']:.3f} p5tray={r['cobertura_p5_tray']:.2f}")
for e, p in res["producto"].items():
    print(e, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in p.items()})
for e, c in res["convergencia"].items():
    print(e, [(x["N"], round(x["p95_Tpmax"], 3), round(x["ee_p95"], 3), round(x["P_alarma_aire"], 3), round(x["ee_alarma"], 3)) for x in c])

# ----- Figuras -----
ej = D["ejemplo"]; t = ej["t"] / 3600
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8), gridspec_kw=dict(width_ratios=[2, 1]))
i = 0
ax[0].plot(t, ej["fusion"][i], ".", ms=1, color="C0", alpha=0.4, label="Aire medido (fusión)")
ax[0].plot(t, ej["Ta"][i], color="C0", lw=0.8, label="Ta verdadera")
ax[0].plot(t, ej["Tp"][i], color="C1", lw=2, label="Tp verdadera")
ax[0].plot(t, ej["pared"][i], ".", ms=1, color="C2", alpha=0.4, label="Pared medida")
ax[0].axvspan(4, 6, color="gray", alpha=0.2, label="Falla")
d = ej["d"][i] > 0
ax[0].fill_between(t, -60, 30, where=d, color="r", alpha=0.3, label="Puerta abierta")
ax[0].axhline(-15, color="k", ls="--", lw=0.8); ax[0].set_ylim(-29, -5)
ax[0].set_xlabel("Tiempo (h)"); ax[0].set_ylabel("°C"); ax[0].legend(fontsize=7, ncol=3, loc="upper left")
ax[0].set_title(f"Trayectoria de ejemplo ({CONJ}): fuga ×2 + falla 4–6 h")
for esc, col in (("nominal_falla", "C0"), ("fuga2x_falla", "C3")):
    c = res["convergencia"][esc]
    Ns = [x["N"] for x in c]
    ax[1].errorbar(Ns, [x["p95_Tpmax"] for x in c], yerr=[1.96 * x["ee_p95"] for x in c], marker="o", capsize=3, color=col, label=esc)
ax[1].set_xscale("log", base=2); ax[1].set_xlabel("Trayectorias"); ax[1].set_ylabel("P95 de max Tp (°C)")
ax[1].set_title("Convergencia Monte Carlo"); ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3)
fig.tight_layout(); fig.savefig(OUT / f"fig04_trayectoria_convergencia_{CONJ}.png", dpi=150)
