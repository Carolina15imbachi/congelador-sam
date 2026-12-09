"""Figuras del examen 3 (semilla 201 de prueba)."""
import pathlib, pickle, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
E3 = pathlib.Path(__file__).resolve().parents[1]
R = E3 / "resultados"
S = pickle.load(open(R / "e3_prueba.pkl", "rb"))["series"]
plt.rcParams.update({"font.size": 8})

# Fig 1: estimación de Tp en falla
s = S["falla"]; v = s["verdad"]; t = v["t_s"] / 3600
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw=dict(width_ratios=[1.6, 1]))
for a, (t0, t1) in zip(ax, ((0, 12), (3.5, 8))):
    m = (t >= t0) & (t <= t1)
    a.plot(t[m], s["Aire RTD (ingenuo)"]["Tp"][m], color="0.75", lw=0.4, label="Aire RTD (ingenuo)")
    k = s["KF aumentado"]; a.fill_between(t[m], k["L"][m], k["U"][m], color="C0", alpha=0.25, lw=0)
    a.plot(t[m], k["Tp"][m], color="C0", lw=1, label="KF aumentado ±95 %")
    p = s["PF 1000"]; a.fill_between(t[m], p["L"][m], p["U"][m], color="C3", alpha=0.3, lw=0)
    a.plot(t[m], p["Tp"][m], color="C3", lw=0.8, label="PF 1000 (P2.5–P97.5)")
    a.plot(t[m], s["KF base (3 estados)"]["Tp"][m], color="C2", lw=0.8, ls="--", label="KF base (3 estados)")
    a.plot(t[m], v["T_producto_C"][m], color="k", lw=1.2, label="Tp verdadera")
    a.axvspan(4, 6, color="gray", alpha=0.15)
    a.set_ylim(-26.5, -21.5); a.set_xlabel("Tiempo (h)"); a.grid(alpha=0.3)
ax[0].set_ylabel("°C"); ax[0].legend(fontsize=6, loc="upper right", ncol=2)
ax[0].set_title("Falla 4–6 h, puerta oculta, semilla 201"); ax[1].set_title("Detalle")
fig.tight_layout(); fig.savefig(R / "fig_e3_1_falla.png", dpi=200)

# Fig 2: diagnósticos de Kalman (pérdida) y de partículas (puerta oculta)
fig, ax = plt.subplots(2, 2, figsize=(7.2, 4.4))
s = S["perdida"]; k = s["KF aumentado"]; t = s["verdad"]["t_s"] / 3600
ax[0, 0].plot(t, k["e"][:, 0], ".", ms=0.6, color="C0", label="innovación RTD")
ax[0, 0].plot(t, 2 * np.sqrt(k["S_diag"][:, 0]), color="k", lw=0.6, label="±2√S")
ax[0, 0].plot(t, -2 * np.sqrt(k["S_diag"][:, 0]), color="k", lw=0.6)
ax[0, 0].set_ylim(-1.5, 1.5); ax[0, 0].set_title("KF: innovaciones (pérdida, 201)")
nis = k["nis"]; ok = ~np.isnan(nis)
ax[0, 0].text(0.02, 0.05, f"NIS medio {nis[ok].mean():.2f} (esperado 3)", transform=ax[0, 0].transAxes, fontsize=6)
P = k["P_diag"]
ax[0, 1].semilogy(t, np.sqrt(P[:, 0]), label="σ Ta"); ax[0, 1].semilogy(t, np.sqrt(P[:, 1]), label="σ Tp")
ax[0, 1].semilogy(t, np.sqrt(P[:, 4]), label="σ sesgo RTD"); ax[0, 1].semilogy(t, np.sqrt(P[:, 3]) / 10, label="σ d / 10 (W)")
ax[0, 1].axvspan(6, 6 + 1 / 6, color="r", alpha=0.25, label="sin mediciones")
ax[0, 1].set_title("KF: evolución de la covarianza"); ax[0, 1].legend(fontsize=5.5, ncol=3, loc="lower center")
ax[0, 1].set_ylim(0.03, 1.5)
s = S["puerta_oculta"]; t = s["verdad"]["t_s"] / 3600
p = s["PF 1000"]; pm = s["PF 1000 + modo puerta"]
ax[1, 0].plot(t, p["neff"], lw=0.3, color="C3", label="Neff PF 1000")
r_ = np.nonzero(p["remuestreos"])[0]
ax[1, 0].plot(t[r_], np.full(r_.size, 1030), "|", ms=3, color="k", label=f"remuestreo ({r_.size} en 12 h)")
ax[1, 0].axhline(500, color="k", ls=":", lw=0.6)
dr = s["verdad"]["puerta_real"] > 0
ta = t[np.argmax(dr)]
ax[1, 0].set_ylim(0, 1060); ax[1, 0].set_xlim(ta - 0.1, ta + 0.15)
ax[1, 0].set_title("PF: Neff alrededor de una apertura oculta")
ax[1, 0].fill_between(t, 0, 1060, where=dr, color="g", alpha=0.3, label="puerta real")
ax[1, 0].plot(t, pm["p_abierta"] * 1000, color="g", lw=1.2, label="P(abierta)×1000, PF+modo")
ax[1, 0].plot(t, pm["neff"], lw=0.5, color="C4", label="Neff PF+modo")
ax[1, 0].legend(fontsize=5.5, loc="lower right")
kk = s["KF aumentado"]
ax[1, 1].plot(t, np.sqrt(kk["P_diag"][:, 4]), color="C0", label="KF: σ sesgo RTD")
for nom, c in (("PF 200", "C1"), ("PF 1000", "C3"), ("PF 5000", "C4")):
    ax[1, 1].plot(t, s[nom]["sd_sesgo"][:, 0], color=c, lw=0.7, label=f"{nom}: dispersión")
ax[1, 1].set_title("Empobrecimiento de estados lentos"); ax[1, 1].legend(fontsize=6)
for a in ax.flat:
    a.set_xlabel("Tiempo (h)"); a.grid(alpha=0.3)
ax[0, 0].legend(fontsize=6, loc="upper right")
fig.tight_layout(); fig.savefig(R / "fig_e3_2_diagnosticos.png", dpi=200)

# Fig 3: convergencia con N
C = json.load(open(R / "e3_convergencia_N.json"))
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.1))
Ns = [200, 1000, 5000, 20000]
for esc, mk in (("nominal", "o-"), ("falla", "s--")):
    for a, key in zip(ax, ("cob", "ancho", "costo_us")):
        a.plot(Ns, [C[f"{esc}_{n}"][key] for n in Ns], mk, label=f"PF, {esc}")
        a.axhline(C[f"{esc}_KF"][key], color="C0" if esc == "nominal" else "C1", lw=0.8, ls=":", label=f"KF, {esc}")
for a, tt in zip(ax, ("Cobertura 95 % de Tp", "Ancho medio (°C)", "Costo (µs/muestra)")):
    a.set_xscale("log"); a.set_title(tt); a.grid(alpha=0.3); a.set_xlabel("Partículas")
ax[2].set_yscale("log"); ax[0].legend(fontsize=5.5)
fig.tight_layout(); fig.savefig(R / "fig_e3_3_convergencia.png", dpi=200)
print("ok")
