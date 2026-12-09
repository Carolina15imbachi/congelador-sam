"""Paso 4: presupuesto de incertidumbre y contraste JΣJ^T (local) vs Monte Carlo.

f(θ) = error de la temperatura reconstruida (una muestra) en condición estable T = -25 °C.
θ: ruido por muestra, sesgo de canal, R0/R25, alpha/beta, errores de referencia de los 4 baños
y ruido promediado en cada baño (calibración). La cuantización (no diferenciable) se suma como
fuente uniforme de varianza LSB^2/12 en la vía analítica y se incluye tal cual en Monte Carlo.
"""
import sys, pathlib, json
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from gemelo import medicion as m

OUT = pathlib.Path(__file__).resolve().parents[1] / "resultados"
rng = np.random.default_rng(7)
NB = 4
NL = m.N_LECT_BANO


def fuentes(canal, escala=1.0):
    """Lista (nombre, tipo, parámetro, sd, unidad, momento de sorteo)."""
    s = escala
    sig = m.SIGMA[canal]
    if canal == "rtd":
        fp = [("R0", "U", 0.001 * s * 100, "Ω", "por trayectoria"), ("alpha", "U", 0.005 * s * 0.00385, "1/K", "por trayectoria")]
    elif canal == "ntc":
        fp = [("R25", "U", 0.001 * s * 1e4, "Ω", "por trayectoria"), ("beta", "U", 0.005 * s * 3950, "K", "por trayectoria")]
    else:
        fp = []
    L = [("ruido", "N", sig, "°C", "por muestra"), ("sesgo", "U", 0.3 * s, "°C", "por trayectoria")] + fp
    L += [(f"e_ref{i+1}", "N", m.SIGMA_REF, "°C", "común por baño") for i in range(NB)]
    L += [(f"ruido_cal{i+1}", "N", sig / np.sqrt(NL), "°C", "promedio en baño") for i in range(NB)]
    return L


def sd_de(f):
    return f[2] / np.sqrt(3) if f[1] == "U" else f[2]


def f_cadena(TH, canal, T, calibrado, cuant):
    """TH: (K, p) desviaciones respecto al nominal. Devuelve error reconstruido (K,)."""
    TH = np.atleast_2d(TH)
    K = TH.shape[0]
    v, b = TH[:, 0], TH[:, 1]
    if canal == "pared":
        e_ref, ec = TH[:, 2:2 + NB], TH[:, 2 + NB:]
        bc = (b[:, None] + ec - e_ref).mean(1) if calibrado else 0.0
        return b + v - bc
    p1 = (100.0 if canal == "rtd" else 1e4) + TH[:, 2]
    p2 = (0.00385 if canal == "rtd" else 3950.0) + TH[:, 3]
    e_ref, ec = TH[:, 4:4 + NB], TH[:, 4 + NB:]
    Rf = (lambda t, a, c: m.R_rtd(t, a, c)) if canal == "rtd" else (lambda t, a, c: m.R_ntc(t, a, c))
    Rl = m.RLIM_RTD if canal == "rtd" else m.RLIM_NTC

    def leer(t):  # t: (K, n)
        n = m.adc(m.divisor(Rf(t, p1[:, None], p2[:, None]), Rl), cuant)
        return n * m.VREF / m.NMAX * Rl / (m.VREF - n * m.VREF / m.NMAX)

    if calibrado:
        Tb = np.broadcast_to(m.BANOS_CAL, (K, NB))
        Rb = leer(Tb + b[:, None] + ec)
        Tref = Tb + e_ref
        if canal == "rtd":
            x, y = Tref, Rb
        else:
            x, y = 1 / (Tref + m.K0), np.log(Rb)
        xm, ym = x.mean(1, keepdims=True), y.mean(1, keepdims=True)
        c1 = ((x - xm) * (y - ym)).sum(1) / ((x - xm) ** 2).sum(1)
        c0 = ym[:, 0] - c1 * xm[:, 0]
        if canal == "rtd":
            q1, q2 = c0, c1 / c0
        else:
            q2 = c1; q1 = np.exp(c0 + c1 / 298.15)
    else:
        q1 = np.full(K, 100.0 if canal == "rtd" else 1e4); q2 = np.full(K, 0.00385 if canal == "rtd" else 3950.0)
    R = leer(np.full((K, 1), T) + (b + v)[:, None])[:, 0]
    That = m.T_rtd(R, q1, q2) if canal == "rtd" else m.T_ntc(R, q1, q2)
    return That - T


def sortear(F, K):
    cols = [rng.uniform(-f[2], f[2], K) if f[1] == "U" else rng.normal(0, f[2], K) for f in F]
    return np.column_stack(cols)


def analizar(canal, calibrado, T=-25.0, escala=1.0, K=200_000):
    F = fuentes(canal, escala)
    if not calibrado:
        F = [f for f in F if not (f[0].startswith("e_ref") or f[0].startswith("ruido_cal"))]
        pad = lambda TH: np.hstack([TH, np.zeros((TH.shape[0], 2 * NB))]) if canal != "pared" or True else TH
    else:
        pad = lambda TH: TH
    p = len(F)
    sds = np.array([sd_de(f) for f in F])
    # Jacobiano por diferencias centrales (sin cuantizar)
    J = np.zeros(p)
    for i in range(p):
        h = np.zeros((1, p)); h[0, i] = 1e-4 * max(sds[i], 1e-12) * 10
        J[i] = (f_cadena(pad(h), canal, T, calibrado, False)[0] - f_cadena(pad(-h), canal, T, calibrado, False)[0]) / (2 * h[0, i])
    contrib = (J * sds) ** 2
    lsb = m.resolucion_C(np.array([T]), canal)[0] if canal != "pared" else 0.0
    u_q2 = lsb ** 2 / 12
    u_lin = np.sqrt(contrib.sum() + u_q2)
    # Monte Carlo
    e = f_cadena(pad(sortear(F, K)), canal, T, calibrado, True)
    u_mc = e.std()
    lo, hi = np.percentile(e, [2.5, 97.5])
    # error MC de la desviación (aprox.) y de los percentiles por bootstrap ligero
    return dict(canal=canal, calibrado=calibrado, T=T, escala_tol=escala,
                u_lineal=float(u_lin), u_mc=float(u_mc), dif_rel=float(u_mc / u_lin - 1),
                sesgo_mc=float(e.mean()), U95_lineal=float(1.96 * u_lin),
                cobertura_intervalo_lineal=float(np.mean(np.abs(e) <= 1.96 * u_lin)),
                p2_5=float(lo), p97_5=float(hi), ancho95_mc=float(hi - lo),
                u_cuantizacion=float(np.sqrt(u_q2)),
                contribuciones={F[i][0]: float(np.sqrt(contrib[i])) for i in range(p)},
                sensibilidades={F[i][0]: float(J[i]) for i in range(p)})


res = {"casos": []}
for canal in ("rtd", "ntc", "pared"):
    for cal in (False, True):
        r = analizar(canal, cal); res["casos"].append(r)
        print(f"{canal:5s} cal={cal!s:5s} u_lin={r['u_lineal']:.4f} u_mc={r['u_mc']:.4f} dif={100*r['dif_rel']:+.2f}% ancho95={r['ancho95_mc']:.3f} ancho_lin={2*r['U95_lineal']:.3f} cob_lin={r['cobertura_intervalo_lineal']:.4f} sesgo={r['sesgo_mc']:+.4f}")

# Régimen de validez: tolerancias escaladas y temperatura fuera del rango calibrado
res["regimen"] = []
for canal in ("ntc", "rtd"):
    for esc in (1, 5, 10, 20, 40):
        r = analizar(canal, False, escala=esc, K=100_000)
        res["regimen"].append(dict(canal=canal, cal=False, escala=esc, T=-25.0, u_lin=r["u_lineal"], u_mc=r["u_mc"], dif_rel=r["dif_rel"], sesgo_mc=r["sesgo_mc"], cob_lin=r["cobertura_intervalo_lineal"],
                                   asim=(r["p97_5"] + r["p2_5"]) / 2))
        print("regimen", canal, esc, round(r["u_lineal"], 4), round(r["u_mc"], 4), f"{100*r['dif_rel']:+.2f}%", round(r["sesgo_mc"], 4))
for T in (-60.0, -45.0, -25.0, 0.0, 25.0):
    r = analizar("ntc", True, T=T, K=100_000)
    res["regimen"].append(dict(canal="ntc", cal=True, escala=1, T=T, u_lin=r["u_lineal"], u_mc=r["u_mc"], dif_rel=r["dif_rel"], sesgo_mc=r["sesgo_mc"]))
    print("T", T, round(r["u_lineal"], 4), round(r["u_mc"], 4), f"{100*r['dif_rel']:+.2f}%", round(r["sesgo_mc"], 4))

# Tabla de fuentes para el informe
res["tabla_fuentes"] = [dict(fuente=f[0], dist=f[1], parametro=f[2], sd=float(sd_de(f)), unidad=f[3], momento=f[4]) for c in ("rtd", "ntc", "pared") for f in fuentes(c)]
json.dump(res, open(OUT / "e03_incertidumbre.json", "w"), indent=2)

# Figura: presupuesto (contribuciones) calibrado vs sin calibrar
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
for a, cal in zip(ax, (False, True)):
    labels, data = [], {}
    for r in res["casos"]:
        if r["calibrado"] != cal: continue
        c = r["contribuciones"]
        grupos = {"ruido": c.get("ruido", 0), "sesgo canal": c.get("sesgo", 0),
                  "R0/R25": c.get("R0", c.get("R25", 0)), "alpha/beta": c.get("alpha", c.get("beta", 0)),
                  "ref. baños": np.sqrt(sum(v ** 2 for k, v in c.items() if k.startswith("e_ref"))),
                  "ruido calib.": np.sqrt(sum(v ** 2 for k, v in c.items() if k.startswith("ruido_cal"))),
                  "cuantización": r["u_cuantizacion"]}
        labels.append(r["canal"].upper()); data[r["canal"]] = grupos
    keys = list(next(iter(data.values())).keys())
    x = np.arange(len(labels)); w = 0.11
    for i, k in enumerate(keys):
        a.bar(x + (i - 3) * w, [data[c][k] for c in data], w, label=k)
    a.set_xticks(x); a.set_xticklabels(labels); a.set_ylabel("Contribución u_i (°C)")
    a.set_title("Calibrado" if cal else "Sin calibrar (parámetros nominales)"); a.grid(alpha=0.3, axis="y")
ax[1].legend(fontsize=7, ncol=2)
fig.tight_layout(); fig.savefig(OUT / "fig03_presupuesto.png", dpi=150)
