
import sys, pathlib, json
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from gemelo import medicion as m

OUT = pathlib.Path(__file__).resolve().parents[1] / "resultados"
rng = np.random.default_rng(2026)
res = {}
T = np.linspace(-45, -5, 401)[None, :]
cero = np.zeros_like(T)
nom1 = {k: np.array([v]) for k, v in m.NOM.items()}
inst0 = dict(nom1, b_rtd=np.zeros(1), b_ntc=np.zeros(1), b_pared=np.zeros(1))
cal0 = m.cal_nominal(1)

def err(canal, inst, cal, ruido=None, cuant=True):
    n = m.codigos(T, inst, canal, cero if ruido is None else ruido, cuant)
    return m.invertir(n, cal, canal)[0] - T

etapas = {}
etapas["a_RTD_ideal_sin_ADC"] = np.abs(err("rtd", inst0, cal0, cuant=False)).max()
etapas["b_RTD_ADC16"] = np.abs(err("rtd", inst0, cal0)).max()
etapas["c_NTC_ideal_sin_ADC"] = np.abs(err("ntc", inst0, cal0, cuant=False)).max()
etapas["d_NTC_ADC16"] = np.abs(err("ntc", inst0, cal0)).max()
res["etapas_error_max_C"] = {k: float(v) for k, v in etapas.items()}

# Resolución y saturación
Tr = np.array([-50, -40, -25, -15, 0, 25.0])
res["resolucion_C"] = {c: dict(zip(map(str, Tr), map(float, m.resolucion_C(Tr, c)))) for c in ("rtd", "ntc")}
# Límites analíticos: código 0 si R <= Rlim*0.5/(NMAX-0.5); código NMAX si R >= Rlim*(NMAX-0.5)/0.5
for c, Rf, Rl in (("rtd", lambda t: m.R_rtd(t, 100, .00385), m.RLIM_RTD), ("ntc", lambda t: m.R_ntc(t, 1e4, 3950), m.RLIM_NTC)):
    Rmin, Rmax = Rl * 0.5 / (m.NMAX - 0.5), Rl * (m.NMAX - 0.5) / 0.5
    if c == "rtd":
        res["saturacion_rtd_C"] = dict(codigo_0_bajo=float(m.T_rtd(Rmin, 100, .00385)), codigo_max_sobre=float(m.T_rtd(Rmax, 100, .00385)))
    else:  # NTC: R grande = frío
        res["saturacion_ntc_C"] = dict(codigo_max_bajo=float(m.T_ntc(Rmax, 1e4, 3950)), codigo_0_sobre=float(m.T_ntc(Rmin, 1e4, 3950)))
    res[f"codigos_rango_operacion_{c}"] = [float(m.adc(m.divisor(Rf(t), Rl))) for t in (-50.0, -15.0)]
# Prueba de circuito abierto / corto: códigos extremos se marcan como saturados (NaN)
Rs, sat = m.reconstruir_R(np.array([0.0, m.NMAX, 30000.0]), m.RLIM_RTD)
res["prueba_saturacion_flags"] = sat.tolist()

# Tolerancias sin calibrar y con calibración (N instrumentos)
N = 2000
inst = m.sortear_instrumento(rng, N)
Tv = np.broadcast_to(m.BANOS_VAL, (N, 3))
calN = m.cal_nominal(N)
cal = m.calibrar(inst, rng)
tab = {}
for c in ("rtd", "ntc"):
    for nombre, cc in (("sin_calibrar", calN), ("calibrado", cal)):
        for ruido_on in (False, True):
            ruido = rng.normal(0, m.SIGMA[c], (N, 3)) if ruido_on else 0 * Tv
            e = m.invertir(m.codigos(Tv, inst, c, ruido), cc, c)[0] - Tv
            tab[f"{c}_{nombre}_{'con' if ruido_on else 'sin'}_ruido"] = {
                str(b): dict(sesgo=float(e[:, i].mean()), sd=float(e[:, i].std()),
                             rmse=float(np.sqrt((e[:, i] ** 2).mean())),
                             p2_5=float(np.percentile(e[:, i], 2.5)), p97_5=float(np.percentile(e[:, i], 97.5)))
                for i, b in enumerate(m.BANOS_VAL)}
for nombre, cc in (("sin_calibrar", calN), ("calibrado", cal)):
    for ruido_on in (False, True):
        ruido = rng.normal(0, m.SIGMA["pared"], (N, 3)) if ruido_on else 0
        e = m.medir_pared(Tv, inst, ruido, cc) - Tv
        tab[f"pared_{nombre}_{'con' if ruido_on else 'sin'}_ruido"] = {
            str(b): dict(sesgo=float(e[:, i].mean()), sd=float(e[:, i].std()), rmse=float(np.sqrt((e[:, i] ** 2).mean())))
            for i, b in enumerate(m.BANOS_VAL)}
res["validacion_banos"] = tab
res["calibracion_param_rel_err_sd"] = dict(
    R0=float(np.std(cal["R0"] / (inst["R0"] * (1 + inst["alpha"] * inst["b_rtd"])) - 1)),
    beta=float(np.std(cal["beta"] / inst["beta"] - 1)))
json.dump(res, open(OUT / "e02_medicion.json", "w"), indent=2)
print(json.dumps({k: v for k, v in res.items() if k != "validacion_banos"}, indent=2))
for k, v in tab.items():
    print(k, {b: (round(x["sesgo"], 3), round(x["sd"], 3)) for b, x in v.items()})

# Figura: error de validación (sin ruido) antes y después de calibrar
fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
for a, c in zip(ax, ("rtd", "ntc", "pared")):
    for nombre, col in (("sin_calibrar", "C1"), ("calibrado", "C0")):
        d = tab[f"{c}_{nombre}_sin_ruido"]
        mu = [d[str(b)]["sesgo"] for b in m.BANOS_VAL]; sd = [d[str(b)]["sd"] for b in m.BANOS_VAL]
        a.errorbar(m.BANOS_VAL + (0.4 if nombre == "calibrado" else -0.4), mu, yerr=1.96 * np.array(sd), fmt="o", color=col, capsize=4, label=nombre.replace("_", " "))
    a.axhline(0, color="k", lw=0.5); a.set_title(f"{c.upper()}: error en baños de validación")
    a.set_xlabel("Baño (°C)"); a.set_ylabel("Error (°C), ±1.96σ"); a.grid(alpha=0.3); a.legend(fontsize=8)
fig.tight_layout(); fig.savefig(OUT / "fig02_calibracion.png", dpi=150)
