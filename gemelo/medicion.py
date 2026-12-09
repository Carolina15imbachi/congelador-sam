"""Cadena de medición: sensor -> divisor -> ADC 16 bit -> reconstrucción -> inversión.

Canales: RTD (aire), NTC (aire), pared (zw = Tw + bw + vw).
Todo vectorizado: los parámetros de instrumento son arrays (N,) que se difunden sobre (N, M).
"""
import numpy as np

VREF = 3.3
NBITS = 16
NMAX = 2 ** NBITS - 1
RLIM_RTD = 100.0
RLIM_NTC = 100e3
K0 = 273.15

NOM = dict(R0=100.0, alpha=0.00385, R25=10e3, beta=3950.0)
SIGMA = dict(rtd=0.15, ntc=0.35, pared=0.20)  # ruido por muestra, °C
SIGMA_REF = 0.05                               # error común por baño, °C
BANOS_CAL = np.array([-40.0, -30.0, -20.0, -10.0])
BANOS_VAL = np.array([-35.0, -25.0, -15.0])
N_LECT_BANO = 30                               # lecturas promediadas por baño (decisión de diseño)


# ---------------- Modelos de sensor ----------------
def R_rtd(T, R0, alpha):
    return R0 * (1.0 + alpha * T)


def R_ntc(T, R25, beta):
    return R25 * np.exp(beta * (1.0 / (T + K0) - 1.0 / 298.15))


def T_rtd(R, R0, alpha):
    return (R / R0 - 1.0) / alpha


def T_ntc(R, R25, beta):
    return 1.0 / (np.log(R / R25) / beta + 1.0 / 298.15) - K0


# ---------------- Acondicionamiento y ADC ----------------
def divisor(R, Rlim):
    return VREF * R / (Rlim + R)


def adc(V, cuantizar=True):
    x = NMAX * V / VREF
    n = np.round(x) if cuantizar else x
    return np.clip(n, 0, NMAX)


def reconstruir_R(n, Rlim):
    """V desde el código y R desde V. Códigos saturados devuelven NaN."""
    V = n * VREF / NMAX
    with np.errstate(divide="ignore", invalid="ignore"):
        R = Rlim * V / (VREF - V)
    sat = (n <= 0) | (n >= NMAX)
    return np.where(sat, np.nan, R), sat


# ---------------- Instrumento sorteado por realización ----------------
def sortear_instrumento(rng, N, tol_escala=1.0):
    u = lambda a: rng.uniform(-a, a, N)
    s = tol_escala
    return dict(
        R0=NOM["R0"] * (1 + u(0.001 * s)), alpha=NOM["alpha"] * (1 + u(0.005 * s)),
        R25=NOM["R25"] * (1 + u(0.001 * s)), beta=NOM["beta"] * (1 + u(0.005 * s)),
        b_rtd=u(0.3 * s), b_ntc=u(0.3 * s), b_pared=u(0.3 * s),
    )


def _col(a):
    a = np.asarray(a, float)
    return a[:, None] if a.ndim == 1 else a


def codigos(T, inst, canal, ruido, cuantizar=True):
    """T: (N, M) temperatura verdadera. ruido: (N, M) en °C (se aplica antes de la conversión)."""
    if canal == "rtd":
        R = R_rtd(T + _col(inst["b_rtd"]) + ruido, _col(inst["R0"]), _col(inst["alpha"]))
        return adc(divisor(R, RLIM_RTD), cuantizar)
    if canal == "ntc":
        R = R_ntc(T + _col(inst["b_ntc"]) + ruido, _col(inst["R25"]), _col(inst["beta"]))
        return adc(divisor(R, RLIM_NTC), cuantizar)
    raise ValueError(canal)


def invertir(n, cal, canal):
    """Temperatura reconstruida con parámetros calibrados (dict con arrays (N,))."""
    if canal == "rtd":
        R, sat = reconstruir_R(n, RLIM_RTD)
        return T_rtd(R, _col(cal["R0"]), _col(cal["alpha"])), sat
    R, sat = reconstruir_R(n, RLIM_NTC)
    return T_ntc(R, _col(cal["R25"]), _col(cal["beta"])), sat


def medir_pared(Tw, inst, ruido, cal=None):
    b = 0.0 if cal is None else _col(cal["b_pared"])
    return Tw + _col(inst["b_pared"]) + ruido - b


# ---------------- Calibración en baños virtuales ----------------
def calibrar(inst, rng, n_lect=N_LECT_BANO, banos=BANOS_CAL, cuantizar=True):
    """Ajuste por realización. Error de referencia común a los tres canales en cada baño.
    RTD: regresión lineal R = R0 + R0*alpha*Tref.  NTC: ln R = a + beta/(Tref+273.15).
    Pared: desplazamiento medio. Devuelve parámetros calibrados (arrays (N,))."""
    N = len(inst["R0"])
    nb = len(banos)
    Tb = np.broadcast_to(banos, (N, nb))
    e_ref = rng.normal(0, SIGMA_REF, (N, nb))
    Tref = Tb + e_ref
    R = {}
    for canal, Rlim in (("rtd", RLIM_RTD), ("ntc", RLIM_NTC)):
        Rm = np.zeros((N, nb))
        for i in range(n_lect):
            ruido = rng.normal(0, SIGMA[canal], (N, nb))
            n = codigos(Tb, inst, canal, ruido, cuantizar)
            Rm += reconstruir_R(n, Rlim)[0]
        R[canal] = Rm / n_lect
    zw = np.zeros((N, nb))
    for i in range(n_lect):
        zw += Tb + inst["b_pared"][:, None] + rng.normal(0, SIGMA["pared"], (N, nb))
    zw /= n_lect
    # RTD
    pr = _ajuste_lineal(Tref, R["rtd"])          # R = c0 + c1*T
    R0c = pr[0]; alc = pr[1] / pr[0]
    # NTC
    x = 1.0 / (Tref + K0)
    pn = _ajuste_lineal(x, np.log(R["ntc"]))     # lnR = a + beta*x
    betac = pn[1]; R25c = np.exp(pn[0] + betac / 298.15)
    return dict(R0=R0c, alpha=alc, R25=R25c, beta=betac, b_pared=(zw - Tref).mean(1), e_ref=e_ref)


def _ajuste_lineal(x, y):
    xm, ym = x.mean(1), y.mean(1)
    c1 = ((x - xm[:, None]) * (y - ym[:, None])).sum(1) / ((x - xm[:, None]) ** 2).sum(1)
    return xm * 0 + (ym - c1 * xm), c1


def cal_nominal(N):
    return dict(R0=np.full(N, NOM["R0"]), alpha=np.full(N, NOM["alpha"]), R25=np.full(N, NOM["R25"]),
                beta=np.full(N, NOM["beta"]), b_pared=np.zeros(N))


# ---------------- Mediciones de una trayectoria completa ----------------
def medir_todo(sim, inst, cal, rng, cuantizar=True):
    N, M = sim["Ta"].shape
    out = {}
    for canal in ("rtd", "ntc"):
        n = codigos(sim["Ta"], inst, canal, rng.normal(0, SIGMA[canal], (N, M)), cuantizar)
        out[canal], out[canal + "_sat"] = invertir(n, cal, canal)
        out[canal + "_cod"] = n
    out["pared"] = medir_pared(sim["Tw"], inst, rng.normal(0, SIGMA["pared"], (N, M)), cal)
    return out


def resolucion_C(T, canal, inst=None):
    """Resolución en °C de un LSB en la temperatura T (numérica)."""
    p = NOM if inst is None else inst
    h = 1e-3
    if canal == "rtd":
        f = lambda t: NMAX * divisor(R_rtd(t, p["R0"], p["alpha"]), RLIM_RTD) / VREF
    else:
        f = lambda t: NMAX * divisor(R_ntc(t, p["R25"], p["beta"]), RLIM_NTC) / VREF
    dn = (f(T + h) - f(T - h)) / (2 * h)
    return 1.0 / np.abs(dn)
