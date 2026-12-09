"""Operación del congelador: termostato ideal, puerta (manual/aleatoria) y fallas.

Simula N trayectorias en paralelo con RK4 (paso dt) y guarda una muestra cada Ts s.
"""
import numpy as np
from .modelo import Parametros, X0, paso_rk4, paso_euler, params_a_arrays

HORIZONTE = 12 * 3600.0
TS = 10.0  # periodo de adquisición


def puerta_manual(t_ini=2 * 3600.0, dur=60.0):
    return [(t_ini, t_ini + dur)]


def puertas_aleatorias(rng, horizonte=HORIZONTE, tasa_h=0.5, dmin=20.0, dmax=90.0):
    """Esperas exponenciales (tasa 0.5/h); la siguiente espera arranca al cerrar."""
    eventos, t = [], 0.0
    while True:
        t += rng.exponential(3600.0 / tasa_h)
        if t >= horizonte:
            break
        dur = rng.uniform(dmin, dmax)
        eventos.append((t, min(t + dur, horizonte)))
        t += dur
    return eventos


def indicador_puerta(eventos_por_tray, t):
    """Matriz (N, len(t)) uint8 con d(t)."""
    D = np.zeros((len(eventos_por_tray), len(t)), dtype=np.uint8)
    for i, ev in enumerate(eventos_por_tray):
        for a, b in ev:
            D[i, (t >= a) & (t < b)] = 1
    return D


def simular(P, eventos_puerta, dt=1.0, horizonte=HORIZONTE, Ts=TS, x0=None,
            falla=None, termostato=True, qc_fijo=None, metodo="rk4", q_inicial=0.0):
    """P: dict de arrays (N,) con parámetros (ver Parametros).
    eventos_puerta: lista (N) de listas de (t_ini, t_fin).
    falla: (t_ini, t_fin) con extracción anulada.
    qc_fijo: si no es None, extracción constante (sin termostato).
    Devuelve dict con t (M,), Ta,Tp,Tw,qc,d (N, M) muestreados cada Ts.
    """
    N = len(P["Ca"])
    n = int(round(horizonte / dt))
    t_int = np.arange(n) * dt
    D = indicador_puerta(eventos_puerta, t_int)
    x = np.tile(X0 if x0 is None else np.asarray(x0, float), (N, 1)).astype(float)
    encendido = np.full(N, q_inicial > 0)
    cada = int(round(Ts / dt))
    M = n // cada + 1
    out = {k: np.empty((N, M)) for k in ("Ta", "Tp", "Tw", "qc", "d")}
    paso = paso_rk4 if metodo == "rk4" else paso_euler
    j = 0
    for k in range(n + 1):
        tk = k * dt
        if qc_fijo is not None:
            qc = np.full(N, float(qc_fijo))
        else:
            if termostato:
                Ta = x[:, 0]
                encendido = np.where(Ta >= P["T_on"], True, np.where(Ta <= P["T_off"], False, encendido))
            qc = np.where(encendido, P["q_on"], 0.0)
        if falla is not None and falla[0] <= tk < falla[1]:
            qc = np.zeros(N)
        d = D[:, k] if k < n else D[:, -1]
        if k % cada == 0:
            out["Ta"][:, j], out["Tp"][:, j], out["Tw"][:, j] = x[:, 0], x[:, 1], x[:, 2]
            out["qc"][:, j], out["d"][:, j] = qc, d
            j += 1
        if k == n:
            break
        x = paso(x, qc, d.astype(float), P, dt)
    out["t"] = np.arange(M) * Ts
    return out


def simular_nominal(p: Parametros = Parametros(), **kw):
    eventos = kw.pop("eventos", [])
    return simular(params_a_arrays(p, 1), [eventos], **kw)
