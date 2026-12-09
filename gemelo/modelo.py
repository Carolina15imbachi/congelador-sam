"""Modelo térmico del congelador (separata SAM 2026-2, ecs. 1-4).

Estados x = [Ta, Tp, Tw] (°C): aire, producto, paredes.
Entradas u = [qc, Te]: extracción térmica (W, >= 0) y ambiente (°C).
Puerta d in {0, 1}.
"""
from dataclasses import dataclass, replace, asdict
import numpy as np
from scipy.linalg import expm


@dataclass(frozen=True)
class Parametros:
    Ca: float = 6000.0     # J/K aire
    Cp: float = 60000.0    # J/K producto
    Cw: float = 30000.0    # J/K paredes
    Gaw: float = 8.0       # W/K aire-pared
    Gap: float = 3.0       # W/K aire-producto
    Gwe: float = 0.8       # W/K pared-ambiente
    Gs: float = 0.15       # W/K sello
    Gd: float = 12.0       # W/K puerta abierta
    Te: float = 25.0       # °C ambiente
    q_on: float = 250.0    # W extracción encendida
    T_on: float = -24.0    # termostato enciende si Ta >= T_on
    T_off: float = -26.0   # termostato apaga si Ta <= T_off

    def con(self, **kw):
        return replace(self, **kw)

    def dict(self):
        return asdict(self)


X0 = np.array([-25.0, -25.0, -20.45])


def matrices(p: Parametros, d: int):
    """A(d), B(d) de la ecuación (4)."""
    g = p.Gs + p.Gd * d
    A = np.array([
        [-(p.Gaw + p.Gap + g) / p.Ca, p.Gap / p.Ca, p.Gaw / p.Ca],
        [p.Gap / p.Cp, -p.Gap / p.Cp, 0.0],
        [p.Gaw / p.Cw, 0.0, -(p.Gwe + p.Gaw) / p.Cw],
    ])
    B = np.array([
        [-1.0 / p.Ca, g / p.Ca],
        [0.0, 0.0],
        [0.0, p.Gwe / p.Cw],
    ])
    return A, B


def discretizar(p: Parametros, d: int, dt: float):
    """Discretización exacta por modo con matriz aumentada (no requiere A invertible)."""
    A, B = matrices(p, d)
    n, m = B.shape
    M = np.zeros((n + m, n + m))
    M[:n, :n] = A
    M[:n, n:] = B
    E = expm(M * dt)
    return E[:n, :n], E[:n, n:]


# ---------- Dinámica vectorizada (N trayectorias con parámetros propios) ----------

def derivada(x, qc, d, P):
    """x: (N,3); qc, d: (N,); P: dict de arrays (N,) con parámetros. Devuelve dx/dt."""
    Ta, Tp, Tw = x[:, 0], x[:, 1], x[:, 2]
    g = P["Gs"] + P["Gd"] * d
    dTa = (P["Gaw"] * (Tw - Ta) + P["Gap"] * (Tp - Ta) + g * (P["Te"] - Ta) - qc) / P["Ca"]
    dTp = P["Gap"] * (Ta - Tp) / P["Cp"]
    dTw = (P["Gwe"] * (P["Te"] - Tw) + P["Gaw"] * (Ta - Tw)) / P["Cw"]
    return np.stack([dTa, dTp, dTw], axis=1)


def paso_rk4(x, qc, d, P, dt):
    k1 = derivada(x, qc, d, P)
    k2 = derivada(x + 0.5 * dt * k1, qc, d, P)
    k3 = derivada(x + 0.5 * dt * k2, qc, d, P)
    k4 = derivada(x + dt * k3, qc, d, P)
    return x + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)


def paso_euler(x, qc, d, P, dt):
    return x + dt * derivada(x, qc, d, P)


def params_a_arrays(p: Parametros, N: int):
    return {k: np.full(N, float(v)) for k, v in p.dict().items()}
