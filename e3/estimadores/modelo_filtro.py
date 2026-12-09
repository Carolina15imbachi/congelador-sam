"""Modelos discretos que comparten Kalman y partículas (parámetros NOMINALES de la separata).

Modelo base (enunciado):  x = [Ta, Tp, Tw],  z = [T_RTD, T_NTC, T_pared] = H x + v.
Modelo aumentado (corrección tras desarrollo, sigue siendo LINEAL):
  x = [Ta, Tp, Tw, d, b_RTD, b_NTC, b_pared]
  d: calor no modelado sobre el aire (W), paseo aleatorio  -> absorbe fugas/aperturas/parámetros
  b_*: sesgos fijos por trayectoria de cada canal (constantes) -> el error que no se promedia
  z = [Ta + b_RTD, Ta + b_NTC, Tw + b_pared] + v,  v = solo ruido por muestra.
F(d) y B(d) por discretización exacta con Δt = 10 s (retención de orden cero).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
import numpy as np
from gemelo.modelo import Parametros, discretizar

DT = 10.0
P_NOM = Parametros()
CANALES = ("T_RTD_C", "T_NTC_C", "T_pared_C")


class Modelo:
    def __init__(self, aumentado=False):
        self.aumentado = aumentado
        self.nx = 7 if aumentado else 3
        self.F, self.B = {}, {}
        for d in (0, 1):
            F3, B3 = discretizar(P_NOM, d, DT)
            if not aumentado:
                self.F[d], self.B[d] = F3, B3
            else:
                F = np.eye(7); F[:3, :3] = F3
                F[:3, 3] = -B3[:, 0]          # d entra como -qc (calor que llega al aire)
                B = np.zeros((7, 2)); B[:3] = B3
                self.F[d], self.B[d] = F, B
        H = np.zeros((3, self.nx))
        H[0, 0] = H[1, 0] = H[2, 2] = 1.0
        if aumentado:
            H[0, 4] = H[1, 5] = H[2, 6] = 1.0
        self.H = H


def cargar_mediciones(ruta):
    """Lee SOLO el archivo de mediciones (nunca el de verdad)."""
    import csv
    filas = list(csv.DictReader(open(ruta)))
    f = lambda c: np.array([float(r[c]) if r[c] != "" else np.nan for r in filas])
    z = np.column_stack([f(c) for c in CANALES])
    return dict(t=f("t_s"), q=f("q_frio_W"), Te=f("T_amb_C"), z=z, puerta=f("puerta_conocida"))


def cargar_verdad(ruta):
    """Solo para EVALUACIÓN."""
    import csv
    filas = list(csv.DictReader(open(ruta)))
    return {c: np.array([float(r[c]) for r in filas]) for c in filas[0]}
