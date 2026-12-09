"""Sorteo de realizaciones (separata §3) con números aleatorios comunes entre escenarios.

Cada semilla base genera flujos independientes (SeedSequence.spawn) para:
proceso, puertas, instrumento, calibración y ruido de medición. Así, cambiar el sellante
o el método de medición no altera las demás variables aleatorias.
"""
import numpy as np
from .modelo import Parametros
from . import medicion as m

CLAVES_PROCESO = ("Ca", "Cp", "Cw", "Gaw", "Gap", "Gwe", "Gs", "Gd")


def sortear_realizacion(semilla, N, p: Parametros = Parametros()):
    ss = np.random.SeedSequence(semilla)
    r_proc, r_puerta, r_inst, r_cal, r_ruido = [np.random.default_rng(s) for s in ss.spawn(5)]
    P = {k: np.full(N, float(v)) for k, v in p.dict().items()}
    for k in CLAVES_PROCESO:
        P[k] = getattr(p, k) * r_proc.uniform(0.9, 1.1, N)
    P["Te"] = r_proc.uniform(23.0, 27.0, N)
    from .simulacion import puertas_aleatorias
    puertas = [puertas_aleatorias(r_puerta) for _ in range(N)]
    inst = m.sortear_instrumento(r_inst, N)
    cal = m.calibrar(inst, r_cal)
    return dict(P=P, puertas=puertas, inst=inst, cal=cal, rng_ruido=r_ruido, semilla=semilla, N=N)
