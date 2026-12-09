"""Pruebas automáticas mínimas (ejecutar con: python -m pytest -q)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
from gemelo.modelo import Parametros, matrices, discretizar
from gemelo.simulacion import simular_nominal, puerta_manual
from gemelo import medicion as m

p = Parametros()


def test_equilibrio_sin_extraccion():
    A, B = matrices(p, 0)
    assert np.abs(A @ np.full(3, p.Te) + B @ [0.0, p.Te]).max() < 1e-12


def test_calentamiento_sin_refrigeracion():
    s = simular_nominal(qc_fijo=0.0, horizonte=3600.0)
    assert np.all(np.diff(s["Ta"][0][10:]) > 0) and s["Tp"][0, -1] > -25.0


def test_mas_extraccion_mas_frio():
    a = simular_nominal(qc_fijo=100.0, horizonte=1800.0)["Ta"][0, -1]
    b = simular_nominal(qc_fijo=250.0, horizonte=1800.0)["Ta"][0, -1]
    assert b < a


def test_puerta_aporta_calor():
    c = simular_nominal(qc_fijo=0.0, horizonte=7500.0)["Ta"][0, -1]
    a = simular_nominal(qc_fijo=0.0, horizonte=7500.0, eventos=puerta_manual())["Ta"][0, -1]
    assert a > c


def test_rk4_igual_discretizacion_exacta():
    s = simular_nominal(qc_fijo=250.0, horizonte=600.0)
    F, G = discretizar(p, 0, 10.0)
    x = np.array([-25.0, -25.0, -20.45])
    for _ in range(len(s["t"]) - 1):
        x = F @ x + G @ [250.0, p.Te]
    assert abs(x[0] - s["Ta"][0, -1]) < 1e-8


def test_inversion_rtd_ntc():
    T = np.linspace(-45, -5, 50)[None, :]
    inst = {k: np.array([v]) for k, v in m.NOM.items()}
    inst.update(b_rtd=np.zeros(1), b_ntc=np.zeros(1), b_pared=np.zeros(1))
    cal = m.cal_nominal(1)
    for c, tol in (("rtd", 0.01), ("ntc", 0.002)):
        Th = m.invertir(m.codigos(T, inst, c, 0 * T), cal, c)[0]
        assert np.abs(Th - T).max() < tol


def test_saturacion_marcada():
    _, sat = m.reconstruir_R(np.array([0.0, m.NMAX]), m.RLIM_RTD)
    assert sat.all()
