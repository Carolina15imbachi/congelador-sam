"""Comprobaciones paso a paso de Kalman y partículas (python -m pytest -q e3/tests)."""
import sys, pathlib
E3 = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(E3.parent)); sys.path.insert(0, str(E3))
import numpy as np
from estimadores.modelo_filtro import Modelo, cargar_mediciones
from estimadores.kalman import kalman
from estimadores.particulas import particulas, remuestreo_sistematico
from estimadores import configuracion as cfg

MED = cargar_mediciones(E3 / "datos" / "nominal_101_mediciones.csv")


def recorte(med, n):
    return {k: v[:n] for k, v in med.items()}


def test_prediccion_sin_ruido_es_el_modelo():
    m = Modelo(False); med = recorte(MED, 200); med["z"] = np.full_like(med["z"], np.nan)
    x0 = np.array([-25.0, -25.0, -20.45])
    o = kalman(med, m, x0, np.zeros((3, 3)), np.zeros((3, 3)), np.eye(3), usar_puerta=True)
    x = x0.copy()
    for k in range(1, 200):
        d = int(med["puerta"][k - 1]); x = m.F[d] @ x + m.B[d] @ [med["q"][k - 1], med["Te"][k - 1]]
    assert np.allclose(o["x"][-1], x, atol=1e-10)


def test_joseph_igual_forma_estandar():
    m = Modelo(True); Q, R, P0 = cfg.matrices(True, "conocida")
    P = P0.copy(); H = m.H
    S = H @ P @ H.T + R; K = np.linalg.solve(S, H @ P).T
    I = np.eye(7)
    Pj = (I - K @ H) @ P @ (I - K @ H).T + K @ R @ K.T
    assert np.allclose(Pj, (I - K @ H) @ P, atol=1e-12)


def test_canales_faltantes_y_solo_prediccion():
    m = Modelo(True); Q, R, P0 = cfg.matrices(True, "conocida"); med = recorte(MED, 50)
    x0 = cfg.inicial(med["z"][0], True)
    med2 = {k: v.copy() for k, v in med.items()}; med2["z"][30:40] = np.nan; med2["z"][45, 1] = np.nan
    o = kalman(med2, m, x0, P0, Q, R)
    assert o["m"][35] == 0 and o["m"][45] == 2 and np.isnan(o["nis"][35])
    assert o["P"][39, 0, 0] > o["P"][29, 0, 0]          # sin datos la incertidumbre crece


def test_pf_converge_a_kf_en_caso_lineal_gaussiano():
    """Datos sintéticos generados con el propio modelo del filtro: PF con muchas partículas ≈ KF."""
    m = Modelo(False); Q, R, P0 = cfg.matrices(False, "conocida"); Q = Q[0]
    rng = np.random.default_rng(3); med = recorte(MED, 300)
    x0 = cfg.inicial(med["z"][0], False); x = rng.multivariate_normal(x0, P0); Z = []
    for k in range(300):
        if k: x = m.F[0] @ x + m.B[0] @ [med["q"][k - 1], med["Te"][k - 1]] + rng.multivariate_normal(np.zeros(3), Q)
        Z.append(m.H @ x + rng.multivariate_normal(np.zeros(3), R))
    med = dict(med, z=np.array(Z), puerta=np.zeros(300))
    o = kalman(med, m, x0, P0, Q, R); p = particulas(med, m, x0, P0, Q, R, N=20000, semilla=1)
    # Horizonte corto (100 muestras): antes de que el empobrecimiento de Tp domine
    assert np.max(np.abs(p["Tp"][:100] - o["Tp"][:100])) < 0.1 * np.sqrt(P0[1, 1]) + 0.02
    assert abs((p["U"][99] - p["L"][99]) / 3.92 / np.sqrt(o["P"][99, 1, 1]) - 1) < 0.15


def test_pesos_robustos_ante_dato_atipico():
    m = Modelo(True); Q, R, P0 = cfg.matrices(True, "conocida"); med = recorte(MED, 20)
    med = {k: v.copy() for k, v in med.items()}; med["z"][10] = [40.0, 40.0, 40.0]
    p = particulas(med, m, cfg.inicial(med["z"][0], True), P0, Q, R, N=500, semilla=0)
    assert p["degeneracion"] == 1 and np.all(np.isfinite(p["Tp"]))


def test_remuestreo_sistematico():
    w = np.array([0.5, 0.25, 0.25, 0.0])
    idx = remuestreo_sistematico(w, np.random.default_rng(0))
    assert np.bincount(idx, minlength=4).tolist() == [2, 1, 1, 0]
