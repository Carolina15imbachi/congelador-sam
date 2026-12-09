"""Filtro de Kalman lineal (forma de Joseph). Recibe solo t, qc, Te, z y, si existe, la puerta conocida."""
import time
import numpy as np


def kalman(med, modelo, x0, P0, Q, R, usar_puerta=True):
    """Q: dict {0: Q_cerrada, 1: Q_abierta} o matriz. R: (3,3) del ruido de medición.
    Canales ausentes (NaN): se omiten sus filas; si faltan todos, solo se predice."""
    t0 = time.perf_counter()
    F, B, H = modelo.F, modelo.B, modelo.H
    z, q, Te, pu = med["z"], med["q"], med["Te"], med["puerta"]
    M, n = len(z), modelo.nx
    Qd = Q if isinstance(Q, dict) else {0: Q, 1: Q}
    x = np.array(x0, float); P = np.array(P0, float)
    out = dict(x=np.zeros((M, n)), P=np.zeros((M, n, n)), e=np.full((M, 3), np.nan),
               S_diag=np.full((M, 3), np.nan), nis=np.full(M, np.nan), m=np.zeros(M, int), fallas=0)
    I = np.eye(n)
    for k in range(M):
        if k > 0:
            d = int(pu[k - 1]) if (usar_puerta and not np.isnan(pu[k - 1])) else 0
            x = F[d] @ x + B[d] @ np.array([q[k - 1], Te[k - 1]])
            P = F[d] @ P @ F[d].T + Qd[d]
        ok = ~np.isnan(z[k])
        if ok.any():
            Hk, Rk = H[ok], R[np.ix_(ok, ok)]
            e = z[k, ok] - Hk @ x
            S = Hk @ P @ Hk.T + Rk
            K = np.linalg.solve(S, Hk @ P).T        # S K^T = H P, sin invertir S
            x = x + K @ e
            IKH = I - K @ Hk
            P = IKH @ P @ IKH.T + K @ Rk @ K.T      # forma de Joseph
            P = 0.5 * (P + P.T)
            out["e"][k, ok] = e; out["S_diag"][k, ok] = np.diag(S)
            out["nis"][k] = e @ np.linalg.solve(S, e); out["m"][k] = ok.sum()
        if not np.all(np.isfinite(x)) or np.linalg.eigvalsh(P).min() <= 0:
            out["fallas"] += 1
        out["x"][k], out["P"][k] = x, P
    out["costo_us_muestra"] = (time.perf_counter() - t0) / M * 1e6
    out["Tp"] = out["x"][:, 1]
    sd = np.sqrt(out["P"][:, 1, 1])
    out["L"], out["U"] = out["Tp"] - 1.96 * sd, out["Tp"] + 1.96 * sd
    return out
