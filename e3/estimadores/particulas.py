"""Filtro de partículas bootstrap con el MISMO modelo, Q, R, x0 y P0 que Kalman."""
import time
import numpy as np
from scipy.stats import chi2


def percentil_ponderado(v, w, ps):
    i = np.argsort(v)
    c = np.cumsum(w[i]); c /= c[-1]
    return [v[i][min(np.searchsorted(c, p), len(v) - 1)] for p in ps]


def remuestreo_sistematico(w, rng):
    N = len(w)
    pos = (rng.random() + np.arange(N)) / N
    idx = np.searchsorted(np.cumsum(w), pos)
    return np.minimum(idx, N - 1)


def particulas(med, modelo, x0, P0, Q, R, N=1000, semilla=0, usar_puerta=True, regularizar=None, delta=0.99, rugosidad=None,
               modo_puerta=False, p_abre=10 / 7200, p_cierra=10 / 55):
    """regularizar: índices de estados casi estáticos (Tp y sesgos) a los que, tras remuestrear, se
    aplica el núcleo de Liu-West (encoge hacia la media y añade ruido con la covarianza ponderada:
    conserva media y covarianza de la nube). None = bootstrap puro.
    rugosidad: constante K de Gordon et al. (1993): tras remuestrear, a los estados en `regularizar`
    se les suma ruido N(0, (K·E·N^(-1/n))²), con E el rango de la nube en ese estado.
    modo_puerta: (opcional, puerta oculta) cada partícula lleva además un modo de puerta d ∈ {0,1}
    que evoluciona como cadena de Markov (tasa 0.5 aperturas/h, duración media 55 s)."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(semilla)
    F, B, H = modelo.F, modelo.B, modelo.H
    z, q, Te, pu = med["z"], med["q"], med["Te"], med["puerta"]
    M, n = len(z), modelo.nx
    Qd = Q if isinstance(Q, dict) else {0: Q, 1: Q}
    Lq = {d: np.linalg.cholesky(Qd[d] + 1e-18 * np.eye(n)) for d in (0, 1)}
    X = rng.multivariate_normal(x0, P0, N)          # misma información inicial que Kalman
    D = np.zeros(N, int)                             # modo de puerta por partícula (opcional)
    a_lw = (3 * delta - 1) / (2 * delta); h_lw = np.sqrt(1 - a_lw ** 2)
    logw = np.full(N, -np.log(N))
    Rinv_full = R
    out = dict(Tp=np.zeros(M), L=np.zeros(M), U=np.zeros(M), x=np.zeros((M, n)), neff=np.zeros(M),
               remuestreos=np.zeros(M, bool), degeneracion=0, fallas=0, sd_sesgo=np.zeros((M, 3)))
    for k in range(M):
        if k > 0:
            u = np.array([q[k - 1], Te[k - 1]])
            if modo_puerta:
                r = rng.random(N)
                D = np.where(D == 0, (r < p_abre).astype(int), (r >= p_cierra).astype(int))
                Xn = np.empty_like(X)
                for d in (0, 1):
                    s_ = D == d
                    Xn[s_] = X[s_] @ F[d].T + B[d] @ u + rng.standard_normal((s_.sum(), n)) @ Lq[d].T
                X = Xn
            else:
                d = int(pu[k - 1]) if (usar_puerta and not np.isnan(pu[k - 1])) else 0
                X = X @ F[d].T + B[d] @ u + rng.standard_normal((N, n)) @ Lq[d].T
        ok = ~np.isnan(z[k])
        if ok.any():                                  # si faltan todas: solo propagar y conservar pesos
            Rk = R[np.ix_(ok, ok)]
            E = z[k, ok] - X @ H[ok].T                # (N, m)
            ll = -0.5 * np.einsum("ij,ij->i", E, np.linalg.solve(Rk, E.T).T)
            # Si todas las verosimilitudes son prácticamente nulas (la mejor partícula fuera del
            # 99.99 % de una χ²), la medición se considera incompatible con toda la nube: no se
            # actualizan los pesos y se registra el evento (evita colapsar en una partícula).
            if -2 * ll.max() > chi2.ppf(0.9999, ok.sum()):
                out["degeneracion"] += 1
            else:
                logw = logw + ll
                logw -= logw.max()                    # restar el máximo antes de exponenciar
                w = np.exp(logw); w /= w.sum(); logw = np.log(np.maximum(w, 1e-300))
        w = np.exp(logw); w /= w.sum()
        neff = 1.0 / np.sum(w ** 2)
        if not np.all(np.isfinite(X)) or not np.isfinite(neff):
            out["fallas"] += 1
        out["neff"][k] = neff
        out["x"][k] = w @ X                            # media y percentiles ANTES de remuestrear
        out["Tp"][k] = out["x"][k, 1]
        out["L"][k], out["U"][k] = percentil_ponderado(X[:, 1], w, (0.025, 0.975))
        if n == 7:
            mu = w @ X[:, 4:]; out["sd_sesgo"][k] = np.sqrt(w @ (X[:, 4:] - mu) ** 2)
        out.setdefault("p_abierta", np.zeros(M))[k] = w @ D
        if ok.any() and neff < N / 2:
            if regularizar is not None:
                S_ = X[:, regularizar]; mu = w @ S_
                C = (S_ - mu).T @ ((S_ - mu) * w[:, None])
                Lc = np.linalg.cholesky(C + 1e-12 * np.eye(len(regularizar)))
            idx = remuestreo_sistematico(w, rng)
            X = X[idx]; D = D[idx]
            if regularizar is not None and rugosidad is not None:
                E_ = np.ptp(X[:, regularizar], axis=0)
                X[:, regularizar] += rng.standard_normal((N, len(regularizar))) * (rugosidad * E_ * N ** (-1 / n))
            elif regularizar is not None:
                X[:, regularizar] = a_lw * X[:, regularizar] + (1 - a_lw) * mu + h_lw * rng.standard_normal((N, len(regularizar))) @ Lc.T
            logw = np.full(N, -np.log(N)); out["remuestreos"][k] = True
    out["costo_us_muestra"] = (time.perf_counter() - t0) / M * 1e6
    return out
