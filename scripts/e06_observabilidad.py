"""Observabilidad y sensibilidad de Tp con H = [[1,0,0],[1,0,0],[0,0,1]] (separata §2).
Información de Fisher sin ruido de proceso: P(T) = (Σ_k (H F^k)^T R^-1 (H F^k))^-1 sobre x0."""
import sys, pathlib, json
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
from gemelo.modelo import Parametros, discretizar
from gemelo.medicion import SIGMA

OUT = pathlib.Path(__file__).resolve().parents[1] / "resultados"
p = Parametros()
H = np.array([[1, 0, 0], [1, 0, 0], [0, 0, 1.0]])
R = np.diag([0.1529 ** 2, 0.3522 ** 2, 0.2024 ** 2])  # u calibradas (e03)
res = {}
for d in (0, 1):
    F, _ = discretizar(p, d, 10.0)
    O = np.vstack([H @ np.linalg.matrix_power(F, k) for k in range(3)])
    sv = np.linalg.svd(O, compute_uv=False)
    res[f"puerta{d}"] = dict(rango=int(np.linalg.matrix_rank(O)), valores_singulares=sv.tolist(), condicion=float(sv[0] / sv[-1]))
F, _ = discretizar(p, 0, 10.0)
Ri = np.linalg.inv(R)
info = np.zeros((3, 3)); Fk = np.eye(3); sd = {}
for k in range(1, 6 * 360 + 1):
    info += (H @ Fk).T @ Ri @ (H @ Fk); Fk = F @ Fk
    if k * 10 in (60, 600, 1800, 3600, 3 * 3600, 6 * 3600):
        sd[f"{k*10//60} min"] = float(np.sqrt(np.linalg.inv(info)[1, 1]))
res["sd_Tp0_sin_ruido_proceso_vs_horizonte"] = sd
json.dump(res, open(OUT / "e06_observabilidad.json", "w"), indent=2)
print(json.dumps(res, indent=2))
