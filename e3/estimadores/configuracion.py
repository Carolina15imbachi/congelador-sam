"""Parámetros de los filtros, cerrados con desarrollo (101-105) antes de evaluar prueba (201-205).
Justificación numérica en resultados/q01_Q_R.json y en el informe."""
import numpy as np

# Errores de reconstrucción con parámetros nominales (presupuesto E2, sin calibrar)
SD_RUIDO = np.array([0.15, 0.35, 0.20])        # por muestra
SD_FIJO = np.array([0.231, 0.211, 0.173])      # sesgo + tolerancias, fijo por trayectoria
SD_TOTAL = np.sqrt(SD_RUIDO ** 2 + SD_FIJO ** 2)

# Q (sd por paso de 10 s): error de predicción a un paso del modelo nominal frente a 400
# realizaciones del gemelo E2 (q01). Ta: 0.058 (cerrada) / 0.21 (abierta) / 0.094 °C (oculta).
# Tw: 1.1e-3 °C inflado por sqrt((1+ρ)/(1-ρ)), ρ = 0.89 (error no blanco).
# Tp: el error por paso (1e-4) es sistemático (Gap/Cp ±10 %): en una falla de 2 h acumula ~0.17 °C.
#     Se adopta un paseo aleatorio de 2e-3 °C/paso (0.12 °C en 2 h); primera versión 4e-4 (v1).
INFL = np.sqrt((1 + 0.89) / (1 - 0.89))
SD_Q_TA = {"conocida": 0.058, "abierta": 0.21, "oculta": 0.094}  # q01: cerrada / abierta / todos
SD_Q_TP, SD_Q_TW = 2.0e-3, 1.1e-3 * INFL
SD_Q_D = 0.5         # W por paso: paseo aleatorio del calor no modelado (ajustado en desarrollo)
SD_Q_B = 0.002       # °C por paso: deriva lenta de los sesgos (evita estados exactamente estáticos)
SD_D0 = 5.0          # W: ±10 % de la carga térmica nominal (~44 W)
SD_TP0 = {"base": 1.0, "aumentado": 0.5}


def matrices(aumentado, puerta):
    """Devuelve (Q, R, P0_diag) para el modelo indicado."""
    qa = SD_Q_TA[puerta]
    if not aumentado:
        Q = np.diag([qa, SD_Q_TP, SD_Q_TW]) ** 2
        R = np.diag(SD_TOTAL ** 2)                 # todo el error tratado como blanco
        if puerta == "conocida":
            Qa = Q.copy(); Qa[0, 0] = SD_Q_TA["abierta"] ** 2
            Q = {0: Q, 1: Qa}
        p0 = np.array([0.30, SD_TP0["base"], 0.30])
    else:
        Q = np.diag([qa, SD_Q_TP, SD_Q_TW, SD_Q_D, SD_Q_B, SD_Q_B, SD_Q_B]) ** 2
        R = np.diag(SD_RUIDO ** 2)                 # solo ruido; el sesgo es estado
        if puerta == "conocida":                   # modo conmutado: Q distinta con puerta abierta
            Qa = Q.copy(); Qa[0, 0] = SD_Q_TA["abierta"] ** 2
            Q = {0: Q, 1: Qa}
        p0 = np.concatenate([[0.30, SD_TP0["aumentado"], 0.30, SD_D0], SD_FIJO])
    return Q, R, np.diag(p0 ** 2)


def inicial(z0, aumentado):
    """Aire y pared desde la primera medición; producto sin medir: régimen previo -> igual al aire.
    (El valor nominal de la separata, -25 °C, coincide con la consigna.)"""
    ta = np.nanmean(z0[:2])
    x0 = [ta, ta, z0[2]]
    if aumentado:
        x0 += [0.0, 0.0, 0.0, 0.0]
    return np.array(x0)
