# Examen 3: Kalman lineal y filtro de partículas

**Simulador elegido:** el *Simulador de referencia para el examen 3* del curso, sin modificaciones. Está en `e3/referencia/` junto con su LEEME original.

## Ejecución (desde la raíz del repositorio)

```
bash e3/generar_datos.sh                      # genera las mediciones y la verdad: 10 semillas × 4 escenarios, más la prueba con dt = 0.5 s
python e3/scripts/q01_derivar_Q_R.py          # justifica Q y R por propagación con el gemelo del examen 2
python -m pytest -q e3/tests                  # comprobaciones paso a paso de los filtros
python e3/scripts/e3_01_evaluar.py dev        # desarrollo: semillas 101-105
python e3/scripts/e3_02_tablas.py dev
python e3/scripts/e3_01_evaluar.py prueba     # prueba: semillas 201-205, con los parámetros ya cerrados
python e3/scripts/e3_02_tablas.py prueba
python e3/scripts/e3_03_convergencia_N.py     # PF con 200, 1000, 5000 y 20000 partículas
python e3/scripts/e3_04_figuras.py
```

Tiempo total: unos 12 minutos.

## Estructura

| Archivo | Contenido |
|---|---|
| `estimadores/modelo_filtro.py` | F y B exactos con Δt = 10 s; modelo base (3 estados) y aumentado (7 estados); lectura de mediciones |
| `estimadores/configuracion.py` | Q, R, x0 y P0 con su justificación, cerrados con desarrollo |
| `estimadores/kalman.py` | Kalman con forma de Joseph y `solve`, canales ausentes, innovaciones y NIS |
| `estimadores/particulas.py` | Filtro de partículas bootstrap con log-pesos, Neff, remuestreo sistemático, manejo de degeneración y modo de puerta opcional |
| `scripts/` | Evaluación, tablas, convergencia y figuras |
| `resultados/` | JSON, tablas en texto y figuras |

**Separación de la información:** los filtros solo leen `*_mediciones.csv`. El archivo `*_verdad.csv` se abre en `e3_01_evaluar.py` únicamente después de filtrar, para evaluar.
