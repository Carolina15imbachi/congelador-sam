# Congelador de medicamentos simulado — SAM 2026-2

Sistemas Avanzados de Medición · Maestría en Ingeniería Eléctrica · UTP
Autora: Carolina Imbachi Hoyos

Rama `examen-2`: gemelo digital, cadena de medición e incertidumbre.
Rama `examen-3`: Kalman lineal y filtro de partículas. Ver `e3/README_E3.md`.

## Requisitos

Python 3.10 o superior con `numpy`, `scipy` y `matplotlib` (versiones probadas: Python 3.13, NumPy 2.5.3, SciPy 1.18.1, Matplotlib 3.11.2):

```
pip install -r requirements.txt
```

## Ejecución (examen 2)

```
python scripts/e01_pruebas_gemelo.py        # pasos 1-2: gemelo, pruebas físicas, termostato, puerta, falla
python scripts/e02_cadena_medicion.py       # paso 3: cadena por etapas, resolución, saturación, calibración
python scripts/e03_incertidumbre.py         # paso 4: presupuesto, J Σ J^T frente a Monte Carlo
python scripts/e04_experimentos.py dev      # paso 5: Monte Carlo con semillas de desarrollo 101-105
python scripts/e05_analisis.py dev
python scripts/e04_experimentos.py prueba   # paso 6: validación con semillas de prueba 201-205
python scripts/e05_analisis.py prueba
python scripts/e06_observabilidad.py        # observabilidad y sensibilidad de Tp
```

Pruebas automáticas del gemelo y de la cadena: `python -m pytest -q`.

También puede ejecutarse todo con `bash ejecutar_todo.sh` (unos 5 minutos). Los resultados (JSON y figuras) se guardan en `resultados/`.

## Estructura

| Archivo | Contenido |
|---|---|
| `gemelo/modelo.py` | Parámetros, ecuaciones (1)-(4), A(d), B(d), discretización exacta, RK4 y Euler |
| `gemelo/simulacion.py` | Termostato ideal, puerta manual y aleatoria, falla, muestreo cada 10 s |
| `gemelo/medicion.py` | RTD, NTC, pared, divisor, ADC de 16 bits, saturación, inversión, calibración |
| `gemelo/realizacion.py` | Sorteo por trayectoria con números aleatorios comunes entre escenarios |
| `scripts/` | Experimentos e01-e06 |

## Configuración y semillas

- Integración: RK4 con dt = 1 s, comprobado con 0.5 s y con discretización exacta. Adquisición cada 10 s. Horizonte de 12 h.
- Desarrollo: semillas 101-105. Prueba: semillas 201-205. Cada semilla tiene 160 trayectorias, 800 por conjunto.
- Cada semilla se divide con `SeedSequence.spawn` en flujos independientes: proceso, puertas, instrumento, calibración y ruido. Así los escenarios comparten realizaciones.
- Calibración: baños a -40, -30, -20 y -10 °C, con 30 lecturas promediadas por baño. Validación en baños a -35, -25 y -15 °C.
- Los parámetros (incertidumbres del presupuesto, pesos de fusión y criterios) se fijaron con desarrollo antes de ejecutar prueba.

## Uso de IA

El código y el borrador del informe se elaboraron con asistencia de Claude (Anthropic). La autora verificó los resultados, los ejecutó y puede explicar el código.
