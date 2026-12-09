#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
python scripts/e01_pruebas_gemelo.py
python scripts/e02_cadena_medicion.py
python scripts/e03_incertidumbre.py
for c in dev prueba; do python scripts/e04_experimentos.py $c; python scripts/e05_analisis.py $c; done
python scripts/e06_observabilidad.py
