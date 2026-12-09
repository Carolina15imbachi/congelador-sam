#!/usr/bin/env bash
# Genera las señales con el Simulador de referencia del examen 3 (procedencia: material del curso SAM 2026-2).
set -e
cd "$(dirname "$0")"
for s in 101 102 103 104 105 201 202 203 204 205; do
  for e in nominal puerta_oculta perdida falla; do
    python3 referencia/simulador_referencia_examen_3.py --seed $s --scenario $e --out datos
  done
done
# Comprobación de convergencia temporal (dt = 0.5 s)
for e in nominal falla; do python3 referencia/simulador_referencia_examen_3.py --seed 101 --scenario $e --out datos/dt05 --dt 0.5; done
