"""Examen 3: genera los datos con el simulador de referencia y ejecuta todo, en orden.
Uso en PyCharm: clic derecho dentro de este archivo -> Run 'preparar_e3'.
Tarda unos 15-20 minutos (la evaluación y la convergencia del PF son lo más largo)."""
import subprocess, sys, pathlib, time

E3 = pathlib.Path(__file__).resolve().parent
RAIZ = E3.parent


def correr(args, titulo, cwd=RAIZ, silencioso=False):
    if titulo:
        print("\n" + "=" * 70 + f"\n>>> {titulo}\n" + "=" * 70, flush=True)
    t0 = time.time()
    r = subprocess.run([sys.executable] + args, cwd=cwd, stdout=subprocess.DEVNULL if silencioso else None)
    if titulo:
        print(f"--- terminó en {time.time() - t0:.0f} s (código {r.returncode})", flush=True)
    if r.returncode != 0:
        print("!!! Hubo un error en este paso. Copia el texto rojo y envíaselo a Claude.")
        sys.exit(1)


print("\n>>> 1/8 Generando datos con el Simulador de referencia (10 semillas x 4 escenarios + dt 0.5)", flush=True)
sim = "referencia/simulador_referencia_examen_3.py"
for s in (101, 102, 103, 104, 105, 201, 202, 203, 204, 205):
    for e in ("nominal", "puerta_oculta", "perdida", "falla"):
        correr([sim, "--seed", str(s), "--scenario", e, "--out", "datos"], None, cwd=E3, silencioso=True)
    print(f"    semilla {s} lista", flush=True)
for e in ("nominal", "falla"):
    correr([sim, "--seed", "101", "--scenario", e, "--out", "datos/dt05", "--dt", "0.5"], None, cwd=E3, silencioso=True)
correr(["e3/scripts/q01_derivar_Q_R.py"], "2/8 Justificación de Q y R")
correr(["-m", "pytest", "-q", "e3/tests"], "3/8 Pruebas automáticas de los filtros")
correr(["e3/scripts/e3_01_evaluar.py", "dev"], "4/8 Evaluación - desarrollo (101-105)")
correr(["e3/scripts/e3_02_tablas.py", "dev"], "5/8 Tabla - desarrollo")
correr(["e3/scripts/e3_01_evaluar.py", "prueba"], "6/8 Evaluación - prueba (201-205)")
correr(["e3/scripts/e3_02_tablas.py", "prueba"], "7/8 Tabla - prueba")
correr(["e3/scripts/e3_03_convergencia_N.py"], "8/8 Convergencia del PF con N")
correr(["e3/scripts/e3_04_figuras.py"], "Figuras")
print("\nLISTO. Resultados y figuras en e3/resultados. Ya puedes grabar el video del examen 3.")
