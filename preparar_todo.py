"""Instala las librerías y ejecuta TODOS los scripts del examen 2, en orden.
Uso en PyCharm: clic derecho dentro de este archivo -> Run 'preparar_todo'.
Tarda unos 6-8 minutos (los experimentos e04 son los más largos)."""
import subprocess, sys, pathlib, time

RAIZ = pathlib.Path(__file__).resolve().parent


def correr(args, titulo):
    print("\n" + "=" * 70 + f"\n>>> {titulo}\n" + "=" * 70, flush=True)
    t0 = time.time()
    r = subprocess.run([sys.executable] + args, cwd=RAIZ)
    print(f"--- terminó en {time.time() - t0:.0f} s (código {r.returncode})", flush=True)
    if r.returncode != 0:
        print("!!! Hubo un error en este paso. Copia el texto rojo y envíaselo a Claude.")
        sys.exit(1)


correr(["-m", "pip", "install", "-r", "requirements.txt"], "1/9 Instalando librerías (numpy, scipy, matplotlib, pytest)")
correr(["scripts/e01_pruebas_gemelo.py"], "2/9 Pruebas del gemelo")
correr(["scripts/e02_cadena_medicion.py"], "3/9 Cadena de medición y calibración")
correr(["scripts/e03_incertidumbre.py"], "4/9 Incertidumbre: lineal vs Monte Carlo")
correr(["scripts/e04_experimentos.py", "dev"], "5/9 Experimentos Monte Carlo - desarrollo (101-105)")
correr(["scripts/e05_analisis.py", "dev"], "6/9 Análisis - desarrollo")
correr(["scripts/e04_experimentos.py", "prueba"], "7/9 Experimentos Monte Carlo - prueba (201-205)")
correr(["scripts/e05_analisis.py", "prueba"], "8/9 Análisis - prueba")
correr(["-m", "pytest", "-q", "tests"], "9/9 Pruebas automáticas")
print("\nLISTO. Todo quedó generado en la carpeta 'resultados'. Ya puedes grabar el video.")
