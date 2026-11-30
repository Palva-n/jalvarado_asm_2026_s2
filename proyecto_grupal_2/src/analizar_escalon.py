# analizar_escalon.py
# Analiza el ensayo de escalon (corre en la COMPUTADORA, no en la Pico)
#
# Uso (desde cualquier carpeta):
#   python analizar_escalon.py escalon_d2.csv
#
# Carpetas (relativas a proyecto_grupal_2/):
#   lee     results/firmware/<archivo>.csv        (datos que saca la Pico)
#   guarda  results/analisis/<archivo>_modelo.csv (K, tau, L, RMSE)
#   guarda  results/figures/<archivo>_ajuste.png y <archivo>_validacion.png
#
# Problema: la velocidad tiene una oscilacion mecanica de +/- 3 rad/s (un ciclo
# cada ~2 vueltas de la rueda) que es casi del tamano del escalon. Si se ajusta
# cada repeticion por separado, la fase de esa oscilacion en el instante del
# escalon cambia K, tau y L por completo (hasta da retardos negativos).
#
# Solucion:
#   1. Se PROMEDIAN las repeticiones, alineadas en el instante del escalon.
#      La oscilacion tiene fase distinta en cada repeticion, asi que se cancela
#      en parte; el escalon es igual en todas, asi que se conserva.
#   2. Al promedio se le ajusta un FOPDT por minimos cuadrados:
#         w(t) = w0                                   si t < L
#         w(t) = w0 + K*du*(1 - exp(-(t - L)/tau))    si t >= L
#      Para cada pareja (tau, L) de una rejilla, w0 y K salen de un ajuste
#      lineal; se queda la pareja con menor error.
#   3. Se VALIDA con el promedio de los escalones de subida (datos no usados).

import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

TS = 0.02          # periodo de muestreo (s)

# Carpetas del proyecto (se ubican a partir de donde esta este script, src/)
CARPETA_PROYECTO = Path(__file__).resolve().parent.parent
CARPETA_FIRMWARE = CARPETA_PROYECTO / "results" / "firmware"
CARPETA_ANALISIS = CARPETA_PROYECTO / "results" / "analisis"
CARPETA_FIGURAS = CARPETA_PROYECTO / "results" / "figures"
CARPETA_ANALISIS.mkdir(parents=True, exist_ok=True)
CARPETA_FIGURAS.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------
# 1. Leer el archivo
# ------------------------------------------------------------------
archivo = Path(sys.argv[1] if len(sys.argv) > 1 else "escalon.csv")
if not archivo.exists():
    archivo = CARPETA_FIRMWARE / archivo.name     # se busca en results/firmware
nombre = archivo.stem                             # p. ej. "escalon_d2"
print("Leyendo", archivo)

datos = []   # (rep, t, u, w)
with open(archivo) as f:
    for linea in f:
        linea = linea.strip()
        if not linea or linea.startswith("#") or linea.startswith("rep"):
            continue
        partes = linea.split(",")
        if len(partes) != 4:
            continue
        rep, t, u, w = partes
        datos.append((int(rep), float(t), float(u), float(w)))

datos = np.array(datos)
reps = sorted(set(int(x) for x in datos[:, 0]))
print("Repeticiones encontradas:", reps)


# ------------------------------------------------------------------
# 2. Funciones auxiliares
# ------------------------------------------------------------------
def forma_fopdt(t, tau, L):
    # Respuesta normalizada (0 -> 1) de un primer orden con retardo L
    y = np.zeros_like(t)
    activo = t >= L
    y[activo] = 1 - np.exp(-(t[activo] - L) / tau)
    return y


def ajustar_fopdt(t, w):
    # Busca tau y L en una rejilla; para cada pareja, w0 y el cambio total
    # (K*du) salen de minimos cuadrados lineales: w = w0 * 1 + cambio * forma
    mejor = None
    for tau in np.arange(0.02, 0.60, 0.002):
        for L in np.arange(0.0, 0.30, 0.002):
            forma = forma_fopdt(t, tau, L)
            A = np.column_stack([np.ones_like(t), forma])
            coef, _, _, _ = np.linalg.lstsq(A, w, rcond=None)
            error = np.sqrt(np.mean((A @ coef - w) ** 2))
            if mejor is None or error < mejor[0]:
                mejor = (error, coef[0], coef[1], tau, L)
    error, w0, cambio, tau, L = mejor
    return w0, cambio, tau, L, error


def tramos(rep):
    # Devuelve (t, w) del escalon de bajada (incluye 1 s antes) y del de subida,
    # interpolados a una rejilla comun para poder promediar repeticiones
    d = datos[datos[:, 0] == rep]
    t, u, w = d[:, 1], d[:, 2], d[:, 3]
    u_alto = u.max()
    idx_alto = np.where(u == u_alto)[0]
    t_subida0 = t[idx_alto[-1] + 1]          # primer instante con el freno de vuelta abajo
    t_fin = t[-1]
    du = u_alto - u[0]
    return t, w, t_subida0, t_fin, du


# ------------------------------------------------------------------
# 3. Promedio de las repeticiones
# ------------------------------------------------------------------
info = [tramos(rep) for rep in reps]
du = info[0][4]
t_bajada_max = min(x[2] for x in info)                  # duracion comun de la bajada
t_subida_max = min(x[3] - x[2] for x in info)           # duracion comun de la subida

rej_bajada = np.arange(-1.0, t_bajada_max, TS)
rej_subida = np.arange(0.0, t_subida_max, TS)

bajadas = []
subidas = []
for t, w, t_subida0, t_fin, _ in info:
    bajadas.append(np.interp(rej_bajada, t, w))
    subidas.append(np.interp(rej_subida, t - t_subida0, w))
bajadas = np.array(bajadas)
subidas = np.array(subidas)

w_bajada = bajadas.mean(axis=0)
w_subida = subidas.mean(axis=0)

# ------------------------------------------------------------------
# 4. Ajuste del modelo al promedio del escalon de bajada
# ------------------------------------------------------------------
w0, cambio, tau, L, rmse_ajuste = ajustar_fopdt(rej_bajada, w_bajada)
K = cambio / du

print("")
print("Ajuste de cada repeticion por separado (solo para ver la dispersion;")
print("la oscilacion mecanica los afecta mucho, NO usar para el PID):")
for i, rep in enumerate(reps):
    a = ajustar_fopdt(rej_bajada, bajadas[i])
    print(f"  Rep {rep}: K = {a[1]/du:.3f}  tau = {a[2]*1000:.0f} ms  L = {a[3]*1000:.0f} ms")

print("")
print("===== MODELO (ajuste al PROMEDIO de las repeticiones) =====")
print(f"w0  = {w0:.2f} rad/s  ->  w_final = {w0 + cambio:.2f} rad/s   (du = {du:.0f} grados)")
print(f"K   = {K:.4f} (rad/s)/grado")
print(f"tau = {tau*1000:.0f} ms")
print(f"L   = {L*1000:.0f} ms")
print(f"RMSE del ajuste = {rmse_ajuste:.3f} rad/s")
print("")
print("Funcion de transferencia local:")
print(f"  G(s) = ({K:.4f}) * exp(-{L:.3f} s) / ({tau:.3f} s + 1)")
print(f"  Polo: s = {-1/tau:.2f} rad/s")
print(f"  Con Ts = {TS} s, polo discreto: z = exp(-Ts/tau) = {np.exp(-TS/tau):.4f}")

# Sensibilidad: tau y L no se separan bien con esta oscilacion, pero tau + L si
print("")
print("Sensibilidad (L fijo, se reajusta lo demas):")
for L_fijo in [0.0, 0.04, 0.08, 0.12, 0.16]:
    mejor = None
    for tau_p in np.arange(0.02, 0.60, 0.002):
        forma = forma_fopdt(rej_bajada, tau_p, L_fijo)
        A = np.column_stack([np.ones_like(rej_bajada), forma])
        coef, _, _, _ = np.linalg.lstsq(A, w_bajada, rcond=None)
        error = np.sqrt(np.mean((A @ coef - w_bajada) ** 2))
        if mejor is None or error < mejor[0]:
            mejor = (error, tau_p)
    print(f"  L = {L_fijo*1000:3.0f} ms -> tau = {mejor[1]*1000:3.0f} ms, "
          f"tau + L = {(mejor[1]+L_fijo)*1000:3.0f} ms, RMSE = {mejor[0]:.3f}")

# Grafica del ajuste
fig, ax = plt.subplots(figsize=(9, 5))
for i, rep in enumerate(reps):
    ax.plot(rej_bajada, bajadas[i], "-", linewidth=0.8, alpha=0.4, label=f"rep {rep}")
ax.plot(rej_bajada, w_bajada, "k-", linewidth=1.5, label="promedio")
ax.plot(rej_bajada, w0 + cambio * forma_fopdt(rej_bajada, tau, L), "r-", linewidth=2.5,
        label=f"FOPDT: K={K:.3f}, tau={tau*1000:.0f} ms, L={L*1000:.0f} ms")
ax.axvline(0, color="gray", linestyle="--", linewidth=0.8)
ax.set_xlabel("t (s)")
ax.set_ylabel("w (rad/s)")
ax.set_title("Escalon de bajada: promedio de repeticiones y modelo FOPDT")
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(CARPETA_FIGURAS / (nombre + "_ajuste.png"), dpi=150)

# ------------------------------------------------------------------
# 5. Validacion con el promedio de los escalones de subida
# ------------------------------------------------------------------
# Prediccion pura: arranca en el nivel final del modelo y sube K*du
w_pred = (w0 + cambio) - cambio * forma_fopdt(rej_subida, tau, L)
rmse_val = np.sqrt(np.mean((w_subida - w_pred) ** 2))
print("")
print(f"Validacion (promedio de subidas): RMSE = {rmse_val:.3f} rad/s")

fig2, ax2 = plt.subplots(figsize=(9, 5))
for i, rep in enumerate(reps):
    ax2.plot(rej_subida, subidas[i], "-", linewidth=0.8, alpha=0.4, label=f"rep {rep}")
ax2.plot(rej_subida, w_subida, "k-", linewidth=1.5, label="promedio")
ax2.plot(rej_subida, w_pred, "r-", linewidth=2.5, label=f"prediccion (RMSE={rmse_val:.2f})")
ax2.set_xlabel("t desde el escalon de subida (s)")
ax2.set_ylabel("w (rad/s)")
ax2.set_title("Validacion: escalon de subida vs prediccion del modelo")
ax2.legend(fontsize=8)
ax2.grid(True, alpha=0.3)
fig2.tight_layout()
fig2.savefig(CARPETA_FIGURAS / (nombre + "_validacion.png"), dpi=150)

# Modelo en CSV (para el paper y para calcular el PID)
ruta_modelo = CARPETA_ANALISIS / (nombre + "_modelo.csv")
with open(ruta_modelo, "w") as f:
    f.write("archivo,repeticiones,du,w0,w_final,K,tau_s,L_s,rmse_ajuste,rmse_validacion\n")
    f.write("{},{},{:.0f},{:.3f},{:.3f},{:.4f},{:.4f},{:.4f},{:.4f},{:.4f}\n".format(
        archivo.name, len(reps), du, w0, w0 + cambio, K, tau, L, rmse_ajuste, rmse_val))

print("")
print("Guardado:")
print("  ", ruta_modelo)
print("  ", CARPETA_FIGURAS / (nombre + "_ajuste.png"))
print("  ", CARPETA_FIGURAS / (nombre + "_validacion.png"))
