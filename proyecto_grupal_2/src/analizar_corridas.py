# analizar_corridas.py  (se corre en la PC, NO en la Pico)
#
# Lee uno o varios CSV de corridas (copiados de la Pico) y compara los controladores:
#   LA     = lazo abierto con accion fija (boton GP18)
#   PID    = PID digital (boton GP17)
#   PIDFF  = PID con prealimentacion (GP17 con USAR_PREALIMENTACION = True)
# Si un mismo modo aparece con ganancias distintas (por ejemplo el estudio de KD),
# cada juego de ganancias se toma como un controlador aparte.
#
# Metricas por corrida (lo que pide la seccion 2.6 del enunciado):
#   IAE        = suma de |e[k]| * Ts                  (error absoluto integrado)
#   RMSE       = raiz( promedio de e[k]^2 )
#   |e|max     = error maximo
#   t_frenado  = tiempo hasta que la velocidad (suavizada) llega por primera vez a
#                la velocidad final de la referencia
#   oscilacion = desviacion estandar del error en el tramo final (referencia constante)
#   caida_max  = cuanto llego a estar la velocidad POR DEBAJO de la referencia
#                (frenado de mas; en un ABS real seria tendencia a bloquear la rueda)
#   saturacion = % de muestras con el freno en U_MIN o en U_MAX
# Por controlador: promedio +/- desviacion estandar, y la variabilidad entre ensayos
# como coeficiente de variacion del IAE (desviacion / promedio).
#
# Uso (desde cualquier carpeta):
#   python analizar_corridas.py corridas_d3.csv
#   python analizar_corridas.py corridas_d3.csv corridas_d3_kd.csv     (varios juntos)
#
# Carpetas (relativas a proyecto_grupal_2/):
#   lee     results/firmware/<archivo>.csv
#   guarda  results/analisis/<nombre>_corridas.csv   (metricas de cada corrida)
#   guarda  results/analisis/<nombre>_resumen.csv    (promedios por controlador)
#   guarda  results/figures/<nombre>_velocidad.png y <nombre>_accion.png
# <nombre> es el nombre del archivo, o "comparacion" si se dan varios.
# Si se dan varios archivos, las corridas se renumeran: archivo 1 -> 101, 102...;
# archivo 2 -> 201, 202... (en la Pico la numeracion empieza en 1 cada vez).

import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

TS = 0.020        # periodo de muestreo de la Pico (s)
U_MIN = 0.0       # freno en el punto de contacto

# Carpetas del proyecto (se ubican a partir de donde esta este script, src/)
CARPETA_PROYECTO = Path(__file__).resolve().parent.parent
CARPETA_FIRMWARE = CARPETA_PROYECTO / "results" / "firmware"
CARPETA_ANALISIS = CARPETA_PROYECTO / "results" / "analisis"
CARPETA_FIGURAS = CARPETA_PROYECTO / "results" / "figures"
CARPETA_ANALISIS.mkdir(parents=True, exist_ok=True)
CARPETA_FIGURAS.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------------
# 1. Leer el archivo y separar las corridas
# ------------------------------------------------------------------
def leer_corridas(nombre, desplazamiento):
    # desplazamiento: se suma al numero de corrida (0 si es un solo archivo)
    corridas = []
    actual = None

    with open(nombre) as f:
        for linea in f:
            linea = linea.strip()

            # Encabezado:
            # "# corrida 3 modo=PID duty=26214 w0=17.52 kp=0.8 ki=8.0 kd=0.0 umax=40.0"
            # (los archivos viejos no traen kp, ki, kd ni umax)
            if linea.startswith("# corrida"):
                partes = linea.split()
                actual = {
                    "numero": int(partes[2]) + desplazamiento,
                    "kp": None,
                    "ki": None,
                    "kd": 0.0,
                    "umax": None,
                    "datos": [],
                    "final": "sin_fin",
                }
                for p in partes[3:]:
                    clave, valor = p.split("=")
                    if clave == "modo":
                        actual["modo"] = valor
                    elif clave == "duty":
                        actual["duty"] = int(valor)
                    else:
                        actual[clave] = float(valor)     # w0, kp, ki, kd, umax
                corridas.append(actual)

            # Cierre:  "# fin ok"  o  "# fin ok - corrida 3 guardada..." (de la terminal)
            elif linea.startswith("# fin") and actual is not None:
                actual["final"] = linea.split()[2]
                actual = None

            # Linea de datos:  t, w_ref, w, error, u
            elif actual is not None and linea and linea[0].isdigit():
                valores = [float(x) for x in linea.split(",")]
                actual["datos"].append(valores)

    # Si una corrida aparece repetida (archivo + terminal), se deja la primera
    vistas = set()
    unicas = []
    for c in corridas:
        if c["numero"] not in vistas and len(c["datos"]) > 0:
            vistas.add(c["numero"])
            c["datos"] = np.array(c["datos"])
            unicas.append(c)
    return unicas


# ------------------------------------------------------------------
# 2. Metricas de una corrida
# ------------------------------------------------------------------
def suavizar(x, n=5):
    # Promedio movil de n muestras (solo para t_frenado, por el ruido de medicion)
    # Se rellenan los bordes repitiendo el primer y el ultimo valor; si se rellenara
    # con ceros, el inicio quedaria artificialmente bajo
    nucleo = np.ones(n) / n
    relleno = np.concatenate([np.full(n // 2, x[0]), x, np.full(n // 2, x[-1])])
    return np.convolve(relleno, nucleo, mode="valid")


def metricas(c):
    d = c["datos"]
    t, w_ref, w, e, u = d[:, 0], d[:, 1], d[:, 2], d[:, 3], d[:, 4]

    m = {}
    m["iae"] = np.sum(np.abs(e)) * TS
    m["rmse"] = np.sqrt(np.mean(e ** 2))
    m["emax"] = np.max(np.abs(e))

    # Fin de la rampa: primer instante en que la referencia ya es la final
    w_final = w_ref[-1]
    t_rampa = t[np.argmax(w_ref <= w_final + 1e-6)]
    m["t_rampa"] = t_rampa

    # Tiempo de frenado: primera vez que la velocidad suavizada llega a w_final
    w_suave = suavizar(w)
    llego = np.where(w_suave <= w_final)[0]
    if len(llego) > 0:
        m["t_frenado"] = t[llego[0]]
    else:
        m["t_frenado"] = np.nan        # nunca llego a la velocidad final

    # Oscilacion en el tramo final (referencia constante)
    tramo = t >= t_rampa
    m["oscilacion"] = np.std(e[tramo])

    # Frenado de mas: velocidad por debajo de la referencia (e negativo)
    m["caida_max"] = max(0.0, -np.min(e))

    # Saturacion del freno
    saturado = u <= U_MIN + 0.01
    if c["umax"] is not None:
        saturado = saturado | (u >= c["umax"] - 0.01)
    m["saturacion"] = 100 * np.mean(saturado)
    return m


def nombre_controlador(c, varias_ganancias):
    # "LA", "PID", "PIDFF", o con las ganancias si en el archivo hay varias
    if c["modo"] == "LA":
        return "LA"
    texto = c["modo"]
    if varias_ganancias[c["modo"]]:
        texto = texto + " kp={:g} ki={:g} kd={:g}".format(c["kp"], c["ki"], c["kd"])
    return texto


def orden_controlador(etiqueta):
    # LA primero, despues PID (por KD creciente), despues PIDFF
    if etiqueta == "LA":
        return (0, 0.0, etiqueta)
    if etiqueta.startswith("PIDFF"):
        return (2, 0.0, etiqueta)
    kd = 0.0
    if "kd=" in etiqueta:
        kd = float(etiqueta.split("kd=")[1])
    return (1, kd, etiqueta)


# ------------------------------------------------------------------
# 3. Leer los archivos
# ------------------------------------------------------------------
archivos = sys.argv[1:] if len(sys.argv) > 1 else ["corridas.csv"]

corridas = []
for i, a in enumerate(archivos):
    ruta = Path(a)
    if not ruta.exists():
        ruta = CARPETA_FIRMWARE / ruta.name       # se busca en results/firmware
    print("Leyendo", ruta)
    if len(archivos) == 1:
        desplazamiento = 0
    else:
        desplazamiento = 100 * (i + 1)
    corridas = corridas + leer_corridas(ruta, desplazamiento)

if len(archivos) == 1:
    nombre = Path(archivos[0]).stem               # p. ej. "corridas_d3"
else:
    nombre = "comparacion"

print("Corridas encontradas:", len(corridas))
print()

# Un modo tiene "varias ganancias" si aparece con mas de un juego de (kp, ki, kd)
juegos = {}
for c in corridas:
    if c["modo"] not in juegos:
        juegos[c["modo"]] = set()
    juegos[c["modo"]].add((c["kp"], c["ki"], c["kd"]))
varias_ganancias = {}
for modo in juegos:
    varias_ganancias[modo] = len(juegos[modo]) > 1

# ------------------------------------------------------------------
# 4. Tabla por corrida
# ------------------------------------------------------------------
print("corrida  PWM   w0     IAE    RMSE  |e|max  t_fren  oscil  caida  sat%  controlador")
for c in corridas:
    c["m"] = metricas(c)
    c["control"] = nombre_controlador(c, varias_ganancias)
    c["pwm"] = 100 * c["duty"] / 65535
    m = c["m"]
    print("{:5d}  {:3.0f}%  {:5.2f}  {:6.3f}  {:5.3f}  {:5.2f}  {:5.2f}  {:5.2f}  {:5.2f}  {:4.0f}  {}{}".format(
        c["numero"], c["pwm"], c["w0"], m["iae"], m["rmse"], m["emax"], m["t_frenado"],
        m["oscilacion"], m["caida_max"], m["saturacion"], c["control"],
        "" if c["final"] == "ok" else "  (" + c["final"] + ")"))
print()

ruta_corridas = CARPETA_ANALISIS / (nombre + "_corridas.csv")
with open(ruta_corridas, "w") as f:
    f.write("corrida,pwm,controlador,w0,iae,rmse,emax,t_rampa,t_frenado,oscilacion,caida_max,saturacion,final\n")
    for c in corridas:
        m = c["m"]
        f.write("{},{:.0f},{},{:.3f},{:.4f},{:.4f},{:.3f},{:.3f},{:.3f},{:.4f},{:.3f},{:.1f},{}\n".format(
            c["numero"], c["pwm"], c["control"], c["w0"], m["iae"], m["rmse"], m["emax"],
            m["t_rampa"], m["t_frenado"], m["oscilacion"], m["caida_max"], m["saturacion"],
            c["final"]))

# ------------------------------------------------------------------
# 5. Promedios por grupo (PWM, controlador)
# ------------------------------------------------------------------
grupos = {}
for c in corridas:
    clave = (c["duty"], c["control"])
    if clave not in grupos:
        grupos[clave] = []
    grupos[clave].append(c)

duties = sorted(set(d for d, k in grupos))
controles = sorted(set(k for d, k in grupos), key=orden_controlador)


def prom(lista, campo):
    valores = np.array([c["m"][campo] for c in lista])
    return np.nanmean(valores), np.nanstd(valores)


print("Resumen por controlador (promedio +/- desviacion estandar):")
resumen = []
for duty in duties:
    for control in controles:
        if (duty, control) not in grupos:
            continue
        lista = grupos[(duty, control)]
        fila = {"pwm": 100 * duty / 65535, "control": control, "n": len(lista)}
        for campo in ["iae", "rmse", "t_frenado", "oscilacion", "caida_max", "saturacion"]:
            fila[campo], fila[campo + "_std"] = prom(lista, campo)
        fila["cv_iae"] = 100 * fila["iae_std"] / fila["iae"]       # variabilidad (%)
        resumen.append(fila)
        print("PWM {:.0f}%  {}  (n = {})".format(fila["pwm"], control, fila["n"]))
        print("    IAE        = {:6.3f} +/- {:5.3f} rad    (variabilidad {:4.1f} %)".format(
            fila["iae"], fila["iae_std"], fila["cv_iae"]))
        print("    RMSE       = {:6.3f} +/- {:5.3f} rad/s".format(fila["rmse"], fila["rmse_std"]))
        print("    t_frenado  = {:6.2f} +/- {:5.2f} s".format(fila["t_frenado"], fila["t_frenado_std"]))
        print("    oscilacion = {:6.3f} +/- {:5.3f} rad/s".format(fila["oscilacion"], fila["oscilacion_std"]))
        print("    caida_max  = {:6.2f} +/- {:5.2f} rad/s".format(fila["caida_max"], fila["caida_max_std"]))
        print("    saturacion = {:6.1f} +/- {:5.1f} %".format(fila["saturacion"], fila["saturacion_std"]))
print()

# Mejora de cada controlador respecto al lazo abierto (negativo = el LA fue mejor)
for duty in duties:
    if (duty, "LA") not in grupos:
        continue
    iae_la = np.mean([c["m"]["iae"] for c in grupos[(duty, "LA")]])
    for control in controles:
        if control == "LA" or (duty, control) not in grupos:
            continue
        iae_c = np.mean([c["m"]["iae"] for c in grupos[(duty, control)]])
        mejora = 100 * (iae_la - iae_c) / iae_la
        print("PWM {:.0f}%: {} reduce el IAE un {:.1f} % respecto al lazo abierto".format(
            100 * duty / 65535, control, mejora))

ruta_resumen = CARPETA_ANALISIS / (nombre + "_resumen.csv")
campos = ["iae", "rmse", "t_frenado", "oscilacion", "caida_max", "saturacion"]
with open(ruta_resumen, "w") as f:
    encabezado = "pwm,controlador,n"
    for campo in campos:
        encabezado = encabezado + "," + campo + "," + campo + "_std"
    f.write(encabezado + ",cv_iae\n")
    for fila in resumen:
        texto = "{:.0f},{},{}".format(fila["pwm"], fila["control"], fila["n"])
        for campo in campos:
            texto = texto + ",{:.4f},{:.4f}".format(fila[campo], fila[campo + "_std"])
        f.write(texto + ",{:.2f}\n".format(fila["cv_iae"]))

print()
print("Tablas guardadas:")
print("  ", ruta_corridas)
print("  ", ruta_resumen)

# ------------------------------------------------------------------
# 6. Graficas: una fila por velocidad inicial, una columna por controlador
# ------------------------------------------------------------------
titulos = {"LA": "Lazo abierto (accion fija)", "PID": "PID", "PIDFF": "PID + prealimentacion"}


def titulo(control):
    modo = control.split()[0]
    resto = control[len(modo):]
    return titulos.get(modo, modo) + resto


n_col = len(controles)

# Velocidad vs referencia
fig, ejes = plt.subplots(len(duties), n_col, figsize=(5.0 * n_col, 3.6 * len(duties)),
                         squeeze=False, sharey="row")
for i, duty in enumerate(duties):
    for j, control in enumerate(controles):
        ax = ejes[i][j]
        for c in grupos.get((duty, control), []):
            d = c["datos"]
            linea, = ax.plot(d[:, 0], d[:, 2], lw=1,
                             label="corrida {} (IAE={:.2f})".format(c["numero"], c["m"]["iae"]))
            ax.plot(d[:, 0], d[:, 1], "--", color=linea.get_color(), lw=1)
        ax.set_title("{} - PWM {:.0f}%".format(titulo(control), 100 * duty / 65535), fontsize=9)
        ax.set_xlabel("t (s)")
        ax.set_ylabel("w (rad/s)")
        ax.grid(alpha=0.3)
        if ax.lines:
            ax.legend(fontsize=7)
fig.suptitle("Velocidad medida (solida) y referencia (punteada)")
fig.tight_layout()
fig.savefig(CARPETA_FIGURAS / (nombre + "_velocidad.png"), dpi=150)

# Accion de control
fig, ejes = plt.subplots(len(duties), n_col, figsize=(5.0 * n_col, 3.0 * len(duties)),
                         squeeze=False, sharey=True)
for i, duty in enumerate(duties):
    for j, control in enumerate(controles):
        ax = ejes[i][j]
        for c in grupos.get((duty, control), []):
            d = c["datos"]
            ax.plot(d[:, 0], d[:, 4], lw=1, label="corrida {}".format(c["numero"]))
        ax.set_title("{} - PWM {:.0f}%".format(titulo(control), 100 * duty / 65535), fontsize=9)
        ax.set_xlabel("t (s)")
        ax.set_ylabel("u (grados)")
        ax.grid(alpha=0.3)
        if ax.lines:
            ax.legend(fontsize=7)
fig.suptitle("Accion de control u (grados mas alla del contacto)")
fig.tight_layout()
fig.savefig(CARPETA_FIGURAS / (nombre + "_accion.png"), dpi=150)

print("Graficas guardadas en", CARPETA_FIGURAS, ":", nombre + "_velocidad.png y", nombre + "_accion.png")
