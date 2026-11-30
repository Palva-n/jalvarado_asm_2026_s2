# pid_frenado.py
# Banco de frenado: PID digital SIN delay (Raspberry Pi Pico W, MicroPython)
#
# Dos modos de prueba, con la MISMA referencia (rampa decreciente):
#   - Boton GP17 -> lazo cerrado (PID)
#   - Boton GP18 -> lazo abierto con ACCION FIJA (un solo angulo constante, sin mirar w)
# Cada corrida se imprime en CSV y se guarda en corridas.csv dentro de la Pico.
#
# Idea general:
#   - Un Timer de hardware levanta una bandera cada TS_MS milisegundos.
#   - Una interrupcion del sensor optico guarda el tiempo entre ranuras.
#   - El ciclo principal NUNCA se bloquea: solo revisa banderas y tiempos.
#
# Opcion B (motor encendido durante el frenado):
#   La caja reductora del DG01D detiene el disco casi al instante si se corta
#   el motor, asi que el motor SIGUE empujando con un PWM fijo y el freno
#   trabaja contra el. Si el disco va rapido, el freno aprieta; si va lento,
#   el freno suelta y el motor lo vuelve a subir.

from machine import Pin, PWM, Timer
import machine
import time
import array
import gc

# ------------------------------------------------------------------
# 1. Parametros (ajustar con los datos reales de la planta)
# ------------------------------------------------------------------
TS_MS = 20                  # periodo de muestreo en ms  -> fs = 50 Hz
TS = TS_MS / 1000           # periodo de muestreo en s

RANURAS = 20                # ranuras del disco del encoder
PERIODO_MIN_US = 2000       # pulsos mas cortos que esto se toman como rebote
                            # (la prueba de rebotes dio 0 rebotes y el intervalo real
                            #  mas corto fue 8.5 ms al 100 %, asi que 2 ms es seguro)
N_PERIODOS = 6              # se usan los ultimos 6 periodos (numero PAR, ver leer_velocidad)
TIMEOUT_US = 200_000        # sin pulsos en 200 ms -> disco detenido

# Ganancias del PID
# 1a version (27/11): SIMC con el modelo del escalon (K = -0.596, tau = 54 ms, L = 114 ms)
#   -> KP = 0.40, KI = 7.4. En el banco OSCILO: ciclo de ~0.85 s que crecia en
#   todas las corridas. Ese periodo corresponde a un retardo real del lazo de ~200 ms
#   (zona muerta del servo, compresion del carton y filtro de mediana a baja velocidad).
# 2a version: SIMC rehecho con L = 0.2 s y K = 0.7 (tau_c = L):
#   KP = tau / (|K| * (tau_c + L)) = 0.054 / (0.7 * 0.4) = 0.19 -> 0.2
#   KI = KP / tau = 0.2 / 0.054 = 3.7 -> 3.6
#   Margen de fase ~55 grados con L = 0.2 s (antes ~20)
#   Con carton: IAE 6.24 (PID) vs 9.65 (lazo abierto) a 40 %.
# 3a version (28/11, zapata de GOMA). Escalon de 20 grados, promedio de 8 reps:
#   K = -0.314 (rad/s)/grado, tau = 0.100 s, L = 0.090 s (RMSE validacion 0.81)
#   Con el carton el retardo REAL del lazo fue ~2 veces el del escalon, asi que
#   se disena para L = 0.2 s (tau_c = L), igual que la version que funciono:
#   KP = tau / (|K| * (tau_c + L)) = 0.1 / (0.314 * 0.4) = 0.80
#   KI = KP / tau = 0.80 / 0.1 = 8.0
#   Margen de fase: 76 grados si L = 0.09 s, 60 grados si L = 0.2 s
#
# !! 28/11 en la noche se descubrio que el sensor CONTABA DE MAS (rebote del LM393
#    sin histeresis: ~1.9 pulsos por ranura). Se arreglo con un capacitor de 100 nF
#    entre D0 y GND. Todo lo anterior se midio con velocidades ~1.9 veces infladas.
#
# 4a version (29/11, sensor arreglado, brazo del servo reubicado, espuma).
#   Escalon u: 35 -> 55 grados (con contacto en -20), promedio de 8 repeticiones:
#   K = -0.116 (rad/s)/grado, tau = 0.076 s, L = 0.210 s (RMSE validacion 0.32)
#   Ahora L > tau. El retardo coincide con lo esperado: filtro de velocidad
#   (~3 periodos de ranura de ~45 ms) + movimiento del servo + Ts/2.
#   La calibracion estatica muestra que la pendiente CRECE con el angulo (hasta ~2.5
#   veces mas cerca de -85), asi que se usa tau_c = 2 L para tener margen:
#   KP = tau / (|K| * (tau_c + L)) = 0.076 / (0.116 * 0.63) = 1.04 -> 1.0
#   KI = KP / tau = 1.0 / 0.076 = 13.2 -> 13
#   Margen de fase 70 grados (GM 4.5) con el K del escalon; 50 grados (GM 2.2)
#   si la pendiente se duplica.
#   RESULTADO (corridas_d5): el PI seguia la rampa con ~2.5 rad/s de atraso al
#   inicio y la prealimentacion oscilaba al final. Causa: la curva del freno es
#   3 veces mas plana cerca del contacto (0.04 rad/s por grado) que al final
#   (0.13): con una sola ganancia el lazo era lento al inicio y nervioso al final.
#
# 5a version (29/11): LINEALIZACION del actuador. El PI ya no calcula grados:
#   calcula v = cuanta velocidad quitar (rad/s). La tabla de calibracion convierte
#   v en grados (inversa de la curva estatica). Visto desde el PI, la planta queda
#   con ganancia casi constante en todo el recorrido:
#     K_lin = K_dinamico / pendiente_estatica = 0.116 / 0.0925 = 1.25 (rad/s)/(rad/s)
#   (pendiente estatica entre -55 y -75 grados, el mismo tramo del escalon)
#   SIMC con tau = 0.076 s, L = 0.21 s, tau_c = L:
#     KP = tau / (K_lin * (tau_c + L)) = 0.076 / (1.25 * 0.42) = 0.145 -> 0.15
#     KI = KP / tau = 0.15 / 0.076 = 2.0
#   Margen de fase 60 grados, margen de ganancia 3.
KP = 0.15
KI = 2.0
# Estudio de KD (requisito 2.5 del enunciado: demostrar el estudio de los 3 terminos).
#   Valor teorico IMC para FOPDT: Td = tau*L / (2*tau + L) = 0.076*0.21 / 0.362 = 0.044 s
#   En corridas_d5 (PI sin linealizar, KP = 1.0): KD = 0, 0.044 y 0.13 dieron el
#   mismo IAE (diferencias < 1 %): la D no aporta. Con la version linealizada el
#   valor equivalente seria KD = 0.15 * 0.044 = 0.0066.
KD = 0.0
ALFA_D = 0.7                # filtro pasa bajas del termino derivativo (0..1)

# Accion de control u = grados de servo por encima del punto de contacto
U_MIN = 0.0                 # freno apenas tocando (no puede "acelerar")
U_MAX = 75.0                # recorrido maximo del freno (grados mas alla del contacto)
                            # -10 - 75 = -85 grados (~64 % de reduccion). El servo no puede
                            # pasar de -90 (pulso de 500 us, tope de mover_servo)

# Calibracion ESTATICA (29/11, sensor arreglado, PWM 40 %, w libre = 9.51 rad/s).
# La curva NO es una recta (la pendiente crece con el angulo), asi que se guarda
# como TABLA y se interpola. Para cada u (grados pasado ANG_CONTACTO = -10):
#   fraccion = w / w_libre
# Se usa para:
#   - LAZO ABIERTO (boton GP18): ACCION FIJA, como pide el enunciado (2.6a). Se aplica
#     desde el inicio un solo angulo constante, el que segun la tabla deja el disco
#     en w_final
#   - Prealimentacion del PID (opcional): la accion que corresponde a cada w_ref
# A 50 % de PWM se supone que la FRACCION es la misma (no se calibro aparte).
TABLA_U = [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75]
TABLA_FRACCION = [1.000, 0.980, 0.958, 0.936, 0.917, 0.893, 0.876, 0.857,
                  0.829, 0.798, 0.761, 0.722, 0.674, 0.604, 0.522, 0.362]
# Tabla a PWM 50 % (calibracion 29/11, w libre = 11.81 rad/s). Con la tabla de 40 %
# el lazo abierto quedaba en 9.5 rad/s en vez de 7.7 (corridas_d5): a 50 % el motor
# tiene mas par y la misma zapata quita una FRACCION menor de la velocidad.
# La medicion tuvo dos puntos que subian en vez de bajar (-30 y -50 grados, ruido),
# asi que se hizo monotona (promediando los puntos vecinos que no cumplian) para
# poder interpolar.
TABLA_FRACCION_50 = [1.000, 0.994, 0.988, 0.952, 0.950, 0.932, 0.919, 0.917,
                     0.915, 0.913, 0.907, 0.877, 0.831, 0.757, 0.674, 0.530]

# Prealimentacion (opcional) en el PID: el PID suma la MISMA accion del lazo abierto
# y solo corrige lo que falta. Con False es un PID puro.
USAR_PREALIMENTACION = True

ANG_LIBRE = 0               # angulo del servo con la zapata separada
ANG_CONTACTO = -10          # ultimo angulo SIN efecto de freno (calibracion 29/11);
                            # en -20 ya frena ~5 %, por eso u = 0 se pone en -10
                            # En este montaje el freno aprieta con angulos NEGATIVOS:
                            # angulo del servo = ANG_CONTACTO - u

MOTOR_DUTY = 32768  #26214 32768         # PWM fijo del motor: 40 % de 65535 (igual que la calibracion)
T_ACELERAR_MS = 3000        # tiempo para llegar a velocidad estable

DECEL_REF = 1.5             # pendiente de la rampa (rad/s^2); al 40 % el motor va a ~9.5 rad/s
                            # (medido con el sensor arreglado): la rampa dura ~2.2 s
W_FINAL_FRAC = 0.65         # la rampa baja hasta 65 % de la velocidad inicial
                            # (el freno logra ~50 % de reduccion como maximo; se deja margen)
T_FINAL_MS = 3000           # tiempo sosteniendo la velocidad final antes de terminar
                            # (con 1.5 s el PI no alcanzaba a asentarse, corridas_d5)

# Proteccion: con el motor encendido, el disco NO debe quedar trabado
# (el motor consume ~1 A trabado y el L9110 da 800 mA continuos)
T_BLOQUEO_MS = 300          # si w = 0 por este tiempo con el motor encendido -> se corta todo
T_MAX_PRUEBA_MS = 15000     # ninguna prueba puede durar mas de 15 s (se corta todo)

# ------------------------------------------------------------------
# 2. Hardware
# ------------------------------------------------------------------
servo = PWM(Pin(16))        # senal del servo (cable naranja) en GP16
                            # NO usar GP15: GP14 y GP15 comparten el slice 7 de PWM
                            # (misma frecuencia) y el motor usa 1 kHz; el servo necesita 50 Hz
servo.freq(50)              # el servo recibe un pulso cada 20 ms

motor = PWM(Pin(14))        # entrada A-IA del L9110 (PWM)
motor.freq(1000)

motor_ib = Pin(13, Pin.OUT) # entrada A-IB del L9110
motor_ib.value(0)           # siempre en 0: el motor gira en un solo sentido

sensor = Pin(15, Pin.IN, Pin.PULL_UP)   # salida D0 del sensor de ranura en GP15
# Los botones del banco son ACTIVOS EN ALTO (prueba_botones.py: suelto = 0, presionado = 1)
BOTON_PRESIONADO = 1
BOTON_SUELTO = 0
boton_pid = Pin(17, Pin.IN, Pin.PULL_DOWN)   # inicia prueba en lazo cerrado
boton_la = Pin(18, Pin.IN, Pin.PULL_DOWN)    # inicia prueba en lazo abierto

ARCHIVO = "corridas.csv"    # archivo en la Pico donde se guardan todas las corridas


def mover_servo(angulo):
    # Angulo -> pulso: 0 grados = 1000 us, cada grado = 1000/180 us
    # Los angulos negativos dan pulsos menores a 1000 us (-90 grados = 500 us)
    pulso_us = 1000 + angulo * 1000 / 180

    # Limite de seguridad: fuera de 500..2500 us el servo puede forzar su tope
    if pulso_us < 500:
        pulso_us = 500
    if pulso_us > 2500:
        pulso_us = 2500

    duty = int(pulso_us / 20000 * 65535)
    servo.duty_u16(duty)


# ------------------------------------------------------------------
# 3. Interrupcion del sensor: mide el tiempo entre ranuras
# ------------------------------------------------------------------
# Se inicia con la hora actual (NO con 0): ticks_us da la vuelta cada ~18 min y
# ticks_diff solo es valido para tiempos separados menos de ~9 min.
ultimo_flanco_us = time.ticks_us()
periodos = array.array("I", [0] * N_PERIODOS)   # ultimos periodos (buffer circular)
indice = 0                                      # donde se guarda el siguiente
n_validos = 0                                   # cuantos periodos validos hay


def isr_sensor(pin):
    global ultimo_flanco_us, indice, n_validos
    ahora = time.ticks_us()
    dt = time.ticks_diff(ahora, ultimo_flanco_us)
    if dt < 0:
        # El ultimo flanco es demasiado viejo (el disco estuvo quieto mucho rato):
        # se toma este como nuevo punto de partida, sin guardar periodo
        ultimo_flanco_us = ahora
    elif dt > PERIODO_MIN_US:         # descarta rebotes
        periodos[indice] = dt         # guarda el periodo en el buffer circular
        indice = (indice + 1) % N_PERIODOS
        if n_validos < N_PERIODOS:
            n_validos = n_validos + 1
        ultimo_flanco_us = ahora


sensor.irq(trigger=Pin.IRQ_RISING, handler=isr_sensor, hard=True)


def leer_velocidad():
    # Copia las variables de la ISR sin que cambien a medio camino
    estado = machine.disable_irq()
    copia = list(periodos)
    n = n_validos
    t = ultimo_flanco_us
    machine.enable_irq(estado)

    # Si hace mucho no llega un pulso, el disco esta (casi) quieto
    if n == 0 or time.ticks_diff(time.ticks_us(), t) > TIMEOUT_US:
        return 0.0

    # Diagnostico del 28/11 (diagnostico_sensor.py, PWM 40 %):
    #   - ~12 % de los periodos salen del DOBLE: el sensor no ve algunas ranuras
    #     (llegan ~18.4 pulsos por vuelta en vez de 20). Si 3 de 5 periodos salian
    #     dobles, la mediana tambien salia doble y la velocidad caia a la MITAD.
    #   - Los periodos normales ALTERNAN 1.0 / 0.9 (ranuras de ancho desigual):
    #     de ahi el ruido de +/- 1 rad/s entre muestras.
    # Solucion: contar cuantas ranuras abarca cada periodo y promediar.
    if n < N_PERIODOS:
        validos = copia[:n]
    else:
        validos = copia

    # Periodo de referencia de UNA ranura: el segundo mas corto de la ventana
    # (el mas corto podria ser un pulso extra; los periodos dobles son los largos)
    ordenados = sorted(validos)
    if len(ordenados) >= 2:
        p_ref = ordenados[1]
    else:
        p_ref = ordenados[0]

    # Cada periodo abarca k ranuras: 1 si es normal, 2 si se perdio una, etc.
    ranuras = 0
    tiempo_us = 0
    for p in validos:
        k = int(p / p_ref + 0.5)          # redondeo al entero mas cercano
        if k < 1:
            k = 1
        if k > 3:
            k = 3                         # mas de 2 ranuras perdidas: se limita
        ranuras = ranuras + k
        tiempo_us = tiempo_us + p

    # Velocidad = angulo recorrido / tiempo. Con 6 periodos (numero par) la
    # alternancia 1.0 / 0.9 entre ranuras se cancela en el promedio
    angulo = ranuras * 2 * 3.14159265 / RANURAS
    return angulo / (tiempo_us * 1e-6)


def reiniciar_sensor():
    # Borra los periodos viejos (por ejemplo, al arrancar una prueba nueva)
    global indice, n_validos, ultimo_flanco_us
    estado = machine.disable_irq()
    indice = 0
    n_validos = 0
    ultimo_flanco_us = time.ticks_us()
    machine.enable_irq(estado)


# ------------------------------------------------------------------
# 4. Timer de muestreo: solo levanta una bandera
# ------------------------------------------------------------------
toca_muestrear = False


def isr_timer(t):
    global toca_muestrear
    toca_muestrear = True


timer = Timer(period=TS_MS, mode=Timer.PERIODIC, callback=isr_timer)

# ------------------------------------------------------------------
# 5. PID discreto con anti-windup
# ------------------------------------------------------------------
integral = 0.0
v_max = 0.0                  # se calcula al empezar cada frenado
derivada = 0.0
w_anterior = 0.0


def reiniciar_pid():
    global integral, derivada, w_anterior
    integral = 0.0
    derivada = 0.0
    w_anterior = 0.0


def pid(w_ref, w, v_ff):
    # Devuelve v = velocidad que hay que QUITAR (rad/s), no grados.
    # La conversion a grados la hace la tabla (accion_calibrada).
    global integral, derivada, w_anterior

    # Error: positivo si el disco va MAS rapido que la referencia
    # (entonces hay que frenar mas)
    error = w - w_ref

    # Termino proporcional
    P = KP * error

    # Termino derivativo sobre la medicion (evita picos por la referencia)
    # y filtrado porque el encoder es ruidoso
    d_cruda = (w - w_anterior) / TS
    derivada = ALFA_D * derivada + (1 - ALFA_D) * d_cruda
    D = KD * derivada
    w_anterior = w

    # Salida tentativa con la integral actual
    v = v_ff + P + integral + D       # v_ff = 0 si no se usa prealimentacion

    # Saturacion: no se puede quitar velocidad negativa (el freno no acelera)
    # ni mas de lo que da el recorrido maximo del servo (v_max)
    if v > v_max:
        v_sat = v_max
    elif v < 0.0:
        v_sat = 0.0
    else:
        v_sat = v

    # Anti-windup (integracion condicional):
    # solo se integra si no estamos saturados, o si el error
    # ayuda a salir de la saturacion
    if v == v_sat:
        integral = integral + KI * TS * error
    elif v > v_max and error < 0:
        integral = integral + KI * TS * error
    elif v < 0.0 and error > 0:
        integral = integral + KI * TS * error

    return error, v_sat


# ------------------------------------------------------------------
# 6. Ciclo principal (maquina de estados, nunca se bloquea)
# ------------------------------------------------------------------
ESPERA = 0
ACELERA = 1
FRENA = 2

estado = ESPERA
w_inicial = 0.0
w_final = 0.0
t_inicio_estado = time.ticks_ms()
t_ultimo_giro = time.ticks_ms()   # ultima vez que el disco se estaba moviendo
t_inicio_prueba = time.ticks_ms() # momento en que se presiono el boton
mover_servo(ANG_LIBRE)
motor.duty_u16(0)


def terminar_prueba():
    # Corta el motor (rueda libre) y suelta el freno
    motor.duty_u16(0)
    mover_servo(ANG_LIBRE)


def accion_calibrada(w_ref):
    # Accion calculada con la tabla de calibracion, NO usa la velocidad medida.
    # - Con w_ref = w_final da la accion FIJA del lazo abierto
    # - Con la rampa w_ref(t) da la prealimentacion del PID
    fraccion = w_ref / w_inicial          # que fraccion de la velocidad libre se quiere
    tabla = TABLA_FRACCION
    if MOTOR_DUTY > 30000 and TABLA_FRACCION_50 is not None:
        tabla = TABLA_FRACCION_50

    if fraccion >= tabla[0]:
        return U_MIN                      # no hace falta frenar
    ultimo = len(TABLA_U) - 1
    if fraccion <= tabla[ultimo]:
        return U_MAX                      # mas freno del que permite el recorrido

    # Buscar el tramo de la tabla donde cae la fraccion e interpolar en linea recta
    i = 0
    while tabla[i + 1] > fraccion:
        i = i + 1
    f1, f2 = tabla[i], tabla[i + 1]
    u1, u2 = TABLA_U[i], TABLA_U[i + 1]
    u = u1 + (u2 - u1) * (f1 - fraccion) / (f1 - f2)

    if u > U_MAX:
        u = U_MAX
    return u


def contar_corridas():
    # Cuenta las corridas que ya hay en el archivo, para seguir la numeracion
    n = 0
    try:
        with open(ARCHIVO, "r") as f:
            for linea in f:
                if linea.startswith("# corrida"):
                    n = n + 1
    except OSError:
        pass                     # el archivo todavia no existe
    return n


def guardar_corrida(final):
    # Se escribe al FINAL de la prueba (escribir en flash es lento y no debe
    # hacerse dentro del ciclo de control).
    # Los datos estan en los arreglos fijos reg_*; cada linea de texto se arma
    # justo antes de escribirla y se libera enseguida (no se guarda una lista
    # de cientos de textos, que fue lo que lleno la RAM: MemoryError).
    gc.collect()
    try:
        with open(ARCHIVO, "a") as f:
            f.write(encabezado + "\n")
            for i in range(n_reg):
                f.write("{:.3f},{:.2f},{:.2f},{:.2f},{:.2f}\n".format(
                    reg_t[i], reg_ref[i], reg_w[i], reg_e[i], reg_u[i]))
            f.write("# fin " + final + "\n")
        print("# fin", final, "- corrida", corrida, "guardada en", ARCHIVO)
    except (MemoryError, OSError) as err:
        # Si falla, el programa NO se cae: los datos igual salieron por la terminal
        print("# ERROR al guardar la corrida", corrida, ":", err)
        print("# (copie las lineas de la terminal; memoria libre:", gc.mem_free(), "bytes)")
    gc.collect()


# ------------------------------------------------------------------
# Antirrebote de los botones: 3 flip-flops en serie (registro de desplazamiento)
# ------------------------------------------------------------------
# Cada TS_MS ms la lectura del pin entra al FF1, FF1 pasa a FF2 y FF2 a FF3.
# La salida solo cambia cuando los 3 flip-flops coinciden (3 lecturas seguidas
# iguales = 60 ms estable); si no coinciden, se mantiene la salida anterior.
reg_pid = [BOTON_SUELTO] * 3          # [FF1, FF2, FF3] del boton GP17
reg_la = [BOTON_SUELTO] * 3           # [FF1, FF2, FF3] del boton GP18
pid_estable = BOTON_PRESIONADO        # salidas filtradas. Arrancan en "presionado" para
la_estable = BOTON_PRESIONADO         # que un boton tenga que verse SUELTO antes de contar


def desplazar(reg, entrada):
    reg[2] = reg[1]          # FF2 -> FF3
    reg[1] = reg[0]          # FF1 -> FF2
    reg[0] = entrada         # pin -> FF1


def salida_estable(reg, anterior):
    if reg[0] == 0 and reg[1] == 0 and reg[2] == 0:
        return 0
    if reg[0] == 1 and reg[1] == 1 and reg[2] == 1:
        return 1
    return anterior          # los flip-flops no coinciden: no se cambia


modo = "PID"                 # "PID" o "LA" (lazo abierto)

# Diagnostico al arrancar: un boton suelto debe leer BOTON_SUELTO (0).
print("# Botones al arrancar: GP17 (PID) =", boton_pid.value(), "| GP18 (LA) =", boton_la.value(),
      "(sueltos deben dar", BOTON_SUELTO, ")")
corrida = contar_corridas()
# Registro de la corrida en arreglos de tamano FIJO, reservados una sola vez al
# arrancar (5 x 760 floats = 15 kB). Asi la RAM usada no crece ni se fragmenta
# de una corrida a otra.
N_MAX = T_MAX_PRUEBA_MS // TS_MS + 10
reg_t = array.array("f", [0.0] * N_MAX)
reg_ref = array.array("f", [0.0] * N_MAX)
reg_w = array.array("f", [0.0] * N_MAX)
reg_e = array.array("f", [0.0] * N_MAX)
reg_u = array.array("f", [0.0] * N_MAX)
n_reg = 0                    # muestras guardadas en la corrida actual
encabezado = ""

# El try/finally garantiza que, pase lo que pase (Stop en Thonny, un error,
# un reinicio por software), el motor se apaga y el freno se suelta.
try:
    while True:
        # --- Tareas periodicas: solo cuando el Timer lo indica ---
        if not toca_muestrear:
            continue
        toca_muestrear = False

        # --- Botones con antirrebote de 3 flip-flops (se muestrean cada TS_MS) ---
        desplazar(reg_pid, boton_pid.value())
        desplazar(reg_la, boton_la.value())
        pid_nuevo = salida_estable(reg_pid, pid_estable)
        la_nuevo = salida_estable(reg_la, la_estable)

        # Flanco = el boton se ACABA de presionar (estable suelto -> estable presionado).
        # Asi un boton trabado no arranca pruebas solo.
        flanco_pid = pid_estable == BOTON_SUELTO and pid_nuevo == BOTON_PRESIONADO
        flanco_la = la_estable == BOTON_SUELTO and la_nuevo == BOTON_PRESIONADO
        pid_estable = pid_nuevo
        la_estable = la_nuevo

        if estado == ESPERA:
            if flanco_pid and flanco_la:
                print("# Ambos botones a la vez: se ignora, presione solo uno")
                continue
            elif flanco_la:
                modo = "LA"
            elif flanco_pid:
                modo = "PID"
            else:
                continue                     # ningun boton: se sigue esperando

            print("# Boton GP17" if modo == "PID" else "# Boton GP18", "-> modo", modo)
            reiniciar_sensor()               # descarta periodos de la prueba anterior
            t_inicio_prueba = time.ticks_ms()
            estado = ACELERA
            t_inicio_estado = time.ticks_ms()
            motor.duty_u16(MOTOR_DUTY)
            continue

        w = leer_velocidad()
        t_estado = time.ticks_diff(time.ticks_ms(), t_inicio_estado) / 1000

        # --- Proteccion por tiempo maximo de prueba ---
        if estado != ESPERA and time.ticks_diff(time.ticks_ms(), t_inicio_prueba) > T_MAX_PRUEBA_MS:
            terminar_prueba()
            print("# TIEMPO MAXIMO: la prueba duro mas de", T_MAX_PRUEBA_MS / 1000, "s, se corto todo")
            if estado == FRENA:
                guardar_corrida("tiempo_maximo")
            estado = ESPERA
            continue

        # --- Proteccion contra bloqueo (motor encendido con el disco quieto) ---
        if w > 0.0:
            t_ultimo_giro = time.ticks_ms()
        elif estado == FRENA and time.ticks_diff(time.ticks_ms(), t_ultimo_giro) > T_BLOQUEO_MS:
            terminar_prueba()
            print("# BLOQUEO: disco detenido con el motor encendido, prueba cancelada")
            guardar_corrida("bloqueo")
            estado = ESPERA
            continue

        if estado == ACELERA:
            # Se espera a que el disco tenga una velocidad estable
            if t_estado * 1000 >= T_ACELERAR_MS:
                # El motor NO se corta: sigue empujando con MOTOR_DUTY
                reiniciar_pid()
                w_anterior = w
                w_inicial = w                # la referencia arranca donde esta el disco
                w_final = W_FINAL_FRAC * w_inicial
                u_fijo = accion_calibrada(w_final)   # accion del lazo abierto (constante)
                # Maximo de velocidad que puede quitar el freno (u = U_MAX en la tabla)
                if MOTOR_DUTY > 30000 and TABLA_FRACCION_50 is not None:
                    v_max = w_inicial * (1 - TABLA_FRACCION_50[-1])
                else:
                    v_max = w_inicial * (1 - TABLA_FRACCION[-1])
                t_ultimo_giro = time.ticks_ms()

                # Encabezado de la corrida (el script de la PC separa las corridas con esto)
                corrida = corrida + 1
                # El modo guardado distingue PID puro de PID con prealimentacion
                if modo == "PID" and USAR_PREALIMENTACION:
                    modo_txt = "PIDFF"
                else:
                    modo_txt = modo
                encabezado = "# corrida {} modo={} duty={} w0={:.2f} kp={} ki={} kd={} umax={}".format(
                    corrida, modo_txt, MOTOR_DUTY, w_inicial, KP, KI, KD, U_MAX)
                print(encabezado)
                n_reg = 0                        # se empieza a llenar desde cero
                gc.collect()                     # se limpia la RAM ANTES de frenar

                estado = FRENA
                t_inicio_estado = time.ticks_ms()

        elif estado == FRENA:
            # Referencia: rampa decreciente que se queda en w_final (no llega a cero,
            # porque con el motor encendido el disco no debe trabarse)
            w_ref = w_inicial - DECEL_REF * t_estado
            if w_ref < w_final:
                w_ref = w_final

            if modo == "PID":
                if USAR_PREALIMENTACION:
                    v_ff = w_inicial - w_ref     # velocidad a quitar segun la rampa
                else:
                    v_ff = 0.0
                error, v = pid(w_ref, w, v_ff)
                u = accion_calibrada(w_inicial - v)   # tabla: rad/s a quitar -> grados
            else:
                error = w - w_ref                # solo se registra, NO se usa
                u = u_fijo                       # ACCION FIJA durante toda la prueba
            mover_servo(ANG_CONTACTO - u)       # negativo: mas u = mas freno

            # Registro en CSV: t, referencia, velocidad, error, accion
            linea = "{:.3f},{:.2f},{:.2f},{:.2f},{:.2f}".format(t_estado, w_ref, w, error, u)
            print(linea)
            if n_reg < N_MAX:
                reg_t[n_reg] = t_estado
                reg_ref[n_reg] = w_ref
                reg_w[n_reg] = w
                reg_e[n_reg] = error
                reg_u[n_reg] = u
                n_reg = n_reg + 1

            # Fin de la prueba: se sostuvo la velocidad final por T_FINAL_MS
            t_rampa = (w_inicial - w_final) / DECEL_REF          # duracion de la rampa (s)
            if t_estado >= t_rampa + T_FINAL_MS / 1000:
                terminar_prueba()                                # el disco se detiene solo
                guardar_corrida("ok")
                estado = ESPERA

except KeyboardInterrupt:
    print("# Programa detenido a mano")

finally:
    terminar_prueba()
    timer.deinit()
    print("# Motor apagado y freno suelto")
