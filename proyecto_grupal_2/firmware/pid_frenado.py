# pid_frenado.py
# Banco de frenado: PID digital SIN delay (Raspberry Pi Pico W, MicroPython)
#
# Dos modos de prueba, con la MISMA referencia (rampa decreciente):
#   - Boton GP17 -> lazo cerrado (PID)
#   - Boton GP18 -> lazo abierto (accion calculada de antemano, sin mirar w)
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

# ------------------------------------------------------------------
# 1. Parametros (ajustar con los datos reales de la planta)
# ------------------------------------------------------------------
TS_MS = 20                  # periodo de muestreo en ms  -> fs = 50 Hz
TS = TS_MS / 1000           # periodo de muestreo en s

RANURAS = 20                # ranuras del disco del encoder
PERIODO_MIN_US = 2000       # pulsos mas cortos que esto se toman como rebote
                            # (la prueba de rebotes dio 0 rebotes y el intervalo real
                            #  mas corto fue 8.5 ms al 100 %, asi que 2 ms es seguro)
N_PERIODOS = 5              # se usa la MEDIANA de los ultimos 5 periodos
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
KP = 0.2
KI = 3.6
KD = 0.0                    # con L > tau la D casi solo amplifica la oscilacion mecanica
ALFA_D = 0.7                # filtro pasa bajas del termino derivativo (0..1)

# Accion de control u = grados de servo por encima del punto de contacto
U_MIN = 0.0                 # freno apenas tocando (no puede "acelerar")
U_MAX = 25.0                # recorrido maximo del freno (grados mas alla del contacto)
                            # -45 - 25 = -70 grados (~62 % de reduccion). NO pasar de -75:
                            # con la zapata de carton el disco se traba en -85

# Lazo abierto: se usa la calibracion ESTATICA con zapata de carton
# (w = 17.58 - 0.451 u, al 40 %, R^2 = 0.974, entre -45 y -75 grados)
# para calcular cuanto freno hace falta para cada valor de la referencia
K_ESTATICA = 0.451          # (rad/s) que baja la velocidad por cada grado de u

# Prealimentacion (opcional) en el PID: el PID suma la MISMA accion del lazo abierto
# y solo corrige lo que falta. Con False es un PID puro.
USAR_PREALIMENTACION = False

ANG_LIBRE = 0               # angulo del servo con la zapata separada
ANG_CONTACTO = -45          # inicio del frenado fuerte (calibracion 27/11, zapata de carton)
                            # En este montaje el freno aprieta con angulos NEGATIVOS:
                            # angulo del servo = ANG_CONTACTO - u

MOTOR_DUTY = 26214          # PWM fijo del motor: 40 % de 65535 (igual que la calibracion)
T_ACELERAR_MS = 3000        # tiempo para llegar a velocidad estable

DECEL_REF = 3.0             # pendiente de la rampa (rad/s^2); al 40 % el motor va a ~18 rad/s
W_FINAL_FRAC = 0.65         # la rampa baja hasta 65 % de la velocidad inicial
                            # (el freno logra ~50 % de reduccion como maximo; se deja margen)
T_FINAL_MS = 1500           # tiempo sosteniendo la velocidad final antes de terminar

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

    # Mediana de los periodos validos: si se pierde una ranura (un periodo
    # del doble), la mediana la ignora; un promedio si se veria afectado
    validos = sorted(copia[:n]) if n < N_PERIODOS else sorted(copia)
    p = validos[len(validos) // 2]

    # Una ranura = 2*pi/RANURAS radianes, recorrida en p microsegundos
    return (2 * 3.14159265 / RANURAS) / (p * 1e-6)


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
derivada = 0.0
w_anterior = 0.0


def reiniciar_pid():
    global integral, derivada, w_anterior
    integral = 0.0
    derivada = 0.0
    w_anterior = 0.0


def pid(w_ref, w, u_ff):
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
    u = u_ff + P + integral + D       # u_ff = 0 si no se usa prealimentacion

    # Saturacion: el freno solo puede frenar, y tiene un recorrido maximo
    if u > U_MAX:
        u_sat = U_MAX
    elif u < U_MIN:
        u_sat = U_MIN
    else:
        u_sat = u

    # Anti-windup (integracion condicional):
    # solo se integra si no estamos saturados, o si el error
    # ayuda a salir de la saturacion
    if u == u_sat:
        integral = integral + KI * TS * error
    elif u > U_MAX and error < 0:
        integral = integral + KI * TS * error
    elif u < U_MIN and error > 0:
        integral = integral + KI * TS * error

    return error, u_sat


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


def lazo_abierto(w_ref):
    # Accion fija calculada de antemano: NO usa la velocidad medida.
    # Para bajar de w_inicial a w_ref hacen falta (w_inicial - w_ref) / K_ESTATICA grados
    u = (w_inicial - w_ref) / K_ESTATICA
    if u > U_MAX:
        u = U_MAX
    if u < U_MIN:
        u = U_MIN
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
    # hacerse dentro del ciclo de control)
    with open(ARCHIVO, "a") as f:
        for linea in lineas:
            f.write(linea + "\n")
        f.write("# fin " + final + "\n")
    print("# fin", final, "- corrida", corrida, "guardada en", ARCHIVO)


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
lineas = []                  # lineas CSV de la corrida actual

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
                t_ultimo_giro = time.ticks_ms()

                # Encabezado de la corrida (el script de la PC separa las corridas con esto)
                corrida = corrida + 1
                # El modo guardado distingue PID puro de PID con prealimentacion
                if modo == "PID" and USAR_PREALIMENTACION:
                    modo_txt = "PIDFF"
                else:
                    modo_txt = modo
                encabezado = "# corrida {} modo={} duty={} w0={:.2f} kp={} ki={}".format(
                    corrida, modo_txt, MOTOR_DUTY, w_inicial, KP, KI)
                print(encabezado)
                lineas = [encabezado]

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
                    u_ff = lazo_abierto(w_ref)
                else:
                    u_ff = 0.0
                error, u = pid(w_ref, w, u_ff)
            else:
                error = w - w_ref                # solo se registra, NO se usa
                u = lazo_abierto(w_ref)
            mover_servo(ANG_CONTACTO - u)       # negativo: mas u = mas freno

            # Registro en CSV: t, referencia, velocidad, error, accion
            linea = "{:.3f},{:.2f},{:.2f},{:.2f},{:.2f}".format(t_estado, w_ref, w, error, u)
            print(linea)
            lineas.append(linea)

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
