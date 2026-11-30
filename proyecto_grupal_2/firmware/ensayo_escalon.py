# ensayo_escalon.py
# Ensayo de escalon del freno a lazo abierto (Raspberry Pi Pico W)
#
# Que hace (se repite REPETICIONES veces):
#   1. Motor a MOTOR_PWM % y freno en U_BASE (apenas en contacto). Espera a que
#      la velocidad se estabilice.
#   2. Registra 1 s antes del escalon.
#   3. ESCALON DE BAJADA: el freno pasa de golpe a U_BASE + DELTA_U. Registra T_ESCALON s.
#   4. ESCALON DE SUBIDA: el freno vuelve a U_BASE. Registra T_ESCALON s.
#      (este segundo escalon sirve para VALIDAR el modelo con datos no usados en el ajuste)
#
# Salida por la consola en CSV:  rep,t,u,w
#   rep = numero de repeticion
#   t   = tiempo desde el primer escalon (s); negativo = antes del escalon
#   u   = accion de freno (grados mas alla del contacto)
#   w   = velocidad medida (rad/s)
#
# Ademas de imprimir, se guarda TODO en el archivo escalon.csv dentro de la Pico.
# Para bajarlo: en Thonny, View -> Files, clic derecho en escalon.csv (parte de
# la Pico) -> "Download to ...". Despues: python analizar_escalon.py escalon.csv

from machine import Pin, PWM, Timer
import machine
import time
import array

# ------------------------------------------------------------------
# Parametros del ensayo
# ------------------------------------------------------------------
MOTOR_PWM = 40              # % de PWM del motor (igual que en el PID)
ANG_LIBRE = 0               # angulo con la zapata separada
ANG_CONTACTO = -20          # inicio del frenado (calibracion 29/11: sensor con capacitor,
                            # brazo del servo reubicado, zapata de espuma)
U_BASE = 35                 # punto de operacion: 35 grados mas alla del contacto (-55)
DELTA_U = 20                # tamano del escalon (grados): u pasa de 35 a 55 (-55 -> -75)
                            # cubre el final de la rampa del PID (~6.2 rad/s, cerca de -73)
                            # sin acercarse al tope del servo (-90 = pulso de 500 us)
                            # la goma frena menos por grado, asi que el escalon es mas
                            # grande para que el cambio (~6 rad/s) supere la oscilacion
REPETICIONES = 8

T_ESTABILIZAR_MS = 3000     # espera inicial en cada repeticion
T_ANTES_S = 1.0             # registro antes del escalon
T_ESCALON_S = 3.0           # registro despues de cada escalon
TS_MS = 20                  # periodo de muestreo (igual que el PID)
ARCHIVO = "escalon.csv"     # archivo donde se guardan los datos en la Pico

RANURAS = 20
PERIODO_MIN_US = 2000
TIMEOUT_US = 200_000
N_PERIODOS = 5              # mediana de 5 periodos (igual que el PID)
PI = 3.14159265

# ------------------------------------------------------------------
# Hardware
# ------------------------------------------------------------------
servo = PWM(Pin(16))        # senal del servo (amarillo) en GP16
servo.freq(50)

motor = PWM(Pin(14))        # A-IA del L9110 (PWM)
motor.freq(1000)
motor_ib = Pin(13, Pin.OUT) # A-IB del L9110, siempre en 0
motor_ib.value(0)

sensor = Pin(15, Pin.IN, Pin.PULL_UP)   # salida D0 del sensor de ranura


def mover_servo(angulo):
    # Angulo -> pulso: 0 grados = 1000 us, cada grado = 1000/180 us
    pulso_us = 1000 + angulo * 1000 / 180
    if pulso_us < 500:
        pulso_us = 500
    if pulso_us > 2500:
        pulso_us = 2500
    servo.duty_u16(int(pulso_us / 20000 * 65535))


def aplicar_freno(u):
    # u = grados mas alla del contacto (positivo = mas freno)
    mover_servo(ANG_CONTACTO - u)


def poner_motor(porcentaje):
    motor.duty_u16(int(porcentaje / 100 * 65535))


# ------------------------------------------------------------------
# Medicion de velocidad (igual que pid_frenado.py)
# ------------------------------------------------------------------
# Se inicia con la hora actual (NO con 0): ticks_us da la vuelta cada ~18 min
ultimo_flanco_us = time.ticks_us()
periodos = array.array("I", [0] * N_PERIODOS)
indice = 0
n_validos = 0


def isr_sensor(pin):
    global ultimo_flanco_us, indice, n_validos
    ahora = time.ticks_us()
    dt = time.ticks_diff(ahora, ultimo_flanco_us)
    if dt < 0:
        ultimo_flanco_us = ahora
    elif dt > PERIODO_MIN_US:
        periodos[indice] = dt
        indice = (indice + 1) % N_PERIODOS
        if n_validos < N_PERIODOS:
            n_validos = n_validos + 1
        ultimo_flanco_us = ahora


sensor.irq(trigger=Pin.IRQ_RISING, handler=isr_sensor, hard=True)


def leer_velocidad():
    estado = machine.disable_irq()
    copia = list(periodos)
    n = n_validos
    t = ultimo_flanco_us
    machine.enable_irq(estado)

    if n == 0 or time.ticks_diff(time.ticks_us(), t) > TIMEOUT_US:
        return 0.0
    if n < N_PERIODOS:
        validos = sorted(copia[:n])
    else:
        validos = sorted(copia)
    p = validos[len(validos) // 2]
    return (2 * PI / RANURAS) / (p * 1e-6)


# ------------------------------------------------------------------
# Timer de muestreo: solo levanta una bandera
# ------------------------------------------------------------------
toca_muestrear = False


def isr_timer(t):
    global toca_muestrear
    toca_muestrear = True


timer = Timer(period=TS_MS, mode=Timer.PERIODIC, callback=isr_timer)


# Las lineas se guardan en memoria durante el ensayo y se escriben al archivo
# al final de cada repeticion (escribir en la flash mientras se muestrea
# podria atrasar las muestras)
lineas = []


def registrar(rep, t_inicio_escalon, u, segundos):
    # Registra 'segundos' de datos, una muestra cada TS_MS, sin delay
    global toca_muestrear
    inicio = time.ticks_ms()
    while time.ticks_diff(time.ticks_ms(), inicio) < segundos * 1000:
        if not toca_muestrear:
            continue
        toca_muestrear = False
        w = leer_velocidad()
        t = time.ticks_diff(time.ticks_ms(), t_inicio_escalon) / 1000
        linea = "{},{:.3f},{},{:.3f}".format(rep, t, u, w)
        print(linea)
        lineas.append(linea)


def guardar_lineas():
    # Agrega las lineas acumuladas al archivo y vacia la lista
    with open(ARCHIVO, "a") as f:
        for linea in lineas:
            f.write(linea + "\n")
    lineas.clear()


def apagar_todo():
    poner_motor(0)
    mover_servo(ANG_LIBRE)


# ------------------------------------------------------------------
# Ensayo
# ------------------------------------------------------------------
try:
    apagar_todo()
    print("# Ensayo de escalon: motor {} %, u de {} a {} grados".format(
        MOTOR_PWM, U_BASE, U_BASE + DELTA_U))
    print("rep,t,u,w")

    # Archivo nuevo con encabezado (borra el ensayo anterior)
    with open(ARCHIVO, "w") as f:
        f.write("rep,t,u,w\n")

    for rep in range(1, REPETICIONES + 1):
        # 1. Punto de operacion
        aplicar_freno(U_BASE)
        poner_motor(MOTOR_PWM)
        time.sleep_ms(T_ESTABILIZAR_MS)

        # 2. Antes del escalon (t negativo)
        t_escalon = time.ticks_add(time.ticks_ms(), int(T_ANTES_S * 1000))
        registrar(rep, t_escalon, U_BASE, T_ANTES_S)

        # 3. Escalon de bajada (mas freno)
        aplicar_freno(U_BASE + DELTA_U)
        registrar(rep, t_escalon, U_BASE + DELTA_U, T_ESCALON_S)

        # 4. Escalon de subida (vuelve al punto de operacion)
        aplicar_freno(U_BASE)
        registrar(rep, t_escalon, U_BASE, T_ESCALON_S)

        # Descanso entre repeticiones (aqui se escribe al archivo, ya sin muestrear)
        apagar_todo()
        guardar_lineas()
        print("# fin repeticion", rep, "- guardada en", ARCHIVO)
        time.sleep_ms(2000)

except KeyboardInterrupt:
    print("# Ensayo detenido a mano")

finally:
    apagar_todo()
    timer.deinit()
    if lineas:
        guardar_lineas()          # guarda lo que haya quedado pendiente
    print("# Motor apagado y freno suelto. Datos en", ARCHIVO)
