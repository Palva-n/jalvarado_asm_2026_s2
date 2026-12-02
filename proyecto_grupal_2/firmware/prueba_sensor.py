# prueba_sensor.py
# Prueba del sensor de ranura con el motor DG01D (Raspberry Pi Pico W)
#
# Que hace:
#   Etapa 1: motor apagado y SIN tocar nada. Debe dar 0 pulsos
#            (si aparecen pulsos, es ruido o el sensor esta mal ubicado).
#   Etapa 2: motor a 40 %, 70 % y 100 % de PWM. Se imprime la velocidad
#            medida de dos formas distintas; si el sensor esta bien,
#            las dos deben dar casi lo mismo.
#   Etapa 3: motor apagado otra vez. La velocidad debe caer a 0.
#
# Las dos formas de medir:
#   - Por conteo:   pulsos contados en 1 s  ->  w = 2*pi * pulsos / (RANURAS * 1 s)
#   - Por periodo:  tiempo entre ranuras    ->  w = 2*pi / (RANURAS * dt)
#     (esta es la que usa pid_frenado.py)

from machine import Pin, PWM
import machine
import time

# ------------------------------------------------------------------
# Parametros
# ------------------------------------------------------------------
RANURAS = 20                # ranuras del disco del encoder
PERIODO_MIN_US = 200        # pulsos mas cortos que esto se toman como rebote
TIMEOUT_US = 200_000        # sin pulsos en 200 ms -> disco detenido

T_REPOSO_S = 3              # segundos con el motor apagado al inicio
T_NIVEL_S = 4               # segundos en cada nivel de PWM
NIVELES = [40, 70, 100]     # porcentajes de PWM del motor
T_APAGADO_S = 3             # segundos con el motor apagado al final

PI = 3.14159265

# ------------------------------------------------------------------
# Hardware (mismos pines que el diagrama y que pid_frenado.py)
# ------------------------------------------------------------------
motor = PWM(Pin(14))        # A-IA del L9110 (PWM)
motor.freq(1000)
motor_ib = Pin(13, Pin.OUT) # A-IB del L9110, siempre en 0
motor_ib.value(0)

sensor = Pin(15, Pin.IN, Pin.PULL_UP)   # salida D0 del sensor de ranura (GP15)

# ------------------------------------------------------------------
# Interrupcion del sensor: cuenta pulsos y mide el tiempo entre ellos
# ------------------------------------------------------------------
pulsos = 0
# Se inicia con la hora actual (NO con 0): ticks_us da la vuelta cada ~18 min y
# ticks_diff solo es valido para tiempos separados menos de ~9 min.
ultimo_flanco_us = time.ticks_us()
periodo_us = 0


def isr_sensor(pin):
    global pulsos, ultimo_flanco_us, periodo_us
    ahora = time.ticks_us()
    dt = time.ticks_diff(ahora, ultimo_flanco_us)
    if dt < 0:
        # Flanco anterior demasiado viejo: cuenta el pulso, pero no el periodo
        pulsos = pulsos + 1
        ultimo_flanco_us = ahora
    elif dt > PERIODO_MIN_US:         # descarta rebotes
        pulsos = pulsos + 1
        periodo_us = dt
        ultimo_flanco_us = ahora


sensor.irq(trigger=Pin.IRQ_RISING, handler=isr_sensor, hard=True)


def tomar_pulsos():
    # Devuelve los pulsos contados desde la ultima llamada y reinicia el contador
    global pulsos
    estado = machine.disable_irq()
    n = pulsos
    pulsos = 0
    machine.enable_irq(estado)
    return n


def velocidad_por_periodo():
    # Misma formula que pid_frenado.py
    estado = machine.disable_irq()
    p = periodo_us
    t = ultimo_flanco_us
    machine.enable_irq(estado)

    if p == 0 or time.ticks_diff(time.ticks_us(), t) > TIMEOUT_US:
        return 0.0
    return (2 * PI / RANURAS) / (p * 1e-6)


def poner_motor(porcentaje):
    motor.duty_u16(int(porcentaje / 100 * 65535))


def medir_durante(segundos, nombre):
    # Imprime una linea por segundo con las dos mediciones
    tomar_pulsos()                       # descarta lo que se conto antes
    for k in range(segundos):
        time.sleep(1)                    # aqui si se vale: es solo una prueba
        n = tomar_pulsos()
        w_conteo = 2 * PI * n / RANURAS  # pulsos en 1 s
        w_periodo = velocidad_por_periodo()
        rpm = w_conteo * 60 / (2 * PI)
        print("{:>10} | pulsos/s = {:4d} | w (conteo) = {:6.2f} rad/s | w (periodo) = {:6.2f} rad/s | {:6.1f} rpm".format(
            nombre, n, w_conteo, w_periodo, rpm))


# ------------------------------------------------------------------
# Prueba
# ------------------------------------------------------------------
poner_motor(0)

print("ETAPA 1: motor apagado, no toquen nada (debe dar 0 pulsos)")
medir_durante(T_REPOSO_S, "reposo")

print("ETAPA 2: motor encendido a distintos PWM")
for nivel in NIVELES:
    poner_motor(nivel)
    time.sleep(1)                        # deja que la velocidad se estabilice
    medir_durante(T_NIVEL_S, "PWM {}%".format(nivel))

print("ETAPA 3: motor apagado")
poner_motor(0)
medir_durante(T_APAGADO_S, "apagado")

print("Listo.")
