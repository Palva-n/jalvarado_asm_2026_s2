# prueba_botones.py
# Prueba de los botones con el MISMO antirrebote de pid_frenado.py
# (3 flip-flops en serie, muestreados cada 20 ms).
# Imprime solo cuando cambia la salida FILTRADA, y avisa cada vez que
# detecta una pulsacion (flanco 1 -> 0).
# Botones ACTIVOS EN ALTO: suelto = 0, presionado = 1.

from machine import Pin
import time

BOTON_PRESIONADO = 1
BOTON_SUELTO = 0
boton_pid = Pin(17, Pin.IN, Pin.PULL_DOWN)
boton_la = Pin(18, Pin.IN, Pin.PULL_DOWN)

reg_pid = [BOTON_SUELTO] * 3          # [FF1, FF2, FF3]
reg_la = [BOTON_SUELTO] * 3
pid_estable = BOTON_PRESIONADO
la_estable = BOTON_PRESIONADO


def desplazar(reg, entrada):
    reg[2] = reg[1]
    reg[1] = reg[0]
    reg[0] = entrada


def salida_estable(reg, anterior):
    if reg[0] == 0 and reg[1] == 0 and reg[2] == 0:
        return 0
    if reg[0] == 1 and reg[1] == 1 and reg[2] == 1:
        return 1
    return anterior


print("Presione los botones uno por uno (Stop en Thonny para salir)")

while True:
    desplazar(reg_pid, boton_pid.value())
    desplazar(reg_la, boton_la.value())
    pid_nuevo = salida_estable(reg_pid, pid_estable)
    la_nuevo = salida_estable(reg_la, la_estable)

    if pid_estable == BOTON_SUELTO and pid_nuevo == BOTON_PRESIONADO:
        print(">> pulsacion GP17 (PID)")
    if la_estable == BOTON_SUELTO and la_nuevo == BOTON_PRESIONADO:
        print(">> pulsacion GP18 (LA)")

    if pid_nuevo != pid_estable or la_nuevo != la_estable:
        print("filtrado: GP17 =", pid_nuevo, "| GP18 =", la_nuevo)

    pid_estable = pid_nuevo
    la_estable = la_nuevo
    time.sleep_ms(20)
