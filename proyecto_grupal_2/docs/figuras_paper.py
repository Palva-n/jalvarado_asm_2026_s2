# figuras_paper.py
# Genera las figuras del paper (PDF vectorial, ancho de una columna IEEE = 3.5 in)
# y las metricas de las tablas, a partir de los CSV de results/firmware.
# Va en proyecto_grupal_2/docs/ y guarda las figuras en docs/fig/.
#   python docs/figuras_paper.py

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.labelsize": 8,
    "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.linewidth": 0.6, "lines.linewidth": 1.0,
    "axes.spines.top": False, "axes.spines.right": False,
    "grid.color": "#dddddd", "grid.linewidth": 0.5,
})
AZUL, NARANJA, AQUA = "#257de0", "#f47230", "#00b894"
GRIS = "#666666"
TS = 0.02

CARPETA_DOCS = Path(__file__).resolve().parent
DATOS = CARPETA_DOCS.parent / "results" / "firmware"
FIG = CARPETA_DOCS / "fig"
FIG.mkdir(exist_ok=True)


# ------------------------------------------------------------------
# Lectura de corridas
# ------------------------------------------------------------------
def leer_corridas(nombre):
    corridas, actual = [], None
    for linea in open(DATOS / nombre):
        linea = linea.strip()
        if linea.startswith("# corrida"):
            partes = linea.split()
            actual = {"num": int(partes[2]), "kd": 0.0, "datos": []}
            for p in partes[3:]:
                k, v = p.split("=")
                actual[k] = v if k == "modo" else float(v)
            corridas.append(actual)
        elif linea.startswith("# fin"):
            actual = None
        elif actual is not None and linea and linea[0].isdigit():
            actual["datos"].append([float(x) for x in linea.split(",")])
    for c in corridas:
        d = np.array(c["datos"])
        c["datos"] = d
        t, w_ref, w, e, u = d[:, 0], d[:, 1], d[:, 2], d[:, 3], d[:, 4]
        c["iae"] = np.sum(np.abs(e)) * TS
        c["rmse"] = np.sqrt(np.mean(e ** 2))
        w_final = w_ref[-1]
        t_rampa = t[np.argmax(w_ref <= w_final + 1e-6)]
        n = 5
        relleno = np.concatenate([np.full(2, w[0]), w, np.full(2, w[-1])])
        w_suave = np.convolve(relleno, np.ones(n) / n, mode="valid")
        llego = np.where(w_suave <= w_final)[0]
        c["t_fr"] = t[llego[0]] if len(llego) else np.nan
        c["osc"] = np.std(e[t >= t_rampa])
        c["caida"] = max(0.0, -np.min(e))
        c["sat"] = 100 * np.mean((u <= 0.01) | (u >= c.get("umax", 1e9) - 0.01))
        c["wmax"] = w.max()
    return corridas


def grupo(corridas, modo, duty, kd=0.0):
    # En lazo abierto KD no se usa (el encabezado guarda el valor que habia puesto)
    return [c for c in corridas if c["modo"] == modo and c["duty"] == duty
            and (modo == "LA" or abs(c["kd"] - kd) < 1e-6)]


def representativa(lista):
    med = np.median([c["iae"] for c in lista])
    return min(lista, key=lambda c: abs(c["iae"] - med))


def resumen(lista):
    r = {"n": len(lista)}
    for k in ["iae", "rmse", "t_fr", "osc", "caida", "sat"]:
        v = np.array([c[k] for c in lista])
        r[k] = np.nanmean(v) if not np.all(np.isnan(v)) else np.nan
        r[k + "_s"] = np.nanstd(v) if not np.all(np.isnan(v)) else np.nan
    r["cv"] = 100 * r["iae_s"] / r["iae"]
    return r


d5 = leer_corridas("corridas_d5.csv")
d6 = leer_corridas("corridas_d6.csv")
d7 = leer_corridas("corridas_d7.csv")
D40, D50 = 26214, 32768

# Conjunto final: d6 salvo PIDFF a 50 % (la corrida 13 tuvo una lectura falsa de
# 14.4 rad/s, mayor que la velocidad libre), que se repitio en d7.
finales = {
    (40, "LA"): grupo(d6, "LA", D40), (40, "PID"): grupo(d6, "PID", D40),
    (40, "PIDFF"): grupo(d6, "PIDFF", D40),
    (50, "LA"): grupo(d6, "LA", D50), (50, "PID"): grupo(d6, "PID", D50),
    (50, "PIDFF"): grupo(d7, "PIDFF", D50),
}

print("=== Tabla final (d6 + d7) ===")
for (pwm, modo), lista in finales.items():
    r = resumen(lista)
    print("{}% {:6s} n={} IAE {:.2f}+/-{:.2f} RMSE {:.2f} t_fr {:.2f} caida {:.2f} osc {:.2f} sat {:.1f} CV {:.1f}".format(
        pwm, modo, r["n"], r["iae"], r["iae_s"], r["rmse"], r["t_fr"], r["caida"], r["osc"], r["sat"], r["cv"]))
for pwm in (40, 50):
    la = resumen(finales[(pwm, "LA")])["iae"]
    for modo in ("PID", "PIDFF"):
        m = resumen(finales[(pwm, modo)])["iae"]
        print("{}% {} mejora {:.0f} %".format(pwm, modo, 100 * (la - m) / la))
print("d6 corrida 13 wmax:", [round(c["wmax"], 2) for c in d6 if c["num"] == 13])

print("=== Ajuste (d5, PI sin linealizar) ===")
for duty, pwm in ((D40, 40), (D50, 50)):
    la = resumen(grupo(d5, "LA", duty))["iae"]
    for modo, kd in (("PID", 0.0), ("PID", 0.044), ("PID", 0.13), ("PIDFF", 0.0)):
        r = resumen(grupo(d5, modo, duty, kd))
        print("{}% {} kd={} IAE {:.2f} ratio {:.2f} osc {:.2f} sat {:.1f}".format(
            pwm, modo, kd, r["iae"], r["iae"] / la, r["osc"], r["sat"]))
    la6 = resumen(finales[(pwm, "LA")])["iae"]
    for modo in ("PID", "PIDFF"):
        r = resumen(finales[(pwm, modo)])
        print("{}% {} lineal IAE {:.2f} ratio {:.2f} osc {:.2f}".format(pwm, modo, r["iae"], r["iae"] / la6, r["osc"]))

# ------------------------------------------------------------------
# Figura 2: identificacion
# ------------------------------------------------------------------
def leer_cal(nombre):
    a, w = [], []
    for linea in open(DATOS / nombre):
        p = linea.strip().split(",")
        if len(p) == 2 and p[0].lstrip("-").isdigit():
            a.append(float(p[0]))
            w.append(float(p[1]))
    return np.array(a), np.array(w)


a40, w40 = leer_cal("calibracion_estatica_40.csv")
a50, w50 = leer_cal("calibracion_estatica_50.csv")

datos = []
for linea in open(DATOS / "escalon_d5.csv"):
    p = linea.strip().split(",")
    if len(p) == 4 and p[0].isdigit():
        datos.append([float(x) for x in p])
datos = np.array(datos)
reps = sorted(set(datos[:, 0]))
rej_b = np.arange(-1.0, 3.0, TS)
rej_s = np.arange(0.0, 3.0, TS)
bajadas, subidas = [], []
for r in reps:
    d = datos[datos[:, 0] == r]
    t, u, w = d[:, 1], d[:, 2], d[:, 3]
    t_sub = t[np.where(u == u.max())[0][-1] + 1]
    bajadas.append(np.interp(rej_b, t, w))
    subidas.append(np.interp(rej_s, t - t_sub, w))
mb, ms = np.mean(bajadas, 0), np.mean(subidas, 0)
w0, K, tau, L, du = 8.23, 0.1161, 0.076, 0.210, 20.0


def forma(t):
    y = np.zeros_like(t)
    act = t >= L
    y[act] = 1 - np.exp(-(t[act] - L) / tau)
    return y


fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.5, 3.6))
m = a40 >= -85
ax1.plot(a40[m], w40[m] / w40[2], "o-", ms=3, color=AZUL, label="PWM 40 %")
m = a50 >= -85
ax1.plot(a50[m], w50[m] / w50[2], "s-", ms=3, color=NARANJA, label="PWM 50 %")
ax1.axvspan(-75, -55, color="#eeeeee", zorder=0)
ax1.text(-65, 0.42, "escalón", ha="center", fontsize=7, color=GRIS)
ax1.set_xlabel("Ángulo del servo (°)")
ax1.set_ylabel(r"$\omega/\omega_{libre}$")
ax1.set_xlim(2, -92)
ax1.legend(loc="lower left", frameon=False)
ax1.grid(True)
ax1.set_title("(a) Calibración estática", fontsize=8, loc="left")

for b in bajadas:
    ax2.plot(rej_b, b, color="#bbbbbb", lw=0.5)
ax2.plot(rej_b, mb, color=AZUL, lw=1.2, label="Promedio 8 rep. (ajuste)")
ax2.plot(rej_b, w0 - K * du * forma(rej_b), "--", color=NARANJA, lw=1.4, label="Modelo FOPDT")
ax2.plot(rej_s + 3.2, ms, color=AQUA, lw=1.2, label="Subida (validación)")
ax2.plot(rej_s + 3.2, (w0 - K * du) + K * du * forma(rej_s), "--", color=NARANJA, lw=1.4)
ax2.axvline(0, color=GRIS, lw=0.5, ls=":")
ax2.axvline(3.2, color=GRIS, lw=0.5, ls=":")
ax2.set_xlabel("t (s)")
ax2.set_ylabel(r"$\omega$ (rad/s)")
ax2.set_ylim(3.5, 9.2)
ax2.legend(loc="lower right", frameon=False, ncol=2, fontsize=6.5, columnspacing=0.8, handlelength=1.5)
ax2.grid(True)
ax2.set_title(r"(b) Escalón $\theta$: $-55^\circ \rightarrow -75^\circ \rightarrow -55^\circ$ (PWM 40 %)",
              fontsize=8, loc="left")
fig.tight_layout(pad=0.3)
fig.savefig(FIG / "identificacion.pdf")

# ------------------------------------------------------------------
# Figura 3: ajuste (PI sin linealizar vs linealizado, PWM 40 %)
# ------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.5, 3.4), sharex=True)
for ax, modo, tit in ((ax1, "PID", "(a) PI"), (ax2, "PIDFF", "(b) PI + prealim.")):
    r1 = representativa(grupo(d5, modo, D40))
    r2 = representativa(finales[(40, modo)])
    ax.plot(r1["datos"][:, 0], r1["datos"][:, 2], color=AZUL,
            label=r"Sin linealizar ($K_p{=}1,\ K_i{=}13$)")
    ax.plot(r1["datos"][:, 0], r1["datos"][:, 1], "--", color=AZUL, lw=0.7)
    ax.plot(r2["datos"][:, 0], r2["datos"][:, 2], color=NARANJA,
            label=r"Linealizado ($K_p{=}0.15,\ K_i{=}2$)")
    ax.plot(r2["datos"][:, 0], r2["datos"][:, 1], "--", color=NARANJA, lw=0.7)
    ax.set_ylabel(r"$\omega$ (rad/s)")
    ax.grid(True)
    ax.set_title(tit + ", PWM 40 % (punteado: ref.)", fontsize=8, loc="left")
ax2.set_xlabel("t (s)")
ax1.legend(loc="upper right", frameon=False, fontsize=6.5)
fig.tight_layout(pad=0.3)
fig.savefig(FIG / "ajuste.pdf")

# ------------------------------------------------------------------
# Figura 4: experimentos finales
# ------------------------------------------------------------------
fig, ejes = plt.subplots(2, 1, figsize=(3.5, 3.8))
estilos = [("LA", AZUL, "Lazo abierto (acción fija)"), ("PID", NARANJA, "PI linealizado"),
           ("PIDFF", AQUA, "PI + prealimentación")]
for ax, pwm, tit in ((ejes[0], 40, "(a) PWM 40 %"), (ejes[1], 50, "(b) PWM 50 %")):
    for modo, col, etq in estilos:
        r = representativa(finales[(pwm, modo)])
        d = r["datos"]
        ax.plot(d[:, 0], d[:, 2], color=col, lw=0.9, label=etq)
        ax.plot(d[:, 0], d[:, 1], "--", color=col, lw=0.7)
    ax.set_ylabel(r"$\omega$ (rad/s)")
    ax.set_xlabel("t (s)")
    ax.grid(True)
    ax.set_title(tit + " (punteado: referencia)", fontsize=8, loc="left")
h, l = ejes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=3, frameon=False, fontsize=6.5,
           handlelength=1.5, columnspacing=0.8)
fig.tight_layout(pad=0.3, rect=(0, 0, 1, 0.95))
fig.savefig(FIG / "finales.pdf")
print("listo")
