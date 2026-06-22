import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# =============================================================================
# Estilo de las gráficas
# =============================================================================
sns.set_style("whitegrid", {
    "grid.color": ".6",
    "grid.linestyle": ":",
    "xtick.top": True,
    "xtick.bottom": True,
    "ytick.left": True,
    "ytick.right": True,
    "axes.grid": True,
    "xtick.direction": "in",
    "ytick.direction": "in",
})

# =============================================================================
# Algoritmo: Límite finito
# =============================================================================

def limite_finito(f, a, delta_0=0.1, epsilon=1e-6, n_iter=20):
    """
    Aproxima el límite finito de f(x) cuando x -> a, siguiendo el
    pseudocódigo del trabajo.

    Parámetros
    ----------
    f       : función a estudiar
    a       : punto donde se estudia el límite
    delta_0 : valor inicial de delta  (Paso 2, debe cumplir delta_0 < epsilon)
    epsilon : tolerancia entre límites laterales (Paso 2 y Paso 4)
    n_iter  : número máximo de iteraciones (reducciones de delta)

    Devuelve
    --------
    limite      : valor aproximado del límite, o None si no converge
    convergio   : True si se detectó convergencia, False en caso contrario
    historial   : lista con la información de cada iteración
    """

    delta = delta_0
    limite = None
    convergio = False
    historial = []

    for j in range(n_iter):

        # Paso 3: calcular los límites laterales con el delta actual
        L_der = f(a + delta)
        L_izq = f(a - delta)

        diferencia = abs(L_der - L_izq)

        info = {
            "iteracion": j + 1,
            "delta":     delta,
            "L_der":     L_der,
            "L_izq":     L_izq,
            "diferencia": diferencia,
        }

        # Paso 4: comprobar si la diferencia entre límites laterales es < epsilon
        if diferencia < epsilon:
            limite    = (L_der + L_izq) / 2   # promedio de ambas aproximaciones
            convergio = True
            info["decision"] = (
                f"|L_der - L_izq| = {diferencia:.3e} < epsilon  ->  límite = {limite:.8f}"
            )
            historial.append(info)
            break
        else:
            info["decision"] = (
                f"|L_der - L_izq| = {diferencia:.3e} >= epsilon  ->  reducir delta"
            )

        historial.append(info)

        # Paso 5: reducir delta
        delta = delta / 10

    if not convergio:
        info_final = {
            "iteracion": n_iter,
            "delta": delta,
            "L_der": None,
            "L_izq": None,
            "diferencia": None,
            "decision": "No se alcanzó la tolerancia en el número máximo de iteraciones.",
        }

    return limite, convergio, historial


# =============================================================================
# Representación gráfica
# =============================================================================

def graficar_limite_finito(f, a, limite, convergio, historial,
                            titulo="", nombre_funcion="f(x)",
                            margen=1.5, y_lim=None):
    """
    Representa f(x) en torno al punto a, marcando la aproximación al límite
    y la evolución de los límites laterales por iteración.
    """

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # ---- Panel izquierdo: gráfica de f(x) ----
    x_izq = np.linspace(a - margen, a - 1e-5, 500)
    x_der = np.linspace(a + 1e-5, a + margen, 500)

    # Evaluar con protección frente a singularidades
    try:
        y_izq = f(x_izq)
        y_der = f(x_der)
    except Exception:
        y_izq = np.array([f(xi) for xi in x_izq])
        y_der = np.array([f(xi) for xi in x_der])

    ax1.plot(x_izq, y_izq, color="steelblue", lw=2, label=nombre_funcion)
    ax1.plot(x_der, y_der, color="steelblue", lw=2)
    ax1.axvline(x=a, color="tomato", linestyle="--", lw=1.4,
                label=f"$x = {a}$")

    if convergio and limite is not None:
        ax1.axhline(y=limite, color="seagreen", linestyle=":", lw=1.4,
                    label=f"Límite $\\approx$ {limite:.6f}")
        ax1.scatter([a], [limite], color="seagreen", zorder=5, s=60)

    ax1.set_xlabel("$x$", fontsize=12)
    ax1.set_ylabel("$f(x)$", fontsize=12)
    ax1.set_title(
        titulo if titulo else f"Gráfica de {nombre_funcion} en torno a $x={a}$",
        fontsize=12
    )
    if y_lim is not None:
        ax1.set_ylim(y_lim)
    ax1.legend(fontsize=10)

    # Cuadro de resultado
    if convergio:
        texto = f"$\\lim_{{x \\to {a}}}\\, f(x) \\approx {limite:.8f}$"
        color_caja = "seagreen"
    else:
        texto = "No converge en el\nnúmero de iteraciones dado."
        color_caja = "tomato"

    ax1.text(0.03, 0.97, texto, transform=ax1.transAxes,
             fontsize=10, verticalalignment="top",
             color=color_caja,
             bbox=dict(boxstyle="round,pad=0.4", facecolor="white",
                       edgecolor=color_caja, alpha=0.85))

    # ---- Panel derecho: evolución de L_der y L_izq por iteración ----
    iteraciones = [it["iteracion"] for it in historial]
    L_ders      = [it["L_der"]     for it in historial]
    L_izqs      = [it["L_izq"]     for it in historial]

    ax2.plot(iteraciones, L_ders, "o-", color="steelblue",
             lw=1.8, ms=5, label=r"$L_+^\delta$")
    ax2.plot(iteraciones, L_izqs, "s--", color="tomato",
             lw=1.8, ms=5, label=r"$L_-^\delta$")

    if convergio and limite is not None:
        ax2.axhline(y=limite, color="seagreen", linestyle=":",
                    lw=1.4, label=f"Límite $\\approx$ {limite:.6f}")

    ax2.set_xlabel("Iteración", fontsize=12)
    ax2.set_ylabel("Valor de la aproximación", fontsize=12)
    ax2.set_title("Convergencia de los límites laterales", fontsize=12)
    ax2.set_xticks(iteraciones)
    ax2.legend(fontsize=10)

    plt.suptitle(
        f"Análisis del límite de {nombre_funcion} en $x = {a}$",
        fontsize=13, y=1.01
    )
    plt.tight_layout()
    plt.savefig("limite_finito.pdf", bbox_inches="tight")
    plt.show()


# =============================================================================
# Ejemplo de uso: f(x) = sin(x)/x en x = 0
# =============================================================================

if __name__ == "__main__":

    # Paso 1: definir la función
    # Ejemplo: f(x) = (e^x - 1) / x, cuyo límite en x=0 es 1
    # Esta función es asimétrica en torno a 0, lo que permite ver
    # cómo los límites laterales convergen progresivamente.
    def f(x):
        return (np.exp(x) - 1) / x

    a = 0   # punto donde se estudia el límite (valor exacto = 1)

    # Parámetros (Paso 2): se requiere delta_0 < epsilon
    delta_0 = 0.1
    epsilon = 1e-6

    # Ejecutar el algoritmo (Pasos 3-5)
    limite, convergio, historial = limite_finito(
        f       = f,
        a       = a,
        delta_0 = delta_0,
        epsilon = epsilon,
        n_iter  = 20,
    )

    # Mostrar historial de iteraciones
    print(r"Análisis del límite de f(x) = (e^x - 1)/x en x = 0")
    print("=" * 68)
    for it in historial:
        print(f"\nIteración {it['iteracion']}  |  delta = {it['delta']:.2e}")
        print(f"  L_der = {it['L_der']:+.10f}")
        print(f"  L_izq = {it['L_izq']:+.10f}")
        print(f"  {it['decision']}")

    print("\n" + "=" * 68)
    if convergio:
        print(f"lim_{{x -> {a}}} f(x)  ≈  {limite:.10f}  (valor exacto = 1)")
    else:
        print("El algoritmo no convergió en el número de iteraciones dado.")

    # Representación gráfica
    graficar_limite_finito(
        f             = f,
        a             = a,
        limite        = limite,
        convergio     = convergio,
        historial     = historial,
        titulo        = r"$f(x) = (e^x-1)/x$ en torno a $x = 0$",
        nombre_funcion= r"$f(x) = (e^x-1)/x$",
        margen        = 1.5,
        y_lim         = (0.85, 1.2),
    )
