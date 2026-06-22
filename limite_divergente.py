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
# Algoritmo: Límite divergente
# =============================================================================

def limite_divergente(f, a, delta_0=0.1, M=1e6, epsilon=1.0, n_iter=10):
    """
    Detecta si f(x) tiende a +inf o -inf cuando x -> a,
    por la izquierda y por la derecha.

    Parámetros
    ----------
    f       : función a estudiar
    a       : punto donde se estudia el límite
    delta_0 : valor inicial de delta (Paso 2)
    M       : umbral para considerar divergencia directa (Paso 4)
    epsilon : tolerancia mínima de incremento para confirmar divergencia (Paso 6)
    n_iter  : número máximo de iteraciones (reducciones de delta)

    Devuelve
    --------
    resultado_der : '+inf', '-inf' o 'no diverge' por la derecha
    resultado_izq : '+inf', '-inf' o 'no diverge' por la izquierda
    historial     : lista con la información de cada iteración
    """

    delta = delta_0
    L_der_prev = None
    L_izq_prev = None
    resultado_der = None
    resultado_izq = None
    historial = []

    for j in range(n_iter):

        # Paso 3: calcular los límites laterales con el delta actual
        L_der = f(a + delta)
        L_izq = f(a - delta)

        info = {
            "iteracion": j + 1,
            "delta": delta,
            "L_der": L_der,
            "L_izq": L_izq,
            "decision_der": "",
            "decision_izq": "",
        }

        # ---- Lado derecho ----
        if resultado_der is None:
            # Paso 4-5: comprobación directa contra M
            if L_der > M:
                resultado_der = "+inf"
                info["decision_der"] = f"L_der = {L_der:.3e} > M  ->  +inf"
            elif L_der < -M:
                resultado_der = "-inf"
                info["decision_der"] = f"L_der = {L_der:.3e} < -M  ->  -inf"
            else:
                # Paso 6: comparar con la iteración anterior
                if L_der_prev is not None:
                    incremento = abs(L_der) - abs(L_der_prev)
                    if incremento > epsilon:
                        # El valor absoluto sigue creciendo -> diverge
                        info["decision_der"] = (
                            f"incremento = {incremento:.3e} > epsilon"
                            f"  ->  sigue creciendo"
                        )
                    else:
                        resultado_der = "no diverge"
                        info["decision_der"] = (
                            f"incremento = {incremento:.3e} <= epsilon"
                            f"  ->  no diverge"
                        )
                else:
                    info["decision_der"] = "primera iteración, sin comparación previa"

        # ---- Lado izquierdo ----
        if resultado_izq is None:
            if L_izq > M:
                resultado_izq = "+inf"
                info["decision_izq"] = f"L_izq = {L_izq:.3e} > M  ->  +inf"
            elif L_izq < -M:
                resultado_izq = "-inf"
                info["decision_izq"] = f"L_izq = {L_izq:.3e} < -M  ->  -inf"
            else:
                if L_izq_prev is not None:
                    incremento = abs(L_izq) - abs(L_izq_prev)
                    if incremento > epsilon:
                        info["decision_izq"] = (
                            f"incremento = {incremento:.3e} > epsilon"
                            f"  ->  sigue creciendo"
                        )
                    else:
                        resultado_izq = "no diverge"
                        info["decision_izq"] = (
                            f"incremento = {incremento:.3e} <= epsilon"
                            f"  ->  no diverge"
                        )
                else:
                    info["decision_izq"] = "primera iteración, sin comparación previa"

        historial.append(info)

        # Si ya tenemos ambos resultados podemos parar
        if resultado_der is not None and resultado_izq is not None:
            break

        # Paso 6: guardar valores actuales para la siguiente iteración
        L_der_prev = L_der
        L_izq_prev = L_izq

        # Paso 7: reducir delta
        delta = delta / 10

    # Si tras todas las iteraciones no se ha decidido
    if resultado_der is None:
        resultado_der = "no diverge"
    if resultado_izq is None:
        resultado_izq = "no diverge"

    return resultado_der, resultado_izq, historial


# =============================================================================
# Representación gráfica
# =============================================================================

def graficar_limite_divergente(f, a, resultado_der, resultado_izq,
                                titulo="", nombre_funcion="f(x)",
                                margen=2.0, y_lim=None):
    """
    Representa f(x) en torno al punto a y muestra los resultados
    detectados por el algoritmo.
    """

    x_izq = np.linspace(a - margen, a - 1e-4, 500)
    x_der = np.linspace(a + 1e-4, a + margen, 500)
    y_izq = f(x_izq)
    y_der = f(x_der)

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(x_izq, y_izq, color="steelblue", lw=2, label=nombre_funcion)
    ax.plot(x_der, y_der, color="steelblue", lw=2)
    ax.axvline(x=a, color="tomato", linestyle="--", lw=1.4,
               label=f"$x = {a}$")

    ax.set_xlabel("$x$", fontsize=12)
    ax.set_ylabel("$f(x)$", fontsize=12)
    ax.set_title(
        titulo if titulo else f"Análisis de divergencia en $x = {a}$",
        fontsize=13
    )

    if y_lim is not None:
        ax.set_ylim(y_lim)

    # Cuadro de texto con los resultados
    texto = (
        f"$\\lim_{{x \\to {a}^+}}\\, f(x) =$ {resultado_der}\n"
        f"$\\lim_{{x \\to {a}^-}}\\, f(x) =$ {resultado_izq}"
    )
    ax.text(0.03, 0.97, texto, transform=ax.transAxes,
            fontsize=11, verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white",
                      edgecolor="gray", alpha=0.85))

    ax.legend(fontsize=11)
    plt.tight_layout()
    plt.savefig("limite_divergente.pdf", bbox_inches="tight")
    plt.show()


# =============================================================================
# Ejemplo de uso: f(x) = 1/x en x = 0
# =============================================================================

if __name__ == "__main__":

    # Paso 1: definir la función
    def f(x):
        return 1 / x

    a = 0   # punto donde se estudia el límite

    # Ejecutar el algoritmo (Pasos 2-7)
    res_der, res_izq, historial = limite_divergente(
        f       = f,
        a       = a,
        delta_0 = 0.1,
        M       = 1e6,
        epsilon = 1.0,
        n_iter  = 10,
    )

    # Mostrar historial de iteraciones
    print(f"Análisis del límite de f(x) = 1/x en x = {a}")
    print("=" * 65)
    for it in historial:
        print(f"\nIteración {it['iteracion']}  |  delta = {it['delta']:.2e}")
        print(f"  L_der = {it['L_der']:+.6e}  ->  {it['decision_der']}")
        print(f"  L_izq = {it['L_izq']:+.6e}  ->  {it['decision_izq']}")

    print("\n" + "=" * 65)
    print(f"lim_{{x -> {a}+}} f(x)  =  {res_der}")
    print(f"lim_{{x -> {a}-}} f(x)  =  {res_izq}")

    # Representación gráfica
    graficar_limite_divergente(
        f             = f,
        a             = a,
        resultado_der = res_der,
        resultado_izq = res_izq,
        titulo        = r"Análisis de divergencia de $f(x) = 1/x$ en $x = 0$",
        nombre_funcion= r"$f(x) = 1/x$",
        margen        = 2.0,
        y_lim         = (-20, 20),
    )
