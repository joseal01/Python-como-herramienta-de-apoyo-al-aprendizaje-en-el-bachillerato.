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
# Algoritmo 1: Construcción de una partición
# =============================================================================

def particion(a, b, N):
    """
    Construye una partición uniforme del intervalo [a, b] en N subintervalos,
    siguiendo el pseudocódigo del Algoritmo 1.

    Parámetros
    ----------
    a : extremo izquierdo del intervalo (x_1 en el pseudocódigo)
    b : extremo derecho del intervalo   (x_2 en el pseudocódigo)
    N : número de subintervalos

    Devuelve
    --------
    P : lista de N+1 puntos p_1, p_2, ..., p_{N+1} que forman la partición
    """

    # Paso 2: calcular la amplitud común h = (x_2 - x_1) / N
    h = (b - a) / N

    # Pasos 3-4: construir y almacenar la partición
    # P = (x_1, x_1+h, x_1+2h, ..., x_1+(N-1)h, x_2)
    P = []
    for i in range(N + 1):
        P.append(a + i * h)

    return P


# =============================================================================
# Algoritmo 2: Área de una partición
# =============================================================================

def area_rect(base, altura):
    """
    Calcula el área de un rectángulo.
    Corresponde al Paso 3c del Algoritmo 2: A_i = h_i * b_i.

    Parámetros
    ----------
    base   : b_i = p_{i+1} - p_i  (anchura del subintervalo)
    altura : h_i = f(p_i)          (valor de la función en el extremo izquierdo)

    Devuelve
    --------
    Área del rectángulo i-ésimo
    """
    return base * altura


def area_particion(f, P):
    """
    Calcula la aproximación del área bajo la curva f mediante la suma
    de las áreas de los rectángulos definidos por la partición P,
    siguiendo el pseudocódigo del Algoritmo 2.

    Parámetros
    ----------
    f : función a integrar (Paso 1)
    P : partición del intervalo, lista de N+1 puntos

    Devuelve
    --------
    S : aproximación del área bajo la curva (Paso 4)
    """

    N = len(P)   # número de puntos = N_subintervalos + 1

    # Paso 2: inicializar el acumulador S = 0
    S = 0

    # Paso 3: bucle sobre los N subintervalos
    for i in range(N - 1):

        # Paso 3a: base del rectángulo i-ésimo: b_i = p_{i+1} - p_i
        base_i = P[i + 1] - P[i]

        # Paso 3b: altura del rectángulo i-ésimo: h_i = f(p_i)
        altura_i = f(P[i])

        # Pasos 3c-3d: calcular A_i y acumular S = S + A_i
        S = S + area_rect(base_i, altura_i)

    # Paso 4: devolver S como aproximación del área
    return S


# =============================================================================
# Algoritmo 3: Cálculo adaptativo del área bajo una curva
# =============================================================================

def calcular_area(f, a, b, N_0=10, tau=1e-6, max_iter=20):
    """
    Aproxima el área bajo la curva f en [a, b] refinando progresivamente
    la partición hasta que la diferencia entre aproximaciones sucesivas
    sea menor que la tolerancia tau, siguiendo el Algoritmo 3.

    Parámetros
    ----------
    f        : función a integrar
    a        : extremo izquierdo del intervalo
    b        : extremo derecho del intervalo
    N_0      : número inicial de subintervalos (Paso 1)
    tau      : tolerancia de convergencia (Paso 1)
    max_iter : número máximo de iteraciones

    Devuelve
    --------
    S_j      : aproximación final del área
    N_j      : número de subintervalos usado en la iteración final
    historial: lista con la información de cada iteración
    """

    historial = []
    S_prev    = None
    N_j       = N_0

    # Paso 2: bucle de iteraciones j = 0, 1, 2, ...
    for j in range(max_iter):

        # Paso 2a: construir la partición con N_j subintervalos
        P = particion(a, b, N_j)

        # Paso 2b: calcular la aproximación S_j
        S_j = area_particion(f, P)

        info = {
            "iteracion": j,
            "N_j":       N_j,
            "S_j":       S_j,
        }

        # Paso 2c: primera iteración -> pasar a N_1 = 10 * N_0 sin comparar
        if j == 0:
            info["decision"] = (
                f"Primera iteración, S_0 = {S_j:.8f}  ->  N_1 = 10 * N_0"
            )
            historial.append(info)
            S_prev = S_j
            N_j    = 10 * N_j
            continue

        # Paso 2d: iteraciones siguientes -> comparar con la anterior
        diferencia = abs(S_j - S_prev)
        info["diferencia"] = diferencia

        if diferencia < tau:
            # Convergencia alcanzada: detener el algoritmo
            info["decision"] = (
                f"|S_j - S_{{j-1}}| = {diferencia:.3e} < tau  ->  converge"
            )
            historial.append(info)
            break
        else:
            # No converge: aumentar N_{j+1} = 10 * N_j
            info["decision"] = (
                f"|S_j - S_{{j-1}}| = {diferencia:.3e} >= tau  ->  N_{{j+1}} = 10 * N_j"
            )
            historial.append(info)
            S_prev = S_j
            N_j    = 10 * N_j

    return S_j, N_j, historial


# =============================================================================
# Representación gráfica
# =============================================================================

def graficar_funcion(f, a_plot, b_plot, a_int, b_int, nombre_funcion="f(x)"):
    """
    Representa f(x) en [a_plot, b_plot] y sombrea el área de integración
    en [a_int, b_int], reproduciendo la primera figura del código original.
    """

    x      = np.linspace(a_plot, b_plot, 1000)
    x_area = np.linspace(a_int,  b_int,  1000)

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(x, f(x), color="steelblue", lw=2, label=nombre_funcion)
    ax.fill_between(x_area, f(x_area),
                    color="cyan", alpha=0.5,
                    edgecolor="tomato", linewidth=1,
                    label=f"Área en $[{a_int}, {b_int}]$")

    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlim(a_plot, b_plot)
    ax.set_xlabel("$x$", fontsize=12)
    ax.set_ylabel("$f(x)$", fontsize=12)
    ax.set_title(f"Función {nombre_funcion} y área de integración", fontsize=13)
    ax.legend(fontsize=11)

    plt.tight_layout()
    plt.savefig("funcion_integral.pdf", bbox_inches="tight")
    plt.show()


def graficar_rectangulos(f, P, a_plot, b_plot, nombre_funcion="f(x)"):
    """
    Representa f(x) y los rectángulos de la partición P,
    reproduciendo exactamente el estilo del código original
    (fill_between por subintervalo, color cyan, borde tomato).

    Parámetros
    ----------
    f        : función a graficar
    P        : partición (lista de puntos)
    a_plot   : extremo izquierdo del rango de la gráfica
    b_plot   : extremo derecho del rango de la gráfica
    """

    N = len(P) - 1   # número de subintervalos

    x = np.linspace(a_plot, b_plot, 1000)

    fig, ax = plt.subplots(figsize=(8, 5))

    # Curva de la función
    ax.plot(x, f(x), color="steelblue", lw=2, label=nombre_funcion, zorder=3)

    # Rectángulos: un fill_between por subintervalo (igual que el original)
    for i in range(N):
        ax.fill_between(
            [P[i], P[i + 1]],          # rango x del rectángulo
            [f(P[i]), f(P[i])],         # altura constante = f(p_i)
            color="cyan", alpha=0.5,
            edgecolor="tomato", linewidth=2,
        )

    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlim(a_plot, b_plot)
    ax.set_xlabel("$x$", fontsize=12)
    ax.set_ylabel("$f(x)$", fontsize=12)
    ax.set_title(f"Aproximación con $N = {N}$ rectángulos — área $\\approx$ "
                 f"{area_particion(f, P):.5f}", fontsize=12)
    ax.legend(fontsize=11)

    plt.tight_layout()
    plt.savefig(f"{N}_puntos.pdf", bbox_inches="tight")
    plt.show()


# =============================================================================
# Ejecución
# =============================================================================

if __name__ == "__main__":

    # Paso 1 (Algoritmo 2): definir la función a integrar
    f = lambda x: (x - 2) * (x + 2) * (x - 5)

    # Intervalo de graficado y de integración
    a_plot, b_plot = -2.5, 5.0
    a_int,  b_int  = -2.0, 2.0

    # -------------------------------------------------------------------------
    # Figura 1: función y área sombreada
    # -------------------------------------------------------------------------
    graficar_funcion(
        f             = f,
        a_plot        = a_plot,
        b_plot        = b_plot,
        a_int         = a_int,
        b_int         = b_int,
        nombre_funcion= r"$f(x) = (x-2)(x+2)(x-5)$",
    )

    # -------------------------------------------------------------------------
    # Figuras 2-4: aproximación con N = 10, 25 y 50 rectángulos
    # -------------------------------------------------------------------------
    for N in [10, 25, 50]:
        P = particion(a_int, b_int, N)
        graficar_rectangulos(
            f             = f,
            P             = P,
            a_plot        = a_plot,
            b_plot        = b_plot,
            nombre_funcion= r"$f(x) = (x-2)(x+2)(x-5)$",
        )

    # -------------------------------------------------------------------------
    # Algoritmo 3: cálculo adaptativo de la integral
    # -------------------------------------------------------------------------
    print("Cálculo adaptativo del área bajo la curva")
    print("=" * 55)
    print(f"Función   : f(x) = (x-2)(x+2)(x-5)")
    print(f"Intervalo : [{a_int}, {b_int}]")
    valor_real = 160 / 3  # integral de (x-2)(x+2)(x-5) en [-2,2] = 160/3
    print(f"Valor real: {valor_real:.8f}")
    print()

    # Paso 1: parámetros iniciales
    N_0 = 10
    tau = 1e-6

    S_final, N_final, historial = calcular_area(
        f       = f,
        a       = a_int,
        b       = b_int,
        N_0     = N_0,
        tau     = tau,
    )

    # Mostrar historial de iteraciones
    for it in historial:
        print(f"Iteración j={it['iteracion']}  |  N_j = {it['N_j']:>8}  |  "
              f"S_j = {it['S_j']:.8f}  |  {it['decision']}")

    print()
    print(f"Aproximación final : S = {S_final:.8f}")
    print(f"Subintervalos usados: N = {N_final}")
    print(f"Valor real          :   {valor_real:.8f}")
    print(f"Error               :   {abs(S_final - valor_real):.3e}")
