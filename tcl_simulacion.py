import numpy as np
import scipy.stats as stats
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
# Algoritmo: Simulación del Teorema Central del Límite (TCL)
# =============================================================================

def generar_medias_muestrales(tipo_variable, N, M, params):
    """
    Genera el conjunto M de medias muestrales para un tamaño muestral N dado,
    siguiendo los Pasos 4 y 5 del pseudocódigo.

    Parámetros
    ----------
    tipo_variable : tipo de variable aleatoria a muestrear.
                    'moneda'  -> variable dicotómica con valores {-1, +1}
                    'normal'  -> variable con distribución normal
    N             : tamaño de cada muestra (Paso 2)
    M             : número de repeticiones, es decir, número de medias
                    muestrales que se generarán (Paso 3)
    params        : diccionario con los parámetros de la distribución:
                    - 'moneda' : no requiere parámetros adicionales
                    - 'normal' : {'mu': media, 'sigma': desviación típica}

    Devuelve
    --------
    M_conjunto : array de longitud M con las medias muestrales (Paso 4)
    """

    # Paso 4: inicializar el conjunto vacío M = {}
    M_conjunto = []

    # Paso 5: bucle sobre las M repeticiones
    for j in range(M):

        # Paso 5a: generar una muestra de tamaño N según el tipo de variable
        if tipo_variable == "moneda":
            # Variable dicotómica: toma valores -1 o +1 con igual probabilidad
            muestra = np.random.choice([-1, 1], size=N)
        elif tipo_variable == "normal":
            # Variable normal con media mu y desviación típica sigma
            muestra = np.random.normal(
                loc=params["mu"], scale=params["sigma"], size=N
            )

        # Paso 5b: calcular la media muestral x̄_N^(j) = (1/N) * sum(x_i)
        media_muestral = np.mean(muestra)

        # Paso 5c: añadir la media muestral al conjunto M
        M_conjunto.append(media_muestral)

    return np.array(M_conjunto)


# =============================================================================
# Representación gráfica (Pasos 6 y 7)
# =============================================================================

def graficar_tcl_moneda(datos_medias, N, M, mu_teorica, var_teorica):
    """
    Paso 6-7: construye el histograma de las medias muestrales y lo compara
    con la distribución normal teórica límite para el caso de la moneda.

    Según el TCL, para la variable dicotómica {-1, +1} con media 0 y
    varianza 1, la distribución de la media muestral converge a
    N(0, 1/N) cuando M -> infinito.

    Parámetros
    ----------
    datos_medias : array con las M medias muestrales generadas
    N            : tamaño muestral usado en la simulación
    M            : número de repeticiones
    mu_teorica   : media teórica de la distribución límite
    var_teorica  : varianza teórica de la variable original
    """

    # Desviación típica teórica de la media muestral: sigma / sqrt(N)
    sigma_muestral_teorica = np.sqrt(var_teorica / N)

    # Eje x centrado en mu_teorica con rango de ±4 desviaciones típicas
    x_eje = np.linspace(
        mu_teorica - 4 * sigma_muestral_teorica,
        mu_teorica + 4 * sigma_muestral_teorica,
        300,
    )

    # Densidad normal teórica límite N(0, 1/N)
    pdf_teorica = stats.norm.pdf(x_eje, loc=mu_teorica,
                                 scale=sigma_muestral_teorica)

    fig, ax = plt.subplots(figsize=(7, 4))

    # Paso 6: histograma de las medias muestrales
    ax.hist(
        datos_medias,
        bins=40,
        density=True,           # normalizar para comparar con la densidad
        alpha=0.5,
        color="turquoise",
        edgecolor="white",
        label=f"Medias muestrales ($M = {M}$)",
    )

    # Paso 7: curva de la distribución normal teórica límite
    ax.plot(
        x_eje, pdf_teorica,
        color="darkcyan", lw=2,
        label=rf"Distribución teórica $\mathcal{{N}}(0,\,1/{N})$",
    )

    ax.set_xlabel(r"Valores de $\bar{x}_N$", fontsize=12)
    ax.set_ylabel("Densidad", fontsize=12)
    ax.set_title(
        rf"TCL — Variable dicotómica $\{{-1,+1\}}$, $N = {N}$",
        fontsize=12
    )
    ax.legend(fontsize=10)

    plt.tight_layout()
    plt.savefig(f"tcl_moneda_N{N}.pdf", bbox_inches="tight")
    plt.show()


def graficar_tcl_normal(datos_medias, N, M, mu_teorica, sigma_original):
    """
    Paso 6-7: construye el histograma de las medias muestrales y lo compara
    con la distribución normal teórica límite para el caso de la normal.

    Incluye además la curva de la población original como referencia visual
    para mostrar el estrechamiento progresivo de la distribución de medias.

    Según el TCL, si X ~ N(mu, sigma²), entonces la media muestral
    converge a N(mu, sigma²/N).

    Parámetros
    ----------
    datos_medias   : array con las M medias muestrales generadas
    N              : tamaño muestral usado en la simulación
    M              : número de repeticiones
    mu_teorica     : media teórica de la distribución (y de sus medias)
    sigma_original : desviación típica de la variable original
    """

    var_teorica = sigma_original ** 2

    # Desviación típica teórica de la media muestral: sigma / sqrt(N)
    sigma_muestral_teorica = np.sqrt(var_teorica / N)

    # Eje x fijo usando la escala de la población original,
    # para que el estrechamiento sea visualmente comparable entre valores de N
    x_eje = np.linspace(
        mu_teorica - 3.5 * sigma_original,
        mu_teorica + 3.5 * sigma_original,
        500,
    )

    # Densidad normal teórica límite N(mu, sigma²/N)
    pdf_teorica = stats.norm.pdf(x_eje, loc=mu_teorica,
                                 scale=sigma_muestral_teorica)

    # Densidad de la población original N(mu, sigma²), como referencia
    pdf_original = stats.norm.pdf(x_eje, loc=mu_teorica,
                                  scale=sigma_original)

    fig, ax = plt.subplots(figsize=(7, 4))

    # Paso 6: histograma de las medias muestrales
    ax.hist(
        datos_medias,
        bins=40,
        density=True,
        alpha=0.5,
        color="coral",
        edgecolor="white",
        label=f"Medias muestrales ($M = {M}$)",
    )

    # Paso 7: curva de la distribución normal teórica límite
    ax.plot(
        x_eje, pdf_teorica,
        color="red", lw=2,
        label=(rf"Distribución de medias "
               rf"$\mathcal{{N}}(0,\,{int(var_teorica)}/{N})$"),
    )

    # Curva de la población original como referencia visual
    ax.plot(
        x_eje, pdf_original,
        color="blue", lw=2, linestyle="--",
        label=rf"Población original $\mathcal{{N}}(0,\,{int(var_teorica)})$",
    )

    ax.set_xlabel(r"Valores de $\bar{x}_N$", fontsize=12)
    ax.set_ylabel("Densidad", fontsize=12)
    ax.set_title(
        rf"TCL — Variable normal $\mathcal{{N}}(0,{int(var_teorica)})$, $N = {N}$",
        fontsize=12
    )

    # Fijar los límites del eje x en la escala de la población original
    # y el eje y ajustado al máximo de la curva teórica de medias
    ax.set_xlim(mu_teorica - 3 * sigma_original,
                mu_teorica + 3 * sigma_original)
    ax.set_ylim(0, max(pdf_teorica) * 1.1)

    ax.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig(f"tcl_normal_N{N}.pdf", bbox_inches="tight")
    plt.show()


# =============================================================================
# Ejecución del algoritmo
# =============================================================================

if __name__ == "__main__":

    # -------------------------------------------------------------------------
    # Parámetros globales de la simulación
    # -------------------------------------------------------------------------

    # Paso 3: número de repeticiones M (número de medias muestrales a generar)
    M = 5000

    # Paso 2: lista de tamaños muestrales N que se van a estudiar.
    # Se simula para varios valores de N para mostrar la convergencia progresiva.
    casos_moneda = [50, 250, 500]
    casos_normal = [5, 10, 25]

    # =========================================================================
    # CASO 1: Variable dicotómica {-1, +1} (modelo de la moneda)
    # =========================================================================

    # Paso 1: variable aleatoria X ~ Uniforme({-1, +1})
    # Media teórica: mu = 0,  Varianza teórica: sigma² = 1
    params_moneda = {}
    mu_moneda  = 0
    var_moneda = 1

    print("=" * 55)
    print("CASO 1: Variable dicotómica {-1, +1}")
    print("=" * 55)

    for N in casos_moneda:

        # Pasos 4-5: generar las M medias muestrales
        datos_medias = generar_medias_muestrales(
            tipo_variable = "moneda",
            N             = N,
            M             = M,
            params        = params_moneda,
        )

        # Mostrar estadísticos básicos
        print(f"\nN = {N}")
        print(f"  Media muestral observada : {np.mean(datos_medias):.5f}"
              f"  (teórica: {mu_moneda})")
        print(f"  Varianza muestral observ.: {np.var(datos_medias):.5f}"
              f"  (teórica: {var_moneda/N:.5f})")

        # Pasos 6-7: histograma y comparación con la normal teórica
        graficar_tcl_moneda(
            datos_medias = datos_medias,
            N            = N,
            M            = M,
            mu_teorica   = mu_moneda,
            var_teorica  = var_moneda,
        )

    # =========================================================================
    # CASO 2: Variable normal N(0, 25)
    # =========================================================================

    # Paso 1: variable aleatoria X ~ N(0, 25)
    # Media teórica: mu = 0,  Varianza teórica: sigma² = 25
    params_normal  = {"mu": 0, "sigma": 5}
    mu_normal      = params_normal["mu"]
    sigma_normal   = params_normal["sigma"]

    print("\n" + "=" * 55)
    print("CASO 2: Variable normal N(0, 25)")
    print("=" * 55)

    for N in casos_normal:

        # Pasos 4-5: generar las M medias muestrales
        datos_medias = generar_medias_muestrales(
            tipo_variable = "normal",
            N             = N,
            M             = M,
            params        = params_normal,
        )

        # Mostrar estadísticos básicos
        print(f"\nN = {N}")
        print(f"  Media muestral observada : {np.mean(datos_medias):.5f}"
              f"  (teórica: {mu_normal})")
        print(f"  Varianza muestral observ.: {np.var(datos_medias):.5f}"
              f"  (teórica: {sigma_normal**2/N:.5f})")

        # Pasos 6-7: histograma y comparación con la normal teórica
        graficar_tcl_normal(
            datos_medias   = datos_medias,
            N              = N,
            M              = M,
            mu_teorica     = mu_normal,
            sigma_original = sigma_normal,
        )
