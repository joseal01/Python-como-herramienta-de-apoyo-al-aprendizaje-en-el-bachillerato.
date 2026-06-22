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
# Algoritmo: Monty Hall
# =============================================================================

def monty_hall(N, cambiar=True, semilla=None):
    """
    Simula el problema de Monty Hall siguiendo el pseudocódigo del trabajo.

    Parámetros
    ----------
    N       : número de simulaciones (Paso 1)
    cambiar : True  -> estrategia de cambiar de puerta  (Paso 2)
              False -> estrategia de mantener la puerta (Paso 2)
    semilla : semilla para el generador aleatorio (reproducibilidad)

    Devuelve
    --------
    p_CP        : probabilidad estimada de ganar cambiando (Paso 5)
    p_MP        : probabilidad estimada de ganar manteniendo (Paso 6)
    victorias   : array con victorias acumuladas tras cada simulación
    """

    if semilla is not None:
        np.random.seed(semilla)

    puertas = np.array([1, 2, 3])

    # Paso 3: inicializar contador de victorias
    V_CP = 0

    # Array para guardar la frecuencia relativa acumulada en cada paso
    victorias = np.zeros(N)

    for i in range(N):

        # Paso 4a: seleccionar la puerta con el premio
        puerta_premio = np.random.choice(puertas)

        # Paso 4b: el concursante elige una puerta al azar
        eleccion = np.random.choice(puertas)

        # Paso 4c: el presentador abre una puerta sin premio,
        # distinta de la elegida por el concursante y de la del premio
        puertas_presentador = [p for p in puertas
                               if p != eleccion and p != puerta_premio]
        puerta_abierta = np.random.choice(puertas_presentador)

        # Paso 4d: aplicar la estrategia
        if cambiar:
            # Cambiar: escoger la puerta que no es la elegida ni la abierta
            puertas_restantes = [p for p in puertas
                                 if p != eleccion and p != puerta_abierta]
            eleccion_final = puertas_restantes[0]
        else:
            # Mantener: quedarse con la elección inicial
            eleccion_final = eleccion

        # Paso 4e: comprobar si el concursante gana
        if eleccion_final == puerta_premio:
            V_CP += 1

        # Guardar la frecuencia relativa acumulada hasta esta simulación
        victorias[i] = V_CP / (i + 1)

    # Paso 5: probabilidad de ganar cambiando
    p_CP = V_CP / N

    # Paso 6: probabilidad de ganar manteniendo
    p_MP = 1 - p_CP

    return p_CP, p_MP, victorias


# =============================================================================
# Representación gráfica
# =============================================================================

def graficar_monty_hall(victorias_cambiar, victorias_mantener, N):
    """
    Representa la convergencia de la frecuencia relativa de victorias
    para las dos estrategias a medida que aumenta el número de simulaciones.
    """

    simulaciones = np.arange(1, N + 1)

    fig, ax = plt.subplots()

    ax.plot(simulaciones, victorias_cambiar, color="steelblue", lw=1.5,
            label=r'$P(\mathrm{ganar\ si\ cambia}) \rightarrow \frac{2}{3}$')
    ax.plot(simulaciones, victorias_mantener, color="tomato", lw=1.5,
            label=r'$P(\mathrm{ganar\ si\ cambia}) \rightarrow \frac{2}{3}$')

    # Líneas de referencia con los valores teóricos
    ax.axhline(y=2/3, color="steelblue", linestyle="--", lw=1.2)
    ax.axhline(y=1/3, color="tomato", linestyle="--", lw=1.2)

    ax.set_xlabel("Número de partidas jugadas", fontsize=12)
    ax.set_ylabel("Probabilidad de victoria", fontsize=12)
    #ax.set_title("Problema de Monty Hall: convergencia de la frecuencia relativa", fontsize=13)
    ax.set_ylim(0, 1)
    ax.legend(fontsize=10)

    plt.tight_layout()
    plt.savefig("monty_hall.pdf", bbox_inches="tight")
    plt.show()


# =============================================================================
# Ejecución del algoritmo
# =============================================================================

if __name__ == "__main__":

    # Paso 1: número de simulaciones
    N = 1500

    # Paso 2: estrategia — simular ambas para comparar
    # Estrategia 1: cambiar de puerta
    p_CP, p_MP_derivada, victorias_cambiar = monty_hall(
        N       = N,
        cambiar = True,
        semilla = 42,
    )

    # Estrategia 2: mantener la puerta
    # (simulamos directamente para obtener su curva de convergencia)
    p_MP, _, victorias_mantener = monty_hall(
        N       = N,
        cambiar = False,
        semilla = 42,
    )

    # Mostrar resultados
    print("Problema de Monty Hall")
    print("=" * 45)
    print(f"Número de simulaciones : N = {N}")
    print()
    print("Estrategia: CAMBIAR de puerta")
    print(f"  Victorias estimadas  : p_CP = {p_CP:.4f}")
    print(f"  Valor teórico        :        {2/3:.4f}")
    print()
    print("Estrategia: MANTENER la puerta")
    print(f"  Victorias estimadas  : p_MP = {p_MP:.4f}")
    print(f"  Valor teórico        :        {1/3:.4f}")
    print()
    print(f"Verificación (p_CP + p_MP = 1): {p_CP + p_MP:.6f}")

    # Representación gráfica
    graficar_monty_hall(
        victorias_cambiar  = victorias_cambiar,
        victorias_mantener = victorias_mantener,
        N                  = N,
    )
