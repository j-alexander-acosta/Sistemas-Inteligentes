"""
Módulo de Razonamiento Bayesiano y Diagnóstico Clínico
Sistemas Inteligentes - Actualización de Creencias bajo Incertidumbre

Este módulo proporciona funciones para calcular la probabilidad a posteriori
(Valor Predictivo Positivo - VPP) aplicando el Teorema de Bayes a partir de:
- Prevalencia P(C): Probabilidad a priori de poseer la condición.
- Sensibilidad P(+|C): Tasa de verdaderos positivos (Verosimilitud).
- Especificidad P(-|¬C): Tasa de verdaderos negativos.
"""

from typing import Dict, Any, Tuple


def calcular_vpp_bayes(
    prevalencia: float,
    sensibilidad: float,
    especificidad: float,
    poblacion_total: int = 100_000
) -> Dict[str, Any]:
    """
    Calcula la probabilidad a posteriori P(Condición | Alerta Positiva) y el
    desglose probabilístico completo usando el Teorema de Bayes y Frecuencias Naturales.

    Parámetros:
    -----------
    prevalencia : float
        Probabilidad a priori de tener la condición, P(C). Valor en el rango [0.0, 1.0].
    sensibilidad : float
        Tasa de verdaderos positivos P(+|C), es decir, la probabilidad de que la
        prueba sea positiva dado que el sujeto tiene la condición. Rango [0.0, 1.0].
    especificidad : float
        Tasa de verdaderos negativos P(-|¬C), es decir, la probabilidad de que la
        prueba sea negativa dado que el sujeto está sano. Rango [0.0, 1.0].
    poblacion_total : int, opcional (por defecto 100,000)
        Tamaño de cohorte hipotética para representar el problema en frecuencias naturales.

    Retorna:
    --------
    Dict[str, Any]:
        Diccionario con métricas detalladas:
        - 'vpp' (float): Valor Predictivo Positivo P(C | +), la probabilidad a posteriori.
        - 'vpn' (float): Valor Predictivo Negativo P(¬C | -).
        - 'evidencia_positiva' (float): Probabilidad marginal de una prueba positiva P(+).
        - 'evidencia_negativa' (float): Probabilidad marginal de una prueba negativa P(-).
        - 'tasa_falsos_positivos' (float): 1.0 - especificidad = P(+|¬C).
        - 'tasa_falsos_negativos' (float): 1.0 - sensibilidad = P(-|C).
        - 'frecuencias_naturales' (dict): Desglose absoluto sobre la cohorte indicada.

    Excepciones:
    ------------
    ValueError:
        Si alguno de los parámetros de probabilidad se encuentra fuera del rango [0.0, 1.0]
        o si la probabilidad marginal de la evidencia P(+) resulta estrictamente cero.
    """
    # 1. Validación defensiva de parámetros de entrada
    metricas = {
        "prevalencia": prevalencia,
        "sensibilidad": sensibilidad,
        "especificidad": especificidad,
    }
    for nombre, valor in metricas.items():
        if not isinstance(valor, (int, float)):
            raise TypeError(f"El parámetro '{nombre}' debe ser un valor numérico.")
        if not (0.0 <= valor <= 1.0):
            raise ValueError(f"El parámetro '{nombre}'={valor} debe estar en el intervalo [0.0, 1.0].")

    if not isinstance(poblacion_total, int) or poblacion_total <= 0:
        raise ValueError("El parámetro 'poblacion_total' debe ser un entero positivo.")

    # 2. Desglose de componentes bayesianos
    p_c = prevalencia                         # P(C): A priori
    p_no_c = 1.0 - prevalencia                 # P(¬C): A priori complementario

    p_pos_dado_c = sensibilidad                # P(+|C): Verosimilitud (Sensibilidad)
    p_neg_dado_c = 1.0 - sensibilidad          # P(-|C): Tasa de falsos negativos

    p_neg_dado_no_c = especificidad            # P(-|¬C): Verosimilitud negativa (Especificidad)
    p_pos_dado_no_c = 1.0 - especificidad      # P(+|¬C): Tasa de falsos positivos

    # 3. Teorema de la Probabilidad Total (Evidencia Marginal P(+))
    # P(+) = P(+|C) * P(C) + P(+|¬C) * P(¬C)
    p_verdaderos_positivos_totales = p_pos_dado_c * p_c
    p_falsos_positivos_totales = p_pos_dado_no_c * p_no_c
    p_evidencia_pos = p_verdaderos_positivos_totales + p_falsos_positivos_totales

    # Evidencia marginal de resultado negativo P(-)
    p_verdaderos_negativos_totales = p_neg_dado_no_c * p_no_c
    p_falsos_negativos_totales = p_neg_dado_c * p_c
    p_evidencia_neg = p_verdaderos_negativos_totales + p_falsos_negativos_totales

    # 4. Cálculo de la Probabilidad a Posteriori (VPP y VPN)
    if p_evidencia_pos == 0.0:
        vpp = 0.0
    else:
        # P(C|+) = [P(+|C) * P(C)] / P(+)
        vpp = p_verdaderos_positivos_totales / p_evidencia_pos

    if p_evidencia_neg == 0.0:
        vpn = 0.0
    else:
        # P(¬C|-) = [P(-|¬C) * P(¬C)] / P(-)
        vpn = p_verdaderos_negativos_totales / p_evidencia_neg

    # 5. Modelado por Frecuencias Naturales (Cohorte)
    n_enfermos = round(poblacion_total * p_c)
    n_sanos = poblacion_total - n_enfermos

    n_verdaderos_positivos = round(n_enfermos * p_pos_dado_c)
    n_falsos_negativos = n_enfermos - n_verdaderos_positivos

    n_verdaderos_negativos = round(n_sanos * p_neg_dado_no_c)
    n_falsos_positivos = n_sanos - n_verdaderos_negativos

    n_alertas_positivas = n_verdaderos_positivos + n_falsos_positivos

    return {
        "vpp": vpp,
        "vpn": vpn,
        "evidencia_positiva": p_evidencia_pos,
        "evidencia_negativa": p_evidencia_neg,
        "tasa_falsos_positivos": p_pos_dado_no_c,
        "tasa_falsos_negativos": p_neg_dado_c,
        "frecuencias_naturales": {
            "poblacion_total": poblacion_total,
            "individuos_con_condicion": n_enfermos,
            "individuos_sanos": n_sanos,
            "verdaderos_positivos": n_verdaderos_positivos,
            "falsos_positivos": n_falsos_positivos,
            "verdaderos_negativos": n_verdaderos_negativos,
            "falsos_negativos": n_falsos_negativos,
            "total_alertas_positivas": n_alertas_positivas,
            "vpp_empirico_cohorte": (
                n_verdaderos_positivos / n_alertas_positivas
                if n_alertas_positivas > 0 else 0.0
            )
        }
    }


def comparar_escenarios(
    escenario_a: Tuple[str, float, float, float],
    escenario_b: Tuple[str, float, float, float]
) -> None:
    """
    Imprime en consola una comparativa formal entre dos escenarios poblacionales.
    Tupla de entrada: (Nombre, Prevalencia, Sensibilidad, Especificidad)
    """
    print("=" * 80)
    print("COMPARACIÓN DE ESCENARIOS DE INFERENCIA BAYESIANA")
    print("=" * 80)

    for nombre, prev, sens, espec in [escenario_a, escenario_b]:
        res = calcular_vpp_bayes(prev, sens, espec)
        fn = res["frecuencias_naturales"]
        print(f"\n[Escenario: {nombre}]")
        print(f"  - Prevalencia a priori P(C)       : {prev * 100:.3f}%")
        print(f"  - Sensibilidad P(+|C)             : {sens * 100:.2f}%")
        print(f"  - Especificidad P(-|¬C)           : {espec * 100:.2f}%")
        print(f"  - Tasa Falsos Positivos P(+|¬C)   : {res['tasa_falsos_positivos'] * 100:.2f}%")
        print(f"  - Evidencia Marginal P(+)         : {res['evidencia_positiva'] * 100:.3f}%")
        print(f"  -> PROBABILIDAD A POSTERIORI VPP  : {res['vpp'] * 100:.2f}%")
        print(f"  -> Valor Predictivo Negativo VPN  : {res['vpn'] * 100:.2f}%")
        print("  Desglose en cohorte de 100,000 personas:")
        print(f"     * Enfermos reales              : {fn['individuos_con_condicion']}")
        print(f"     * Sanos                        : {fn['individuos_sanos']}")
        print(f"     * Verdaderos Positivos (VP)    : {fn['verdaderos_positivos']}")
        print(f"     * Falsos Positivos (FP)        : {fn['falsos_positivos']}")
        print(f"     * Total de pruebas positivas   : {fn['total_alertas_positivas']}")
        print(f"     * Razón VP / (VP + FP)         : {fn['verdaderos_positivos']} / {fn['total_alertas_positivas']} = {fn['vpp_empirico_cohorte'] * 100:.2f}%")
    print("=" * 80)


if __name__ == "__main__":
    # Caso 0: Ejercicio Solicitado por el Usuario
    # "A disease affects 2% of the population. A medical test has:
    #  - 95% probability of detecting the disease when a person is infected.
    #  - 10% probability of giving a positive result when a person is healthy."
    # Prevalencia = 2% (0.02), Sensibilidad = 95% (0.95), Falsos Positivos = 10% (0.10 -> Especificidad = 90% = 0.90)
    caso_usuario = ("Ejercicio Clínico (Infección 2% - Falsos Positivos 10%)", 0.02, 0.95, 0.90)

    # Caso 1: Población de Alto Riesgo con la misma prueba
    caso_alto_riesgo = ("Población de Alto Riesgo (Prevalencia 15%)", 0.15, 0.95, 0.90)

    comparar_escenarios(caso_usuario, caso_alto_riesgo)
