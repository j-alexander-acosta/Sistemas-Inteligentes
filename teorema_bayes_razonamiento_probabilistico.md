# Teorema de Bayes y Razonamiento Probabilístico en Sistemas Inteligentes

> **Módulo:** Sistemas Inteligentes — Razonamiento Bajo Incertidumbre  
> **Tema:** Inferencia Bayesiana, Actualización de Creencias y el Problema del Falso Positivo  
> **Archivos asociados:** [bayes_reasoning.py](file:///Users/alexanderacosta/Documents/Proyectos/Sistemas%20Inteligentes/bayes_reasoning.py) | [dashboard_bayes.html](file:///Users/alexanderacosta/Documents/Proyectos/Sistemas%20Inteligentes/dashboard_bayes.html) | [context1.md](file:///Users/alexanderacosta/Documents/Proyectos/Sistemas%20Inteligentes/contexto/context1.md)

---

## 1. Introducción: Incertidumbre y Creencias en Agentes de IA

En el mundo real, los agentes inteligentes rara vez disponen de **información completa y determinista**. Sensores ruidosos, diagnósticos clínicos preliminares, modelos predictivos imprecisos y entornos estocásticos fuerzan a los sistemas de inteligencia artificial a razonar bajo **incertidumbre**.

El **razonamiento probabilístico** dota al agente de un mecanismo formal para representar su *grado subjetivo de creencia* respecto a una hipótesis $H$ o estado del mundo. Lejos de ser un estado estático, el conocimiento de un agente inteligente es **dinámico**: cada vez que el agente percibe un nuevo dato, lectura sensorial o evidencia $E$, debe sintetizarla con su conocimiento previo y **actualizar sus creencias**. El principio matemático rector de esta dinámica epistémica es el **Teorema de Bayes**.

---

## 2. Definición Formal del Teorema de Bayes

El Teorema de Bayes (Thomas Bayes, 1763) proporciona la regla óptima para invertir probabilidades condicionales, permitiendo transitar de la causa al efecto y viceversa.

### 2.1. Ecuación Fundamental

$$P(A \mid B) = \frac{P(B \mid A) \cdot P(A)}{P(B)}$$

En la formulación canónica de agentes de decisión, denotamos la **hipótesis** como $H$ (o la condición/enfermedad $C$) y la **evidencia** perceptiva observada como $E$ (o el resultado positivo de la prueba $+$):

$$P(H \mid E) = \frac{P(E \mid H) \cdot P(H)}{P(E)}$$

---

### 2.2. Desglose de los Cuatro Componentes Clave

| Componente | Notación Formal | Interpretación en Sistemas Inteligentes |
| :--- | :---: | :--- |
| **Probabilidad a Priori** (*Prior*) | $P(H)$ o $P(A)$ | La creencia inicial que tiene el agente sobre la veracidad de la hipótesis **antes** de observar la evidencia actual. Representa el conocimiento de fondo (frecuencia histórica, prevalencia epidemiológica o modelo de mundo base). |
| **Verosimilitud** (*Likelihood*) | $P(E \mid H)$ o $P(B \mid A)$ | La probabilidad condicional de observar la evidencia $E$ suponiendo que la hipótesis $H$ es verdadera. En diagnóstico y sensores, corresponde a la **Sensibilidad** del detector (tasa de verdaderos positivos). |
| **Evidencia Marginal** (*Marginal Likelihood*) | $P(E)$ o $P(B)$ | La probabilidad total de que se observe la evidencia $E$ bajo cualquier circunstancia (tanto si $H$ ocurre como si no). Opera como una **constante de normalización** para garantizar que las probabilidades a posteriori sumen 1. |
| **Probabilidad a Posteriori** (*Posterior*) | $P(H \mid E)$ o $P(A \mid B)$ | La creencia revisada y actualizada del agente acerca de la hipótesis $H$ **después** de haber procesado la evidencia observada $E$. Es la métrica que guía la toma de decisiones racionales del agente. |

---

### 2.3. Descomposición de la Evidencia Marginal (Ley de Probabilidad Total)

El término del denominador $P(E)$ rara vez se mide de forma directa. Dado que una hipótesis $H$ y su complemento $\neg H$ forman una partición exhaustiva y mutuamente excluyente del espacio muestral, aplicamos el **Teorema de la Probabilidad Total**:

$$P(E) = P(E \mid H) \cdot P(H) + P(E \mid \neg H) \cdot P(\neg H)$$

Sustituyendo en la ecuación bayesiana para un sistema de diagnóstico con condición $C$ y resultado de prueba $+$:

$$P(C \mid +) = \frac{P(+ \mid C) \cdot P(C)}{P(+ \mid C) \cdot P(C) + P(+ \mid \neg C) \cdot P(\neg C)}$$

Donde:
* $P(C)$: Prevalencia a priori de la condición.
* $P(\neg C) = 1 - P(C)$: Proporción de la población libre de la condición (individuos sanos).
* $P(+ \mid C)$: **Sensibilidad** de la prueba (verdaderos positivos).
* $P(+ \mid \neg C) = 1 - \text{Especificidad}$: Tasa de **falsos positivos** (probabilidad de dar positivo estando sano).

---

## 3. Caso de Estudio Clínico: El Problema del Falso Positivo

Uno de los errores más comunes en la interpretación humana de la inteligencia artificial y las pruebas diagnósticas es la **Falacia de la Tasa Base** (*Base Rate Neglect*): asumir que si un clasificador o prueba médica tiene un $99\%$ de sensibilidad, un resultado positivo implica un $99\%$ de probabilidad de estar enfermo.

### 3.1. Definición del Escenario de Tamizaje Asintomático

Consideremos un programa de tamizaje médico masivo en población asintomática para la detección temprana de una patología poco frecuente:

1. **Prevalencia a priori reducida:** $P(C) = 0.005$ ($0.5\%$ de la población padece la condición; 1 de cada 200 personas).
2. **Alta Sensibilidad:** $P(+ \mid C) = 0.99$ ($99\%$ de probabilidad de dar positivo si se tiene la patología).
3. **Especificidad realista:** $P(- \mid \neg C) = 0.95$ ($95\%$ de probabilidad de dar negativo si se está sano).
   * Por tanto, la **tasa de falsos positivos** es $P(+ \mid \neg C) = 1 - 0.95 = 0.05$ ($5\%$).

### 3.2. Pregunta de Decisión del Agente

> *"Si el sistema de IA arroja una alerta positiva ($+$), ¿cuál es la probabilidad real $P(C \mid +)$ de que el paciente efectivamente tenga la condición?"*

---

### 3.3. Cálculo Bayesiano Paso a Paso

#### Paso 1: Identificación de probabilidades elementales
* $P(C) = 0.005$
* $P(\neg C) = 1 - 0.005 = 0.995$
* $P(+ \mid C) = 0.99$
* $P(+ \mid \neg C) = 0.05$

#### Paso 2: Cálculo del numerador (Verdaderos Positivos Conjuntos)
$$P(+ \mid C) \cdot P(C) = 0.99 \times 0.005 = 0.00495$$

#### Paso 3: Cálculo de los Falsos Positivos Conjuntos
$$P(+ \mid \neg C) \cdot P(\neg C) = 0.05 \times 0.995 = 0.04975$$

#### Paso 4: Cálculo de la Evidencia Marginal $P(+)$
$$P(+) = (0.99 \times 0.005) + (0.05 \times 0.995) = 0.00495 + 0.04975 = 0.05470 \quad (5.47\%)$$

#### Paso 5: Cálculo de la Probabilidad a Posteriori (VPP)
$$P(C \mid +) = \frac{0.00495}{0.05470} \approx 0.090493 \quad \mathbf{(9.05\%)}$$

> **Conclusión Contraintuitiva pero Rigurosa:**  
> A pesar de contar con una prueba con **$99\%$ de sensibilidad**, ante una alerta positiva la probabilidad real de que el paciente tenga la enfermedad es de apenas un **$9.05\%$**. En más del $90\%$ de los casos positivos, se trata de una **falsa alarma**.

---

### 3.4. Explicación Intuitiva mediante Frecuencias Naturales

Para erradicar la intuición errónea, visualicemos una cohorte de **$100,000$ personas**:

```
                       Población Total: 100,000
                                 │
           ┌─────────────────────┴─────────────────────┐
           ▼                                           ▼
   Enfermos (0.5%): 500                       Sanos (99.5%): 99,500
           │                                           │
     ┌─────┴─────┐                               ┌─────┴─────┐
     ▼           ▼                               ▼           ▼
Prueba (+)  Prueba (-)                      Prueba (+)  Prueba (-)
 99% sens    1% FN                           5% FP       95% VN
   495           5                           4,975       94,525
 (Verdaderos Positivos)                    (Falsos Positivos)
```

1. **Total de alertas positivas generadas:** $495 \text{ (VP)} + 4,975 \text{ (FP)} = 5,470 \text{ positivos}$.
2. **De esas $5,470$ alertas positivas:** sólo $495$ provienen de personas enfermas.
3. **Cálculo directo:**
   $$\text{VPP} = \frac{495}{5,470} \approx 9.05\%$$

El volumen masivo de individuos sanos ($99,500$) genera una cantidad absoluta de falsos positivos ($4,975$) que supera en **10 veces** a los verdaderos positivos ($495$).

---

### 3.5. Ejercicio Clínico Adicional: Patología Infecciosa al 2%

> **Enunciado:**  
> *"A disease affects 2% of the population. A medical test has:*  
> *- 95% probability of detecting the disease when a person is infected.*  
> *- 10% probability of giving a positive result when a person is healthy."*

#### Parámetros:
* **Prevalencia a priori:** $P(C) = 0.02$ ($2\%$)
* **Sensibilidad:** $P(+ \mid C) = 0.95$ ($95\%$)
* **Tasa de falsos positivos:** $P(+ \mid \neg C) = 0.10$ ($10\%$) $\implies$ Especificidad $P(- \mid \neg C) = 0.90$ ($90\%$)

#### Resolución Bayesiana:
1. **Verdaderos Positivos Conjuntos:**
   $$P(+ \mid C) \cdot P(C) = 0.95 \times 0.02 = 0.0190$$
2. **Falsos Positivos Conjuntos:**
   $$P(+ \mid \neg C) \cdot P(\neg C) = 0.10 \times (1 - 0.02) = 0.10 \times 0.98 = 0.0980$$
3. **Evidencia Marginal Total $P(+)$:**
   $$P(+) = 0.0190 + 0.0980 = 0.1170 \quad (11.7\%)$$
4. **Probabilidad a Posteriori (VPP):**
   $$P(C \mid +) = \frac{0.0190}{0.1170} \approx 0.16239 \quad \mathbf{(16.24\%)}$$

#### Desglose en Cohorte de 100,000 Personas:
* $2,000$ personas infectadas: $1,900$ dan positivo (VP) y $100$ dan falso negativo (FN).
* $98,000$ personas sanas: $9,800$ dan falso positivo (FP) y $88,200$ dan verdadero negativo (VN).
* Total de alertas positivas: $1,900 + 9,800 = 11,700$.
* **Probabilidad real:** $\frac{1,900}{11,700} \approx \mathbf{16.24\%}$.

---

## 4. Implementación en Python

El módulo [bayes_reasoning.py](file:///Users/alexanderacosta/Documents/Proyectos/Sistemas%20Inteligentes/bayes_reasoning.py) encapsula la inferencia bayesiana con tipado estático, validaciones estrictas y modelado por frecuencias naturales.

```python
from typing import Dict, Any

def calcular_vpp_bayes(
    prevalencia: float,
    sensibilidad: float,
    especificidad: float,
    poblacion_total: int = 100_000
) -> Dict[str, Any]:
    """
    Calcula la probabilidad a posteriori P(Condición | Positivo) mediante el Teorema de Bayes.

    Parámetros:
    -----------
    prevalencia : float
        Probabilidad a priori P(C) de poseer la condición. Intervalo [0.0, 1.0].
    sensibilidad : float
        Tasa de verdaderos positivos P(+|C). Intervalo [0.0, 1.0].
    especificidad : float
        Tasa de verdaderos negativos P(-|¬C). Intervalo [0.0, 1.0].
    poblacion_total : int, opcional
        Tamaño de cohorte para el desglose en frecuencias naturales (def: 100,000).

    Retorna:
    --------
    Dict[str, Any]:
        Diccionario estructurado con el VPP (posterior), VPN, evidencia y desglose cohorte.
    """
    # 1. Validación de rangos probabilísticos
    for nombre, valor in [("prevalencia", prevalencia), 
                          ("sensibilidad", sensibilidad), 
                          ("especificidad", especificidad)]:
        if not (0.0 <= valor <= 1.0):
            raise ValueError(f"El parámetro '{nombre}'={valor} debe estar en [0.0, 1.0].")

    # 2. Desglose de componentes
    p_c = prevalencia
    p_no_c = 1.0 - prevalencia
    p_pos_dado_c = sensibilidad
    p_pos_dado_no_c = 1.0 - especificidad  # Tasa de falsos positivos

    # 3. Teorema de la probabilidad total (Evidencia P(+))
    p_vp = p_pos_dado_c * p_c
    p_fp = p_pos_dado_no_c * p_no_c
    p_evidencia_pos = p_vp + p_fp

    # 4. Probabilidad a posteriori (VPP)
    vpp = (p_vp / p_evidencia_pos) if p_evidencia_pos > 0 else 0.0

    # 5. Modelado sobre cohorte
    n_enfermos = round(poblacion_total * p_c)
    n_sanos = poblacion_total - n_enfermos
    vp = round(n_enfermos * p_pos_dado_c)
    fp = round(n_sanos * p_pos_dado_no_c)
    total_pos = vp + fp

    return {
        "vpp": vpp,
        "evidencia_positiva": p_evidencia_pos,
        "tasa_falsos_positivos": p_pos_dado_no_c,
        "frecuencias_naturales": {
            "cohorte": poblacion_total,
            "verdaderos_positivos": vp,
            "falsos_positivos": fp,
            "total_alertas_positivas": total_pos,
            "vpp_empirico": (vp / total_pos) if total_pos > 0 else 0.0
        }
    }
```

---

## 5. Interfaz Interactiva y Comparación de Escenarios

Para permitir la experimentación activa de los usuarios, se diseñó e implementó la aplicación interactiva web [dashboard_bayes.html](file:///Users/alexanderacosta/Documents/Proyectos/Sistemas%20Inteligentes/dashboard_bayes.html).

### 5.1. Requerimientos de la Interfaz Interactiva

1. **Controles de Entrada (Sliders de Precisión):**
   * **Prevalencia a Priori ($P(C)$):** Rango de $0.01\%$ a $50.0\%$ con paso fino para capturar enfermedades raras y patologías epidémicas.
   * **Sensibilidad ($P(+ \mid C)$):** Rango de $70.0\%$ a $100.0\%$.
   * **Especificidad ($P(- \mid \neg C)$):** Rango de $70.0\%$ a $100.0\%$, permitiendo ver el impacto directo de reducir la tasa de falsos positivos.

2. **Gráficas Manipulables Dinámicas:**
   * **Curva de Actualización Bayesiana ($VPP$ vs. Prevalencia):** Curva sigmoidea que ilustra cómo varía la probabilidad a posteriori conforme se modifica la prevalencia de fondo de $0\%$ a $50\%$. Los puntos de operación de los escenarios activos se grafican de forma superpuesta.
   * **Gráfica de Barras Superpuestas:** Contraste simultáneo de la creencia inicial ($P(C)$), la evidencia marginal ($P(+)$), la probabilidad a posteriori ($VPP$) y el valor predictivo negativo ($VPN$).

3. **Matriz de Confusión y Cohorte en Tiempo Real:**
   * Desglose numérico interactivo de Verdaderos Positivos (VP), Falsos Positivos (FP), Verdaderos Negativos (VN) y Falsos Negativos (FN) recalculado al vuelo para una cohorte base de $100,000$ pacientes.

---

### 5.2. Comparación de Escenarios Simultáneos

La clave pedagógica del razonamiento probabilístico radica en contrastar dos poblaciones con la **misma prueba diagnóstica** pero con **distintas probabilidades a priori**:

| Parámetro / Métrica | Escenario 1: Población General (Bajo Riesgo) | Escenario 2: Grupo de Alto Riesgo (Sintomático) | Impacto Inferencia |
| :--- | :---: | :---: | :--- |
| **Población Objetivo** | Tamizaje rutinario asintomático | Pacientes con síntomas o factores genéticos | Contexto clínico previo |
| **Prevalencia a Priori $P(C)$** | **$0.50\%$** ($0.005$) | **$15.00\%$** ($0.150$) | **$\times 30$** mayor en Escenario 2 |
| **Sensibilidad $P(+ \mid C)$** | $99.00\%$ | $99.00\%$ | Misma prueba |
| **Especificidad $P(- \mid \neg C)$** | $95.00\%$ ($5\%$ falsos positivos) | $95.00\%$ ($5\%$ falsos positivos) | Misma prueba |
| **Evidencia Marginal $P(+)$** | $5.47\%$ | $19.10\%$ | Mayor tasa de positivos totales |
| **Verdaderos Positivos (en 100k)**| $495$ | $14,850$ | Crecimiento proporcional al prior |
| **Falsos Positivos (en 100k)** | $4,975$ | $4,250$ | Ligeramente menor en Escenario 2 |
| **PROBABILIDAD A POSTERIORI (VPP)** | **$9.05\%$** | **$77.75\%$** | **De casi 1 de cada 11 a casi 4 de cada 5** |

> **Lección para el Diseño de Sistemas de IA:**  
> Un clasificador no opera en el vacío. La fiabilidad del veredicto de un agente inteligente depende críticamente del entorno y la distribución a priori del dominio. El despliegue de sistemas de IA en poblaciones de baja prevalencia exige umbrales de especificidad extremadamente altos para evitar la saturación por falsas alarmas.

---

## 6. Instrucciones de Ejecución

1. **Ejecución del script analítico en terminal:**
   ```bash
   python3 bayes_reasoning.py
   ```
2. **Visualización del Dashboard Interactivo:**
   * Abrir el archivo [dashboard_bayes.html](file:///Users/alexanderacosta/Documents/Proyectos/Sistemas%20Inteligentes/dashboard_bayes.html) en cualquier navegador web moderno (Google Chrome, Firefox, Safari o Edge).
   * Mover los deslizadores para ver la actualización inmediata de las curvas no lineales y las barras de contraste.
