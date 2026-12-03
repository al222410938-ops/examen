import numpy as np  # Biblioteca para cálculos numéricos y números aleatorios
import pandas as pd  # Biblioteca para trabajar con tablas (DataFrame)
from config import TOTAL_ENVIOS, SEMILLA, CARPETA_DATOS  # Trae los valores de configuración que necesita este archivo


def generar_datos():  # Define la función de la actividad 1
    """Actividad 1: genera el conjunto de envíos y lo guarda en CSV."""  # Documentación: explica qué hace la función
    np.random.seed(SEMILLA)  # Fija la semilla para que los números aleatorios sean reproducibles
    n = TOTAL_ENVIOS  # Guarda el número de envíos en una variable corta

    distancia_km = np.random.uniform(1, 1500, n)  # Crea n distancias aleatorias entre 1 y 1500 km
    peso_kg = np.random.uniform(0.1, 40, n)  # Crea n pesos aleatorios entre 0.1 y 40 kg
    trafico = np.random.randint(1, 11, n)  # Crea n niveles de tráfico enteros entre 1 y 10
    preparacion_horas = np.random.uniform(0.1, 12, n)  # Crea n tiempos de preparación entre 0.1 y 12 horas
    paquetes = np.random.randint(1, 21, n)  # Crea n cantidades de paquetes enteras entre 1 y 20

    puntuacion = (  # Inicia el cálculo de la puntuación de riesgo de cada envío
        -3.8  # Valor base de la fórmula
        + 0.85 * (distancia_km / 100)  # Entre más lejos, más riesgo de retraso
        + 0.32 * (trafico - 5)  # Más tráfico aumenta el riesgo (5 es el punto de referencia)
        + 0.55 * (preparacion_horas - 2)  # Más tiempo de preparación aumenta el riesgo (2 horas de referencia)
        + 0.08 * ((peso_kg - 20) / 5)  # Un peso mayor a 20 kg aumenta un poco el riesgo
        + 0.18 * (paquetes - 2)  # Más paquetes aumenta el riesgo (2 paquetes de referencia)
    )  # Termina la fórmula de la puntuación
    probabilidad = 1 / (1 + np.exp(-puntuacion))  # Convierte la puntuación en un valor entre 0 y 1 (función sigmoide)
    retraso = (np.random.random(n) < probabilidad).astype(int)  # Sortea cada envío: 1 si se retrasa, 0 si llega a tiempo

    datos = pd.DataFrame({  # Crea una tabla con todas las columnas
        "distancia_km": distancia_km,  # Columna de distancia
        "peso_kg": peso_kg,  # Columna de peso
        "trafico": trafico,  # Columna de tráfico
        "preparacion_horas": preparacion_horas,  # Columna de tiempo de preparación
        "paquetes": paquetes,  # Columna de número de paquetes
        "retraso": retraso,  # Columna objetivo: 1 = retrasado, 0 = a tiempo
    })  # Termina la creación de la tabla

    datos.to_csv(f"{CARPETA_DATOS}/envios_logistica.csv", index=False)  # Guarda la tabla en un CSV sin el número de fila
    return datos  # Devuelve la tabla para que otros archivos la usen