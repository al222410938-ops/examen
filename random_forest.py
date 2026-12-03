import joblib  # Permite guardar el modelo entrenado en un archivo
import pandas as pd  # Permite crear tablas, por ejemplo la de importancia de variables
from sklearn.model_selection import train_test_split  # Función que divide los datos en entrenamiento y prueba
from sklearn.ensemble import RandomForestClassifier  # Modelo de bosque aleatorio para clasificar
from sklearn.metrics import (  # Funciones para medir qué tan bien funciona el modelo
    accuracy_score, precision_score, recall_score, f1_score,  # Métricas de aciertos, precisión, recall y F1
    confusion_matrix, classification_report  # Matriz de confusión y reporte completo
)
from matplotlib.figure import Figure  # Clase para crear una figura de gráficas sin abrir una ventana aparte
from matplotlib.colors import LinearSegmentedColormap  # Crea un mapa de color personalizado con los colores neón
import matplotlib.patheffects as pe  # Permite agregar un contorno al texto para que se lea bien sobre cualquier color

from config import VARIABLES, SEMILLA, CARPETA_MODELOS, CARPETA_RESULTADOS, PANEL, FONDO, NEON_CYAN, NEON_ROSA, TEXTO  # Trae la configuración necesaria
from graficas import estilo  # Trae la función que aplica el tema neón a las gráficas


def entrenar_random_forest(datos, log):  # Define la función de la actividad 2; recibe los datos y la función para escribir en la consola
    """Actividad 2: entrena Random Forest. Devuelve la figura para mostrar."""  # Documentación de la función
    X = datos[VARIABLES]  # Variables de entrada: las columnas que describen cada envío
    y = datos["retraso"]  # Variable objetivo: lo que queremos predecir

    X_train, X_test, y_train, y_test = train_test_split(  # Divide los datos en partes de entrenamiento y de prueba
        X, y, test_size=0.20, random_state=SEMILLA, stratify=y  # 20 por ciento para prueba, misma semilla y misma proporción de retrasos
    )  # Termina la división
    log(f"Entrenamiento: {len(X_train):,} | Prueba: {len(X_test):,}")  # Muestra en la consola cuántos datos hay en cada parte

    modelo = RandomForestClassifier(  # Crea el modelo Random Forest con sus parámetros
        n_estimators=100,  # Número de árboles de decisión en el bosque
        max_depth=18,  # Profundidad máxima de cada árbol, para evitar que memorice los datos
        min_samples_split=10,  # Mínimo de datos necesarios para dividir un nodo
        min_samples_leaf=5,  # Mínimo de datos que debe tener cada hoja final
        class_weight="balanced",  # Da más peso a la clase menos frecuente para no ignorarla
        random_state=SEMILLA,  # Semilla para que el resultado sea reproducible
        n_jobs=-1  # Usa todos los núcleos del procesador para entrenar más rápido
    )  # Termina la configuración del modelo
    log("Entrenando modelo...")  # Avisa en la consola que empieza el entrenamiento
    modelo.fit(X_train, y_train)  # Entrena el modelo con los datos de entrenamiento
    pred = modelo.predict(X_test)  # Predice si cada envío de prueba se retrasa o no

    log("\nRESULTADOS RANDOM FOREST")  # Escribe el encabezado de resultados
    log(f"Accuracy:  {accuracy_score(y_test, pred):.4f}")  # Porcentaje total de predicciones correctas
    log(f"Precision: {precision_score(y_test, pred, zero_division=0):.4f}")  # De los que predijo como retrasados, cuántos sí lo eran
    log(f"Recall:    {recall_score(y_test, pred, zero_division=0):.4f}")  # De los que sí se retrasaron, cuántos detectó el modelo
    log(f"F1-score:  {f1_score(y_test, pred, zero_division=0):.4f}")  # Promedio entre precisión y recall
    log("\n" + classification_report(y_test, pred, zero_division=0))  # Muestra el reporte completo de métricas por clase

    matriz = confusion_matrix(y_test, pred, labels=[0, 1])  # Crea la matriz de aciertos y errores entre real y predicho
    importancias = pd.DataFrame({  # Crea una tabla con la importancia de cada variable
        "variable": VARIABLES,  # Nombre de cada variable
        "importancia": modelo.feature_importances_,  # Qué tanto influyó cada variable en las decisiones
    }).sort_values("importancia", ascending=False)  # Ordena de la más importante a la menos importante

    log("Importancia de variables:")  # Escribe el encabezado de la tabla
    log(importancias.to_string(index=False))  # Muestra la tabla de importancias sin el número de fila

    importancias.to_csv(f"{CARPETA_RESULTADOS}/importancia_variables.csv", index=False)  # Guarda la tabla de importancias en CSV
    joblib.dump(modelo, f"{CARPETA_MODELOS}/random_forest.joblib")  # Guarda el modelo entrenado para usarlo después
    log("\nModelo guardado en /modelos.")  # Avisa que el modelo se guardó

    # Figura con dos gráficas
    total = matriz.sum()  # Total de envíos en la prueba, para calcular porcentajes
    maximo = matriz.max()  # Celda con más envíos, para escalar el color

    fig = Figure(figsize=(10, 4.5), facecolor=PANEL)  # Crea una figura de 10 por 4.5 pulgadas con fondo oscuro
    ax1 = fig.add_subplot(1, 2, 1)  # Espacio izquierdo para la matriz de confusión
    ax2 = fig.add_subplot(1, 2, 2)  # Espacio derecho para la importancia de variables

    # Mapa de color que va del fondo oscuro al cian y de ahí al rosa neón
    cmap_matriz = LinearSegmentedColormap.from_list("neon_matriz", [FONDO, NEON_CYAN, NEON_ROSA])  # Crea la escala de color

    ax1.imshow(matriz, cmap=cmap_matriz, vmin=0, vmax=maximo)  # Dibuja la matriz como mapa de color con escala fija
    ax1.set_title("Matriz de confusión")  # Título de la matriz
    ax1.set_xlabel("Predicción")  # Etiqueta del eje horizontal
    ax1.set_ylabel("Valor real")  # Etiqueta del eje vertical
    ax1.set_xticks([0, 1])  # Posiciones de las categorías en el eje horizontal
    ax1.set_xticklabels(["A tiempo", "Retrasado"])  # Nombres de las categorías en el eje horizontal
    ax1.set_yticks([0, 1])  # Posiciones de las categorías en el eje vertical
    ax1.set_yticklabels(["A tiempo", "Retrasado"])  # Nombres de las categorías en el eje vertical

    # Líneas cian que separan las celdas
    ax1.set_xticks([-0.5, 0.5], minor=True)  # Marca las fronteras verticales entre celdas
    ax1.set_yticks([-0.5, 0.5], minor=True)  # Marca las fronteras horizontales entre celdas
    ax1.grid(which="minor", color=NEON_CYAN, linewidth=2)  # Dibuja las líneas cian en esas fronteras
    ax1.tick_params(which="minor", bottom=False, left=False)  # Oculta las marcas pequeñas de las fronteras

    contorno = [pe.withStroke(linewidth=3, foreground=FONDO)]  # Contorno oscuro alrededor de las letras
    for i in range(2):  # Recorre las filas de la matriz
        for j in range(2):  # Recorre las columnas de la matriz
            valor = matriz[i, j]  # Cantidad de envíos en esta celda
            porcentaje = valor / total * 100  # Porcentaje que representa esta celda del total
            ax1.text(  # Escribe el número y el porcentaje dentro de la celda
                j, i, f"{valor:,}\n({porcentaje:.1f}%)",  # Cantidad con separador de miles y porcentaje debajo
                ha="center", va="center", color="white",  # Centrado y en color blanco
                fontsize=12, fontweight="bold",  # Letra grande y en negrita
                path_effects=contorno,  # Aplica el contorno oscuro para que se lea sobre cualquier color
            )
    estilo(ax1)  # Aplica el tema neón a la matriz

    ax2.barh(importancias["variable"], importancias["importancia"], color=NEON_ROSA)  # Barras horizontales de importancia
    ax2.set_title("Importancia de variables")  # Título de la gráfica de importancia
    estilo(ax2)  # Aplica el tema neón a la gráfica de importancia

    fig.tight_layout()  # Acomoda los elementos para que no se encimen
    return fig  # Devuelve la figura para que la interfaz la muestre