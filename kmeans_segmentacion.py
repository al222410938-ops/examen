import joblib  # Permite guardar el modelo y el escalador en archivos
from sklearn.preprocessing import StandardScaler  # Herramienta que pone todas las variables en una escala parecida
from sklearn.cluster import KMeans  # Algoritmo que agrupa datos en clusters
from matplotlib.figure import Figure  # Clase para crear la figura de la gráfica

from config import VARIABLES, SEMILLA, CARPETA_MODELOS, CARPETA_RESULTADOS, PANEL, NEON_CYAN, NEON_ROSA, NEON_VERDE, TEXTO  # Trae la configuración necesaria
from graficas import estilo  # Trae la función que aplica el tema neón


def segmentar_envios(datos, log):  # Define la función de la actividad 3; recibe los datos y la función de consola
    """Actividad 3: agrupa envíos con K-Means. Devuelve la figura para mostrar."""  # Documentación de la función
    escalador = StandardScaler()  # Crea el escalador que iguala las escalas de las variables
    X_escalado = escalador.fit_transform(datos[VARIABLES])  # Calcula el promedio y la desviación de cada variable y las transforma

    modelo = KMeans(n_clusters=3, random_state=SEMILLA, n_init=10)  # Crea K-Means con 3 grupos, semilla fija y 10 intentos
    datos["cluster"] = modelo.fit_predict(X_escalado)  # Agrupa los envíos y guarda en una nueva columna el grupo de cada uno

    log("Cantidad por cluster:")  # Escribe el encabezado de conteo
    log(datos["cluster"].value_counts().sort_index().to_string())  # Muestra cuántos envíos tiene cada grupo, ordenado por número de grupo

    perfil = datos.groupby("cluster")[VARIABLES + ["retraso"]].mean()  # Calcula el promedio de cada variable para cada grupo
    perfil["porcentaje_retrasos"] = datos.groupby("cluster")["retraso"].mean() * 100  # Calcula el porcentaje de retrasos por grupo
    log("\nPerfiles de clusters:")  # Escribe el encabezado de perfiles
    log(perfil.round(2).to_string())  # Muestra los promedios redondeados a dos decimales

    perfil.to_csv(f"{CARPETA_RESULTADOS}/perfil_clusters.csv")  # Guarda la tabla de perfiles en CSV
    datos.to_csv(f"{CARPETA_RESULTADOS}/envios_segmentados.csv", index=False)  # Guarda todos los envíos con su grupo asignado
    joblib.dump(modelo, f"{CARPETA_MODELOS}/kmeans.joblib")  # Guarda el modelo K-Means entrenado
    joblib.dump(escalador, f"{CARPETA_MODELOS}/escalador.joblib")  # Guarda el escalador para poder usarlo después con datos nuevos
    log("\nModelo K-Means y escalador guardados.")  # Avisa que todo se guardó

    muestra = datos.sample(15000, random_state=SEMILLA)  # Toma 15 000 envíos al azar para que la gráfica no se vea saturada
    colores = [NEON_CYAN, NEON_ROSA, NEON_VERDE]  # Lista de colores, uno por cada grupo

    fig = Figure(figsize=(9, 5.5), facecolor=PANEL)  # Crea la figura de 9 por 5.5 pulgadas con fondo oscuro
    ax = fig.add_subplot(1, 1, 1)  # Crea un solo espacio de gráfica
    for c in range(3):  # Recorre los grupos 0, 1 y 2
        sub = muestra[muestra["cluster"] == c]  # Selecciona solo los envíos de ese grupo
        ax.scatter(sub["distancia_km"], sub["peso_kg"], s=6, alpha=0.6,  # Dibuja los puntos de distancia contra peso
                   color=colores[c], label=f"Grupo {c}")  # Cada grupo con su color y su nombre en la leyenda
    ax.set_title("Segmentación de envíos")  # Pone el título de la gráfica
    ax.set_xlabel("Distancia km")  # Etiqueta del eje horizontal
    ax.set_ylabel("Peso kg")  # Etiqueta del eje vertical
    leyenda = ax.legend(facecolor=PANEL, edgecolor=NEON_CYAN)  # Crea la leyenda con fondo oscuro y borde cian
    for texto in leyenda.get_texts():  # Recorre cada texto de la leyenda
        texto.set_color(TEXTO)  # Cambia el color del texto para que se lea bien sobre fondo oscuro
    estilo(ax)  # Aplica el tema neón a la gráfica
    fig.tight_layout()  # Acomoda los elementos para que no se encimen
    return fig  # Devuelve la figura para que la interfaz la muestre