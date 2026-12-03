from config import TOTAL_ENVIOS  # Trae el número de envíos esperado para compararlo con los datos reales


def verificar(datos, log):  # Define la función de la actividad 5; recibe los datos y la función de consola
    """Actividad 5: revisiones generales del conjunto de datos."""  # Documentación de la función
    if datos is None:  # Revisa si todavía no se han generado los datos
        log("Primero genera los datos (actividad 1).")  # Avisa al usuario qué debe hacer primero
        return  # Termina la función aquí porque no hay nada que revisar

    revisiones = [  # Lista de pares (nombre de la revisión, resultado True o False)
        ("Total de registros correcto", len(datos) == TOTAL_ENVIOS),  # Revisa que haya exactamente un millón de filas
        ("Sin valores nulos", datos.isnull().sum().sum() == 0),  # Revisa que no falte ningún dato en la tabla
        ("Variable 'retraso' solo tiene 0 y 1", datos["retraso"].isin([0, 1]).all()),  # Revisa que la columna objetivo sea solo 0 o 1
        ("Existen 3 clusters", "cluster" in datos.columns and datos["cluster"].nunique() == 3),  # Revisa que K-Means haya formado tres grupos
    ]  # Termina la lista de revisiones

    log("VERIFICACIÓN GENERAL")  # Escribe el encabezado de la verificación
    log(f"Total de registros: {len(datos):,}")  # Muestra cuántas filas tiene la tabla
    log(f"Columnas: {list(datos.columns)}")  # Muestra el nombre de todas las columnas
    for nombre, ok in revisiones:  # Recorre cada revisión con su nombre y su resultado
        log(f"[{'OK' if ok else 'FALLO'}] {nombre}")  # Escribe OK si pasó la revisión o FALLO si no pasó

    if all(ok for _, ok in revisiones):  # Verifica si todas las revisiones son verdaderas
        log("\nTODAS LAS VALIDACIONES FUERON CORRECTAS.")  # Mensaje de éxito total
    else:  # Si alguna revisión falló
        log("\nAlgunas validaciones fallaron. Revisa los puntos marcados.")  # Mensaje pidiendo revisar los fallos