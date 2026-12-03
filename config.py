import os  # Importa el módulo para trabajar con carpetas y rutas del sistema

TOTAL_ENVIOS = 1_000_000  # Número total de envíos que se generan (un millón)
EPOCAS_CNN = 5  # Cuántas veces la CNN recorre todo el conjunto de entrenamiento
SEMILLA = 42  # Número fijo para que los datos aleatorios salgan siempre iguales

VARIABLES = ["distancia_km", "peso_kg", "trafico", "preparacion_horas", "paquetes"]  # Columnas que usan los modelos como entrada

CARPETA_DATOS = "datos"  # Nombre de la carpeta donde se guardan los CSV de datos
CARPETA_MODELOS = "modelos"  # Nombre de la carpeta donde se guardan los modelos entrenados
CARPETA_RESULTADOS = "resultados"  # Nombre de la carpeta donde se guardan tablas y gráficas

for carpeta in (CARPETA_DATOS, CARPETA_MODELOS, CARPETA_RESULTADOS):  # Recorre las tres carpetas una por una
    os.makedirs(carpeta, exist_ok=True)  # Crea la carpeta si no existe; si ya existe, no hace nada ni marca error

# Paleta de colores neón
FONDO = "#0d0221"  # Color de fondo oscuro de la ventana y de las gráficas
PANEL = "#1a0b3d"  # Color un poco más claro para paneles y pestañas
NEON_CYAN = "#00f5ff"  # Color cian neón para títulos y bordes
NEON_ROSA = "#ff00e6"  # Color rosa neón para botones y acentos
NEON_VERDE = "#39ff14"  # Color verde neón para botones y texto destacado
NEON_AMARILLO = "#ffe600"  # Color amarillo neón para botones y etiquetas
TEXTO = "#e0d7ff"  # Color claro para el texto normal