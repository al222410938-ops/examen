import torch  # Biblioteca principal de PyTorch para redes neuronales
import torch.nn as nn  # Módulo con las capas de la red (convolución, lineal, etc.)
import torch.optim as optim  # Módulo con los optimizadores que ajustan los pesos
from torchvision import datasets, transforms  # Herramientas para descargar MNIST y transformar imágenes
from torch.utils.data import DataLoader  # Herramienta que entrega las imágenes en lotes (batches)
from matplotlib.figure import Figure  # Clase para crear la figura de la gráfica

from config import EPOCAS_CNN, SEMILLA, CARPETA_DATOS, CARPETA_MODELOS, PANEL  # Trae la configuración necesaria
from graficas import estilo  # Trae la función que aplica el tema neón


class RedCNN(nn.Module):  # Define la red neuronal convolucional; hereda de nn.Module
    def __init__(self):  # Método que se ejecuta al crear la red y define sus capas
        super().__init__()  # Inicializa la parte base de nn.Module
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)  # Primera capa convolucional: 1 canal de entrada (imagen en gris), 32 filtros de 3x3
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)  # Segunda capa convolucional: recibe 32 canales y produce 64 filtros de 3x3
        self.pool = nn.MaxPool2d(2)  # Capa que reduce a la mitad el tamaño de la imagen, quedándose con el valor máximo
        self.relu = nn.ReLU()  # Función de activación que deja pasar solo valores positivos
        self.fc1 = nn.Linear(64 * 7 * 7, 128)  # Primera capa totalmente conectada: de 3136 valores a 128
        self.fc2 = nn.Linear(128, 10)  # Capa final: de 128 valores a 10, uno por cada dígito del 0 al 9

    def forward(self, x):  # Describe el camino que sigue cada imagen por la red
        x = self.pool(self.relu(self.conv1(x)))  # Aplica la primera convolución, luego ReLU y luego reduce el tamaño
        x = self.pool(self.relu(self.conv2(x)))  # Aplica la segunda convolución, luego ReLU y luego reduce el tamaño
        x = x.view(x.size(0), -1)  # Convierte el mapa de características en una lista plana por cada imagen
        x = self.relu(self.fc1(x))  # Aplica la primera capa lineal con activación ReLU
        return self.fc2(x)  # Devuelve los 10 puntajes, uno por cada dígito


def entrenar_cnn(log):  # Define la función de la actividad 4; recibe la función de consola
    """Actividad 4: entrena la CNN con MNIST. Devuelve la figura para mostrar."""  # Documentación de la función
    torch.manual_seed(SEMILLA)  # Fija la semilla de PyTorch para que el entrenamiento sea reproducible
    dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # Usa la tarjeta gráfica si existe; si no, el procesador
    log(f"Dispositivo: {dispositivo}")  # Muestra en la consola qué dispositivo se usa

    transformacion = transforms.Compose([  # Crea una lista de transformaciones que se aplican a cada imagen
        transforms.ToTensor(),  # Convierte la imagen en un tensor de PyTorch con valores entre 0 y 1
        transforms.Normalize((0.1307,), (0.3081,)),  # Ajusta los valores con la media y desviación típica de MNIST
    ])  # Termina la lista de transformaciones

    log("Descargando MNIST (si hace falta)...")  # Avisa que puede tardar si es la primera vez
    entrenamiento = datasets.MNIST(f"{CARPETA_DATOS}/MNIST", train=True, download=True, transform=transformacion)  # Carga las imágenes de entrenamiento y las descarga si no existen
    prueba = datasets.MNIST(f"{CARPETA_DATOS}/MNIST", train=False, download=True, transform=transformacion)  # Carga las imágenes de prueba

    cargador_entrenamiento = DataLoader(entrenamiento, batch_size=128, shuffle=True)  # Entrega las imágenes de entrenamiento en lotes de 128, mezcladas
    cargador_prueba = DataLoader(prueba, batch_size=256, shuffle=False)  # Entrega las imágenes de prueba en lotes de 256, sin mezclar

    modelo = RedCNN().to(dispositivo)  # Crea la red y la envía al dispositivo elegido (CPU o GPU)
    perdida_fn = nn.CrossEntropyLoss()  # Función que mide qué tan equivocada está la red
    optimizador = optim.Adam(modelo.parameters(), lr=0.001)  # Optimizador Adam que ajusta los pesos con una velocidad de aprendizaje de 0.001

    for epoca in range(EPOCAS_CNN):  # Repite el entrenamiento completo tantas veces como épocas configuradas
        modelo.train()  # Pone la red en modo entrenamiento
        perdida_total = 0.0  # Reinicia el acumulado de pérdida de esta época
        for imagenes, etiquetas in cargador_entrenamiento:  # Recorre el entrenamiento lote por lote
            imagenes = imagenes.to(dispositivo)  # Envía las imágenes al dispositivo elegido
            etiquetas = etiquetas.to(dispositivo)  # Envía las respuestas correctas al mismo dispositivo
            optimizador.zero_grad()  # Borra los cálculos de gradiente del paso anterior
            error = perdida_fn(modelo(imagenes), etiquetas)  # Calcula el error entre lo que predijo la red y la respuesta correcta
            error.backward()  # Calcula cuánto debe cambiar cada peso para reducir el error
            optimizador.step()  # Aplica el ajuste a los pesos de la red
            perdida_total += error.item()  # Suma el error de este lote al acumulado de la época
        log(f"Época {epoca + 1}: pérdida {perdida_total / len(cargador_entrenamiento):.4f}")  # Muestra el error promedio de la época

    modelo.eval()  # Pone la red en modo evaluación, sin ajustar pesos
    correctos, total = 0, 0  # Inicia los contadores de aciertos y de imágenes evaluadas
    with torch.no_grad():  # Desactiva el cálculo de gradientes porque solo estamos midiendo
        for imagenes, etiquetas in cargador_prueba:  # Recorre las imágenes de prueba lote por lote
            imagenes = imagenes.to(dispositivo)  # Envía las imágenes al dispositivo
            etiquetas = etiquetas.to(dispositivo)  # Envía las respuestas correctas al dispositivo
            pred = modelo(imagenes).argmax(dim=1)  # Toma el dígito con mayor puntaje como predicción
            correctos += (pred == etiquetas).sum().item()  # Cuenta cuántas predicciones coinciden con la respuesta correcta
            total += etiquetas.size(0)  # Suma cuántas imágenes tiene este lote

    log(f"\nACCURACY CNN: {correctos / total * 100:.2f} %")  # Muestra el porcentaje total de aciertos

    imagen, etiqueta_real = prueba[0]  # Toma la primera imagen de prueba y su respuesta correcta
    with torch.no_grad():  # Desactiva los gradientes para la predicción de ejemplo
        prediccion = modelo(imagen.unsqueeze(0).to(dispositivo)).argmax(dim=1).item()  # Predice el dígito de esa imagen y lo convierte en número normal
    log(f"Número real: {etiqueta_real} | Número reconocido: {prediccion}")  # Muestra la respuesta correcta y la predicción

    torch.save(modelo.state_dict(), f"{CARPETA_MODELOS}/cnn_logistica.pth")  # Guarda los pesos entrenados de la red
    log("\nPesos de la CNN guardados.")  # Avisa que los pesos se guardaron

    fig = Figure(figsize=(4.5, 4.5), facecolor=PANEL)  # Crea una figura cuadrada con fondo oscuro
    ax = fig.add_subplot(1, 1, 1)  # Crea un solo espacio de gráfica
    ax.imshow(imagen.squeeze().numpy() * 0.3081 + 0.1307, cmap="gray")  # Muestra la imagen en escala de grises, deshaciendo la normalización
    ax.set_title(f"Real: {etiqueta_real} | Predicho: {prediccion}")  # Pone como título la respuesta real y la predicha
    ax.axis("off")  # Oculta los ejes para que solo se vea la imagen
    estilo(ax)  # Aplica el tema neón al fondo y al título
    fig.tight_layout()  # Acomoda los elementos para que no se encimen
    return fig  # Devuelve la figura para que la interfaz la muestre