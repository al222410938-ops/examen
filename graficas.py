from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg  # Clase que permite meter una gráfica de matplotlib dentro de tkinter
from config import FONDO, NEON_CYAN, TEXTO  # Trae los colores que usa el tema neón


def estilo(ax):  # Función que aplica el tema oscuro a un eje de gráfica
    """Aplica el tema neón oscuro a un eje de matplotlib."""  # Documentación de la función
    ax.set_facecolor(FONDO)  # Pone el fondo oscuro dentro del área de la gráfica
    ax.tick_params(colors=TEXTO)  # Pone de color claro los números de los ejes
    for borde in ax.spines.values():  # Recorre los cuatro bordes del eje
        borde.set_color(NEON_CYAN)  # Pinta cada borde de color cian neón
    ax.title.set_color(NEON_CYAN)  # Pone el título de la gráfica en cian
    ax.xaxis.label.set_color(TEXTO)  # Pone el nombre del eje horizontal en color claro
    ax.yaxis.label.set_color(TEXTO)  # Pone el nombre del eje vertical en color claro


def incrustar_figura(fig, contenedor):  # Función que mete una figura dentro de un widget de tkinter
    """Dibuja una figura de matplotlib dentro de un widget de tkinter.
    La figura se ajusta al tamaño del contenedor para no salirse de la ventana."""  # Documentación de la función
    fig.set_layout_engine("tight")  # Activa el acomodo automático de los elementos de la gráfica

    canvas = FigureCanvasTkAgg(fig, master=contenedor)  # Crea el lienzo que dibuja la figura dentro del contenedor de tkinter
    widget = canvas.get_tk_widget()  # Obtiene el widget de tkinter que contiene el lienzo
    widget.pack(fill="both", expand=True)  # Coloca el widget y lo hace crecer para llenar el espacio disponible

    def ajustar(evento):  # Función que se ejecuta cada vez que cambia el tamaño del contenedor
        ancho = max(evento.width, 100)  # Toma el nuevo ancho, con un mínimo de 100 píxeles
        alto = max(evento.height, 100)  # Toma el nuevo alto, con un mínimo de 100 píxeles
        fig.set_size_inches(ancho / fig.dpi, alto / fig.dpi, forward=True)  # Convierte píxeles a pulgadas y ajusta la figura a ese tamaño
        canvas.draw_idle()  # Pide redibujar la gráfica cuando tkinter esté libre

    contenedor.bind("<Configure>", ajustar)  # Conecta la función ajustar al evento de cambio de tamaño del contenedor
    canvas.draw()  # Dibuja la gráfica por primera vez
    return canvas  # Devuelve el lienzo por si se necesita después