import threading  # Permite ejecutar los cálculos en un hilo aparte para que la ventana no se congele
import queue  # Cola segura para enviar mensajes desde el hilo de cálculo hacia la ventana
import tkinter as tk  # Biblioteca gráfica base para crear ventanas, botones y textos
from tkinter import ttk, messagebox  # ttk da widgets más modernos; messagebox muestra mensajes emergentes

from config import (  # Trae los valores de configuración y los colores
    FONDO, PANEL, NEON_CYAN, NEON_ROSA, NEON_VERDE, NEON_AMARILLO, TEXTO
)
from generador_datos import generar_datos  # Función de la actividad 1
from random_forest import entrenar_random_forest  # Función de la actividad 2
from kmeans_segmentacion import segmentar_envios  # Función de la actividad 3
from cnn_mnist import entrenar_cnn  # Función de la actividad 4
from verificacion import verificar  # Función de la actividad 5
from graficas import incrustar_figura  # Función que mete las gráficas en la ventana


class App(tk.Tk):  # Define la ventana principal; hereda de tk.Tk

    def __init__(self):  # Método que se ejecuta al crear la ventana
        super().__init__()  # Inicializa la ventana base de tkinter
        self.title("Sistema Inteligente de Logística - LOGISTICA MEXICANA")  # Pone el título en la barra de la ventana

        # Tamaño que cabe en la mayoría de pantallas (con margen para la barra de tareas)
        ancho_pantalla = self.winfo_screenwidth()  # Obtiene el ancho de la pantalla en píxeles
        alto_pantalla = self.winfo_screenheight()  # Obtiene el alto de la pantalla en píxeles
        ancho = min(1280, ancho_pantalla - 60)  # Usa 1280 de ancho o menos si la pantalla es más pequeña
        alto = min(800, alto_pantalla - 100)  # Usa 800 de alto o menos, dejando espacio para la barra de tareas
        self.geometry(f"{ancho}x{alto}+20+20")  # Fija el tamaño de la ventana y su posición en la pantalla
        self.configure(bg=FONDO)  # Pone el color de fondo oscuro en la ventana
        self.minsize(1000, 680)  # Impide que la ventana se haga más pequeña que este tamaño

        self.cola = queue.Queue()  # Crea la cola donde los hilos dejan mensajes para la interfaz
        self.datos = None  # Aquí se guardará la tabla de envíos cuando se genere
        self.ocupado = False  # Indica si hay una tarea corriendo en este momento
        self.botones = []  # Lista de botones para poder desactivarlos mientras se trabaja

        self.crear_interfaz()  # Construye todos los elementos visuales
        self.animar_titulo()  # Inicia el cambio de color del título
        self.revisar_cola()  # Inicia la revisión periódica de mensajes pendientes

    # ---------------- INTERFAZ ----------------

    def crear_interfaz(self):  # Construye la parte visual de la ventana
        estilo_barra = ttk.Style()  # Crea un estilo para personalizar widgets ttk
        estilo_barra.theme_use("clam")  # Usa el tema "clam", que permite cambiar los colores
        estilo_barra.configure(  # Configura los colores de la barra de progreso
            "Neon.Horizontal.TProgressbar",  # Nombre del estilo personalizado
            troughcolor=PANEL, background=NEON_ROSA,  # Fondo de la barra y color de avance
            bordercolor=PANEL, lightcolor=NEON_ROSA, darkcolor=NEON_ROSA,  # Colores de los bordes
        )

        # Encabezado compacto
        encabezado = tk.Frame(self, bg=FONDO)  # Marco superior que agrupa los títulos
        encabezado.pack(fill="x", pady=(8, 2))  # Lo coloca arriba, ocupando todo el ancho, con separación
        self.titulo = tk.Label(  # Etiqueta del título principal
            encabezado, text="SISTEMA INTELIGENTE DE LOGÍSTICA",  # Texto del título
            font=("Segoe UI", 20, "bold"), bg=FONDO, fg=NEON_CYAN,  # Tipo de letra, fondo y color de texto
        )
        self.titulo.pack()  # Coloca el título dentro del encabezado
        tk.Label(  # Etiqueta con el nombre de la empresa
            encabezado, text="LOGISTICA MEXICANA S.A. DE C.V.",  # Texto con el nombre de la empresa
            font=("Segoe UI", 10), bg=FONDO, fg=NEON_VERDE,  # Letra pequeña, fondo oscuro y texto verde
        ).pack()  # Lo coloca debajo del título

        # Cuerpo principal: botones a la izquierda, contenido a la derecha
        cuerpo = tk.Frame(self, bg=FONDO)  # Marco que contiene el panel izquierdo y el derecho
        cuerpo.pack(fill="both", expand=True, padx=12, pady=8)  # Ocupa el resto de la ventana con márgenes

        panel_botones = tk.Frame(cuerpo, bg=PANEL, width=230)  # Panel izquierdo para los botones, de 230 píxeles de ancho
        panel_botones.pack(side="left", fill="y", padx=(0, 10))  # Lo pone a la izquierda ocupando todo el alto
        panel_botones.pack_propagate(False)  # Evita que el panel cambie de tamaño según sus hijos

        tk.Label(  # Título del panel de botones
            panel_botones, text="ACTIVIDADES", font=("Segoe UI", 13, "bold"),  # Texto y tipo de letra
            bg=PANEL, fg=NEON_ROSA,  # Fondo del panel y color rosa del texto
        ).pack(pady=(14, 8))  # Lo coloca arriba con separación

        self.crear_boton(panel_botones, "1. Generar datos", NEON_CYAN, self.lanzar_datos)  # Botón de la actividad 1
        self.crear_boton(panel_botones, "2. Random Forest", NEON_ROSA, self.lanzar_rf)  # Botón de la actividad 2
        self.crear_boton(panel_botones, "3. K-Means", NEON_VERDE, self.lanzar_kmeans)  # Botón de la actividad 3
        self.crear_boton(panel_botones, "4. CNN (MNIST)", NEON_AMARILLO, self.lanzar_cnn)  # Botón de la actividad 4
        self.crear_boton(panel_botones, "5. Verificación", NEON_CYAN, self.lanzar_verificacion)  # Botón de la actividad 5
        self.crear_boton(panel_botones, "EJECUTAR TODO", NEON_ROSA, self.lanzar_todo)  # Botón que ejecuta todas las actividades

        self.barra = ttk.Progressbar(  # Barra de progreso que indica que algo se está ejecutando
            panel_botones, mode="indeterminate", style="Neon.Horizontal.TProgressbar"  # Modo indeterminado y estilo neón
        )
        self.barra.pack(fill="x", padx=14, pady=(16, 4))  # Coloca la barra debajo de los botones

        self.estado = tk.Label(panel_botones, text="Listo", bg=PANEL, fg=TEXTO, font=("Segoe UI", 10))  # Etiqueta que muestra el estado actual
        self.estado.pack()  # Coloca la etiqueta debajo de la barra

        # Panel derecho dividido en dos: gráficas arriba, consola abajo.
        # PanedWindow permite arrastrar la barra para dar más o menos espacio a cada parte.
        panel_derecho = tk.PanedWindow(  # Contenedor dividido en dos partes con una barra ajustable
            cuerpo, orient="vertical", bg=FONDO,  # Divide en vertical y pone fondo oscuro
            sashwidth=8, sashrelief="flat", bd=0,  # Grosor de la barra divisoria, sin relieve y sin borde
        )
        panel_derecho.pack(side="left", fill="both", expand=True)  # Lo coloca a la derecha ocupando el espacio restante

        # Parte superior: pestañas con gráficas
        marco_graficas = tk.Frame(panel_derecho, bg=FONDO)  # Marco que contendrá el cuaderno de pestañas
        self.pestanas = ttk.Notebook(marco_graficas)  # Crea el cuaderno de pestañas
        self.pestanas.pack(fill="both", expand=True)  # Hace que el cuaderno ocupe todo el marco
        self.pestana_rf = self.crear_pestana("Random Forest")  # Crea la pestaña de Random Forest y guarda su marco
        self.pestana_kmeans = self.crear_pestana("K-Means")  # Crea la pestaña de K-Means
        self.pestana_cnn = self.crear_pestana("CNN")  # Crea la pestaña de la CNN
        panel_derecho.add(marco_graficas, stretch="always", minsize=260)  # Agrega esta parte arriba con altura mínima de 260 píxeles

        # Parte inferior: consola con altura mínima garantizada
        marco_consola = tk.Frame(panel_derecho, bg=FONDO)  # Marco de la parte inferior
        tk.Label(  # Título de la consola
            marco_consola, text="CONSOLA", bg=FONDO, fg=NEON_AMARILLO,  # Texto amarillo sobre fondo oscuro
            font=("Segoe UI", 10, "bold"),  # Letra pequeña en negrita
        ).pack(anchor="w")  # Lo alinea a la izquierda
        self.consola = tk.Text(  # Área de texto donde aparecen los mensajes
            marco_consola, height=8, bg="#050110", fg=NEON_VERDE,  # Altura de 8 líneas, fondo casi negro y texto verde
            font=("Consolas", 10), relief="flat", state="disabled", wrap="none",  # Letra tipo consola, sin relieve, solo lectura y sin ajuste de línea
        )
        self.consola.pack(fill="both", expand=True)  # Hace que la consola ocupe el espacio disponible
        panel_derecho.add(marco_consola, stretch="never", minsize=150, height=190)  # Agrega la consola abajo con altura mínima de 150 píxeles

    def crear_pestana(self, nombre):  # Crea una pestaña nueva con un nombre
        marco = tk.Frame(self.pestanas, bg=PANEL)  # Marco vacío que servirá como contenido de la pestaña
        self.pestanas.add(marco, text=nombre)  # Agrega el marco al cuaderno con el nombre indicado
        return marco  # Devuelve el marco para poder guardar la referencia

    def crear_boton(self, padre, texto, color, comando):  # Crea un botón con estilo neón
        boton = tk.Button(  # Crea el botón
            padre, text=texto, bg=color, fg=FONDO,  # Texto del botón, color de fondo y texto oscuro
            activebackground=TEXTO, activeforeground=FONDO,  # Colores cuando el botón se presiona
            font=("Segoe UI", 10, "bold"), relief="flat",  # Letra en negrita y sin relieve
            cursor="hand2", pady=6, command=comando,  # Cursor de mano, separación interna y función que se ejecuta al presionar
        )
        boton.bind("<Enter>", lambda e: boton.config(bg=TEXTO))  # Al pasar el mouse, cambia el fondo a color claro
        boton.bind("<Leave>", lambda e: boton.config(bg=color))  # Al quitar el mouse, regresa al color original
        boton.pack(fill="x", padx=12, pady=4)  # Coloca el botón ocupando el ancho del panel
        self.botones.append(boton)  # Guarda el botón en la lista para poder desactivarlo después

    def animar_titulo(self, i=0):  # Cambia el color del título cada medio segundo
        colores = [NEON_CYAN, NEON_ROSA, NEON_VERDE, NEON_AMARILLO]  # Lista de colores que se van alternando
        self.titulo.config(fg=colores[i % len(colores)])  # Asigna el color según el número i, dando la vuelta a la lista
        self.after(500, self.animar_titulo, i + 1)  # Vuelve a llamarse después de 500 milisegundos con el siguiente color

    # ---------------- COMUNICACION ENTRE HILOS ----------------

    def log(self, mensaje):  # Envía un texto para mostrarlo en la consola
        """Seguro para llamar desde cualquier hilo: solo encola el texto."""  # Documentación: se puede usar desde hilos secundarios
        self.cola.put(("log", str(mensaje) + "\n"))  # Mete en la cola un mensaje de tipo "log" con el texto y un salto de línea

    def revisar_cola(self):  # Revisa la cola de mensajes y los procesa en el hilo principal
        try:  # Intenta leer mensajes mientras haya alguno
            while True:  # Repite hasta que la cola esté vacía
                tipo, valor = self.cola.get_nowait()  # Saca el siguiente mensaje sin esperar
                if tipo == "log":  # Si el mensaje es de texto
                    self.escribir(valor)  # Lo escribe en la consola
                elif tipo == "figura":  # Si el mensaje es una gráfica
                    destino, figura = valor  # Separa la pestaña destino y la figura
                    self.mostrar_en(destino, figura)  # Muestra la figura en esa pestaña
                elif tipo == "error":  # Si el mensaje es un error
                    self.escribir(f"\nERROR: {valor}\n")  # Escribe el error en la consola
                elif tipo == "fin":  # Si el mensaje indica que la tarea terminó
                    self.terminar_tarea()  # Reactiva los botones y detiene la barra
        except queue.Empty:  # Cuando la cola ya está vacía, get_nowait lanza esta excepción
            pass  # No hace nada y sigue
        self.after(100, self.revisar_cola)  # Vuelve a revisar la cola en 100 milisegundos

    def escribir(self, texto):  # Escribe texto al final de la consola
        self.consola.config(state="normal")  # Permite escribir temporalmente en la consola
        self.consola.insert("end", texto)  # Agrega el texto al final
        self.consola.see("end")  # Desplaza la vista para que se vea la última línea
        self.consola.config(state="disabled")  # Vuelve a bloquear la consola para que sea solo lectura

    def mostrar_en(self, pestana, figura):  # Muestra una gráfica dentro de una pestaña
        for widget in pestana.winfo_children():  # Recorre los elementos que ya estén en la pestaña
            widget.destroy()  # Los borra para dejar espacio a la gráfica nueva
        incrustar_figura(figura, pestana)  # Mete la nueva figura en la pestaña
        self.pestanas.select(pestana)  # Cambia la vista a esa pestaña automáticamente

    def terminar_tarea(self):  # Restablece la interfaz cuando termina una tarea
        self.ocupado = False  # Indica que ya no hay tarea corriendo
        self.barra.stop()  # Detiene la animación de la barra de progreso
        self.estado.config(text="Listo")  # Regresa el texto de estado a "Listo"
        for boton in self.botones:  # Recorre todos los botones
            boton.config(state="normal")  # Los vuelve a activar

    # ---------------- LANZAR TAREAS ----------------

    def lanzar(self, nombre, funcion):  # Inicia una tarea en segundo plano
        if self.ocupado:  # Revisa si ya hay una tarea corriendo
            messagebox.showinfo("Espera", "Ya hay una tarea en ejecución.")  # Muestra un aviso y no inicia otra
            return  # Sale de la función sin hacer nada más
        self.ocupado = True  # Marca que ahora hay una tarea corriendo
        self.barra.start(12)  # Inicia la animación de la barra cada 12 milisegundos
        self.estado.config(text=nombre)  # Muestra el nombre de la tarea en el estado
        for boton in self.botones:  # Recorre todos los botones
            boton.config(state="disabled")  # Los desactiva para evitar pulsaciones dobles
        self.log(f"\n{'=' * 60}\n{nombre}\n{'=' * 60}")  # Escribe un encabezado separador en la consola
        threading.Thread(target=self.ejecutar, args=(funcion,), daemon=True).start()  # Crea un hilo secundario que ejecuta la tarea y lo inicia

    def ejecutar(self, funcion):  # Función que corre dentro del hilo secundario
        try:  # Intenta ejecutar la tarea
            funcion()  # Ejecuta la función de cálculo
        except Exception as error:  # Si ocurre cualquier error
            self.cola.put(("error", str(error)))  # Envía el mensaje de error a la cola
        self.cola.put(("fin", None))  # Avisa a la interfaz que la tarea terminó, haya salido bien o mal

    def asegurar_datos(self):  # Verifica que existan datos antes de usarlos
        if self.datos is None:  # Si todavía no se han generado datos
            self.log("Generando datos primero...")  # Avisa en la consola
            self.datos = generar_datos()  # Genera los datos automáticamente

    def tarea_datos(self):  # Tarea de la actividad 1
        self.datos = generar_datos()  # Genera los datos y los guarda en la aplicación
        self.log(self.datos.head().to_string())  # Muestra las primeras cinco filas
        self.log("\nDistribución de retrasos:")  # Escribe el encabezado de la distribución
        self.log(self.datos["retraso"].value_counts().to_string())  # Muestra cuántos envíos son 0 y cuántos son 1
        self.log(f"\nDATOS GENERADOS: {len(self.datos):,}")  # Muestra el total de registros generados

    def tarea_rf(self):  # Tarea de la actividad 2
        self.asegurar_datos()  # Verifica que existan datos
        figura = entrenar_random_forest(self.datos, self.log)  # Entrena el modelo y obtiene la figura
        self.cola.put(("figura", (self.pestana_rf, figura)))  # Envía la figura a la pestaña de Random Forest

    def tarea_kmeans(self):  # Tarea de la actividad 3
        self.asegurar_datos()  # Verifica que existan datos
        figura = segmentar_envios(self.datos, self.log)  # Agrupa los envíos y obtiene la figura
        self.cola.put(("figura", (self.pestana_kmeans, figura)))  # Envía la figura a la pestaña de K-Means

    def tarea_cnn(self):  # Tarea de la actividad 4
        figura = entrenar_cnn(self.log)  # Entrena la CNN y obtiene la figura
        self.cola.put(("figura", (self.pestana_cnn, figura)))  # Envía la figura a la pestaña de CNN

    def tarea_verificacion(self):  # Tarea de la actividad 5
        verificar(self.datos, self.log)  # Ejecuta las revisiones sobre los datos

    def tarea_todo(self):  # Ejecuta todas las actividades en orden
        self.tarea_datos()  # Primero genera los datos
        self.tarea_rf()  # Luego entrena Random Forest
        self.tarea_kmeans()  # Después hace K-Means
        self.tarea_cnn()  # Después entrena la CNN
        self.tarea_verificacion()  # Al final verifica todo

    def lanzar_datos(self):  # Función que conecta el botón 1 con su tarea
        self.lanzar("Generar datos", self.tarea_datos)  # Lanza la tarea de generar datos en segundo plano

    def lanzar_rf(self):  # Función que conecta el botón 2 con su tarea
        self.lanzar("Random Forest", self.tarea_rf)  # Lanza Random Forest en segundo plano

    def lanzar_kmeans(self):  # Función que conecta el botón 3 con su tarea
        self.lanzar("K-Means", self.tarea_kmeans)  # Lanza K-Means en segundo plano

    def lanzar_cnn(self):  # Función que conecta el botón 4 con su tarea
        self.lanzar("CNN", self.tarea_cnn)  # Lanza la CNN en segundo plano

    def lanzar_verificacion(self):  # Función que conecta el botón 5 con su tarea
        self.lanzar("Verificación", self.tarea_verificacion)  # Lanza la verificación en segundo plano

    def lanzar_todo(self):  # Función que conecta el botón de ejecutar todo
        self.lanzar("Ejecutar todo", self.tarea_todo)  # Lanza todas las actividades en segundo plano


if __name__ == "__main__":  # Revisa si este archivo se está ejecutando directamente y no importado
    App().mainloop()  # Crea la ventana y la mantiene abierta esperando acciones del usuario