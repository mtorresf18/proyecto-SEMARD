import cv2
import json
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk

# Importamos la clase principal de nuestro motor
from evaluator import MotorPoomsae

class AppPoomsae:
    def __init__(self, root):
        self.root = root
        self.root.title("Sistema de Evaluación Poomsae WT")
        self.root.geometry("800x650")
        
        # 1. Cargar Base de Datos
        self.reglamento = self.cargar_reglamento('BDproyecto.json')
        # Filtramos para mostrar solo las posiciones (excluyendo variables sueltas como torso_angulo_ideal)
        self.nombres_posiciones = [k for k in self.reglamento.get('posiciones', {}).keys() if isinstance(self.reglamento['posiciones'][k], dict)]
        
        self.posicion_actual = tk.StringVar(value=self.nombres_posiciones[0] if self.nombres_posiciones else "")
        self.tolerancia_general = 10
        
        # 2. Inicializar el Motor Matemático
        self.motor = MotorPoomsae()
        
        # 3. Construir Interfaz Visual
        self.frame_controles = tk.Frame(self.root, pady=10)
        self.frame_controles.pack(side=tk.TOP, fill=tk.X)
        
        tk.Label(self.frame_controles, text="Seleccione la Posición a Evaluar:", font=("Arial", 14)).pack(side=tk.LEFT, padx=10)
        
        self.combo_posiciones = ttk.Combobox(self.frame_controles, textvariable=self.posicion_actual, values=self.nombres_posiciones, state="readonly", font=("Arial", 14), width=20)
        self.combo_posiciones.pack(side=tk.LEFT, padx=10)
        
        self.video_label = tk.Label(self.root)
        self.video_label.pack(side=tk.TOP, pady=10)
        
        self.cap = cv2.VideoCapture(0)
        self.actualizar_frame()

    def cargar_reglamento(self, ruta):
        try:
            with open(ruta, 'r', encoding='utf-8') as f:
                return json.load(f)
        except FileNotFoundError:
            print("Error: No se encontró BDproyecto.json")
            return {}

    def actualizar_frame(self):
        ret, frame = self.cap.read()
        if ret:
            frame = cv2.flip(frame, 1)
            height, width, _ = frame.shape
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Obtener reglas de la selección actual
            tecnica = self.posicion_actual.get()
            reglas = self.reglamento.get('posiciones', {}).get(tecnica, {})
            
            # --- LA MAGIA OCURRE AQUÍ ---
            # Enviamos el frame al motor y recibimos las instrucciones de dibujo
            paquete = self.motor.procesar_fotograma(frame_rgb, reglas, width, height, self.tolerancia_general)
            
            # La interfaz es ciega: simplemente dibuja lo que el motor le ordena
            for pt1, pt2, color in paquete["lineas"]:
                cv2.line(frame_rgb, pt1, pt2, color, 6)
                
            for texto, posicion, color in paquete["textos"]:
                cv2.putText(frame_rgb, texto, posicion, cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            
            # Convertir a formato de Tkinter
            imagen_pil = Image.fromarray(frame_rgb)
            imagen_tk = ImageTk.PhotoImage(image=imagen_pil)
            
            self.video_label.imgtk = imagen_tk
            self.video_label.configure(image=imagen_tk)
            
        self.root.after(10, self.actualizar_frame)

    def cerrar(self):
        self.cap.release()
        self.root.destroy()

if __name__ == "__main__":
    root = tk.Tk()
    app = AppPoomsae(root)
    root.protocol("WM_DELETE_WINDOW", app.cerrar)
    root.mainloop()