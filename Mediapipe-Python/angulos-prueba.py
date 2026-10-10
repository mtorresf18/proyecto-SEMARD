import cv2
import mediapipe as mp
import numpy as np
import json
from math import acos, degrees

# 1. Cargar la base de datos normativa (Reglamento WT)
def cargar_reglamento(ruta):
    try:
        with open(ruta, 'r', encoding='utf-8') as f:
            return json.load(f)
    except FileNotFoundError:
        print("Error: No se encontró BDproyecto.json. Usando datos por defecto.")
        # Datos de respaldo por si falla el archivo
        return {"posiciones": {"ap_kubi": {"rodilla_delantera_angulo_ideal": 90, "rodilla_delantera_tolerancia": 15, "pierna_trasera_angulo_ideal": 180, "pierna_trasera_tolerancia": 10}}}

reglamento = cargar_reglamento('C:\\Users\\User\\OneDrive\\Desktop\\TORRES\\SEMARD\\Mediapipe Python\\BDproyecto.json')
reglas_ap_kubi = reglamento['posiciones']['ap_kubi']

# 2. Funciones matemáticas y de evaluación
def calcular_angulo(p1, p2, p3):
    """Calcula el ángulo en p2 usando la Ley de los Cosenos con coordenadas (x,y)"""
    l1 = np.linalg.norm(p2 - p3)
    l2 = np.linalg.norm(p1 - p3)
    l3 = np.linalg.norm(p1 - p2)
    if l1 == 0 or l3 == 0:
        return 0
    valor = (l1**2 + l3**2 - l2**2) / (2 * l1 * l3)
    valor = max(-1.0, min(1.0, valor)) 
    return degrees(acos(valor))

def evaluar_postura(angulo_detectado, angulo_ideal, tolerancia):
    """Retorna el color de la línea (Verde o Rojo) y un mensaje de error"""
    limite_inf = angulo_ideal - tolerancia
    limite_sup = angulo_ideal + tolerancia
    
    if limite_inf <= angulo_detectado <= limite_sup:
        return (0, 255, 0), "OK" # Verde
    else:
        return (0, 0, 255), f"Error: {int(angulo_detectado)}/{angulo_ideal}" # Rojo

# 3. Inicialización de MediaPipe y OpenCV
mp_pose = mp.solutions.pose
cap = cv2.VideoCapture(0)

with mp_pose.Pose(static_image_mode=False, min_detection_confidence=0.5) as pose:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        
        frame = cv2.flip(frame, 1)
        height, width, _ = frame.shape
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(frame_rgb)

        if results.pose_landmarks:
            landmarks = results.pose_landmarks.landmark
            tolerancia = 10  # Tolerancia general para visualización
            
            # --- PIERNA IZQUIERDA ---
            xi1, yi1 = int(landmarks[23].x * width), int(landmarks[23].y * height)
            xi2, yi2 = int(landmarks[25].x * width), int(landmarks[25].y * height)
            xi3, yi3 = int(landmarks[27].x * width), int(landmarks[27].y * height)
            pi1, pi2, pi3 = np.array([xi1, yi1]), np.array([xi2, yi2]), np.array([xi3, yi3])
            angulo_izq = calcular_angulo(pi1, pi2, pi3)
            
            # --- PIERNA DERECHA ---
            xd1, yd1 = int(landmarks[24].x * width), int(landmarks[24].y * height)
            xd2, yd2 = int(landmarks[26].x * width), int(landmarks[26].y * height)
            xd3, yd3 = int(landmarks[28].x * width), int(landmarks[28].y * height)
            pd1, pd2, pd3 = np.array([xd1, yd1]), np.array([xd2, yd2]), np.array([xd3, yd3])
            angulo_der = calcular_angulo(pd1, pd2, pd3)
            
            # --- LÓGICA DINÁMICA: ¿QUÉ PIERNA ESTÁ ADELANTE? ---
            # Comparamos la profundidad (Z) del tobillo izquierdo (27) y derecho (28)
            # Un valor Z menor (más negativo) significa que está más cerca de la cámara
            if landmarks[27].z < landmarks[28].z:
                # La pierna IZQUIERDA está adelante
                color_izq, msg_izq = evaluar_postura(angulo_izq, reglas_ap_kubi['rodilla_delantera_angulo_ideal'], tolerancia)
                color_der, msg_der = evaluar_postura(angulo_der, reglas_ap_kubi['pierna_trasera_angulo_ideal'], tolerancia)
                etiqueta_izq = "Frente: " + msg_izq
                etiqueta_der = "Atras: " + msg_der
            else:
                # La pierna DERECHA está adelante
                color_der, msg_der = evaluar_postura(angulo_der, reglas_ap_kubi['rodilla_delantera_angulo_ideal'], tolerancia)
                color_izq, msg_izq = evaluar_postura(angulo_izq, reglas_ap_kubi['pierna_trasera_angulo_ideal'], tolerancia)
                etiqueta_der = "Frente: " + msg_der
                etiqueta_izq = "Atras: " + msg_izq

            # --- VISUALIZACIÓN ---
            # Dibujar Pierna Izquierda
            cv2.line(frame, (xi1, yi1), (xi2, yi2), color_izq, 6)
            cv2.line(frame, (xi2, yi2), (xi3, yi3), color_izq, 6)
            cv2.putText(frame, etiqueta_izq, (xi2 + 20, yi2), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color_izq, 2)

            # Dibujar Pierna Derecha
            cv2.line(frame, (xd1, yd1), (xd2, yd2), color_der, 6)
            cv2.line(frame, (xd2, yd2), (xd3, yd3), color_der, 6)
            cv2.putText(frame, etiqueta_der, (xd2 - 150, yd2), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color_der, 2)
            
            # Interfaz General
            cv2.rectangle(frame, (0, 0), (640, 50), (0,0,0), -1)
            cv2.putText(frame, "Evaluando: AP KUBI (Paso Largo)", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        cv2.imshow("Sistema de Evaluacion Poomsae WT", frame)
        if cv2.waitKey(1) & 0xFF == 27: 
            break

cap.release()
cv2.destroyAllWindows()
