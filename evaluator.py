import mediapipe as mp
import numpy as np
from math import acos, degrees

def calcular_angulo(p1, p2, p3):
    l1 = np.linalg.norm(p2 - p3)
    l2 = np.linalg.norm(p1 - p3)
    l3 = np.linalg.norm(p1 - p2)
    if l1 == 0 or l3 == 0:
        return 0
    valor = (l1**2 + l3**2 - l2**2) / (2 * l1 * l3)
    valor = max(-1.0, min(1.0, valor)) 
    return degrees(acos(valor))

def evaluar_postura(angulo_detectado, angulo_ideal, tolerancia):
    limite_inf = angulo_ideal - tolerancia
    limite_sup = angulo_ideal + tolerancia
    
    if limite_inf <= angulo_detectado <= limite_sup:
        return (0, 255, 0), "OK" # Verde
    else:
        return (0, 0, 255), f"Error: {int(angulo_detectado)}/{angulo_ideal}" # Rojo

class MotorPoomsae:
    def __init__(self):
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(static_image_mode=False, min_detection_confidence=0.5)

    def procesar_fotograma(self, frame_rgb, reglas, width, height, tolerancia):
        results = self.pose.process(frame_rgb)
        
        # Paquete de instrucciones que se enviará a la interfaz ciega
        paquete = {
            "lineas": [],
            "textos": []
        }

        if results.pose_landmarks and reglas:
            landmarks = results.pose_landmarks.landmark
            
            # Solo procesamos si la regla actual evalúa piernas (ej. Ap Kubi)
            if "rodilla_delantera_angulo_ideal" in reglas:
                # Pierna Izquierda
                xi1, yi1 = int(landmarks[23].x * width), int(landmarks[23].y * height)
                xi2, yi2 = int(landmarks[25].x * width), int(landmarks[25].y * height)
                xi3, yi3 = int(landmarks[27].x * width), int(landmarks[27].y * height)
                pi1, pi2, pi3 = np.array([xi1, yi1]), np.array([xi2, yi2]), np.array([xi3, yi3])
                angulo_izq = calcular_angulo(pi1, pi2, pi3)
                
                # Pierna Derecha
                xd1, yd1 = int(landmarks[24].x * width), int(landmarks[24].y * height)
                xd2, yd2 = int(landmarks[26].x * width), int(landmarks[26].y * height)
                xd3, yd3 = int(landmarks[28].x * width), int(landmarks[28].y * height)
                pd1, pd2, pd3 = np.array([xd1, yd1]), np.array([xd2, yd2]), np.array([xd3, yd3])
                angulo_der = calcular_angulo(pd1, pd2, pd3)
                
                # Lógica dinámica por profundidad (Z)
                if landmarks[27].z < landmarks[28].z:
                    c_izq, m_izq = evaluar_postura(angulo_izq, reglas['rodilla_delantera_angulo_ideal'], tolerancia)
                    c_der, m_der = evaluar_postura(angulo_der, reglas['pierna_trasera_angulo_ideal'], tolerancia)
                    etiq_izq, etiq_der = "Frente: " + m_izq, "Atras: " + m_der
                else:
                    c_der, m_der = evaluar_postura(angulo_der, reglas['rodilla_delantera_angulo_ideal'], tolerancia)
                    c_izq, m_izq = evaluar_postura(angulo_izq, reglas['pierna_trasera_angulo_ideal'], tolerancia)
                    etiq_der, etiq_izq = "Frente: " + m_der, "Atras: " + m_izq

                # Empacar instrucciones de dibujo para la pierna izquierda
                paquete["lineas"].extend([
                    ((xi1, yi1), (xi2, yi2), c_izq),
                    ((xi2, yi2), (xi3, yi3), c_izq)
                ])
                paquete["textos"].append((etiq_izq, (xi2 + 20, yi2), c_izq))

                # Empacar instrucciones de dibujo para la pierna derecha
                paquete["lineas"].extend([
                    ((xd1, yd1), (xd2, yd2), c_der),
                    ((xd2, yd2), (xd3, yd3), c_der)
                ])
                paquete["textos"].append((etiq_der, (xd2 - 150, yd2), c_der))
                
        return paquete