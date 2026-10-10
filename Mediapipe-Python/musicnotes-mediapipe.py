import cv2
import mediapipe as mp
import pygame


mp_hands = mp.solutions.hands  # Inicializar los módulos de MediaPipe para manos y dibujo
mp_drawing = mp.solutions.drawing_utils  #Para trazar las lineas entre articulaciones de la mano con los puntos de articulación

pygame.mixer.init()  # Inicializar el mezclador de Pygame para reproducir sonidos   

sounds = [
    pygame.mixer.Sound("#fa.wav"),  #Índice Izquierdo  0
    pygame.mixer.Sound("la.wav"),  #Medio Izquierdo  1
    pygame.mixer.Sound("re.wav"),  # Anular Izquierdo  2
    pygame.mixer.Sound("#do.wav"),  #Índice Derecho  3
    pygame.mixer.Sound("#sol.wav"),  #Medio Derecho  4
    pygame.mixer.Sound("si.wav"),  # Anular Derecho  5
]

def is_finger_down(landmarks, finger_tip, finger_mcp):
    return landmarks[finger_tip].y > landmarks[finger_mcp].y

cap = cv2.VideoCapture(0)#'http://192.168.1.9:81/stream')  # Iniciar la captura de video (0 es la cámara web por defecto, se puede pegar el link de esp23 http://192.168.1.11:81/stream, cambiar a otro número si hay varias cámaras o usar la ruta de un archivo de video)

with mp_hands.Hands(min_detection_confidence=0.5, min_tracking_confidence=0.5,
                    max_num_hands=2) as hands:    # Configurar el modelo de MediaPipe Hands con context manager
    finger_states = [False] * 6  # Estado de cada dedo (False = levantado, True = presionado)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:  #Si no se puede obtener el frame, salir del bucle
            print("No se pudo acceder a la cámara.")
            break

        frame = cv2.flip(frame, 1)  # Voltear la imagen horizontalmente para un efecto de espejo
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)  # MediaPipe requiere imágenes en formato RGB, pero OpenCV usa BGR. Hacemos la conversión de color aquí
        results = hands.process(rgb_frame)  # Procesar la imagen para buscar manos    
        
        if results.multi_hand_landmarks:    # Si se detectan manos, dibujar los puntos y conexiones
            for h, hand_landmarks in enumerate(results.multi_hand_landmarks):
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                finger_tips = [8, 12, 16]  # Puntos de las puntas de los dedos (índice, medio, anular)
                finger_mcps = [5, 9, 13]   # Puntos de las articulaciones MCP correspondientes (índice, medio, anular)

                for i in range(3):  # Iterar sobre los dedos índice, medio y anular 
                    finger_index = i + h*3
                    if is_finger_down(hand_landmarks.landmark, finger_tips[i], finger_mcps[i]):
                        if not finger_states[finger_index]:  # Si el dedo estaba levantado y ahora está presionado
                            sounds[finger_index].play()  # Reproducir el sonido correspondiente al dedo
                            finger_states[finger_index] = True  # Actualizar el estado del dedo a presionado
                    else:
                        finger_states[finger_index] = False  # Actualizar el estado del dedo a levantado


        cv2.imshow('Deteccion de Manos con MediaPipe', frame)  # Mostrar la imagen con las manos detectadas
        if cv2.waitKey(1) & 0xFF == ord('q'):    # Presiona la tecla 'q' para cerrar la ventana y detener el programa
            break             

# Liberar la cámara y cerrar las ventanas
cap.release()
cv2.destroyAllWindows()
