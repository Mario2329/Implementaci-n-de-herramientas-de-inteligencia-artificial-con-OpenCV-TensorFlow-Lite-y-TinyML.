import cv2
import numpy as np
import tensorflow as tf
import time

# Cargar modelo de inteligencia artificial
interprete = tf.lite.Interpreter(
    model_path="mnist_int8.tflite"
)

interprete.allocate_tensors()

entrada = interprete.get_input_details()[0]
salida = interprete.get_output_details()[0]


def preprocesar(imagen):

    # Convertir a escala de grises
    gris = cv2.cvtColor(
        imagen, cv2.COLOR_BGR2GRAY
    )

    # Mejorar la iluminacion y el contraste
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    gris = clahe.apply(gris)

    # Reducir ruido
    gris = cv2.GaussianBlur(gris, (5, 5), 0)

    # Separar el numero del fondo
    binaria = cv2.adaptiveThreshold(
    gris,
    255,
    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    cv2.THRESH_BINARY_INV,
    31,
    7
)

    # Eliminar ruido y lineas delgadas
    kernel = cv2.getStructuringElement(
    cv2.MORPH_ELLIPSE, (3, 3)
)

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (3, 3)
    )

    binaria = cv2.morphologyEx(
        binaria,
        cv2.MORPH_CLOSE,
        kernel
    )

    # Detectar contornos
    contornos, _ = cv2.findContours(
        binaria,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    alto, ancho = binaria.shape

    candidatos = []

    for c in contornos:

        x, y, w, h = cv2.boundingRect(c)
        area = cv2.contourArea(c)

        if (
            area > 100
            and h > 25
            and x > 2
            and y > 2
            and x + w < ancho - 2
            and y + h < alto - 2
        ):
            candidatos.append(c)

    if not candidatos:
        return None

    # Seleccionar el objeto principal
    contorno = max(
        candidatos, key=cv2.contourArea
    )

    # Aislar solamente el numero
    mascara = np.zeros_like(binaria)

    cv2.drawContours(
        mascara, [contorno], -1,
        255, cv2.FILLED
    )

    numero = cv2.bitwise_and(
        binaria, mascara
    )

    x, y, w, h = cv2.boundingRect(contorno)

    recorte = numero[y:y+h, x:x+w]

    # Redimensionar conservando las proporciones
    factor = 20 / max(w, h)

    nw = max(1, int(w * factor))
    nh = max(1, int(h * factor))

    recorte = cv2.resize(
        recorte,
        (nw, nh),
        interpolation=cv2.INTER_AREA
    )

    # Crear imagen compatible con MNIST
    lienzo = np.zeros(
        (28, 28), dtype=np.uint8
    )

    dx = (28 - nw) // 2
    dy = (28 - nh) // 2

    lienzo[dy:dy+nh, dx:dx+nw] = recorte

    # Centrar el numero por centro de masa
    M = cv2.moments(lienzo)

    if M["m00"] != 0:

        cx = M["m10"] / M["m00"]
        cy = M["m01"] / M["m00"]

        matriz = np.float32([
            [1, 0, 13.5 - cx],
            [0, 1, 13.5 - cy]
        ])

        lienzo = cv2.warpAffine(
            lienzo, matriz, (28, 28)
        )

    # Mostrar lo que realmente recibe la IA
    vista = cv2.resize(
        lienzo,
        (280, 280),
        interpolation=cv2.INTER_NEAREST
    )

    cv2.imshow("Imagen procesada - IA", vista)

    return lienzo.astype(
        np.float32
    ).reshape(1, 28, 28, 1) / 255.0


def predecir(imagen):

    dato = preprocesar(imagen)

    if dato is None:
        return None

    escala, cero = entrada["quantization"]

    dato = np.clip(
        np.round(dato / escala + cero),
        -128, 127
    ).astype(np.int8)

    interprete.set_tensor(
        entrada["index"], dato
    )

    inicio = time.perf_counter()

    interprete.invoke()

    ms = (time.perf_counter() - inicio) * 1000

    resultado = interprete.get_tensor(
        salida["index"]
    )

    escala_s, cero_s = salida["quantization"]

    probabilidades = (
        resultado.astype(np.float32) - cero_s
    ) * escala_s

    numero = int(np.argmax(probabilidades))
    confianza = float(np.max(probabilidades))

    if confianza < 0.80:
        return "No reconocido", confianza, ms

    return numero, confianza, ms


# Activar camara
camara = cv2.VideoCapture(0)

if not camara.isOpened():
    raise RuntimeError("No se pudo abrir la camara")

while True:

    ret, frame = camara.read()

    if not ret:
        break

    alto, ancho = frame.shape[:2]

    lado = min(250, alto, ancho)

    x = (ancho - lado) // 2
    y = (alto - lado) // 2

    roi = frame[y:y+lado, x:x+lado].copy()

    resultado = predecir(roi)

    cv2.rectangle(
        frame,
        (x, y),
        (x+lado, y+lado),
        (0, 255, 0),
        2
    )

    if resultado is not None:

        numero, confianza, ms = resultado

        cv2.putText(
            frame,
            f"Numero: {numero}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1, (0, 255, 0), 2
        )

        cv2.putText(
            frame,
            f"Confianza: {confianza*100:.2f}%",
            (20, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7, (0, 255, 0), 2
        )

        cv2.putText(
            frame,
            f"Inferencia: {ms:.2f} ms",
            (20, 110),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7, (0, 255, 0), 2
        )

    cv2.imshow(
        "SENATI - Reconocimiento de digitos",
        frame
    )

    tecla = cv2.waitKey(1) & 0xFF

    if tecla == ord("s"):
        cv2.imwrite("evidencia_escritorio.jpg", frame)
        print("Evidencia guardada")

    if tecla == ord("q"):
        break

camara.release()
cv2.destroyAllWindows()