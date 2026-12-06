# Proyecto de Seminario 2

Proyecto de visión por computadora y aprendizaje automático con OpenCV y TensorFlow Lite.

## Contenido

- `Tarea_9_4_12_26.ipynb`: prácticas de procesamiento de imágenes, detección de objetos y rostros, entrenamiento de MNIST y conversión a TensorFlow Lite.
- `S16_HT04_App_Escritorio_Digitos.py`: aplicación de escritorio que reconoce dígitos desde la cámara web usando `mnist_int8.tflite`.
- `mnist.keras`, `mnist_*.tflite`, `gestos*.tflite` y `model.h`: modelos y archivo C generado para las prácticas.
- Archivos PNG, JPG y CSV: resultados y evidencias del proyecto.

## Requisitos

Se recomienda usar una versión de Python compatible con TensorFlow. Instala las dependencias desde la carpeta del proyecto:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

La carpeta `ia/` que se usó durante el desarrollo no se incluye: es un entorno virtual local y debe recrearse en cada equipo.

## Aplicación de reconocimiento de dígitos

Desde la carpeta del proyecto, ejecuta:

```powershell
python S16_HT04_App_Escritorio_Digitos.py
```

La aplicación requiere una cámara web y el archivo `mnist_int8.tflite` en la carpeta actual. Presiona `q` para salir o `s` para guardar una evidencia.

## Cuaderno

Abre `Tarea_9_4_12_26.ipynb` en Google Colab. El cuaderno usa funciones de `google.colab` para cargar archivos y descargar resultados.

Para volver a ejecutar todas las celdas que procesan imágenes, agrega `fruits.jpg` y `smarties.png` a la sesión de Colab. Esos archivos originales no están incluidos en el repositorio; los resultados guardados e incrustados en el cuaderno sí se conservaron.
