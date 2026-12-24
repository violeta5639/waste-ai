import os
#silenciar alertas
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
from flask import Flask, render_template, request
import tensorflow as tf
from tensorflow.keras.utils import img_to_array
from PIL import Image, ImageOps
import numpy as np

app = Flask(__name__)

# Cargar el modelo entrenado
model = tf.keras.models.load_model("modelo_basura.keras")

class_names = [
    "cardboard",
    "e-waste",
    "glass",
    "metal",
    "organic",
    "paper",
    "plastic",
    "textile",
    "trash"
]

UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


@app.route("/", methods=["GET", "POST"])
def index():

    resultado = None
    confianza = None
    imagen = None

    if request.method == "POST":

        archivo = request.files["imagen"]

        if archivo:

            ruta = os.path.join(UPLOAD_FOLDER, archivo.filename)
            archivo.save(ruta)

            imagen_pil = Image.open(ruta).convert("RGB")
            imagen_modelo = ImageOps.fit(imagen_pil, (224, 224), Image.Resampling.LANCZOS)

            imagen_array = img_to_array(imagen_modelo)
            imagen_array = np.expand_dims(imagen_array, axis=0)

            prediccion = model.predict(imagen_array)

            indice = np.argmax(prediccion[0])

            resultado = class_names[indice].upper()
            confianza = round(
                float(prediccion[0][indice]) * 100,
                2
            )

            imagen = "/" + ruta.replace("\\", "/")

    return render_template(
        "index.html",
        resultado=resultado,
        confianza=confianza,
        imagen=imagen
    )


if __name__ == "__main__":
    app.run(debug=True)
