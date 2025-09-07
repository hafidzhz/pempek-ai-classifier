import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
import sys

try:
    model = tf.keras.models.load_model('pempek_vs_submarine_classifier.h5')
except IOError:
    print("Error: File model 'pempek_vs_submarine_classifier.h5' tidak ditemukan. Pastikan file ini ada di folder yang sama.")
    sys.exit()

def predict_image(image_path, class_labels):
    try:
        img = image.load_img(image_path, target_size=(224, 224))
        
        img_array = image.img_to_array(img)
        
        img_batch = np.expand_dims(img_array, axis=0)
        
        img_preprocessed = img_batch / 255.0
        
        prediction = model.predict(img_preprocessed)
        
        if prediction[0][0] < 0.5:
            predicted_class = class_labels[0]
            confidence = 1 - prediction[0][0]
        else:
            predicted_class = class_labels[1]
            confidence = prediction[0][0]
            
        print("\n--- Hasil Prediksi ---")
        print(f"Gambar: {image_path}")
        print(f"Prediksi: Ini adalah **{predicted_class}**")
        print(f"Tingkat Keyakinan: {confidence:.2%}")
        print("----------------------")

    except FileNotFoundError:
        print(f"Error: File gambar tidak ditemukan di '{image_path}'")
    except Exception as e:
        print(f"Terjadi error saat memproses gambar: {e}")

if __name__ == '__main__':
    CLASS_NAMES = ['kapal_selam', 'pempek_kapal_selam'] 

    if len(sys.argv) > 1:
        image_to_predict = sys.argv[1]
        predict_image(image_to_predict, CLASS_NAMES)
    else:
        print("\nCara Penggunaan:")
        print("python predict.py <path_ke_gambar_anda.jpg>")