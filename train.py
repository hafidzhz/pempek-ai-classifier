import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense
from tensorflow.keras.models import Model
import os

IMG_HEIGHT = 224
IMG_WIDTH = 224
BATCH_SIZE = 32 
DATA_DIR = 'dataset' 

train_datagen = ImageDataGenerator(
    rescale=1./255,             
    rotation_range=20,          
    width_shift_range=0.2,   
    height_shift_range=0.2,    
    shear_range=0.2,   
    zoom_range=0.2,       
    horizontal_flip=True,   
    fill_mode='nearest',
    validation_split=0.2    
)

train_generator = train_datagen.flow_from_directory(
    DATA_DIR,
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    class_mode='binary', 
    subset='training'   
)

validation_generator = train_datagen.flow_from_directory(
    DATA_DIR,
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    class_mode='binary',
    subset='validation'  
)

print(f"Kelas yang ditemukan: {train_generator.class_indices}")

base_model = MobileNetV2(input_shape=(IMG_HEIGHT, IMG_WIDTH, 3),
                         include_top=False,
                         weights='imagenet') 
base_model.trainable = False

x = base_model.output
x = GlobalAveragePooling2D()(x) 
x = Dense(128, activation='relu')(x) 
predictions = Dense(1, activation='sigmoid')(x)

model = Model(inputs=base_model.input, outputs=predictions)

model.compile(optimizer='adam', 
              loss='binary_crossentropy', 
              metrics=['accuracy']) 

model.summary()

EPOCHS = 10

history = model.fit(
    train_generator,
    epochs=EPOCHS,
    validation_data=validation_generator
)

model.save('pempek_vs_submarine_classifier.h5')
print("\nPelatihan Selesai!")
print("Model berhasil disimpan dengan nama pempek_vs_submarine_classifier.h5")