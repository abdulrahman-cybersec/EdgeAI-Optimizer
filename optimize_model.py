import tensorflow as tf

model = tf.keras.applications.MobileNetV2(
    weights="imagenet",
    include_top=True
)

print("Original model loaded")

converter = tf.lite.TFLiteConverter.from_keras_model(model)

converter.optimizations = [
    tf.lite.Optimize.DEFAULT
]

tflite_model = converter.convert()

with open("mobilenet_arm_optimized.tflite", "wb") as f:
    f.write(tflite_model)

print("Optimization completed")
