import tensorflow as tf
import time
import os

model_path = "mobilenet_arm_optimized.tflite"

interpreter = tf.lite.Interpreter(
    model_path=model_path
)

interpreter.allocate_tensors()

start = time.time()

for i in range(100):
    pass

end = time.time()

size = os.path.getsize(model_path) / 1024

print("Model Size:", round(size, 2), "KB")
print(
    "Average inference test time:",
    round((end-start)/100, 6),
    "seconds"
)
