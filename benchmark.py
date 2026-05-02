import time
import numpy as np
import cv2
import tensorflow as tf


IMAGE_PATH = "sample_images/test.jpg"


def load_image():
    img = cv2.imread(IMAGE_PATH)
    img = cv2.resize(img, (640, 640))
    img = img.astype(np.float32) / 255.0
    return np.expand_dims(img, axis=0)


def benchmark_tflite(model_path, runs=20, use_gpu=False):
    if use_gpu:
        delegates = [tf.lite.experimental.load_delegate("libtensorflowlite_gpu_delegate.so")]
        interpreter = tf.lite.Interpreter(model_path=model_path, experimental_delegates=delegates)
    else:
        interpreter = tf.lite.Interpreter(model_path=model_path)

    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    input_data = load_image()

    times = []

    for _ in range(runs):
        start = time.time()

        interpreter.set_tensor(input_details[0]['index'], input_data)
        interpreter.invoke()

        _ = interpreter.get_tensor(output_details[0]['index'])

        end = time.time()
        times.append((end - start) * 1000)

    return np.mean(times), np.std(times)


def run_benchmark():
    print("📊 Running Benchmark...\n")

    models = {
        "FP32": "best_float32.tflite",
        "FP16": "best_float16.tflite",
        "INT8": "best_int8.tflite",
    }

    for name, path in models.items():
        print(f"🔹 {name} (CPU)")
        mean, std = benchmark_tflite(path)
        print(f"Latency: {mean:.2f} ms ± {std:.2f}\n")

        try:
            print(f"🔹 {name} (GPU)")
            mean, std = benchmark_tflite(path, use_gpu=True)
            print(f"Latency: {mean:.2f} ms ± {std:.2f}\n")
        except:
            print("⚠️ GPU delegate not available\n")


if __name__ == "__main__":
    run_benchmark()