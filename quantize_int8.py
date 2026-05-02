import tensorflow as tf
import numpy as np
import cv2
import os

# Path to your FP32 TFLite model
MODEL_PATH = "best_float32.tflite"
OUTPUT_PATH = "best_int8.tflite"

# Calibration dataset
CALIBRATION_IMAGES = "sample_images/"


def representative_data_gen():
    for img_name in os.listdir(CALIBRATION_IMAGES):
        img_path = os.path.join(CALIBRATION_IMAGES, img_name)

        img = cv2.imread(img_path)
        img = cv2.resize(img, (640, 640))
        img = img.astype(np.float32) / 255.0
        img = np.expand_dims(img, axis=0)

        yield [img]


def quantize():
    converter = tf.lite.TFLiteConverter.from_saved_model("saved_model/")

    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_data_gen

    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.uint8
    converter.inference_output_type = tf.uint8

    tflite_model = converter.convert()

    with open(OUTPUT_PATH, "wb") as f:
        f.write(tflite_model)

    print("✅ INT8 model saved at:", OUTPUT_PATH)


if __name__ == "__main__":
    quantize()