import tensorflow as tf
from tensorflow.keras import layers, models


def acff_block(input_tensor, filters=64, depth_reduction=2):
    reduced = layers.Conv2D(filters // depth_reduction, 1, activation='relu')(input_tensor)
    conv1 = layers.DepthwiseConv2D(3, dilation_rate=1, padding='same')(reduced)
    conv2 = layers.DepthwiseConv2D(3, dilation_rate=2, padding='same')(reduced)
    conv3 = layers.DepthwiseConv2D(3, dilation_rate=3, padding='same')(reduced)
    fused = layers.Concatenate()([conv1, conv2, conv3])
    fused = layers.Conv2D(filters, 1, activation='relu')(fused)
    return fused

def build_disaster_model(input_shape=(224, 224, 3), num_classes=5):
    inputs = tf.keras.Input(shape=input_shape)
    x = layers.Conv2D(16, 3, activation='relu', padding='same')(inputs)
    x = layers.MaxPooling2D()(x)
    x = acff_block(x, filters=32)
    x = layers.MaxPooling2D()(x)
    x = acff_block(x, filters=64)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(64, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    return tf.keras.Model(inputs, outputs)
print("model created")