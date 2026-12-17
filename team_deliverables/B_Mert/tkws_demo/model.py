"""DS-CNN adapted from the same pinned MLPerf Tiny reference used in Week 4."""
import math
import numpy as np
import tensorflow as tf


def build_model(input_shape, cfg, seed=42):
    tf.keras.utils.set_random_seed(seed)
    layers = tf.keras.layers
    reg = tf.keras.regularizers.l2(cfg["model"]["weight_decay"])
    filters = cfg["model"]["filters"]
    inp = layers.Input(shape=input_shape, name="log_mel")
    x = layers.Conv2D(filters, (10, 4), strides=(2, 2), padding="same",
                      kernel_regularizer=reg, name="stem")(inp)
    x = layers.BatchNormalization(name="stem_bn")(x)
    x = layers.ReLU(name="stem_relu")(x)
    x = layers.Dropout(.2)(x)
    for block in range(cfg["model"]["blocks"]):
        x = layers.DepthwiseConv2D(3, padding="same", depthwise_regularizer=reg,
                                   name=f"dw_{block}")(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
        x = layers.Conv2D(filters, 1, padding="same", kernel_regularizer=reg,
                          name=f"pw_{block}")(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
    x = layers.Dropout(.4)(x)
    x = layers.AveragePooling2D((math.ceil(input_shape[0] / 2),
                                 math.ceil(input_shape[1] / 2)))(x)
    out = layers.Dense(len(cfg["labels"]), activation="softmax", name="classes")(layers.Flatten()(x))
    model = tf.keras.Model(inp, out, name="tkws_demo_ds_cnn")
    model.compile(optimizer=tf.keras.optimizers.Adam(cfg["training"]["learning_rate"]),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def model_cost(model):
    """Count convolution/dense MACs for one window, excluding DSP and BN."""
    rows = []
    for layer in model.layers:
        name = type(layer).__name__
        macs = 0
        if name in {"Conv2D", "DepthwiseConv2D"}:
            shape = layer.output.shape
            kernel = layer.get_weights()[0].shape
            macs = int(shape[1] * shape[2] * np.prod(kernel))
        elif name == "Dense":
            macs = int(np.prod(layer.get_weights()[0].shape))
        if macs:
            rows.append({"layer": layer.name, "type": name, "macs": macs})
    return {"parameters_total": model.count_params(),
            "parameters_trainable": sum(int(np.prod(w.shape)) for w in model.trainable_weights),
            "macs_per_window": sum(r["macs"] for r in rows), "layers": rows,
            "scope": "Batch 1 conv/depthwise/dense MACs; excludes frontend, BN, activations and buffering. Peak RAM and board latency remain unmeasured."}
