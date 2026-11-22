"""Shared one-window inference API for Basak's demo application."""
import json
from pathlib import Path
import numpy as np
from .common import LABELS, config_digest, digest
from .frontend import LogMelFrontend
from .metrics import decisions


class WindowClassifier:
    """Load an exported B bundle once and classify normalized 16 kHz PCM.

    Args:
        bundle_dir: Export directory containing bundle.json and TFLite files.
        quantized: Use the v1 full-int8 model when available.
    """
    def __init__(self, bundle_dir, quantized=True):
        root = Path(bundle_dir)
        self.metadata = json.loads((root / "bundle.json").read_text(encoding="utf-8"))
        cfg = self.metadata["config"]
        if config_digest(cfg) != self.metadata["config_sha256"]:
            raise ValueError("Bundle configuration checksum mismatch.")
        self.frontend = LogMelFrontend(cfg["frontend"])
        key = "int8_model" if quantized else "float_model"
        if not self.metadata.get(key):
            raise ValueError(f"The bundle has no {key}; use the exported stage's format.")
        model_path = root / self.metadata[key]
        if digest(model_path) != self.metadata["model_sha256"][self.metadata[key]]:
            raise ValueError("Model checksum mismatch.")
        try:
            from ai_edge_litert.interpreter import Interpreter
        except ImportError:
            import tensorflow as tf
            Interpreter = tf.lite.Interpreter
        self.interpreter = Interpreter(model_path=str(root / self.metadata[key]), num_threads=1)
        self.interpreter.allocate_tensors()
        self.input = self.interpreter.get_input_details()[0]
        self.output = self.interpreter.get_output_details()[0]
        if self.input["shape"].tolist() != [1, *self.frontend.shape]:
            raise ValueError("The model input does not match the shared frontend.")
        threshold_path = root / ("thresholds_int8.json" if quantized else "thresholds_float.json")
        if not threshold_path.is_file():
            threshold_path = root / "thresholds.json"
        self.thresholds = json.loads(threshold_path.read_text(encoding="utf-8"))["thresholds"]

    def predict_features(self, features):
        x = np.asarray(features, dtype=np.float32)[None]
        if self.input["dtype"] == np.int8:
            scale, zero = self.input["quantization"]
            if scale <= 0:
                raise ValueError("Invalid int8 input scale.")
            x = np.clip(np.rint(x / scale + zero), -128, 127).astype(np.int8)
        self.interpreter.set_tensor(self.input["index"], x)
        self.interpreter.invoke()
        p = self.interpreter.get_tensor(self.output["index"])[0]
        if self.output["dtype"] == np.int8:
            scale, zero = self.output["quantization"]
            p = (p.astype(np.float32) - zero) * scale
        return p.astype(np.float32)

    def predict_window(self, pcm):
        """Return scores and a thresholded proposal; retain no input audio."""
        p = self.predict_features(self.frontend(pcm))
        prediction = int(decisions(p[None], self.thresholds)[0])
        return {"label": LABELS[prediction], "command": LABELS[prediction] if prediction < 3 else None,
                "confidence": float(p.max()), "scores": dict(zip(LABELS, map(float, p)))}
