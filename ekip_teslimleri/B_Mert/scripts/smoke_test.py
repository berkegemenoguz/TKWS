#!/usr/bin/env python3
"""Exercise training and full-int8 conversion with non-speech technical fixtures."""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import tensorflow as tf
from tkws_demo.common import load_config, write_json
from tkws_demo.frontend import LogMelFrontend
from tkws_demo.model import build_model, model_cost
from tkws_demo.workflow import convert, weight_bytes


def run(root=".local/technical_smoke"):
    root = Path(root); root.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    frontend = LogMelFrontend(cfg["frontend"])
    rng = np.random.default_rng(42)
    pcm = rng.normal(0, .01, (10, 16000)).astype(np.float32)
    x = frontend(pcm)
    m = build_model(frontend.shape, cfg)
    m.train_on_batch(x[:5], np.arange(5))
    convert(m, root / "structure_float.tflite")
    convert(m, root / "structure_int8.tflite", x)
    outputs = {}
    for tag, dtype in [("float", np.float32), ("int8", np.int8)]:
        it = tf.lite.Interpreter(model_path=str(root / f"structure_{tag}.tflite"), num_threads=1)
        it.allocate_tensors(); inp=it.get_input_details()[0];out=it.get_output_details()[0]
        assert inp["dtype"] == out["dtype"] == dtype
        sample=x[:1]
        if dtype == np.int8:
            scale,zero=inp["quantization"];sample=np.clip(np.rint(sample/scale+zero),-128,127).astype(np.int8)
        it.set_tensor(inp["index"],sample);it.invoke()
        values=it.get_tensor(out["index"])
        assert values.shape==(1,5) and np.isfinite(values).all()
        outputs[tag] = {"input_shape": inp["shape"].tolist(), "output_shape": out["shape"].tolist(),
                        "input_dtype": str(inp["dtype"]), "output_dtype": str(out["dtype"])}
    cost=weight_bytes(root / "structure_int8.tflite")
    assert cost["int8_weight_bytes"] <= cfg["evaluation"]["maximum_int8_weight_bytes"]
    result={"purpose":"technical_non_speech_fixture_only", "training_batch_executed":True,
            "float_and_full_int8_inference_executed":True,"frontend_shape":list(frontend.shape),
            "cost":model_cost(m),"converted_structure":cost,"io":outputs,
            "tensorflow":tf.__version__,"numpy":np.__version__,
            "limitations":"No Turkish corpus or TTS was used. These artifacts and measurements establish software compatibility only; no accuracy, recall, false-accept or board-RAM claim is made."}
    write_json("results/technical_smoke.json",result)
    print("Technical smoke passed; Turkish model training is pending A/C data.")


if __name__ == "__main__":
    run()
