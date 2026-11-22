"""Train, export and validate the same B model without touching any test set."""
import json
from collections import Counter
import platform
from pathlib import Path
import numpy as np
import tensorflow as tf
import soundfile as sf
from scipy.signal import resample_poly
from math import gcd
from .common import LABELS, config_digest, digest, write_csv, write_json
from .frontend import LogMelFrontend
from .model import build_model, model_cost
from .metrics import calibrate, classification_report, decisions


def load_prepared(root, stage):
    root = Path(root)
    audit = json.loads((root / "audit.json").read_text())
    if audit["stage"] != stage or audit["purpose"] != "real_team_data":
        raise ValueError("Prepared data belongs to another stage or is diagnostic-only.")
    if digest(root / "audio.npz") != audit["audio_sha256"]:
        raise ValueError("Prepared audio checksum mismatch; prepare again.")
    with np.load(root / "audio.npz", allow_pickle=False) as z:
        arrays = {k: z[k] for k in ["pcm", "y", "split"]}
    if digest(root / "records.json") != audit["records_sha256"]:
        raise ValueError("Prepared metadata checksum mismatch; prepare again.")
    records = json.loads((root / "records.json").read_text())
    return arrays, records, audit


def load_noise(root):
    root = Path(root)
    provenance = json.loads((root / "source.json").read_text())
    if provenance.get("source") != "speech_commands_v0.02_training_background_noise":
        raise ValueError("Noise must come from the assigned training background-noise source.")
    files = sorted(root.glob("*.wav"))
    if not files:
        raise ValueError("v1 needs the real training background-noise WAV files.")
    waves = []
    for path in files:
        if provenance.get("sha256", {}).get(path.name) != digest(path):
            raise ValueError(f"Noise provenance/hash missing: {path.name}")
        x, rate = sf.read(path, dtype="float32", always_2d=True)
        x = x.mean(axis=1)
        if rate != 16000:
            g = gcd(rate, 16000); x = resample_poly(x, 16000 // g, rate // g)
        if len(x) < 16000:
            raise ValueError("Noise recordings must contain at least one second.")
        waves.append(np.asarray(x, np.float32))
    return waves


class TrainingBatches(tf.keras.utils.PyDataset):
    """Apply gain, waveform noise and SpecAugment only to training rows."""
    def __init__(self, pcm, y, frontend, cfg, seed, noise=None, sample_weights=None):
        super().__init__(workers=0, use_multiprocessing=False, max_queue_size=1)
        self.pcm, self.y, self.frontend, self.cfg = pcm, y, frontend, cfg
        self.seed, self.noise, self.epoch = seed, noise or [], 0
        self.sample_weights = sample_weights
        self.sampling_probability = None
        if sample_weights is not None:
            weights = np.asarray(sample_weights, dtype=np.float64)
            if weights.shape != (len(y),) or not np.isfinite(weights).all() or np.any(weights <= 0):
                raise ValueError('Training loss weights must be finite, positive and match the rows.')
            self.sampling_probability = weights / weights.sum()
        self.indices = np.arange(len(y))
        self.batch = cfg["training"]["batch_size"]
        self.on_epoch_end()

    def __len__(self):
        return int(np.ceil(len(self.y) / self.batch))

    def on_epoch_end(self):
        self.epoch += 1
        rng = np.random.default_rng(self.seed + self.epoch)
        if self.sampling_probability is None:
            rng.shuffle(self.indices)
        else:
            order = rng.permutation(len(self.y))
            order = order[np.argsort(self.y[order], kind='stable')]
            cumulative = np.cumsum(self.sampling_probability[order])
            cumulative[-1] = 1.0
            for start in range(0, len(self.y), self.batch):
                count = min(self.batch, len(self.y) - start)
                positions = (np.arange(count) + rng.random()) / count
                ids = order[np.searchsorted(cumulative, positions, side='right')]
                rng.shuffle(ids)
                self.indices[start:start + count] = ids

    def __getitem__(self, index):
        rng = np.random.default_rng(self.seed + self.epoch * 100003 + index)
        ids = self.indices[index * self.batch:(index + 1) * self.batch]
        waves = self.pcm[ids].copy()
        c = self.cfg["training"]
        for i, audio in enumerate(waves):
            audio *= 10 ** (rng.uniform(*c["gain_db"]) / 20)
            if self.noise and rng.random() < c["noise_probability"]:
                source = self.noise[rng.integers(len(self.noise))]
                start = rng.integers(len(source) - 16000 + 1)
                bg = source[start:start + 16000].copy()
                rms = max(float(np.sqrt(np.mean(audio ** 2))), 1e-5)
                bg *= rms / max(float(np.sqrt(np.mean(bg ** 2))), 1e-8)
                audio += bg * 10 ** (-rng.uniform(*c["snr_db"]) / 20)
            waves[i] = np.clip(audio, -1, 1)
        x = self.frontend(waves)
        for feature in x:
            fill = float(feature.min())
            for axis, limit in [(0, c["time_mask_frames"]), (1, c["frequency_mask_bins"])]:
                width = int(rng.integers(min(limit, feature.shape[axis]) + 1))
                start = int(rng.integers(feature.shape[axis] - width + 1))
                if axis == 0:
                    feature[start:start + width, :, :] = fill
                else:
                    feature[:, start:start + width, :] = fill
        if self.sample_weights is not None:
            # Importance correction preserves the original weighted-loss objective.
            corrected = self.sample_weights[ids] / (len(self.y) * self.sampling_probability[ids])
            return x, self.y[ids], corrected.astype(np.float32)
        return x, self.y[ids]


def training_weights(records):
    """Balance five training classes and A's other-class subgroups in the loss."""
    if not records or any(r['split'] != 'train' for r in records):
        raise ValueError('Loss weights may use training records only.')
    keys = [(r['label'], (r.get('alt_grup') or 'unspecified')
             if r['label'] == 'diğer' else '') for r in records]
    counts = Counter(keys)
    groups = Counter(label for label, _ in counts)
    if set(groups) != set(LABELS):
        raise ValueError('All five training classes are required for balancing.')
    return np.array([len(records) / (len(LABELS) * groups[label] * counts[(label, group)])
                     for label, group in keys], dtype=np.float32)


def probabilities(model, x, batch=32):
    return np.concatenate([np.asarray(model(x[i:i + batch], training=False))
                           for i in range(0, len(x), batch)])


def validation_mask(arrays, records):
    mask = np.array([split == "val" and bool(r["speaker_id"]) and r["source"] != "tts"
                     for split, r in zip(arrays["split"], records)])
    if any(not np.any(arrays["y"][mask] == k) for k in range(5)):
        raise ValueError("Primary validation needs all five classes with actual speaker identities; ISSAI split-group IDs cannot substitute for speakers.")
    return mask


def task_selection_key(trial):
    return (trial['minimum_command_recall'], trial['mean_command_recall'],
            -trial['other_false_accept_rate'], -trial['validation_loss'], -trial.get('seed', 0))


class TaskCheckpoint(tf.keras.callbacks.Callback):
    """Select weights on the fixed primary validation task, without test access."""
    def __init__(self, x, y, cfg):
        super().__init__()
        self.x, self.y, self.cfg = x, y, cfg
        self.best_key, self.best_weights, self.best_epoch = None, None, None
        self.rows = []

    def on_epoch_end(self, epoch, logs=None):
        logs = logs if logs is not None else {}
        cal = calibrate(self.y, probabilities(self.model, self.x),
                        self.cfg['evaluation']['maximum_other_false_accept_rate'],
                        self.cfg['evaluation']['minimum_command_recall'])
        report = cal['validation_report']
        row = {'epoch': epoch + 1, 'minimum_command_recall': min(r['recall'] for r in report['per_class'][:3]),
               'mean_command_recall': report['mean_command_recall'],
               'other_false_accept_rate': report['other_false_accept_rate'],
               'acceptance_targets_met': cal['acceptance_targets_met'],
               'validation_loss': float(logs['val_loss'])}
        self.rows.append(row)
        logs['val_min_command_recall'] = row['minimum_command_recall']
        logs['val_mean_command_recall'] = row['mean_command_recall']
        logs['val_other_false_accept_rate'] = row['other_false_accept_rate']
        logs['val_command_score'] = row['minimum_command_recall'] + .001 * row['mean_command_recall']
        key = task_selection_key(row)
        if self.best_key is None or key > self.best_key:
            self.best_key, self.best_epoch = key, epoch + 1
            self.best_weights = self.model.get_weights()

    def on_train_end(self, logs=None):
        if self.best_weights is None:
            raise ValueError('No task-validated checkpoint was recorded.')
        self.model.set_weights(self.best_weights)


def train(prepared, out, cfg, stage, noise_root=None):
    if (Path(prepared).parent / 'defer_training').is_file():
        raise ValueError('Corpus preparation completed. Training is deferred pending GPU setup; no long CPU run was started.')
    arrays, records, audit = load_prepared(prepared, stage)
    train_mask, val_mask = arrays["split"] == "train", validation_mask(arrays, records)
    frontend = LogMelFrontend(cfg["frontend"])
    val_x, val_y = frontend(arrays["pcm"][val_mask]), arrays["y"][val_mask]
    noise = load_noise(noise_root) if stage == "v1" and noise_root else []
    if stage == "v1" and not noise:
        raise ValueError("v1 requires the assigned training noise and source.json.")
    out = Path(out)
    if (out / "selection.json").exists():
        raise ValueError("An existing run must not be overwritten; choose a fresh output directory.")
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "config.json", cfg)
    training_records = [r for r, keep in zip(records, train_mask) if keep]
    weights = training_weights(training_records) if cfg['training'].get('loss_weighting') == 'class_and_other_subgroup' else None
    if weights is not None:
        write_json(out / 'training_balance.json', {
            'method': 'Equal total loss weight per class, then per other-class subgroup; training only.',
            'sampling': 'Systematic stratified batches proportional to existing loss weights, with importance correction.',
            'implementation_revision': 'balanced_systematic_batches_v1',
            'scope': 'Same expected weighted loss; batch size, epoch length, data membership and validation unchanged.',
            'rows': len(weights), 'mean_weight': float(weights.mean()),
            'class_weight_totals': {label: float(weights[[r['label'] == label for r in training_records]].sum()) for label in LABELS},
            'validation': 'Original assigned rows and unweighted metrics are unchanged.'})
    trials = []
    for seed in cfg["training"]["seeds"]:
        tf.keras.backend.clear_session()
        model = build_model(frontend.shape, cfg, seed)
        batches = TrainingBatches(arrays["pcm"][train_mask], arrays["y"][train_mask], frontend, cfg, seed, noise, weights)
        checkpoint = TaskCheckpoint(val_x, val_y, cfg)
        early = tf.keras.callbacks.EarlyStopping(monitor="val_command_score", mode='max',
                    patience=cfg["training"]["patience"], restore_best_weights=False)
        history = model.fit(batches, epochs=cfg["training"]["epochs"],
                            validation_data=(val_x, val_y), callbacks=[checkpoint, early], verbose=2)
        p = probabilities(model, val_x)
        loss = float(model.evaluate(val_x, val_y, verbose=0)[0])
        model.save(out / f"seed_{seed}.keras")
        trial = {"seed": seed, "validation_loss": loss, "epochs_run": len(history.history["loss"]),
                 "best_epoch": checkpoint.best_epoch,
                 "accuracy": float(np.mean(p.argmax(1) == val_y))}
        calibrated = calibrate(val_y, p, cfg['evaluation']['maximum_other_false_accept_rate'], cfg['evaluation']['minimum_command_recall'])
        measured = calibrated['validation_report']
        trial.update(minimum_command_recall=min(r['recall'] for r in measured['per_class'][:3]),
                     mean_command_recall=measured['mean_command_recall'],
                     other_false_accept_rate=measured['other_false_accept_rate'],
                     acceptance_targets_met=calibrated['acceptance_targets_met'])
        trials.append(trial)
        write_csv(out / f"seed_{seed}_history.csv", [dict(epoch=i + 1, **{k: float(v[i]) for k,v in history.history.items()}) for i in range(len(history.history["loss"]))])
        write_json(out / f"seed_{seed}_validation.json", classification_report(val_y, p.argmax(1)))
        write_csv(out / f'seed_{seed}_acceptance_history.csv', checkpoint.rows)
        plot_history(history.history, out / f"seed_{seed}_learning_curves.png", seed)
    selected = max(trials, key=task_selection_key)
    write_csv(out / "seed_comparison.csv", trials)
    write_json(out / "selection.json", {"stage": stage, "selected": selected, "all_seeds": trials,
        "training_implementation_revision": "balanced_batches_task_metric_v2",
        "criterion": "Primary validation only: maximize minimum command recall under the shared other-class FA cap; break ties by mean command recall, lower FA, lower validation loss and lower seed.",
        "early_stopping": "Patience 8 on minimum command recall + 0.001 times mean command recall; checkpoint ties use lower FA and validation loss.",
        "config_sha256": config_digest(cfg), "data_audit": audit,
        "noise_provenance": json.loads((Path(noise_root) / "source.json").read_text()) if noise_root else None,
        "data_records_sha256": digest(Path(prepared) / "records.json"),
        "validation_accuracy_mean": float(np.mean([t["accuracy"] for t in trials])),
        "validation_accuracy_std": float(np.std([t["accuracy"] for t in trials])),
        "primary_validation_rows": int(val_mask.sum()),
        "primary_validation": "Only A-assigned validation clips with actual speaker identities; ISSAI proxy groups are not treated as speakers.",
        "tensorflow": tf.__version__, "numpy": np.__version__, "platform": platform.platform()})
    return selected


def convert(model, path, representative=None):
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    if representative is not None:
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.representative_dataset = lambda: ([x[None].astype(np.float32)] for x in representative)
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        converter.inference_input_type = tf.int8
        converter.inference_output_type = tf.int8
    Path(path).write_bytes(converter.convert())


def weight_bytes(path):
    """Count actual int8 conv/dense weight buffers, separately from the file."""
    from tensorflow.lite.python import schema_py_generated as schema
    raw = Path(path).read_bytes()
    m = schema.Model.GetRootAsModel(raw, 0)
    g = m.Subgraphs(0)
    allowed = {schema.BuiltinOperator.CONV_2D, schema.BuiltinOperator.DEPTHWISE_CONV_2D,
               schema.BuiltinOperator.FULLY_CONNECTED}
    buffers, operators = set(), []
    for i in range(g.OperatorsLength()):
        op = g.Operators(i)
        code = m.OperatorCodes(op.OpcodeIndex()).BuiltinCode()
        operators.append(int(code))
        if code in allowed:
            tensor = g.Tensors(op.Inputs(1))
            if tensor.Type() != schema.TensorType.INT8:
                raise ValueError("A convolution/dense weight tensor is not int8.")
            buffers.add(tensor.Buffer())
    return {"int8_weight_bytes": sum(m.Buffers(i).DataLength() for i in buffers),
            "tflite_file_bytes": len(raw), "operator_codes": sorted(set(operators)),
            "scope": "Weight buffers only; excludes biases, activations, metadata and board runtime."}


def export(prepared, run_dir, bundle_dir, stage):
    run_dir, bundle_dir = Path(run_dir), Path(bundle_dir)
    selection = json.loads((run_dir / "selection.json").read_text())
    cfg = json.loads((run_dir / "config.json").read_text())
    arrays, records, audit = load_prepared(prepared, stage)
    if (selection["stage"] != stage or audit != selection["data_audit"] or
            digest(Path(prepared) / "records.json") != selection["data_records_sha256"] or
            config_digest(cfg) != selection["config_sha256"]):
        raise ValueError("Training, export configuration or data provenance changed.")
    if bundle_dir.exists() and any(bundle_dir.iterdir()):
        raise ValueError("Export destination must be empty.")
    bundle_dir.mkdir(parents=True, exist_ok=True)
    model = tf.keras.models.load_model(run_dir / f"seed_{selection['selected']['seed']}.keras")
    frontend = LogMelFrontend(cfg["frontend"])
    train_ids = np.flatnonzero(arrays["split"] == "train")
    rng = np.random.default_rng(selection["selected"]["seed"])
    groups = [rng.permutation(train_ids[arrays["y"][train_ids] == k]) for k in range(5)]
    calibration_ids = np.array([int(g[i]) for i in range(max(map(len, groups))) for g in groups if i < len(g)])[:256]
    representative = frontend(arrays["pcm"][calibration_ids])
    convert(model, bundle_dir / "model_float.tflite")
    costs = model_cost(model)
    if stage == "v1":
        convert(model, bundle_dir / "model_int8.tflite", representative)
        costs.update(weight_bytes(bundle_dir / "model_int8.tflite"))
        costs["int8_weight_budget_passed"] = costs["int8_weight_bytes"] <= cfg["evaluation"]["maximum_int8_weight_bytes"]
    write_json(bundle_dir / "cost.json", costs)
    write_json(bundle_dir / "calibration.json", {"partition": "train", "clip_ids": [records[i]["clip_id"] for i in calibration_ids],
                                                 "used_for_int8": stage == "v1"})
    write_json(bundle_dir / "bundle.json", {"stage": stage, "labels": list(LABELS),
        "float_model": "model_float.tflite", "int8_model": "model_int8.tflite" if stage == "v1" else None,
        "config": cfg, "config_sha256": config_digest(cfg), "selection": selection,
        "model_sha256": {"model_float.tflite": digest(bundle_dir / "model_float.tflite"), **({"model_int8.tflite": digest(bundle_dir / "model_int8.tflite")} if stage == "v1" else {})},
        "acceptance_status": "pending_validation", "frontend_module": "tkws_demo.frontend.LogMelFrontend"})
    evaluate(prepared, bundle_dir)
    return costs


def evaluate(prepared, bundle_dir):
    from .runtime import WindowClassifier
    root = Path(bundle_dir)
    meta = json.loads((root / "bundle.json").read_text())
    arrays, records, audit = load_prepared(prepared, meta["stage"])
    if audit != meta["selection"]["data_audit"]:
        raise ValueError("Validation data differs from the training run.")
    mask = validation_mask(arrays, records)
    indices = np.flatnonzero(mask); y = arrays["y"][mask]
    frontend = LogMelFrontend(meta["config"]["frontend"])
    x = frontend(arrays["pcm"][mask])
    reports, predictions, raw_reports, format_probabilities = {}, [], {}, {}
    for quantized in ([False, True] if meta["int8_model"] else [False]):
        tag = "int8" if quantized else "float"
        # Provisional thresholds are replaced using this validation split only.
        write_json(root / "thresholds.json", {"thresholds": dict.fromkeys(LABELS[:3], 0.0)})
        runtime = WindowClassifier(root, quantized=quantized)
        p = np.stack([runtime.predict_features(feature) for feature in x])
        format_probabilities[tag] = p
        raw_reports[tag] = classification_report(y, p.argmax(1))
        cal = calibrate(y, p, meta["config"]["evaluation"]["maximum_other_false_accept_rate"],
                        meta["config"]["evaluation"]["minimum_command_recall"])
        write_json(root / f"thresholds_{tag}.json", cal)
        report = cal["validation_report"]
        report["targets_met"] = cal["acceptance_targets_met"]
        cv = np.array([records[i]["source"] == "common_voice" for i in indices])
        if cv.any():
            report["common_voice_known_speakers"] = classification_report(y[cv], decisions(p[cv], cal["thresholds"]))
        report["speaker_independence"] = "Primary validation uses actual speaker identities only."
        report["excluded_from_primary_validation"] = int(np.sum(arrays["split"] == "val") - mask.sum())
        reports[tag] = report
        write_csv(root / f"per_class_{tag}.csv", report["per_class"])
        plot_confusion(report, root / f"validation_{tag}_confusion.png", tag)
        pred = decisions(p, cal["thresholds"])
        for j, i in enumerate(indices):
            predictions.append({"format": tag, "clip_id": records[i]["clip_id"],
                "source": records[i]["source"], "true_label": LABELS[y[j]],
                "predicted_label": LABELS[pred[j]], **{f"p_{label}": float(p[j,k]) for k,label in enumerate(LABELS)}})
    chosen = "int8" if meta["int8_model"] else "float"
    (root / "thresholds.json").write_bytes((root / f"thresholds_{chosen}.json").read_bytes())
    comparison = {"reports": reports, "raw_argmax_reports": raw_reports, "scope": "Validation-only; each format uses its own validation-calibrated proposal thresholds. Live acceptance is pending D's rehearsal."}
    if "int8" in reports:
        comparison["int8_minus_float_argmax_accuracy"] = raw_reports["int8"]["accuracy"] - raw_reports["float"]["accuracy"]
        float_thresholds = json.loads((root / "thresholds_float.json").read_text())["thresholds"]
        comparison["int8_at_frozen_float_thresholds"] = classification_report(y, decisions(format_probabilities["int8"], float_thresholds))
        comparison["mean_absolute_probability_difference"] = float(np.mean(np.abs(format_probabilities["int8"] - format_probabilities["float"])))
        comparison["argmax_disagreements"] = int(np.sum(format_probabilities["int8"].argmax(1) != format_probabilities["float"].argmax(1)))
        comparison["int8_minus_float_argmax_mean_command_recall"] = raw_reports["int8"]["mean_command_recall"] - raw_reports["float"]["mean_command_recall"]
    secondary_mask = (arrays["split"] == "val") & ~mask
    if secondary_mask.any():
        runtime = WindowClassifier(root, quantized=bool(meta["int8_model"]))
        secondary_x = frontend(arrays["pcm"][secondary_mask])
        secondary_p = np.stack([runtime.predict_features(feature) for feature in secondary_x])
        comparison["speaker_unverified_validation_diagnostic"] = classification_report(arrays["y"][secondary_mask], decisions(secondary_p, runtime.thresholds))
        comparison["speaker_unverified_validation_diagnostic"]["used_for_selection_or_thresholds"] = False
    write_json(root / "validation.json", comparison)
    write_csv(root / "validation_predictions.csv", predictions)
    meta["acceptance_status"] = "validation_targets_met_live_pending" if reports[chosen]["targets_met"] else "validation_targets_not_met"
    if meta["int8_model"] and not json.loads((root / "cost.json").read_text())["int8_weight_budget_passed"]:
        meta["acceptance_status"] = "int8_weight_budget_exceeded"
    meta["speaker_independence"] = audit["speaker_independence"]
    meta["live_calibration_status"] = "pending joint session with D"
    write_json(root / "bundle.json", meta)
    return comparison


def plot_confusion(report, destination, tag):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cm = np.asarray(report["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(6.3, 5.3), layout="constrained")
    ax.imshow(cm, cmap="Blues")
    for i in range(5):
        for j in range(5):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i,j] > cm.max()/2 else "black")
    ax.set(xticks=range(5), yticks=range(5), xticklabels=LABELS, yticklabels=LABELS,
           xlabel="Predicted class", ylabel="True class",
           title=f"{tag} model — validation clips, n={report['rows']}")
    fig.savefig(destination, dpi=180);plt.close(fig)


def plot_history(history, destination, seed):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4), layout="constrained")
    epoch = np.arange(1, len(history["loss"])+1)
    for ax, key, ylabel in [(axes[0], "loss", "Cross-entropy plus L2 loss"),
                            (axes[1], "accuracy", "Accuracy")]:
        ax.plot(epoch, history[key], label="Training")
        ax.plot(epoch, history["val_"+key], label="Validation speakers")
        ax.set(xlabel="Epoch", ylabel=ylabel);ax.legend()
    fig.suptitle(f"DS-CNN learning curves — seed {seed}")
    fig.savefig(destination, dpi=180);plt.close(fig)
