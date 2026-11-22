#!/usr/bin/env python3
"""TKWS Part B entry point. Run with --help for the single supported workflow."""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
os.environ.setdefault("MPLCONFIGDIR", ".local/matplotlib")
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/demo.json")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("status", help="Show the current handoff state without reading audio.")
    sub.add_parser("inspect", help="Build the fixed architecture and report parameters/MACs.")
    prepare = sub.add_parser("prepare", help="Validate A/C metadata and prepare local audio only.")
    prepare.add_argument("--manifest", required=True)
    prepare.add_argument("--metadata")
    prepare.add_argument("--tts-manifest")
    prepare.add_argument("--registry", default="data/split_registry.json")
    prepare.add_argument("--audio-root", required=True)
    prepare.add_argument("--stage", choices=["v0", "v1"], required=True)
    prepare.add_argument("--out", required=True)
    train = sub.add_parser("train", help="Train three fixed-architecture seeds on development data.")
    train.add_argument("--prepared", required=True)
    train.add_argument("--stage", choices=["v0", "v1"], required=True)
    train.add_argument("--noise-root")
    train.add_argument("--out", required=True)
    export = sub.add_parser("export", help="Export the validation-selected checkpoint.")
    export.add_argument("--prepared", required=True)
    export.add_argument("--run", required=True)
    export.add_argument("--stage", choices=["v0", "v1"], required=True)
    export.add_argument("--out", required=True)
    evaluate = sub.add_parser("evaluate", help="Recompute validation evidence without changing weights.")
    evaluate.add_argument("--prepared", required=True)
    evaluate.add_argument("--bundle", required=True)
    args = parser.parse_args()
    from tkws_demo.common import load_config, write_json
    cfg = load_config(args.config)
    if args.command == "status":
        status = {"state": "infrastructure_ready_real_data_pending",
                  "required_from_A": ["clip list and cutting script", "speaker/split metadata and complete test-exclusion registry", "locally accessible corpus audio"],
                  "required_from_C_for_v1": ["TTS clips and manifest with transcripts/voice/license", "at least 200 clips per bare-stem command"],
                  "model_quality": "not measured", "live_acceptance": "pending D integration",
                  "frontend": cfg["frontend"]["status"]}
        received = Path('results/received_handoff_audit.json')
        if received.exists():
            audit = json.loads(received.read_text(encoding='utf-8'))
            status.update(state=audit['state'],
                required_from_A=[],
                required_local_setup=['MDC account dataset access and a local API key; no full archive download required.'],
                local_MDC_key_present=bool(os.environ.get('MDC_API_KEY')) or Path('.local/mdc_api_key').is_file(),
                corpus_mode='Streaming archives; only assigned crops are retained locally.',
                training_deferred_for_GPU=Path('.local/team_training/defer_training').is_file(),
                required_from_C_for_v1=[],
                received_TTS=audit['C']['accepted_training_rows'],
                TTS_quarantined=audit['C']['quarantined_rows'],
                pending_team_decisions=audit['team_decisions_pending'],
                received_audit_scope='Snapshot from 29 October; rerun scripts/check_team_handoff.py when inputs change.')
        bundles = {}
        for stage in ['v0', 'v1']:
            bundle_path = Path('models') / stage / 'bundle.json'
            if bundle_path.is_file():
                bundle = json.loads(bundle_path.read_text(encoding='utf-8'))
                bundles[stage] = {'acceptance_status': bundle['acceptance_status'],
                                 'selected_seed': bundle['selection']['selected']['seed']}
        if len(bundles) == 2:
            status.update(state='real_models_exported_validation_targets_not_met'
                          if any(b['acceptance_status'] == 'validation_targets_not_met' for b in bundles.values())
                          else 'real_models_exported_check_bundle_acceptance',
                          bundles=bundles, required_from_A=[], required_from_C_for_v1=[],
                          required_local_setup=[], model_quality='Measured; see models/*/validation.json.',
                          training_deferred_for_GPU=False,
                          local_CPU_deferral_marker_present=Path('.local/team_training/defer_training').is_file(),
                          live_acceptance='Unmeasured; pending D microphone rehearsal.')
        print(json.dumps(status, ensure_ascii=False, indent=2))
    elif args.command == "inspect":
        from tkws_demo.frontend import LogMelFrontend
        from tkws_demo.model import build_model, model_cost
        f = LogMelFrontend(cfg["frontend"])
        m = build_model(f.shape, cfg)
        root = Path("models");root.mkdir(exist_ok=True)
        (root / "ds_cnn_architecture.json").write_text(m.to_json(), encoding="utf-8")
        lines = [];m.summary(print_fn=lines.append)
        (root / "model_summary.txt").write_text("\n".join(lines), encoding="utf-8")
        cost = model_cost(m);cost["input_shape"] = list(f.shape)
        cost["state"] = "architecture_only_no_trained_Turkish_weights"
        write_json(root / "architecture_cost.json", cost)
        print(json.dumps(cost, indent=2))
    elif args.command == "prepare":
        from tkws_demo.data import prepare
        print(json.dumps(prepare(args.manifest, args.registry, args.audio_root, args.out,
                                 args.stage, args.metadata, args.tts_manifest), ensure_ascii=False, indent=2))
    elif args.command == "train":
        from tkws_demo.workflow import train
        print(train(args.prepared, args.out, cfg, args.stage, args.noise_root))
    elif args.command == "export":
        from tkws_demo.workflow import export
        print(export(args.prepared, args.run, args.out, args.stage))
    elif args.command == "evaluate":
        from tkws_demo.workflow import evaluate
        print(json.dumps(evaluate(args.prepared, args.bundle), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError) as error:
        raise SystemExit(f"Input not ready: {error}")
