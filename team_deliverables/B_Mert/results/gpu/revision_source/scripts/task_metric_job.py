"""Rank existing v0 checkpoints and train v1 on the prescribed validation task."""
from pathlib import Path
import gc
import json
import shutil
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tkws_demo.common import LABELS, write_json, write_csv, digest
from tkws_demo.workflow import (load_prepared, validation_mask, LogMelFrontend, probabilities,
                                calibrate, task_selection_key, train, export)
from gpu_job import verify_job, require_gpu, pack_results
import tensorflow as tf


def rerank_v0(cfg):
    legacy = ROOT / 'outputs_balanced_loss/runs/v0'
    run = ROOT / 'outputs/runs/v0'
    shutil.copytree(legacy, run, dirs_exist_ok=True)
    saved = json.loads((legacy / 'selection.json').read_text())
    arrays, records, audit = load_prepared(ROOT / 'inputs/prepared_v0', 'v0')
    mask = validation_mask(arrays, records)
    x, y = LogMelFrontend(cfg['frontend'])(arrays['pcm'][mask]), arrays['y'][mask]
    trials = []
    for original in saved['all_seeds']:
        model = tf.keras.models.load_model(run / f"seed_{original['seed']}.keras")
        measured = calibrate(y, probabilities(model, x), cfg['evaluation']['maximum_other_false_accept_rate'],
                             cfg['evaluation']['minimum_command_recall'])
        report = measured['validation_report']
        row = dict(original, minimum_command_recall=min(r['recall'] for r in report['per_class'][:3]),
                   mean_command_recall=report['mean_command_recall'],
                   other_false_accept_rate=report['other_false_accept_rate'],
                   acceptance_targets_met=measured['acceptance_targets_met'])
        trials.append(row)
        print('v0 existing seed task score:', row, flush=True)
    selected = max(trials, key=task_selection_key)
    saved.update(selected=selected, all_seeds=trials,
                 criterion='Re-rank all three existing v0 seed checkpoints by primary-validation minimum command recall, mean recall, lower FA, lower loss and seed.',
                 checkpoint_selection_scope='Historical v0 checkpoints used minimum validation loss within each seed. Only the three-seed ranking is changed; v0 is a baseline, not a controlled ablation of the final v1 checkpoint policy.',
                 seed_selection_revision='task_metric_v2',
                 legacy_selection_sha256=digest(legacy / 'selection.json'))
    write_json(run / 'selection.json', saved)
    write_csv(run / 'seed_comparison.csv', trials)
    export(ROOT / 'inputs/prepared_v0', run, ROOT / 'outputs/models/v0', 'v0')
    del arrays, records, model, x, y
    tf.keras.backend.clear_session(); gc.collect()


def final_v1(cfg):
    prepared = ROOT / 'inputs/prepared_v1'
    run = ROOT / 'outputs/runs/v1'
    train(prepared, run, cfg, 'v1', ROOT / 'data/noise')
    saved = json.loads((run / 'selection.json').read_text())
    comparisons = []
    for trial in saved['all_seeds']:
        seed = trial['seed']
        candidate_run = ROOT / f'outputs/candidate_runs/v1_seed_{seed}'
        candidate_run.mkdir(parents=True, exist_ok=True)
        for name in ['config.json', f'seed_{seed}.keras']:
            shutil.copy2(run / name, candidate_run / name)
        candidate = dict(saved, selected=trial, criterion='Candidate export for validation-only comparison of the same three trained seeds in float and int8.')
        write_json(candidate_run / 'selection.json', candidate)
        bundle = ROOT / f'outputs/candidate_models/v1_seed_{seed}'
        export(prepared, candidate_run, bundle, 'v1')
        meta = json.loads((bundle / 'bundle.json').read_text())
        validation = json.loads((bundle / 'validation.json').read_text())
        reports = list(validation['reports'].values())
        cost = json.loads((bundle / 'cost.json').read_text())
        recalls = [r['recall'] for report in reports for r in report['per_class'][:3]]
        row = dict(seed=seed, all_formats_passed=all(r['targets_met'] for r in reports) and cost['int8_weight_budget_passed'],
                   minimum_recall_all_formats=min(recalls), mean_recall_all_formats=sum(recalls) / len(recalls),
                   maximum_other_FA=max(r['other_false_accept_rate'] for r in reports),
                   validation_loss=trial['validation_loss'],
                   float_recalls={r['label']:r['recall'] for r in validation['reports']['float']['per_class'][:3]},
                   int8_recalls={r['label']:r['recall'] for r in validation['reports']['int8']['per_class'][:3]})
        comparisons.append(row)
        print('v1 genuine candidate:', json.dumps(row, ensure_ascii=False), flush=True)
        tf.keras.backend.clear_session(); gc.collect()
    chosen = max(comparisons, key=lambda r:(r['all_formats_passed'], r['minimum_recall_all_formats'],
                 r['mean_recall_all_formats'], -r['maximum_other_FA'], -r['validation_loss'], -r['seed']))
    saved.update(selected=next(r for r in saved['all_seeds'] if r['seed'] == chosen['seed']),
                 criterion='Validation only: require the fixed recall/FA targets in both float and int8 and the weight budget when any seed is eligible; then rank minimum recall across formats, mean recall, lower FA, loss and seed.',
                 checkpoint_criterion='Within each seed, maximize minimum and mean command recall under the fixed FA cap, then lower FA and validation loss.',
                 post_training_seed_comparison=comparisons,
                 selection_uses_test_data=False)
    write_json(run / 'selection.json', saved)
    write_json(run / 'post_training_seed_comparison.json', comparisons)
    source = ROOT / f"outputs/candidate_models/v1_seed_{chosen['seed']}"
    target = ROOT / 'outputs/models/v1'
    shutil.copytree(source, target)
    meta = json.loads((target / 'bundle.json').read_text()); meta['selection'] = saved
    write_json(target / 'bundle.json', meta)
    print('FINAL v1 selection:', json.dumps(chosen, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    cfg, manifest = verify_job(ROOT)
    require_gpu(ROOT)
    rerank_v0(cfg)
    final_v1(cfg)
    pack_results(ROOT)
