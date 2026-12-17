"""Protect per-command acceptance from negative-class loss dominance."""
import numpy as np
from tkws_demo.common import load_config
from tkws_demo.metrics import calibrate
from tkws_demo.workflow import TaskCheckpoint, task_selection_key


def test_feasible_per_command_targets_take_priority_over_larger_mean_recall():
    y = np.r_[np.repeat(np.arange(3), 10), np.repeat(3, 20), np.repeat(4, 10)]
    p = np.zeros((60, 5), np.float32)
    p[np.arange(60), y] = .95
    for k in range(3):
        for i in [k * 10 + 8, k * 10 + 9]:
            p[i] = 0; p[i, k] = .7; p[i, 3] = .3
        for i in [30 + k * 2, 31 + k * 2]:
            p[i] = 0; p[i, k] = .8; p[i, 3] = .2
    p[27] = [0, 0, .7, .3, 0]
    p[28:30] = [0, 0, .05, .95, 0]
    cal = calibrate(y, p, .1, .8)
    assert cal['acceptance_targets_met']
    assert all(r['recall'] >= .8 for r in cal['validation_report']['per_class'][:3])
    assert cal['validation_report']['other_false_accept_rate'] <= .1


def test_task_checkpoint_retains_rare_command_performance_despite_lower_later_loss(monkeypatch):
    import tkws_demo.workflow as workflow
    y = np.repeat(np.arange(5), 10)
    outputs = []
    for correct in [3, 9, 8]:
        p = np.zeros((50, 5), np.float32)
        p[np.arange(50), y] = .95
        for k in range(3):
            p[k * 10 + correct:(k + 1) * 10] = [0, 0, 0, .95, 0]
        outputs.append(p)
    monkeypatch.setattr(workflow, 'probabilities', lambda model, x: outputs.pop(0))
    class Model:
        weight = 0
        def get_weights(self): return [np.array([self.weight])]
        def set_weights(self, weights): self.weight = int(weights[0][0])
    model = Model(); callback = TaskCheckpoint(np.zeros((50, 1)), y, load_config())
    callback.set_model(model)
    for epoch, loss in enumerate([.05, .2, .1]):
        model.weight = epoch + 1
        callback.on_epoch_end(epoch, {'val_loss': loss})
    callback.on_train_end()
    assert model.weight == 2 and callback.best_epoch == 2
    assert callback.rows[1]['acceptance_targets_met']


def test_seed_ranking_protects_worst_command_before_aggregate_loss():
    passing = dict(minimum_command_recall=.8, mean_command_recall=.8, other_false_accept_rate=.1, validation_loss=.4, seed=43)
    failing = dict(minimum_command_recall=.75, mean_command_recall=.9, other_false_accept_rate=.01, validation_loss=.1, seed=42)
    assert task_selection_key(passing) > task_selection_key(failing)
