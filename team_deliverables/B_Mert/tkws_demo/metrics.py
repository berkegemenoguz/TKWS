"""Validation-only class metrics and constrained command thresholds."""
import numpy as np
from .common import LABELS


def decisions(probabilities, thresholds):
    p = np.asarray(probabilities)
    winner = p.argmax(axis=1)
    result = winner.copy()
    for k in range(3):
        result[(winner == k) & (p[:, k] < thresholds[LABELS[k]])] = 3
    return result


def classification_report(y, prediction):
    y, prediction = np.asarray(y), np.asarray(prediction)
    matrix = np.zeros((5, 5), dtype=int)
    np.add.at(matrix, (y, prediction), 1)
    rows = []
    for k, label in enumerate(LABELS):
        tp, support = int(matrix[k, k]), int(matrix[k].sum())
        precision = tp / max(int(matrix[:, k].sum()), 1)
        recall = tp / support if support else None
        f1 = 2 * precision * recall / max(precision + recall, 1e-12) if support else None
        rows.append({"label": label, "support": support, "precision": precision,
                     "recall": recall, "f1": f1})
    other = y == 3
    silence = y == 4
    other_fa = float(np.mean(prediction[other] < 3)) if other.any() else None
    silence_fa = float(np.mean(prediction[silence] < 3)) if silence.any() else None
    recalls = [r["recall"] for r in rows[:3]]
    return {"rows": len(y), "accuracy": float(np.mean(y == prediction)),
            "confusion_matrix": matrix.tolist(), "labels": list(LABELS),
            "per_class": rows, "other_false_accept_rate": other_fa,
            "silence_false_accept_rate": silence_fa,
            "mean_command_recall": float(np.mean(recalls)) if all(x is not None for x in recalls) else None,
            "scope": "A-assigned validation clips only; false accepts per negative clip, not streaming FA/hour."}


def calibrate(y, probabilities, maximum_fa=.1, minimum_recall=.8):
    """Meet every command target when feasible, then maximize mean recall.

    Thresholds only reject the softmax winner. A small exact dynamic program
    accounts for the shared negative budget across the three commands.
    """
    y, p = np.asarray(y), np.asarray(probabilities)
    if any(not np.any(y == k) for k in range(5)):
        raise ValueError("Threshold calibration requires all five validation classes.")
    winners = p.argmax(axis=1)
    budget = int(np.floor(maximum_fa * np.sum(y == 3) + 1e-9))
    options = []
    for k in range(3):
        candidates = np.unique(np.r_[0.0, p[winners == k, k], 1.000001])
        by_cost = {}
        for threshold in candidates:
            accepted = (winners == k) & (p[:, k] >= threshold)
            fa = int(np.sum(accepted & (y == 3)))
            if fa > budget:
                continue
            recall = float(np.sum(accepted & (y == k)) / np.sum(y == k))
            if fa not in by_cost or (recall, float(threshold)) > by_cost[fa][:2]:
                by_cost[fa] = (recall, float(threshold))
        options.append([(cost, score, threshold) for cost, (score, threshold) in by_cost.items()])
    def search(available):
        states = {0: (0.0, [])}
        for choices in available:
            new = {}
            for used, (score, selected) in states.items():
                for cost, recall, threshold in choices:
                    if used + cost <= budget:
                        candidate = (score + recall, selected + [threshold])
                        if used + cost not in new or candidate[0] > new[used + cost][0]:
                            new[used + cost] = candidate
            states = new
        return states
    states = search([[choice for choice in choices if choice[1] >= minimum_recall] for choices in options])
    if not states:
        states = search(options)
    used, (_, selected) = max(states.items(), key=lambda item: (item[1][0], -item[0]))
    thresholds = dict(zip(LABELS[:3], selected))
    report = classification_report(y, decisions(p, thresholds))
    passed = (all(r["recall"] >= minimum_recall for r in report["per_class"][:3])
              and report["other_false_accept_rate"] <= maximum_fa)
    return {"thresholds": thresholds, "validation_report": report,
            "acceptance_targets_met": bool(passed), "negative_budget_used": used,
            "selection": "Validation only; first satisfy every command recall target when feasible under the shared other-class false-accept cap, then maximize mean recall and minimize false accepts. If infeasible, report the best mean-recall proposal as failed.",
            "live_status": "Threshold proposals only; smoothing, cooldown and live calibration belong to D."}
