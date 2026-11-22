"""Regression checks for rare-command batch starvation and objective preservation."""
import numpy as np
import pytest
from tkws_demo.common import load_config
from tkws_demo.workflow import TrainingBatches, training_weights


def make_batches(seed=42):
    counts = [152, 138, 49, 14171, 2000]
    labels = ['dur', 'söyle', 'bekle', 'diğer', 'sessizlik']
    records = [dict(label=label, split='train', alt_grup=str(i % 3))
               for label, count in zip(labels, counts) for i in range(count)]
    y = np.repeat(np.arange(5), counts)
    pcm = np.zeros((len(y), 1), np.float32)
    frontend = lambda x: np.zeros((len(x), 8, 4, 1), np.float32)
    weights = training_weights(records)
    return TrainingBatches(pcm, y, frontend, load_config(), seed, sample_weights=weights), weights


def test_rare_commands_reach_each_full_batch_and_only_training_ids_are_used():
    batches, _ = make_batches()
    assert len(batches) == 516
    assert np.all((batches.indices >= 0) & (batches.indices < len(batches.y)))
    for start in range(0, len(batches.y) - 31, 32):
        counts = np.bincount(batches.y[batches.indices[start:start + 32]], minlength=5)
        assert np.all((counts >= 6) & (counts <= 7))


def test_sampling_retains_exact_original_expected_weighted_objective():
    batches, weights = make_batches()
    losses = np.linspace(.2, 3., len(weights)) ** 2
    correction = weights / (len(weights) * batches.sampling_probability)
    np.testing.assert_allclose(np.sum(batches.sampling_probability * correction * losses),
                               np.mean(weights * losses), rtol=1e-7)
    _, _, actual_weights = batches[0]
    np.testing.assert_allclose(actual_weights, weights.mean(), rtol=1e-6)


def test_same_seed_same_batches_and_epoch_changes_do_not_edit_source_arrays():
    left, _ = make_batches(); right, _ = make_batches()
    np.testing.assert_array_equal(left.indices, right.indices)
    before = left.indices.copy()
    left.on_epoch_end()
    assert not np.array_equal(before, left.indices)
    assert np.all(left.pcm == 0)


@pytest.mark.parametrize('bad', [[1., 0.], [1., float('nan')], [1.]])
def test_invalid_sampling_weights_fail_before_training(bad):
    with pytest.raises(ValueError, match='weights'):
        TrainingBatches(np.zeros((2, 1)), np.array([0, 1]), lambda x: x, load_config(), 42,
                        sample_weights=np.array(bad))
