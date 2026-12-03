"""Stage 2 measurement contracts on small, hand-checkable arrays."""
import numpy as np
import pytest

from analyse2 import (Layout, block_outputs, endpoint_angles, gap_keep, gap_report,
                      nearest_map, network_readouts, query_halves, reference_matrices)
from layerspace.space import class_reference


def layout(a, b):
    return Layout(['a', 'b'], [a, b], [dict(family='test', signal='labels', arch='vit', endpoint='out')] * 2)


def test_nearest_map_tau_share_and_tie_rule():
    m = nearest_map(np.array([[0.3, 0.1, 0.5], [0.3, 0.1, 0.1], [0.6, 0.6, 0.2]]), np.array([0.1, 0, 0.2]))
    assert m['index'].tolist() == [1, 1, 2]
    assert m['depth'].tolist() == [0.5, 0.5, 1.0]
    assert (m['hit_min'], m['hit_max']) == (0.5, 1)
    assert m['mean_angle'] == pytest.approx(0.4 / 3)
    assert m['mean_ratio'] == pytest.approx(1)
    assert m['share_hit'] == pytest.approx(2 / 3)
    assert m['tau_b'] == pytest.approx(np.sqrt(2 / 3))
    assert m['ties'] == m['undefined_ratio'] == 1
    constant = nearest_map(np.array([[0.3, 0.1], [0.5, 0.2]]), np.ones(2))
    assert constant['tau_b'] is None and constant['share_hit'] == 0.5
    assert nearest_map(np.empty((3, 0)), np.ones(3)) is None


def test_early_late_odd_and_target_unrestricted():
    assert query_halves([1, 3, 5, 7, 9], np.arange(5), 5) == (3, 8)
    lay = layout(['stem', 'b1', 'out'], ['b1', 'out'])
    t = np.zeros((5, 5))
    t[:3, 3:] = [[0.8, 0.2], [0.8, 0.4], [0.6, 0.9]]
    t[3:, :3] = t[:3, 3:].T
    m = network_readouts(t, lay)['matrices']
    # A's early queries both find B's late site; B's early/late minima are 0.6 and 0.2.
    assert m['first_half'][0, 1] == pytest.approx((0.3 + 0.6) / 2)
    assert m['second_half'][0, 1] == pytest.approx((0.6 + 0.2) / 2)


def test_endpoint_by_name_not_position_and_unavailable():
    lay = layout(['b1', 'out', 'extra'], ['out', 'b1'])
    t = np.arange(25).reshape(5, 5)
    assert endpoint_angles(t, lay)[0, 1] == t[1, 3]
    keep = [np.array([True, False, True]), np.ones(2, bool)]
    assert np.isnan(endpoint_angles(t, lay, keep)[0, 1])
    reduced_t, reduced = lay.subset(t, keep)
    assert np.isnan(endpoint_angles(reduced_t, reduced)[0, 1])


def test_block_selection_uses_indices_in_block_chain():
    sites = ['stem', *[f'b{i}' for i in range(1, 13)], 'pool', 'out']
    assert block_outputs(sites, 8).tolist() == [1, 3, 4, 6, 7, 9, 10, 12]
    assert block_outputs(sites).tolist() == list(range(1, 13))
    assert block_outputs(sites[:9] + ['pool'], 8).tolist() == list(range(1, 9))


def test_gap_filter_freezes_chain_and_uses_surviving_candidates():
    lay = layout(['stem', 'b1', 'b2', 'b3', 'out'], ['b1', 'b2', 'out'])
    t = np.full((8, 8), 0.9)
    np.fill_diagonal(t, 0)
    for i, a in enumerate([0.2, 0.4, 0.6, 0.8]):
        t[i, i + 1] = t[i + 1, i] = a
    t[:5, 5:] = [[0.2, 0.1, 0.3], [0.2, 0.1, 0.3], [0.2, 0.1, 0.3], [0.7, 0.1, 0.2], [0.3, 0.1, 0.2]]
    t[5:, :5] = t[:5, 5:].T
    counts = [[12, 0, 0, 0, 30], [0, 18, 0]]
    keep = gap_keep(counts)
    assert gap_report(counts, lay, ['ties15'] * 2)['flagged_sites'][0]['affected_share'] == 12 / 2000
    result = network_readouts(t, lay, keep=keep)
    m = result['maps']['a>b']
    assert m['query_index'].tolist() == [1, 2, 3]
    assert m['index'].tolist() == [0, 0, 2] and m['depth'].tolist() == [0, 0, 1]
    assert m['share_hit'] == 1  # two distinct hits out of two surviving targets
    assert m['ratio'].tolist() == pytest.approx([0.2 / 0.3, 0.2 / 0.5, 0.2 / 0.7])
    assert result['matrices']['first_half'][0, 1] == pytest.approx(0.2)
    assert np.isnan(result['matrices']['endpoint'][0, 1])
    keep[0][:3] = False
    result = network_readouts(t, lay, keep=keep)
    assert np.isnan(result['matrices']['first_half'][0, 1])
    keep[0][3] = False
    result = network_readouts(t, lay, keep=keep)
    assert result['maps']['a>b'] is None and result['maps']['b>a'] is None
    assert np.isnan(result['matrices']['path'][0, 1])


def test_within_class_reference_matches_library_including_diagonal():
    b = np.array([[[1000, 2000], [2000, 3000]], [[4000, 5000], [5000, 6000]]])
    d = np.array([[1, 2], [3, 4]])
    counts = np.array([700, 1300])
    stats = [dict(class_counts=counts, layers=[{'ea100': {'p1': dict(s_off=B.sum()-D.sum(), s_diag=D.sum(),
                                                                    block=B, block_diag=D)}} for B, D in zip(b, d)])]
    _, cls = reference_matrices(stats, 'inval')
    for i in range(2):
        for j in range(2):
            assert cls[i, j] == pytest.approx(class_reference(b[i], d[i], b[j], d[j], counts))
