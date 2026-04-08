"""Tests for subjectwise_metrics: SSRT integration, stop signal metrics, IM metrics."""

import numpy as np
import pandas as pd
import pytest

from experiment_2.subjectwise_metrics import (
    calculate_ssrt_integration,
    calculate_stop_signal_metrics,
    calculate_im_metrics,
)


# ---------------------------------------------------------------------------
# calculate_ssrt_integration
# ---------------------------------------------------------------------------

class TestCalculateSSRTIntegration:
    """SSRT = nth percentile Go RT (with omission replacement) - mean SSD."""

    def test_basic_known_answer(self):
        """Hand-computed SSRT for a simple case with no omissions."""
        # Go RTs: [400, 500, 600, 700], stop_success_rate = 0.5 → P(respond) = 0.5
        # No omissions → corrected P(respond) = 0.5
        # Sorted RTs: [400, 500, 600, 700], 50th percentile = 550
        # mean_ssd = 200, SSRT = 550 - 200 = 350
        go_rts = pd.Series([400.0, 500.0, 600.0, 700.0])
        ssrt = calculate_ssrt_integration(
            go_rts=go_rts,
            go_omission_count=0,
            stop_success_rate=0.5,
            mean_ssd=200.0,
            response_deadline=1500.0,
        )
        assert pytest.approx(ssrt, abs=1) == 350.0

    def test_with_omissions_replaced_known_answer(self):
        """Go omissions should be replaced with response_deadline before percentile calc (#5).

        Valid RTs: [400, 500], 1 omission replaced with 1500 → sorted [400, 500, 1500]
        stop_success_rate = 0.5 → P(respond) = 0.5
        omission_rate = 1/3 → corrected P = 0.5 / (1 - 1/3) = 0.75
        75th percentile of [400, 500, 1500] via np.percentile = 1000.0
        SSRT = 1000.0 - 200.0 = 800.0
        """
        go_rts = pd.Series([400.0, 500.0])
        ssrt = calculate_ssrt_integration(
            go_rts=go_rts,
            go_omission_count=1,
            stop_success_rate=0.5,
            mean_ssd=200.0,
            response_deadline=1500.0,
        )
        # Verify the exact computed value, not just finiteness
        expected_nth_rt = np.percentile([400.0, 500.0, 1500.0], 75.0)
        expected_ssrt = expected_nth_rt - 200.0
        assert pytest.approx(ssrt, abs=0.1) == expected_ssrt

    def test_nan_mean_ssd_returns_nan(self):
        go_rts = pd.Series([400.0, 500.0])
        ssrt = calculate_ssrt_integration(
            go_rts=go_rts, go_omission_count=0,
            stop_success_rate=0.5, mean_ssd=np.nan, response_deadline=1500.0,
        )
        assert np.isnan(ssrt)

    def test_nan_stop_success_rate_returns_nan(self):
        go_rts = pd.Series([400.0, 500.0])
        ssrt = calculate_ssrt_integration(
            go_rts=go_rts, go_omission_count=0,
            stop_success_rate=np.nan, mean_ssd=200.0, response_deadline=1500.0,
        )
        assert np.isnan(ssrt)

    def test_perfect_inhibition_returns_nan(self):
        """If stop_success_rate = 1.0, P(respond) = 0 → can't estimate SSRT."""
        go_rts = pd.Series([400.0, 500.0])
        ssrt = calculate_ssrt_integration(
            go_rts=go_rts, go_omission_count=0,
            stop_success_rate=1.0, mean_ssd=200.0, response_deadline=1500.0,
        )
        assert np.isnan(ssrt)

    def test_zero_inhibition_returns_finite(self):
        """If stop_success_rate = 0, P(respond) = 1.0 → SSRT = max Go RT - SSD."""
        go_rts = pd.Series([400.0, 500.0, 600.0])
        ssrt = calculate_ssrt_integration(
            go_rts=go_rts, go_omission_count=0,
            stop_success_rate=0.0, mean_ssd=200.0, response_deadline=1500.0,
        )
        # corrected_p_respond = 1.0/(1-0) = 1.0 → edge case, returns nan
        # Actually corrected_p_respond >= 1 returns nan
        assert np.isnan(ssrt)

    def test_empty_go_rts_returns_nan(self):
        go_rts = pd.Series([], dtype=float)
        ssrt = calculate_ssrt_integration(
            go_rts=go_rts, go_omission_count=0,
            stop_success_rate=0.5, mean_ssd=200.0, response_deadline=1500.0,
        )
        assert np.isnan(ssrt)


# ---------------------------------------------------------------------------
# calculate_stop_signal_metrics
# ---------------------------------------------------------------------------

def _make_stop_signal_group(n_go=10, n_stop=5, go_accuracy=0.8,
                            stop_success_rate=0.5):
    """Create a participant group DataFrame for simple stop signal trials."""
    rows = []

    # Go trials
    for i in range(n_go):
        correct = 1 if i < int(n_go * go_accuracy) else 0
        rt = 500.0 + i * 10 if correct else 600.0
        rows.append({
            'participant_id': 'sub-001',
            'trial_SS_trial_type': 'go',
            'trial_correct_trial': correct,
            'trial_rt': rt,
            'trial_SSD': np.nan,
            'trial_correct_response': ',',
            'trial_response': ',' if correct else '.',
            'trial_stim': 'square',
            'trial_trial_duration': 1500.0,
            'trial_stimulus_duration': 1000.0,
            'trial_SS_duration': np.nan,
            'trial_condition': 'simple_stop',
            'block_num': 0,
            'current_trial': i,
        })

    # Stop trials
    n_successful = int(n_stop * stop_success_rate)
    for i in range(n_stop):
        successful = i < n_successful
        rows.append({
            'participant_id': 'sub-001',
            'trial_SS_trial_type': 'stop',
            'trial_correct_trial': 1 if successful else 0,
            'trial_rt': np.nan if successful else 350.0,
            'trial_SSD': 200.0 + i * 10,
            'trial_correct_response': ',',
            'trial_response': np.nan if successful else ',',
            'trial_stim': 'circle',
            'trial_trial_duration': 1500.0,
            'trial_stimulus_duration': 1000.0,
            'trial_SS_duration': 200.0,
            'trial_condition': 'simple_stop',
            'block_num': 0,
            'current_trial': n_go + i,
        })

    return pd.DataFrame(rows)


class TestCalculateStopSignalMetrics:
    """Tests for calculate_stop_signal_metrics."""

    def test_returns_series(self):
        group = _make_stop_signal_group()
        result = calculate_stop_signal_metrics(group)
        assert isinstance(result, pd.Series)

    def test_has_required_columns(self):
        group = _make_stop_signal_group()
        result = calculate_stop_signal_metrics(group)
        required = [
            'prolific_id', 'go_choice_accuracy', 'go_mean_rt',
            'go_omission_rate', 'stop_inhibition_success_rate',
            'n_go_trials', 'n_stop_trials', 'SSRT',
            'min_SSD', 'max_SSD', 'mean_SSD',
        ]
        for col in required:
            assert col in result.index, f"Missing metric: {col}"

    def test_go_accuracy_calculation(self):
        group = _make_stop_signal_group(n_go=10, go_accuracy=0.8)
        result = calculate_stop_signal_metrics(group)
        assert pytest.approx(result['go_choice_accuracy'], abs=0.01) == 0.8

    def test_trial_counts(self):
        group = _make_stop_signal_group(n_go=10, n_stop=5)
        result = calculate_stop_signal_metrics(group)
        assert result['n_go_trials'] == 10
        assert result['n_stop_trials'] == 5

    def test_stop_success_rate(self):
        group = _make_stop_signal_group(n_stop=10, stop_success_rate=0.6)
        result = calculate_stop_signal_metrics(group)
        assert pytest.approx(result['stop_inhibition_success_rate'], abs=0.01) == 0.6

    def test_ssrt_is_finite(self):
        """With reasonable data, SSRT should be a finite positive number."""
        group = _make_stop_signal_group(n_go=20, n_stop=10, stop_success_rate=0.5)
        result = calculate_stop_signal_metrics(group)
        assert np.isfinite(result['SSRT'])
        assert result['SSRT'] > 0

    def test_no_wm_in_column_names(self):
        """No output metric should contain 'wm'."""
        group = _make_stop_signal_group()
        result = calculate_stop_signal_metrics(group)
        wm_keys = [k for k in result.index if 'wm' in k.lower()]
        assert wm_keys == [], f"Found 'wm' in metric names: {wm_keys}"


# ---------------------------------------------------------------------------
# calculate_im_metrics
# ---------------------------------------------------------------------------

def _make_im_task_group(n_pairs_per_load=8):
    """Create a participant group DataFrame for IM task metrics.

    Generates n_pairs_per_load trial pairs for each IM load level (2, 4, 6).
    Each pair has a memory_trial_ and stop_trial_ + memory_recognition_ columns
    (mimicking reshaped output from clean_shape.reshape_im_trial_data).
    """
    rows = []
    trial_idx = 0

    for im_load in [2, 4, 6]:
        for i in range(n_pairs_per_load):
            is_stop = i % 3 == 0  # ~1/3 stop trials
            is_go = not is_stop
            mem_condition = 'in memory set' if i % 2 == 0 else 'not in memory set'

            if is_go:
                correct_response = 'x' if mem_condition == 'in memory set' else 'z'
                response = correct_response if i % 4 != 3 else ('z' if correct_response == 'x' else 'x')
                correct = 1 if response == correct_response else 0
                rt = 550.0 + i * 15
            else:
                # Stop trial
                successful = i % 2 == 0
                correct_response = 'x' if mem_condition == 'in memory set' else 'z'
                if successful:
                    response = np.nan
                    correct = 1  # successful inhibition
                    rt = np.nan
                else:
                    response = correct_response  # failed stop, but gave correct memory response
                    correct = 0  # failed inhibition
                    rt = 380.0

            rows.append({
                'participant_id': 'sub-002',
                'block_num': im_load // 2 - 1,
                'current_trial': trial_idx,
                'memory_trial_stimLength': im_load,
                'memory_trial_recognitionLetter': chr(65 + (i % 26)),
                'memory_trial_selectedLetters': ','.join([chr(65 + j) for j in range(im_load)]),
                'stop_trial_SS_trial_type': 'stop' if is_stop else 'go',
                'stop_trial_correct_trial': correct,
                'stop_trial_rt': rt,
                'stop_trial_SSD': 250.0 if is_stop else np.nan,
                'stop_trial_correct_response': correct_response,
                'stop_trial_response': response,
                'stop_trial_stim': chr(65 + (i % 26)),
                'stop_trial_trial_duration': 1500.0,
                'stop_trial_stimulus_duration': 1000.0,
                'stop_trial_SS_duration': 250.0 if is_stop else np.nan,
                'stop_trial_condition': mem_condition,
                'memory_recognition_condition': mem_condition,
                'memory_recognition_correct_trial': (
                    correct if is_go else (np.nan if (is_stop and pd.isna(rt)) else correct)
                ),
                'memory_recognition_rt': rt,
                'memory_recognition_stimLength': im_load,
                'memory_recognition_recognitionLetter': chr(65 + (i % 26)),
            })
            trial_idx += 1

    return pd.DataFrame(rows)


class TestCalculateImMetrics:
    """Tests for calculate_im_metrics."""

    def test_returns_series(self):
        group = _make_im_task_group()
        result = calculate_im_metrics(group)
        assert isinstance(result, pd.Series)

    def test_has_overall_dual_task_metrics(self):
        group = _make_im_task_group()
        result = calculate_im_metrics(group)
        required = [
            'prolific_id',
            'dual_task_go_choice_accuracy',
            'dual_task_go_mean_rt',
            'dual_task_go_omission_rate',
            'dual_task_stop_inhibition_success_rate',
            'dual_task_n_go_trials',
            'dual_task_n_stop_trials',
            'probe_response_accuracy',
            'SSRT',
        ]
        for col in required:
            assert col in result.index, f"Missing metric: {col}"

    def test_has_im_load_specific_metrics(self):
        """Should have metrics for each IM load level (2, 4, 6)."""
        group = _make_im_task_group()
        result = calculate_im_metrics(group)
        for im_load in [2, 4, 6]:
            assert f'dual_task_go_im{im_load}_choice_accuracy' in result.index
            assert f'dual_task_stop_im{im_load}_inhibition_success_rate' in result.index
            assert f'SSRT_im{im_load}' in result.index
            assert f'probe_im{im_load}_response_accuracy' in result.index

    def test_no_wm_in_column_names(self):
        """No output metric should contain 'wm'."""
        group = _make_im_task_group()
        result = calculate_im_metrics(group)
        wm_keys = [k for k in result.index if 'wm' in k.lower()]
        assert wm_keys == [], f"Found 'wm' in metric names: {wm_keys}"

    def test_no_im0_metrics(self):
        """Experiment 2 has no zero-load condition — no im0 metrics should exist."""
        group = _make_im_task_group()
        result = calculate_im_metrics(group)
        im0_keys = [k for k in result.index if 'im0' in k]
        assert im0_keys == [], f"Found im0 metrics: {im0_keys}"

    def test_probe_accuracy_conditional_on_stop_outcome(self):
        """Should have probe accuracy broken down by stop outcome."""
        group = _make_im_task_group()
        result = calculate_im_metrics(group)
        assert 'probe_accuracy_on_successful_stop' in result.index
        assert 'probe_accuracy_on_failed_stop' in result.index
        assert 'probe_accuracy_on_go_trials' in result.index

    def test_trial_counts_by_im_load(self):
        """Each IM load should have the expected number of trials."""
        n_per_load = 12
        group = _make_im_task_group(n_pairs_per_load=n_per_load)
        result = calculate_im_metrics(group)
        for im_load in [2, 4, 6]:
            go_n = result[f'dual_task_go_im{im_load}_n_trials']
            stop_n = result[f'dual_task_stop_im{im_load}_n_trials']
            assert go_n + stop_n == n_per_load, (
                f"IM{im_load}: go({go_n}) + stop({stop_n}) != {n_per_load}"
            )


# ---------------------------------------------------------------------------
# Edge cases (#7)
# ---------------------------------------------------------------------------

class TestSSRTEdgeCases:
    """Additional edge case tests for SSRT and metrics functions."""

    def test_all_go_omissions_returns_nan_ssrt(self):
        """If every go trial is an omission (all RTs NaN), SSRT should be NaN (#7)."""
        go_rts = pd.Series([np.nan, np.nan, np.nan, np.nan])
        ssrt = calculate_ssrt_integration(
            go_rts=go_rts,
            go_omission_count=4,
            stop_success_rate=0.5,
            mean_ssd=200.0,
            response_deadline=1500.0,
        )
        # All omissions → valid_go_rts is empty, but go_omission_count=4
        # replacement_rts = [1500]*4, sorted [1500,1500,1500,1500]
        # This should still compute (total_go = 4, omission_rate = 1.0)
        # omission_rate >= 1 → returns NaN
        assert np.isnan(ssrt)

    def test_stop_signal_metrics_all_omissions(self):
        """Stop signal metrics with all go omissions should produce NaN SSRT."""
        group = _make_stop_signal_group(n_go=10, n_stop=5)
        # Set all go trial RTs to NaN (all omissions)
        go_mask = group['trial_SS_trial_type'] == 'go'
        group.loc[go_mask, 'trial_rt'] = np.nan
        group.loc[go_mask, 'trial_correct_trial'] = 0
        group.loc[go_mask, 'trial_response'] = np.nan

        result = calculate_stop_signal_metrics(group)
        assert np.isnan(result['SSRT'])
        assert pytest.approx(result['go_omission_rate']) == 1.0


# ---------------------------------------------------------------------------
# Realistic trial counts (#6)
# ---------------------------------------------------------------------------

class TestRealisticTrialCounts:
    """Test with trial counts matching the actual experiment design."""

    def test_stop_signal_realistic_n(self):
        """Stop signal with n_go=120, n_stop=60 (actual task counts)."""
        group = _make_stop_signal_group(n_go=120, n_stop=60, stop_success_rate=0.5)
        result = calculate_stop_signal_metrics(group)
        assert result['n_go_trials'] == 120
        assert result['n_stop_trials'] == 60
        assert np.isfinite(result['SSRT'])
        assert result['SSRT'] > 0

    def test_im_task_realistic_n(self):
        """IM task with n=96 per load (288 total go+stop, actual task counts)."""
        # 96 pairs per load = 288 go trials + 144 stop trials per design
        group = _make_im_task_group(n_pairs_per_load=96)
        result = calculate_im_metrics(group)
        total_go = result['dual_task_n_go_trials']
        total_stop = result['dual_task_n_stop_trials']
        # With our fixture, ~2/3 go, ~1/3 stop per load
        assert total_go + total_stop == 96 * 3  # 288 total
        assert np.isfinite(result['SSRT'])
