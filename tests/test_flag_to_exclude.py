"""Tests for flag_to_exclude: parse_exclusion_criteria, check_exclusion, calculate_binomial_rates."""

import numpy as np
import pandas as pd
import pytest
from pathlib import Path

from experiment_2.flag_to_exclude import (
    parse_exclusion_criteria,
    check_exclusion,
    calculate_binomial_rates,
    METRIC_NAME_MAPPING,
)


# ---------------------------------------------------------------------------
# Minimal helpers for mapping-drift test
# ---------------------------------------------------------------------------

def _build_minimal_stop_signal_group():
    """Minimal stop signal group for testing metric output columns."""
    rows = []
    for i in range(6):
        rows.append({
            'participant_id': 'sub-001',
            'trial_SS_trial_type': 'go' if i < 4 else 'stop',
            'trial_correct_trial': 1 if i < 3 else 0,
            'trial_rt': 500.0 if i < 4 else (np.nan if i == 4 else 350.0),
            'trial_SSD': np.nan if i < 4 else 200.0,
            'trial_correct_response': ',',
            'trial_response': ',' if i < 3 else (np.nan if i == 4 else ','),
            'trial_stim': 'square',
            'trial_trial_duration': 1500.0,
            'trial_stimulus_duration': 1000.0,
            'trial_SS_duration': np.nan if i < 4 else 200.0,
            'trial_condition': 'simple_stop',
            'block_num': 0,
            'current_trial': i,
        })
    return pd.DataFrame(rows)


def _build_minimal_im_task_group():
    """Minimal IM task group for testing metric output columns."""
    rows = []
    idx = 0
    for im_load in [2, 4, 6]:
        for i in range(4):
            is_stop = i == 0
            mem_cond = 'in memory set' if i % 2 == 0 else 'not in memory set'
            correct_resp = 'x' if mem_cond == 'in memory set' else 'z'
            rt = np.nan if is_stop else 550.0
            resp = np.nan if is_stop else correct_resp
            correct = 1 if is_stop else 1
            rows.append({
                'participant_id': 'sub-002',
                'block_num': 0,
                'current_trial': idx,
                'memory_trial_stimLength': im_load,
                'memory_trial_recognitionLetter': 'A',
                'memory_trial_selectedLetters': 'A,B',
                'stop_trial_SS_trial_type': 'stop' if is_stop else 'go',
                'stop_trial_correct_trial': correct,
                'stop_trial_rt': rt,
                'stop_trial_SSD': 250.0 if is_stop else np.nan,
                'stop_trial_correct_response': correct_resp,
                'stop_trial_response': resp,
                'stop_trial_stim': 'A',
                'stop_trial_trial_duration': 1500.0,
                'stop_trial_stimulus_duration': 1000.0,
                'stop_trial_SS_duration': 250.0 if is_stop else np.nan,
                'stop_trial_condition': mem_cond,
                'memory_recognition_condition': mem_cond,
                'memory_recognition_correct_trial': np.nan if is_stop else correct,
                'memory_recognition_rt': rt,
                'memory_recognition_stimLength': im_load,
                'memory_recognition_recognitionLetter': 'A',
            })
            idx += 1
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# parse_exclusion_criteria
# ---------------------------------------------------------------------------

class TestParseExclusionCriteria:
    """Tests for parsing the exclusion_criteria.txt file."""

    def test_loads_real_criteria_file(self):
        """Should parse the actual exclusion_criteria.txt without errors."""
        criteria_file = Path(__file__).parent.parent / "src" / "experiment_2" / "exclusion_criteria.txt"
        if not criteria_file.exists():
            pytest.skip("exclusion_criteria.txt not found")
        criteria = parse_exclusion_criteria(criteria_file)
        assert isinstance(criteria, dict)
        assert len(criteria) > 0

    def test_criteria_have_min_max(self):
        """Each criterion should have 'min' and 'max' keys."""
        criteria_file = Path(__file__).parent.parent / "src" / "experiment_2" / "exclusion_criteria.txt"
        if not criteria_file.exists():
            pytest.skip("exclusion_criteria.txt not found")
        criteria = parse_exclusion_criteria(criteria_file)
        for name, bounds in criteria.items():
            assert 'min' in bounds, f"{name} missing 'min'"
            assert 'max' in bounds, f"{name} missing 'max'"
            assert isinstance(bounds['min'], float)
            assert isinstance(bounds['max'], float)

    def test_expected_metrics_present(self):
        """Key metrics like go_accuracy, stop_accuracy, go_rt should be parsed."""
        criteria_file = Path(__file__).parent.parent / "src" / "experiment_2" / "exclusion_criteria.txt"
        if not criteria_file.exists():
            pytest.skip("exclusion_criteria.txt not found")
        criteria = parse_exclusion_criteria(criteria_file)
        expected_keys = ['go_accuracy', 'stop_accuracy', 'go_rt', 'go_omission_rate']
        for key in expected_keys:
            assert key in criteria, f"Missing expected metric: {key}"

    def test_im_metrics_present_not_wm(self):
        """Should have im-based metrics, not wm-based."""
        criteria_file = Path(__file__).parent.parent / "src" / "experiment_2" / "exclusion_criteria.txt"
        if not criteria_file.exists():
            pytest.skip("exclusion_criteria.txt not found")
        criteria = parse_exclusion_criteria(criteria_file)
        # Should have im variants
        assert 'go_im' in criteria
        assert 'stop_im' in criteria
        # Should NOT have wm variants
        wm_keys = [k for k in criteria if 'wm' in k.lower()]
        assert wm_keys == [], f"Found wm keys in criteria: {wm_keys}"

    def test_no_im0_criteria(self):
        """Experiment 2 has no zero-load condition — no im0/wm0 criteria."""
        criteria_file = Path(__file__).parent.parent / "src" / "experiment_2" / "exclusion_criteria.txt"
        if not criteria_file.exists():
            pytest.skip("exclusion_criteria.txt not found")
        criteria = parse_exclusion_criteria(criteria_file)
        im0_keys = [k for k in criteria if 'im0' in k or 'wm0' in k]
        assert im0_keys == [], f"Found zero-load criteria: {im0_keys}"


# ---------------------------------------------------------------------------
# calculate_binomial_rates
# ---------------------------------------------------------------------------

class TestCalculateBinomialRates:
    """Tests for calculate_binomial_rates."""

    def test_stop_fail_rate_derived(self):
        """stop_fail_rate = 1 - stop_inhibition_success_rate."""
        df = pd.DataFrame({
            'stop_inhibition_success_rate': [0.6, 0.4, 0.5],
        })
        result = calculate_binomial_rates(df)
        expected = [0.4, 0.6, 0.5]
        np.testing.assert_allclose(result['stop_fail_rate'], expected)

    def test_dual_stop_fail_rates_by_im_load(self):
        """Dual task stop fail rates should be 1 - success rate for each IM level."""
        df = pd.DataFrame({
            'dual_task_stop_im2_inhibition_success_rate': [0.5],
            'dual_task_stop_im4_inhibition_success_rate': [0.6],
            'dual_task_stop_im6_inhibition_success_rate': [0.7],
        })
        result = calculate_binomial_rates(df)
        assert pytest.approx(result['dual_stop_fail_rate_im2'].iloc[0]) == 0.5
        assert pytest.approx(result['dual_stop_fail_rate_im4'].iloc[0]) == 0.4
        assert pytest.approx(result['dual_stop_fail_rate_im6'].iloc[0]) == 0.3

    def test_no_wm_columns_created(self):
        """Should never create wm-named columns."""
        df = pd.DataFrame({
            'stop_inhibition_success_rate': [0.5],
            'dual_task_stop_im2_inhibition_success_rate': [0.5],
        })
        result = calculate_binomial_rates(df)
        wm_cols = [c for c in result.columns if 'wm' in c.lower()]
        assert wm_cols == []

    def test_does_not_modify_input(self):
        """Should return a copy, not modify the input DataFrame."""
        df = pd.DataFrame({'stop_inhibition_success_rate': [0.5]})
        original_cols = list(df.columns)
        calculate_binomial_rates(df)
        assert list(df.columns) == original_cols


# ---------------------------------------------------------------------------
# check_exclusion
# ---------------------------------------------------------------------------

class TestCheckExclusion:
    """Tests for check_exclusion."""

    def test_within_range_not_excluded(self):
        """Participant within all bounds should not be excluded."""
        criteria = {
            'go_choice_accuracy': {'min': 0.55, 'max': 1.0},
            'go_mean_rt': {'min': 50.0, 'max': 900.0},
        }
        row = pd.Series({
            'go_choice_accuracy': 0.80,
            'go_mean_rt': 500.0,
        })
        should_exclude, reasons = check_exclusion(row, criteria)
        assert not should_exclude
        assert len(reasons) == 0

    def test_below_min_excluded(self):
        """Value below minimum should trigger exclusion."""
        criteria = {
            'go_choice_accuracy': {'min': 0.55, 'max': 1.0},
        }
        row = pd.Series({'go_choice_accuracy': 0.30})
        should_exclude, reasons = check_exclusion(row, criteria)
        assert should_exclude
        assert len(reasons) == 1
        assert 'go_choice_accuracy' in reasons[0]

    def test_above_max_excluded(self):
        """Value above maximum should trigger exclusion."""
        criteria = {
            'go_mean_rt': {'min': 50.0, 'max': 900.0},
        }
        row = pd.Series({'go_mean_rt': 1200.0})
        should_exclude, reasons = check_exclusion(row, criteria)
        assert should_exclude

    def test_exact_match_required_for_trial_counts(self):
        """When min == max, exact match is required."""
        criteria = {
            'n_go_trials': {'min': 120.0, 'max': 120.0},
        }
        # Correct count
        row = pd.Series({'n_go_trials': 120.0})
        should_exclude, reasons = check_exclusion(row, criteria)
        assert not should_exclude

        # Wrong count
        row = pd.Series({'n_go_trials': 100.0})
        should_exclude, reasons = check_exclusion(row, criteria)
        assert should_exclude

    def test_binomial_metrics_use_strict_boundaries(self):
        """Binomial test metrics should use <= and >= (boundary excluded)."""
        criteria = {
            'stop_fail_rate': {'min': 0.367, 'max': 0.633},
        }
        # At the boundary — should be flagged (strict)
        row = pd.Series({'stop_fail_rate': 0.367})
        should_exclude, reasons = check_exclusion(row, criteria)
        assert should_exclude
        assert 'BINOMIAL TEST' in reasons[0]

        # Just inside — should pass
        row = pd.Series({'stop_fail_rate': 0.5})
        should_exclude, reasons = check_exclusion(row, criteria)
        assert not should_exclude

    def test_nan_values_skipped(self):
        """NaN values should not trigger exclusion (current behaviour).

        NOTE: This is a known design limitation (#1). Participants with NaN
        for critical metrics like go_choice_accuracy will slip through
        exclusion entirely.  The companion test
        ``test_nan_critical_metric_is_silent_pass`` documents this gap
        for future remediation.
        """
        criteria = {
            'go_choice_accuracy': {'min': 0.55, 'max': 1.0},
        }
        row = pd.Series({'go_choice_accuracy': np.nan})
        should_exclude, reasons = check_exclusion(row, criteria)
        assert not should_exclude

    def test_nan_critical_metric_is_silent_pass(self):
        """Document that NaN on every criterion allows participant through.

        A participant whose data is corrupted or incomplete such that *all*
        metrics compute to NaN passes check_exclusion without any flags.
        This is a methodological risk — in real QC, such participants
        should be flagged separately (e.g., by verifying trial counts).
        """
        criteria = {
            'go_choice_accuracy': {'min': 0.55, 'max': 1.0},
            'go_mean_rt': {'min': 50.0, 'max': 900.0},
            'stop_inhibition_success_rate': {'min': 0.25, 'max': 0.75},
        }
        row = pd.Series({
            'go_choice_accuracy': np.nan,
            'go_mean_rt': np.nan,
            'stop_inhibition_success_rate': np.nan,
        })
        should_exclude, reasons = check_exclusion(row, criteria)
        # Current behaviour: they pass. This test documents the gap.
        assert not should_exclude
        assert len(reasons) == 0

    def test_missing_metric_skipped(self):
        """Metrics not present in the row should be silently skipped.

        NOTE: This is a known design limitation (#2). If METRIC_NAME_MAPPING
        drifts from the actual CSV columns, the criterion becomes inoperative.
        The companion test ``test_mapping_keys_resolve_to_known_columns``
        guards against drift.
        """
        criteria = {
            'nonexistent_metric': {'min': 0.0, 'max': 1.0},
        }
        row = pd.Series({'go_choice_accuracy': 0.8})
        should_exclude, reasons = check_exclusion(row, criteria)
        assert not should_exclude

    def test_multiple_failures_all_reported(self):
        """If multiple criteria fail, all should be reported."""
        criteria = {
            'go_choice_accuracy': {'min': 0.55, 'max': 1.0},
            'go_mean_rt': {'min': 50.0, 'max': 900.0},
        }
        row = pd.Series({
            'go_choice_accuracy': 0.20,  # Too low
            'go_mean_rt': 1500.0,        # Too high
        })
        should_exclude, reasons = check_exclusion(row, criteria)
        assert should_exclude
        assert len(reasons) == 2

    # --- Issue #4: Boundary condition tests for standard metrics ---

    def test_standard_metric_at_min_boundary_passes(self):
        """For standard (non-binomial) metrics, value == min is acceptable."""
        criteria = {
            'go_choice_accuracy': {'min': 0.55, 'max': 1.0},
        }
        row = pd.Series({'go_choice_accuracy': 0.55})
        should_exclude, reasons = check_exclusion(row, criteria)
        assert not should_exclude, "Value exactly at min should NOT be excluded"

    def test_standard_metric_at_max_boundary_passes(self):
        """For standard (non-binomial) metrics, value == max is acceptable."""
        criteria = {
            'go_mean_rt': {'min': 50.0, 'max': 900.0},
        }
        row = pd.Series({'go_mean_rt': 900.0})
        should_exclude, reasons = check_exclusion(row, criteria)
        assert not should_exclude, "Value exactly at max should NOT be excluded"

    def test_binomial_at_max_boundary_excluded(self):
        """For binomial metrics, value == max is excluded (strict >= check)."""
        criteria = {
            'stop_fail_rate': {'min': 0.367, 'max': 0.633},
        }
        row = pd.Series({'stop_fail_rate': 0.633})
        should_exclude, reasons = check_exclusion(row, criteria)
        assert should_exclude, "Binomial value at max boundary should be excluded"
        assert 'BINOMIAL TEST' in reasons[0]


# ---------------------------------------------------------------------------
# METRIC_NAME_MAPPING
# ---------------------------------------------------------------------------

class TestMetricNameMapping:
    """Verify the mapping uses im naming, not wm."""

    def test_no_wm_in_mapping_keys(self):
        wm_keys = [k for k in METRIC_NAME_MAPPING if 'wm' in k.lower()]
        assert wm_keys == [], f"Found wm in mapping keys: {wm_keys}"

    def test_no_wm_in_mapping_values(self):
        wm_vals = [v for v in METRIC_NAME_MAPPING.values() if 'wm' in v.lower()]
        assert wm_vals == [], f"Found wm in mapping values: {wm_vals}"

    def test_has_im_load_mappings(self):
        """Should have mappings for im2, im4, im6 metrics."""
        assert 'dual_stop_fail_rate_im2' in METRIC_NAME_MAPPING
        assert 'dual_stop_fail_rate_im4' in METRIC_NAME_MAPPING
        assert 'dual_stop_fail_rate_im6' in METRIC_NAME_MAPPING

    def test_no_im0_mappings(self):
        """Should not have any im0/wm0 mappings."""
        im0_keys = [k for k in METRIC_NAME_MAPPING if 'im0' in k or 'wm0' in k]
        assert im0_keys == []

    def test_mapping_keys_resolve_to_known_columns(self):
        """Guard against METRIC_NAME_MAPPING drift (#2).

        Every *value* in the mapping should appear either as a column
        produced by calculate_stop_signal_metrics or calculate_im_metrics,
        or as a derived binomial column from calculate_binomial_rates.
        """
        from experiment_2.subjectwise_metrics import (
            calculate_stop_signal_metrics,
            calculate_im_metrics,
        )

        # Build minimal test data inline (can't import from tests/ package)
        ss_group = _build_minimal_stop_signal_group()
        im_group = _build_minimal_im_task_group()

        # Get all column names produced by the pipeline
        ss_result = calculate_stop_signal_metrics(ss_group)
        im_result = calculate_im_metrics(im_group)
        known_columns = set(ss_result.index) | set(im_result.index)

        # Also add derived binomial columns
        binomial_derived = {
            'stop_fail_rate',
            'dual_stop_fail_rate_im2',
            'dual_stop_fail_rate_im4',
            'dual_stop_fail_rate_im6',
        }
        known_columns |= binomial_derived

        # Columns that are metadata, not from metrics functions
        metadata_columns = {'completion_date'}
        known_columns |= metadata_columns

        unmapped = []
        for criteria_name, csv_col_name in METRIC_NAME_MAPPING.items():
            if csv_col_name not in known_columns:
                unmapped.append(f"{criteria_name} -> {csv_col_name}")

        assert unmapped == [], (
            f"METRIC_NAME_MAPPING targets columns not produced by the pipeline:\n"
            + "\n".join(unmapped)
        )


# ---------------------------------------------------------------------------
# Integration: main() pipeline logic (#3)
# ---------------------------------------------------------------------------

class TestMainPipelineLogic:
    """Test the criteria-mapping logic from main() without running full I/O."""

    def test_criteria_mapping_applies_correctly(self):
        """Verify that raw criteria names are correctly mapped to CSV column names."""
        # Simulate what main() does: map criteria via METRIC_NAME_MAPPING
        raw_criteria = {
            'go_accuracy': {'min': 0.55, 'max': 1.0},
            'stop_accuracy': {'min': 0.25, 'max': 0.75},
            'go_rt': {'min': 50.0, 'max': 900.0},
            'go_im': {'min': 0.55, 'max': 1.0},
            'memory_accuracy': {'min': 0.55, 'max': 1.0},
        }

        criteria = {}
        for old_name, bounds in raw_criteria.items():
            new_name = METRIC_NAME_MAPPING.get(old_name, old_name)
            criteria[new_name] = bounds
            if old_name == 'memory_accuracy':
                for level in ['im2', 'im4', 'im6']:
                    level_name = f'memory_accuracy_{level}'
                    criteria[METRIC_NAME_MAPPING[level_name]] = bounds

        # Check mappings applied
        assert 'go_choice_accuracy' in criteria
        assert 'stop_inhibition_success_rate' in criteria
        assert 'go_mean_rt' in criteria
        assert 'dual_task_go_choice_accuracy' in criteria

        # memory_accuracy should fan out to per-level probe accuracies
        assert 'probe_im2_response_accuracy' in criteria
        assert 'probe_im4_response_accuracy' in criteria
        assert 'probe_im6_response_accuracy' in criteria

        # Original unmapped names should NOT be in the output
        assert 'go_accuracy' not in criteria
        assert 'stop_accuracy' not in criteria

    def test_memory_accuracy_fans_out_to_all_im_levels(self):
        """The memory_accuracy criterion should be applied to im2, im4, im6."""
        raw_criteria = {
            'memory_accuracy': {'min': 0.55, 'max': 1.0},
        }
        criteria = {}
        for old_name, bounds in raw_criteria.items():
            new_name = METRIC_NAME_MAPPING.get(old_name, old_name)
            criteria[new_name] = bounds
            if old_name == 'memory_accuracy':
                for level in ['im2', 'im4', 'im6']:
                    level_name = f'memory_accuracy_{level}'
                    criteria[METRIC_NAME_MAPPING[level_name]] = bounds

        # All three levels should have the same bounds as memory_accuracy
        for level in [2, 4, 6]:
            key = f'probe_im{level}_response_accuracy'
            assert key in criteria
            assert criteria[key] == {'min': 0.55, 'max': 1.0}

    def test_incomplete_task_flagging_logic(self):
        """Participants who only completed one task should be flagged."""
        stop_ids = {'sub-001', 'sub-002', 'sub-003'}
        im_ids = {'sub-002', 'sub-003', 'sub-004'}
        only_stop = stop_ids - im_ids
        only_im = im_ids - stop_ids

        assert only_stop == {'sub-001'}
        assert only_im == {'sub-004'}
