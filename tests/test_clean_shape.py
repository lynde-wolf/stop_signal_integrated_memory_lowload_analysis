"""Tests for clean_shape: load_and_clean_simple_stop, load_and_clean_im_task, reshape_im_trial_data."""

import numpy as np
import pandas as pd
import pytest

from experiment_2.clean_shape import (
    load_and_clean_simple_stop,
    load_and_clean_im_task,
    reshape_im_trial_data,
    COLUMNS_TO_DROP,
    SIMPLE_STOP_TRIAL_IDS,
    IM_TASK_TRIAL_IDS,
)


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------

def _make_simple_stop_df(n_trials=6):
    """Create a minimal DataFrame mimicking simple stop signal trials.

    Simple stop trials use shapes (square/circle) with keys '.' and ','.
    trial_id is 'test_simple_stop_trial'.
    """
    go_stop = ['go', 'go', 'stop', 'go', 'stop', 'go'][:n_trials]
    correct = [1, 1, 1, 0, 0, 1][:n_trials]
    rts = [450.0, 520.0, np.nan, 600.0, 350.0, 480.0][:n_trials]
    ssds = [np.nan, np.nan, 200.0, np.nan, 250.0, np.nan][:n_trials]

    return pd.DataFrame({
        'exp_stage': ['test'] * n_trials,
        'trial_id': ['test_simple_stop_trial'] * n_trials,
        'condition': ['simple_stop'] * n_trials,
        'SS_trial_type': go_stop,
        'correct_trial': correct,
        'rt': rts,
        'SSD': ssds,
        'correct_response': [',', '.', ',', '.', ',', '.'][:n_trials],
        'response': [',', '.', np.nan, ',', '.', '.'][:n_trials],
        'stim': ['square', 'circle', 'square', 'circle', 'square', 'circle'][:n_trials],
        'trial_duration': [1500] * n_trials,
        'stimulus_duration': [1000] * n_trials,
        'SS_duration': [np.nan, np.nan, 200.0, np.nan, 250.0, np.nan][:n_trials],
        'block_num': [0] * n_trials,
        'current_trial': list(range(n_trials)),
        'block_order': [0] * n_trials,
        # Columns that should be dropped
        'internal_node_id': ['node1'] * n_trials,
        'view_history': ['vh'] * n_trials,
        'trial_type': ['html-keyboard-response'] * n_trials,
        'trial_index': list(range(n_trials)),
        'time_elapsed': [1000 * (i + 1) for i in range(n_trials)],
        'stimulus': ['<div>stim</div>'] * n_trials,
        # NOTE: exp_stage is already defined above; do NOT duplicate here (#8)
    })


def _make_im_task_df(n_pairs=3, im_loads=None):
    """Create a minimal DataFrame mimicking integrated memory + stop signal trials.

    Each 'pair' consists of a test_memory_trial followed by a
    test_integrated_probe_trial.  The probe's current_trial is offset by +1
    from the memory trial (matching the real task).

    Args:
        n_pairs: number of memory+probe pairs to generate
        im_loads: list of stimLength values (one per pair); defaults to [2, 4, 6]
    """
    if im_loads is None:
        im_loads = [2, 4, 6][:n_pairs]
    if len(im_loads) < n_pairs:
        im_loads = (im_loads * ((n_pairs // len(im_loads)) + 1))[:n_pairs]

    rows = []
    for i in range(n_pairs):
        base_trial = i * 2  # memory at even, probe at odd (offset +1)
        im_load = im_loads[i]
        go_or_stop = 'go' if i % 2 == 0 else 'stop'
        is_stop = go_or_stop == 'stop'

        mem_condition = 'in memory set' if i % 2 == 0 else 'not in memory set'

        # Memory trial row
        rows.append({
            'exp_stage': 'test',
            'trial_id': 'test_memory_trial',
            'current_trial': base_trial,
            'block_num': 0,
            'stimLength': im_load,
            'memory_condition': mem_condition,
            'recognitionLetter': chr(65 + i),
            'selectedLetters': ','.join([chr(65 + j) for j in range(im_load)]),
            'rt': np.nan,
            'SS_trial_type': np.nan,
            'correct_trial': np.nan,
            'SSD': np.nan,
            'correct_response': np.nan,
            'response': np.nan,
            'stim': np.nan,
            'trial_duration': 3000,
            'stimulus_duration': 2000,
            'SS_duration': np.nan,
            'condition': np.nan,
        })

        # Probe trial row (current_trial is offset +1 from memory)
        probe_rt = np.nan if is_stop else 650.0 + i * 50
        probe_response = np.nan if is_stop else ('x' if mem_condition == 'in memory set' else 'z')
        probe_correct = np.nan if is_stop else 1

        rows.append({
            'exp_stage': 'test',
            'trial_id': 'test_integrated_probe_trial',
            'current_trial': base_trial + 1,  # offset +1
            'block_num': 0,
            'stimLength': im_load,
            'memory_condition': mem_condition,
            'recognitionLetter': chr(65 + i),
            'selectedLetters': ','.join([chr(65 + j) for j in range(im_load)]),
            'SS_trial_type': go_or_stop,
            'correct_trial': probe_correct,
            'rt': probe_rt,
            'SSD': 250.0 if is_stop else np.nan,
            'correct_response': 'x' if mem_condition == 'in memory set' else 'z',
            'response': probe_response,
            'stim': chr(65 + i),
            'trial_duration': 1500,
            'stimulus_duration': 1000,
            'SS_duration': 250.0 if is_stop else np.nan,
            'condition': mem_condition,
        })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# load_and_clean_simple_stop
# ---------------------------------------------------------------------------

class TestLoadAndCleanSimpleStop:
    """Tests for load_and_clean_simple_stop."""

    def test_filters_to_test_stage_only(self):
        """Practice rows should be excluded."""
        df = _make_simple_stop_df()
        # Add practice rows
        practice = df.iloc[:2].copy()
        practice['exp_stage'] = 'practice'
        combined = pd.concat([df, practice], ignore_index=True)

        result = load_and_clean_simple_stop(combined)
        assert len(result) == len(df)

    def test_filters_to_simple_stop_trial_id(self):
        """Only test_simple_stop_trial rows should survive."""
        df = _make_simple_stop_df()
        # Add a non-simple-stop trial
        extra = df.iloc[:1].copy()
        extra['trial_id'] = 'test_memory_trial'
        combined = pd.concat([df, extra], ignore_index=True)

        result = load_and_clean_simple_stop(combined)
        assert all(
            tid in SIMPLE_STOP_TRIAL_IDS
            for tid in result['trial_id'].unique()
        )

    def test_drops_metadata_columns(self):
        """Columns in COLUMNS_TO_DROP should not be in the output."""
        df = _make_simple_stop_df()
        result = load_and_clean_simple_stop(df)
        for col in COLUMNS_TO_DROP:
            assert col not in result.columns

    def test_renames_columns_with_trial_prefix(self):
        """Key columns should be prefixed with 'trial_'."""
        df = _make_simple_stop_df()
        result = load_and_clean_simple_stop(df)
        expected_prefixed = [
            'trial_SS_trial_type', 'trial_correct_trial', 'trial_rt',
            'trial_SSD', 'trial_correct_response', 'trial_response',
            'trial_stim', 'trial_trial_duration', 'trial_stimulus_duration',
            'trial_SS_duration', 'trial_condition',
        ]
        for col in expected_prefixed:
            assert col in result.columns, f"Missing expected column: {col}"

    def test_preserves_block_and_trial_identifiers(self):
        """block_num and current_trial should remain."""
        df = _make_simple_stop_df()
        result = load_and_clean_simple_stop(df)
        assert 'block_num' in result.columns
        assert 'current_trial' in result.columns

    def test_empty_input_returns_empty(self):
        """If no simple stop trials exist, return empty DataFrame."""
        df = _make_im_task_df(n_pairs=2)
        result = load_and_clean_simple_stop(df)
        assert len(result) == 0


# ---------------------------------------------------------------------------
# load_and_clean_im_task
# ---------------------------------------------------------------------------

class TestLoadAndCleanImTask:
    """Tests for load_and_clean_im_task."""

    def test_filters_to_test_stage(self):
        """Practice rows should be excluded."""
        df = _make_im_task_df(n_pairs=3)
        practice = df.iloc[:2].copy()
        practice['exp_stage'] = 'practice'
        combined = pd.concat([df, practice], ignore_index=True)

        result = load_and_clean_im_task(combined)
        assert len(result) == len(df)

    def test_keeps_only_im_trial_ids(self):
        """Only test_memory_trial and test_integrated_probe_trial should survive."""
        df = _make_im_task_df(n_pairs=3)
        extra = df.iloc[:1].copy()
        extra['trial_id'] = 'test_simple_stop_trial'
        combined = pd.concat([df, extra], ignore_index=True)

        result = load_and_clean_im_task(combined)
        assert set(result['trial_id'].unique()).issubset(set(IM_TASK_TRIAL_IDS))

    def test_drops_metadata_columns(self):
        """Columns in COLUMNS_TO_DROP should be removed."""
        df = _make_im_task_df(n_pairs=2)
        # Add some droppable columns
        df['internal_node_id'] = 'node'
        df['view_history'] = 'vh'
        result = load_and_clean_im_task(df)
        assert 'internal_node_id' not in result.columns
        assert 'view_history' not in result.columns

    def test_preserves_trial_id_column(self):
        """trial_id is needed for reshape step and must survive."""
        df = _make_im_task_df(n_pairs=2)
        result = load_and_clean_im_task(df)
        assert 'trial_id' in result.columns


# ---------------------------------------------------------------------------
# reshape_im_trial_data
# ---------------------------------------------------------------------------

class TestReshapeImTrialData:
    """Tests for reshape_im_trial_data (pivot memory+probe pairs into single rows)."""

    def test_one_row_per_trial_pair(self):
        """Each memory+probe pair should become exactly one row."""
        n_pairs = 4
        df = _make_im_task_df(n_pairs=n_pairs, im_loads=[2, 4, 6, 2])
        cleaned = load_and_clean_im_task(df)
        reshaped = reshape_im_trial_data(cleaned)
        assert len(reshaped) == n_pairs

    def test_probe_offset_correction(self):
        """Probe current_trial should be adjusted -1 to align with its memory trial."""
        df = _make_im_task_df(n_pairs=2)
        cleaned = load_and_clean_im_task(df)
        reshaped = reshape_im_trial_data(cleaned)
        # After reshape, current_trial values should match the memory trial indices
        expected_trials = [0, 2]  # base_trial for pairs 0 and 1
        assert sorted(reshaped['current_trial'].tolist()) == sorted(expected_trials)

    def test_stop_trial_columns_present(self):
        """Reshaped data should have stop_trial_ prefixed columns from the probe."""
        df = _make_im_task_df(n_pairs=3)
        cleaned = load_and_clean_im_task(df)
        reshaped = reshape_im_trial_data(cleaned)
        stop_cols = [c for c in reshaped.columns if c.startswith('stop_trial_')]
        assert len(stop_cols) > 0, "No stop_trial_ columns found"
        assert 'stop_trial_SS_trial_type' in reshaped.columns
        assert 'stop_trial_rt' in reshaped.columns
        assert 'stop_trial_SSD' in reshaped.columns

    def test_memory_trial_columns_present(self):
        """Reshaped data should have memory_trial_ prefixed columns from the memory phase."""
        df = _make_im_task_df(n_pairs=3)
        cleaned = load_and_clean_im_task(df)
        reshaped = reshape_im_trial_data(cleaned)
        mem_cols = [c for c in reshaped.columns if c.startswith('memory_trial_')]
        assert len(mem_cols) > 0, "No memory_trial_ columns found"
        assert 'memory_trial_stimLength' in reshaped.columns

    def test_memory_recognition_columns_present(self):
        """Reshaped data should have memory_recognition_ columns for the probe."""
        df = _make_im_task_df(n_pairs=3)
        cleaned = load_and_clean_im_task(df)
        reshaped = reshape_im_trial_data(cleaned)
        assert 'memory_recognition_condition' in reshaped.columns
        assert 'memory_recognition_correct_trial' in reshaped.columns
        assert 'memory_recognition_rt' in reshaped.columns

    def test_no_orphan_rows(self):
        """Every row should have non-NaN stop_trial_SS_trial_type (no orphans from offset bug)."""
        df = _make_im_task_df(n_pairs=6, im_loads=[2, 4, 6, 2, 4, 6])
        cleaned = load_and_clean_im_task(df)
        reshaped = reshape_im_trial_data(cleaned)
        orphans = reshaped[reshaped['stop_trial_SS_trial_type'].isna()]
        assert len(orphans) == 0, f"Found {len(orphans)} orphan rows"

    def test_memory_recognition_correct_trial_go(self):
        """For go trials, memory_recognition_correct_trial should equal stop_trial_correct_trial."""
        df = _make_im_task_df(n_pairs=4, im_loads=[2, 2, 2, 2])
        cleaned = load_and_clean_im_task(df)
        reshaped = reshape_im_trial_data(cleaned)

        go_rows = reshaped[reshaped['stop_trial_SS_trial_type'] == 'go']
        for _, row in go_rows.iterrows():
            expected = row['stop_trial_correct_trial']
            actual = row['memory_recognition_correct_trial']
            if pd.notna(expected):
                assert actual == expected, (
                    f"Go trial memory correct mismatch: expected {expected}, got {actual}"
                )

    def test_memory_recognition_correct_trial_successful_stop(self):
        """For successful stop trials (no response), memory_recognition_correct_trial should be NaN."""
        df = _make_im_task_df(n_pairs=4, im_loads=[2, 2, 2, 2])
        cleaned = load_and_clean_im_task(df)
        reshaped = reshape_im_trial_data(cleaned)

        stop_rows = reshaped[reshaped['stop_trial_SS_trial_type'] == 'stop']
        for _, row in stop_rows.iterrows():
            response = row.get('stop_trial_response')
            if pd.isna(response):
                # Successful stop — memory accuracy is unknown
                assert pd.isna(row['memory_recognition_correct_trial']), \
                    "Successful stop should have NaN memory_recognition_correct_trial"

    def test_memory_recognition_rt_equals_stop_trial_rt(self):
        """memory_recognition_rt should be identical to stop_trial_rt."""
        df = _make_im_task_df(n_pairs=3)
        cleaned = load_and_clean_im_task(df)
        reshaped = reshape_im_trial_data(cleaned)

        for _, row in reshaped.iterrows():
            stop_rt = row['stop_trial_rt']
            mem_rt = row['memory_recognition_rt']
            if pd.notna(stop_rt):
                assert stop_rt == mem_rt
            else:
                assert pd.isna(mem_rt)

    def test_stimlength_preserved(self):
        """memory_trial_stimLength should reflect the IM load levels."""
        im_loads = [2, 4, 6]
        df = _make_im_task_df(n_pairs=3, im_loads=im_loads)
        cleaned = load_and_clean_im_task(df)
        reshaped = reshape_im_trial_data(cleaned)

        actual_loads = sorted(reshaped['memory_trial_stimLength'].dropna().astype(int).tolist())
        assert actual_loads == sorted(im_loads)

    def test_block_num_preserved(self):
        """block_num should survive the reshape."""
        df = _make_im_task_df(n_pairs=3)
        cleaned = load_and_clean_im_task(df)
        reshaped = reshape_im_trial_data(cleaned)
        assert 'block_num' in reshaped.columns


# ---------------------------------------------------------------------------
# Integration: full pipeline on mixed data
# ---------------------------------------------------------------------------

class TestCleanShapeIntegration:
    """End-to-end tests combining simple stop + IM task data."""

    @pytest.fixture
    def mixed_df(self):
        """Create a DataFrame with both simple stop and IM task trials."""
        simple = _make_simple_stop_df(n_trials=4)
        im = _make_im_task_df(n_pairs=3)
        # Ensure both DataFrames have compatible columns
        return pd.concat([simple, im], ignore_index=True)

    def test_simple_stop_excludes_im_trials(self, mixed_df):
        """load_and_clean_simple_stop should ignore IM task trials."""
        result = load_and_clean_simple_stop(mixed_df)
        # All rows should be from simple stop only
        assert len(result) == 4

    def test_im_task_excludes_simple_stop_trials(self, mixed_df):
        """load_and_clean_im_task should ignore simple stop trials."""
        result = load_and_clean_im_task(mixed_df)
        assert set(result['trial_id'].unique()) == {
            'test_memory_trial', 'test_integrated_probe_trial'
        }

    def test_no_wm_references_in_output(self, mixed_df):
        """Output columns should use 'im' naming, never 'wm'."""
        simple_result = load_and_clean_simple_stop(mixed_df)
        im_result = load_and_clean_im_task(mixed_df)
        reshaped = reshape_im_trial_data(im_result)

        for df_name, df in [('simple_stop', simple_result),
                            ('im_task', im_result),
                            ('reshaped', reshaped)]:
            wm_cols = [c for c in df.columns if 'wm' in c.lower()]
            assert wm_cols == [], (
                f"{df_name} still has 'wm' columns: {wm_cols}"
            )


# ---------------------------------------------------------------------------
# Column hygiene tests (#9, #10)
# ---------------------------------------------------------------------------

class TestColumnHygiene:
    """Verify columns are properly renamed and no stale unprefixed columns remain."""

    def test_unprefixed_columns_absent_after_rename(self):
        """Original unprefixed columns (rt, SSD, etc.) should NOT exist after renaming (#10)."""
        df = _make_simple_stop_df()
        result = load_and_clean_simple_stop(df)
        # These raw column names should have been renamed to trial_* prefixed versions
        stale_cols = {'rt', 'SSD', 'SS_trial_type', 'correct_trial',
                      'correct_response', 'response', 'stim',
                      'trial_duration', 'stimulus_duration', 'SS_duration',
                      'condition'}
        surviving_stale = stale_cols & set(result.columns)
        assert surviving_stale == set(), (
            f"Unprefixed columns still present after rename: {surviving_stale}"
        )

    def test_block_order_preserved_in_simple_stop(self):
        """block_order should survive load_and_clean_simple_stop if present (#9)."""
        df = _make_simple_stop_df()
        result = load_and_clean_simple_stop(df)
        # block_order is in the rename_map so it should be kept
        assert 'block_order' in result.columns


# ---------------------------------------------------------------------------
# Pivot collision test (#11)
# ---------------------------------------------------------------------------

class TestPivotCollision:
    """Ensure pivot_table with aggfunc='first' doesn't silently lose data."""

    def test_duplicate_current_trial_detected(self):
        """If two probe trials share a current_trial, data loss would occur.

        This test verifies that our offset correction prevents collisions:
        after subtracting 1 from probe current_trial, every (block_num,
        current_trial) pair should be unique per trial_id.
        """
        df = _make_im_task_df(n_pairs=6, im_loads=[2, 4, 6, 2, 4, 6])
        cleaned = load_and_clean_im_task(df)

        # Apply the offset correction manually (same as reshape_im_trial_data)
        df_fixed = cleaned.copy()
        probe_mask = df_fixed['trial_id'] == 'test_integrated_probe_trial'
        df_fixed.loc[probe_mask, 'current_trial'] = (
            df_fixed.loc[probe_mask, 'current_trial'] - 1
        )

        # Check for uniqueness within each trial_id group
        for trial_id in IM_TASK_TRIAL_IDS:
            subset = df_fixed[df_fixed['trial_id'] == trial_id]
            dupes = subset.duplicated(subset=['block_num', 'current_trial'], keep=False)
            assert not dupes.any(), (
                f"Duplicate (block_num, current_trial) in {trial_id} "
                f"after offset correction — pivot would silently drop data"
            )

    def test_reshape_preserves_all_data(self):
        """Every trial pair's data should survive the pivot — no silent NaN injection."""
        n_pairs = 6
        df = _make_im_task_df(n_pairs=n_pairs, im_loads=[2, 4, 6, 2, 4, 6])
        cleaned = load_and_clean_im_task(df)
        reshaped = reshape_im_trial_data(cleaned)

        # Every pair should have non-NaN memory_trial_stimLength
        assert reshaped['memory_trial_stimLength'].notna().all(), \
            "Some memory_trial_stimLength values are NaN — data was lost in pivot"
