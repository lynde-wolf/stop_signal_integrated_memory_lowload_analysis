# Clean And Shape Data for Analysis
# Output: Every row is a trial, saves to the analysis folder
#
# Experiment 2 uses a single combined task (stop_signal_with_integrated_memory)
# that contains both simple stop signal blocks and integrated memory + stop blocks.
#
# This script splits the data into two output files:
#   1. stop_signal — rows from test_simple_stop_trial (standalone go/stop trials)
#   2. stop_signal_im_task — rows from test_memory_trial + test_integrated_probe_trial
#      (memory encoding + integrated stop+probe trials), reshaped to one row per trial

# ============================================================================
# Imports
# ============================================================================
import numpy as np
import pandas as pd

from experiment_2.config import ProjectConfig

# Initialize configuration
config = ProjectConfig()
PREPROCESSED_DATA_DIR = config.preprocessed_data_dir
ANALYSIS_DIR = config.results_dir

# ============================================================================
# Trial ID constants
# ============================================================================
# Simple stop signal trials (standalone go/stop, no memory component)
SIMPLE_STOP_TRIAL_IDS = ['test_simple_stop_trial']

# Integrated memory + stop signal trials
IM_TASK_TRIAL_IDS = ['test_memory_trial', 'test_integrated_probe_trial']

# Columns to drop during cleaning (metadata not needed for analysis)
COLUMNS_TO_DROP = [
    'internal_node_id', 'view_history', 'attention_check_question',
    'success', 'trial_type', 'trial_index', 'time_elapsed',
    'stimulus', 'exp_stage', 'response_ends_trial', 'SS_stimulus',
    'choices', 'timing_post_trial', 'question', 'exp_id',
    'bot_fingerprint', 'group_index',
]


# ============================================================================
# Functions
# ============================================================================
def load_and_clean_simple_stop(df):
    """Clean and extract simple stop signal trials.

    Simple stop trials are standalone go/stop trials without a memory
    component. Each row is one trial — no reshaping needed.
    """
    df = df.query('exp_stage == "test"').copy()
    df = df[df['trial_id'].isin(SIMPLE_STOP_TRIAL_IDS)]

    # Drop columns that exist in the dataframe
    cols_to_drop = [col for col in COLUMNS_TO_DROP if col in df.columns]
    df.drop(columns=cols_to_drop, inplace=True)

    # Rename columns to match the experiment 1 stop_signal naming convention
    # so downstream subjectwise_metrics.py can process them
    rename_map = {
        'trial_id': 'trial_id',
        'condition': 'condition',
        'SS_trial_type': 'SS_trial_type',
        'correct_trial': 'correct_trial',
        'rt': 'rt',
        'SSD': 'SSD',
        'correct_response': 'correct_response',
        'response': 'response',
        'stim': 'stim',
        'trial_duration': 'trial_duration',
        'stimulus_duration': 'stimulus_duration',
        'SS_duration': 'SS_duration',
        'block_num': 'block_num',
        'current_trial': 'current_trial',
        'block_order': 'block_order',
    }
    # Keep only columns that exist and are in the rename map or are useful
    keep_cols = [c for c in df.columns if c in rename_map]
    df = df[keep_cols]

    # Prefix columns with 'trial_' to match experiment 1 naming for
    # subjectwise_metrics.py compatibility
    prefix_cols = {
        'SS_trial_type': 'trial_SS_trial_type',
        'correct_trial': 'trial_correct_trial',
        'rt': 'trial_rt',
        'SSD': 'trial_SSD',
        'correct_response': 'trial_correct_response',
        'response': 'trial_response',
        'stim': 'trial_stim',
        'trial_duration': 'trial_trial_duration',
        'stimulus_duration': 'trial_stimulus_duration',
        'SS_duration': 'trial_SS_duration',
        'condition': 'trial_condition',
    }
    df.rename(columns=prefix_cols, inplace=True)

    return df


def load_and_clean_im_task(df):
    """Clean and extract integrated memory + stop signal trials.

    These trials have a memory encoding phase (test_memory_trial) followed by
    an integrated stop+probe phase (test_integrated_probe_trial). This function
    filters and reshapes the data so each row represents one trial sequence.
    """
    df = df.query('exp_stage == "test"').copy()
    df = df[df['trial_id'].isin(IM_TASK_TRIAL_IDS)]

    # Drop columns that exist in the dataframe
    cols_to_drop = [col for col in COLUMNS_TO_DROP if col in df.columns]
    df.drop(columns=cols_to_drop, inplace=True)

    return df


def reshape_im_trial_data(df):
    """Reshape integrated memory task data so each row is one trial sequence.

    Pivots test_memory_trial and test_integrated_probe_trial into columns
    prefixed with 'memory_trial_' and 'memory_recognition_' respectively,
    matching the experiment 1 naming convention.
    """
    df_fixed = df.copy()

    # The integrated probe trial is offset by +1 from its memory_trial
    # (same as experiment 1). Adjust probe's current_trial so it matches
    # the memory_trial it belongs to.
    probe_mask = df_fixed['trial_id'] == 'test_integrated_probe_trial'
    df_fixed.loc[probe_mask, 'current_trial'] = (
        df_fixed.loc[probe_mask, 'current_trial'] - 1
    )

    # Get columns to exclude from pivoting
    id_cols = ['current_trial', 'block_num']

    # Select value columns (everything except index and trial_id pivot key)
    value_cols = [col for col in df_fixed.columns
                  if col not in id_cols + ['trial_id']]

    # Melt the data
    melted = df_fixed.melt(
        id_vars=['current_trial', 'block_num', 'trial_id'],
        value_vars=value_cols,
        var_name='metric',
        value_name='value'
    )

    # Map trial_ids to the prefixes that subjectwise_metrics.py expects
    # test_memory_trial -> memory_trial_
    # test_integrated_probe_trial -> this carries both stop signal and
    #   memory recognition data, so we split into stop_trial_ and
    #   memory_recognition_ prefixes
    melted['trial_metric'] = (
        melted['trial_id'].str.replace('test_', '') + '_' + melted['metric']
    )

    # Pivot to one row per trial
    pivoted = melted.pivot_table(
        index=['block_num', 'current_trial'],
        columns='trial_metric',
        values='value',
        aggfunc='first'
    ).reset_index()

    pivoted.columns.name = None

    # Rename integrated_probe_trial columns to match experiment 1 naming:
    # The integrated probe carries both stop signal info and memory recognition
    # info. We need to create aliases for subjectwise_metrics.py.
    rename_map = {}
    for col in pivoted.columns:
        if col.startswith('integrated_probe_trial_'):
            suffix = col.replace('integrated_probe_trial_', '')
            # Stop signal columns (SS_trial_type, SSD, SS_duration, condition,
            # correct_trial, rt, response, correct_response, trial_duration,
            # stimulus_duration, stim)
            if suffix in ['SS_trial_type', 'SSD', 'SS_duration', 'condition',
                          'correct_trial', 'rt', 'response', 'correct_response',
                          'trial_duration', 'stimulus_duration', 'stim']:
                rename_map[col] = f'stop_trial_{suffix}'
            # Memory recognition columns (memory_condition, recognitionLetter,
            # selectedLetters)
            elif suffix in ['memory_condition', 'recognitionLetter',
                            'selectedLetters']:
                rename_map[col] = f'memory_recognition_{suffix}'
            # stimLength is shared — keep on both
            elif suffix == 'stimLength':
                rename_map[col] = f'memory_recognition_{suffix}'
            else:
                rename_map[col] = f'stop_trial_{suffix}'

    pivoted.rename(columns=rename_map, inplace=True)

    # Rename the redundant double-prefix column
    if 'memory_recognition_memory_condition' in pivoted.columns:
        pivoted.rename(
            columns={'memory_recognition_memory_condition':
                     'memory_recognition_condition'},
            inplace=True
        )

    # ---- Derive memory_recognition_correct_trial ----
    # In experiment 2, the integrated probe combines the stop signal with the
    # memory recognition probe. The response keys (x/z) indicate whether the
    # participant thinks the letter was in the memory set:
    #   "in memory set"     → correct response is 'x'
    #   "not in memory set" → correct response is 'z'
    #
    # For GO trials, stop_trial_correct_trial already reflects memory accuracy
    # (correct key press for the probe).
    # For STOP trials:
    #   - Successful stops (no response) → memory accuracy is unknown (NaN)
    #   - Failed stops (responded anyway) → derive from response + condition
    def _derive_memory_correct(row):
        ss_type = row.get('stop_trial_SS_trial_type')
        condition = row.get('memory_recognition_condition')

        if ss_type == 'go':
            return row.get('stop_trial_correct_trial')

        if ss_type == 'stop':
            response = row.get('stop_trial_response')
            if pd.isna(response):
                return np.nan  # successful stop — cannot assess memory
            # Failed stop — check if the memory key was correct
            if condition == 'in memory set' and response == 'x':
                return 1.0
            if condition == 'not in memory set' and response == 'z':
                return 1.0
            if condition in ('in memory set', 'not in memory set'):
                return 0.0
        return np.nan

    pivoted['memory_recognition_correct_trial'] = pivoted.apply(
        _derive_memory_correct, axis=1
    )

    # ---- Derive memory_recognition_rt ----
    # The response time to the integrated probe IS the memory recognition RT
    # (same keypress serves both stop-signal go response and probe response).
    pivoted['memory_recognition_rt'] = pivoted['stop_trial_rt']

    return pivoted


# ============================================================================
# Main
# ============================================================================
def main():
    """Main function to clean and shape data for analysis."""
    # Collect DataFrames for each output task type
    stop_signal_dfs = []
    im_task_dfs = []

    # Process each subject's folder individually
    for subject_dir in PREPROCESSED_DATA_DIR.iterdir():
        if not subject_dir.is_dir():
            continue

        print(f"Processing subject: {subject_dir.name}")

        # Process the stop_signal_with_integrated_memory task
        task_dir = subject_dir / 'stop_signal_with_integrated_memory'
        if not task_dir.exists():
            print(f"  No stop_signal_with_integrated_memory task found")
            continue

        csv_files = list(task_dir.glob('*.csv'))
        if not csv_files:
            print(f"  No CSV files found")
            continue

        csv_file = csv_files[0]
        print(f"  Using file: {csv_file.name}")

        participant_df = pd.read_csv(csv_file)

        # === Simple stop signal trials ===
        simple_stop_df = load_and_clean_simple_stop(participant_df)
        if len(simple_stop_df) > 0:
            simple_stop_df['participant_id'] = subject_dir.name

            # Save individual file
            output_file = (subject_dir
                           / f"reshaped_stop_signal_data_{subject_dir.name}.csv")
            simple_stop_df.to_csv(output_file, index=False)
            print(f"  Saved simple stop data: {len(simple_stop_df)} trials")
            stop_signal_dfs.append(simple_stop_df)
        else:
            print(f"  No simple stop trials found")

        # === Integrated memory + stop trials ===
        im_df = load_and_clean_im_task(participant_df)
        if len(im_df) > 0:
            reshaped_im = reshape_im_trial_data(im_df)
            reshaped_im['participant_id'] = subject_dir.name

            # Save individual file
            output_file = (subject_dir
                           / f"reshaped_stop_signal_im_task_data_{subject_dir.name}.csv")
            reshaped_im.to_csv(output_file, index=False)
            print(f"  Saved IM task data: {len(reshaped_im)} trials")
            im_task_dfs.append(reshaped_im)
        else:
            print(f"  No IM task trials found")

    # Save combined output files
    if stop_signal_dfs:
        combined_stop = pd.concat(stop_signal_dfs, ignore_index=True)
        output_path = ANALYSIS_DIR / 'all_participants_reshaped_data_stop_signal.csv'
        combined_stop.to_csv(output_path, index=False)
        print(f"\nSaved combined stop signal data to: {output_path}")
        print(f"Total participants: {combined_stop['participant_id'].nunique()}")
        print(f"Total trials: {len(combined_stop)}")
    else:
        print("\nNo stop signal data found across any participants")

    if im_task_dfs:
        combined_im = pd.concat(im_task_dfs, ignore_index=True)
        output_path = ANALYSIS_DIR / 'all_participants_reshaped_data_stop_signal_im_task.csv'
        combined_im.to_csv(output_path, index=False)
        print(f"\nSaved combined IM task data to: {output_path}")
        print(f"Total participants: {combined_im['participant_id'].nunique()}")
        print(f"Total trials: {len(combined_im)}")
    else:
        print("\nNo IM task data found across any participants")


if __name__ == "__main__":
    main()
