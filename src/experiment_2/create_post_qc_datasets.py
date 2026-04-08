"""
Create post-QC datasets containing only subjects that passed all exclusion criteria.

This module filters the stop signal and stop signal + IM metrics to include only
subjects that are not flagged in either task (i.e., passed quality control).
"""
# ============================================================================
# Imports
# ============================================================================
from pathlib import Path

import pandas as pd

try:
    from .config import ProjectConfig
except ImportError:
    from config import ProjectConfig

# ============================================================================
# Functions
# ============================================================================
def load_metrics(results_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load the full metrics CSV files.

    Args:
        results_dir: Path to the results directory

    Returns:
        Tuple of (stop_signal_metrics, im_task_metrics) DataFrames
    """
    stop_metrics_path = results_dir / 'stop_signal_metrics.csv'
    im_metrics_path = results_dir / 'stop_signal_im_task_metrics.csv'

    stop_metrics = pd.read_csv(stop_metrics_path)
    im_metrics = pd.read_csv(im_metrics_path)

    print(f"Loaded {len(stop_metrics)} subjects from stop_signal_metrics.csv")
    print(
        f"Loaded {len(im_metrics)} subjects from "
        "stop_signal_im_task_metrics.csv"
    )

    return stop_metrics, im_metrics


def load_trial_data(results_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load the trial-level data CSV files.

    Args:
        results_dir: Path to the results directory

    Returns:
        Tuple of (stop_signal_trials, im_task_trials) DataFrames
    """
    stop_trials_path = (
        results_dir / 'all_participants_reshaped_data_stop_signal.csv'
    )
    im_trials_path = (
        results_dir / 'all_participants_reshaped_data_stop_signal_im_task.csv'
    )

    stop_trials = pd.read_csv(stop_trials_path)
    im_trials = pd.read_csv(im_trials_path)

    print(
        f"Loaded {len(stop_trials)} trials from "
        "all_participants_reshaped_data_stop_signal.csv"
    )
    print(
        f"Loaded {len(im_trials)} trials from "
        "all_participants_reshaped_data_stop_signal_im_task.csv"
    )

    return stop_trials, im_trials


def load_flagged_subjects(results_dir: Path) -> set[str]:
    """
    Load all flagged subjects from both flagged CSV files.

    Args:
        results_dir: Path to the results directory

    Returns:
        Set of prolific_ids that are flagged
    """
    stop_flagged_path = results_dir / 'stop_signal_metrics__flagged.csv'
    im_flagged_path = results_dir / 'stop_signal_im_task_metrics__flagged.csv'

    flagged_subjects = set()

    # Load stop signal flagged subjects
    if stop_flagged_path.exists():
        stop_flagged = pd.read_csv(stop_flagged_path)
        stop_flagged_ids = set(stop_flagged['prolific_id'].astype(str))
        flagged_subjects.update(stop_flagged_ids)
        print(
            f"Found {len(stop_flagged_ids)} flagged subjects in "
            "stop_signal_metrics__flagged.csv"
        )

    # Load IM flagged subjects
    if im_flagged_path.exists():
        im_flagged = pd.read_csv(im_flagged_path)
        im_flagged_ids = set(im_flagged['prolific_id'].astype(str))
        flagged_subjects.update(im_flagged_ids)
        print(
            f"Found {len(im_flagged_ids)} flagged subjects in "
            "stop_signal_im_task_metrics__flagged.csv"
        )

    print(f"Total unique flagged subjects: {len(flagged_subjects)}")

    return flagged_subjects


def filter_post_qc_subjects(
    stop_metrics: pd.DataFrame,
    im_metrics: pd.DataFrame,
    flagged_subjects: set[str],
) -> tuple[pd.DataFrame, pd.DataFrame, set[str]]:
    """
    Filter metrics to only include subjects that passed QC.

    Args:
        stop_metrics: Full stop signal metrics DataFrame
        im_metrics: Full IM task metrics DataFrame
        flagged_subjects: Set of flagged prolific_ids

    Returns:
        Tuple of (post_qc_stop_metrics, post_qc_im_metrics, post_qc_subjects)
    """
    # Convert prolific_id to string for consistent comparison
    stop_metrics['prolific_id'] = stop_metrics['prolific_id'].astype(str)
    im_metrics['prolific_id'] = im_metrics['prolific_id'].astype(str)

    # Get subjects that have data in both tasks
    stop_subjects = set(stop_metrics['prolific_id'])
    im_subjects = set(im_metrics['prolific_id'])
    subjects_in_both = stop_subjects.intersection(im_subjects)

    print(f"\nSubjects with stop signal data: {len(stop_subjects)}")
    print(f"Subjects with IM data: {len(im_subjects)}")
    print(f"Subjects in both tasks: {len(subjects_in_both)}")

    # Find subjects that passed QC (in both tasks and not flagged)
    post_qc_subjects = subjects_in_both - flagged_subjects

    print(f"Subjects that passed QC: {len(post_qc_subjects)}")

    # Filter the DataFrames
    post_qc_subjects_list = list(post_qc_subjects)
    post_qc_stop = stop_metrics[
        stop_metrics['prolific_id'].isin(post_qc_subjects_list)
    ].copy()
    post_qc_im = im_metrics[
        im_metrics['prolific_id'].isin(post_qc_subjects_list)
    ].copy()

    # Sort by prolific_id for consistency
    post_qc_stop = post_qc_stop.sort_values(
        by='prolific_id'
    ).reset_index(drop=True)
    post_qc_im = post_qc_im.sort_values(
        by='prolific_id'
    ).reset_index(drop=True)

    return post_qc_stop, post_qc_im, post_qc_subjects


def filter_post_qc_trials(
    stop_trials: pd.DataFrame,
    im_trials: pd.DataFrame,
    post_qc_subjects: set[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Filter trial-level data to only include subjects that passed QC.

    Args:
        stop_trials: Full stop signal trial-level DataFrame
        im_trials: Full IM task trial-level DataFrame
        post_qc_subjects: Set of prolific_ids that passed QC

    Returns:
        Tuple of (post_qc_stop_trials, post_qc_im_trials) DataFrames
    """
    # Convert participant_id to string for consistent comparison
    stop_trials['participant_id'] = stop_trials['participant_id'].astype(str)
    im_trials['participant_id'] = im_trials['participant_id'].astype(str)

    # Filter trials to only include post-QC participants
    post_qc_subjects_list = list(post_qc_subjects)
    post_qc_stop_trials = stop_trials[
        stop_trials['participant_id'].isin(post_qc_subjects_list)
    ].copy()
    post_qc_im_trials = im_trials[
        im_trials['participant_id'].isin(post_qc_subjects_list)
    ].copy()

    # Calculate removed trials
    n_removed_stop = len(stop_trials) - len(post_qc_stop_trials)
    n_removed_im = len(im_trials) - len(post_qc_im_trials)

    print("\nTotal trials before QC filtering:")
    print(f"  - Stop signal: {len(stop_trials)}")
    print(f"  - IM task: {len(im_trials)}")
    print("\nTotal trials after QC filtering:")
    print(f"  - Stop signal: {len(post_qc_stop_trials)}")
    print(f"  - IM task: {len(post_qc_im_trials)}")
    print("\nTrials removed:")
    print(f"  - Stop signal: {n_removed_stop}")
    print(f"  - IM task: {n_removed_im}")

    return post_qc_stop_trials, post_qc_im_trials


def save_post_qc_datasets(
    post_qc_stop: pd.DataFrame,
    post_qc_im: pd.DataFrame,
    post_qc_stop_trials: pd.DataFrame,
    post_qc_im_trials: pd.DataFrame,
    results_dir: Path,
) -> None:
    """
    Save the post-QC datasets to CSV files.

    Args:
        post_qc_stop: Post-QC stop signal metrics DataFrame
        post_qc_im: Post-QC IM task metrics DataFrame
        post_qc_stop_trials: Post-QC stop signal trial-level DataFrame
        post_qc_im_trials: Post-QC IM task trial-level DataFrame
        results_dir: Path to the results directory
    """
    # Save metrics
    stop_output_path = results_dir / 'post_qc_stop_signal_metrics.csv'
    im_output_path = results_dir / 'post_qc_stop_signal_im_metrics.csv'

    post_qc_stop.to_csv(stop_output_path, index=False)
    post_qc_im.to_csv(im_output_path, index=False)

    # Save trial-level data
    stop_trials_output_path = results_dir / 'post_qc_stop_signal_trials.csv'
    im_trials_output_path = results_dir / 'post_qc_stop_signal_im_trials.csv'

    post_qc_stop_trials.to_csv(stop_trials_output_path, index=False)
    post_qc_im_trials.to_csv(im_trials_output_path, index=False)

    print("\nSaved post-QC datasets:")
    print("  Metrics:")
    print(f"    - {stop_output_path} ({len(post_qc_stop)} subjects)")
    print(f"    - {im_output_path} ({len(post_qc_im)} subjects)")
    print("  Trial-level data:")
    print(f"    - {stop_trials_output_path} ({len(post_qc_stop_trials)} trials)")
    print(f"    - {im_trials_output_path} ({len(post_qc_im_trials)} trials)")


def create_post_qc_datasets() -> None:
    """
    Main function to create post-QC datasets.

    This function:
    1. Loads the full metrics from both tasks
    2. Loads the trial-level data from both tasks
    3. Identifies all flagged subjects from both flagged CSVs
    4. Filters to only include subjects that:
       - Have data in both tasks
       - Are not flagged in either task
    5. Filters trial-level data to only include post-QC subjects
    6. Saves the filtered datasets as:
       - post_qc_stop_signal_metrics.csv
       - post_qc_stop_signal_im_metrics.csv
       - post_qc_stop_signal_trials.csv
       - post_qc_stop_signal_im_trials.csv
    """
    print("=" * 80)
    print("Creating Post-QC Datasets")
    print("=" * 80)

    # Initialize configuration
    config = ProjectConfig()

    # Load data
    print("\nStep 1: Loading metrics...")
    stop_metrics, im_metrics = load_metrics(config.results_dir)

    print("\nStep 2: Loading trial-level data...")
    stop_trials, im_trials = load_trial_data(config.results_dir)

    print("\nStep 3: Loading flagged subjects...")
    flagged_subjects = load_flagged_subjects(config.results_dir)

    print("\nStep 4: Filtering to post-QC subjects...")
    post_qc_stop, post_qc_im, post_qc_subjects = filter_post_qc_subjects(
        stop_metrics, im_metrics, flagged_subjects
    )

    print("\nStep 5: Filtering trial-level data to post-QC subjects...")
    post_qc_stop_trials, post_qc_im_trials = filter_post_qc_trials(
        stop_trials, im_trials, post_qc_subjects
    )

    print("\nStep 6: Saving post-QC datasets...")
    save_post_qc_datasets(
        post_qc_stop, post_qc_im,
        post_qc_stop_trials, post_qc_im_trials,
        config.results_dir
    )

    print("\n" + "=" * 80)
    print("Post-QC datasets created successfully!")
    print("=" * 80)


# ============================================================================
# Main
# ============================================================================
if __name__ == '__main__':
    create_post_qc_datasets()
