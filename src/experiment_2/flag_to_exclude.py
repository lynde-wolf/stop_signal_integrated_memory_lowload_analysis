"""Flag participants based on exclusion criteria.

This script flags participants to exclude from the analysis and adds
a column to all_participants_reshaped_data, stop_signal_metrics.csv,
and stop_signal_im_task_metrics.csv indicating they have been flagged.
Another column states what exclusion criteria they were flagged for.

Output:
- stop_signal_metrics__flagged.csv
- stop_signal_im_task_metrics__flagged.csv
"""
# ============================================================================
# Imports
# ============================================================================
from pathlib import Path

import pandas as pd
from scipy import stats

from experiment_2.config import ProjectConfig

# ============================================================================
# Functions
# ============================================================================
def parse_exclusion_criteria(filepath):
    """Parse exclusion criteria from text file.

    Args:
        filepath: Path to exclusion_criteria.txt file

    Returns:
        Dictionary mapping metric names to min/max bounds
    """
    criteria = {}

    with open(filepath, 'r') as f:
        lines = f.readlines()

    # Parse header to get metric names (skip first empty column)
    header_line = lines[0].strip()
    header_parts = [m.strip() for m in header_line.split('|')]
    metrics = [m for m in header_parts if m and m != '']

    # Parse min values (line 2)
    min_line = lines[2].strip()
    min_parts = [v.strip() for v in min_line.split('|')]
    min_values = [v for v in min_parts if v and v != '']

    # Parse max values (line 3)
    max_line = lines[3].strip()
    max_parts = [v.strip() for v in max_line.split('|')]
    max_values = [v for v in max_parts if v and v != '']

    # Build criteria dictionary
    # metrics has column names, min/max_values have 'min'/'max' label as first element
    # So metric index 0 corresponds to min/max index 1, etc.
    for i, metric_name in enumerate(metrics):
        criteria[metric_name] = {
            'min': float(min_values[i + 1]),  # +1 to skip the 'min' label
            'max': float(max_values[i + 1])   # +1 to skip the 'max' label
        }

    return criteria


# Mapping from criteria file names to actual CSV column names
METRIC_NAME_MAPPING = {
    'go_accuracy': 'go_choice_accuracy',
    'stop_accuracy': 'stop_inhibition_success_rate',
    'go_rt': 'go_mean_rt',
    'go_omission_rate': 'go_omission_rate',
    'go_im': 'dual_task_go_choice_accuracy',
    'stop_im': 'dual_task_stop_inhibition_success_rate',
    'memory_accuracy': 'probe_response_accuracy',
    'go_im_omission': 'dual_task_go_omission_rate',
    'completion_date': 'completion_date',
    # Binomial test thresholds for stop trials (derived metrics)
    'stop_fail_rate': 'stop_fail_rate',
    'dual_stop_fail_rate_im2': 'dual_stop_fail_rate_im2',
    'dual_stop_fail_rate_im4': 'dual_stop_fail_rate_im4',
    'dual_stop_fail_rate_im6': 'dual_stop_fail_rate_im6',
    # Level-specific memory accuracy metrics
    'memory_accuracy_im2': 'probe_im2_response_accuracy',
    'memory_accuracy_im4': 'probe_im4_response_accuracy',
    'memory_accuracy_im6': 'probe_im6_response_accuracy',
}


# This function calculates the binomial rate metrics for the exclusion checking.
def calculate_binomial_rates(df):
    """Calculate derived binomial rate metrics for exclusion checking.

    These rates test whether participants' stop trial responses are significantly
    different from chance (p = 0.5), which would indicate they're not following
    the task instructions or the staircase isn't working properly.

    Args:
        df: DataFrame with participant metrics

    Returns:
        DataFrame with added binomial rate columns for stop trials
    """
    df = df.copy()

    # Stop trial failed inhibition rate (for stop signal task)
    # Rate of responding when they should stop (1 - inhibition success rate)
    if 'stop_inhibition_success_rate' in df.columns:
        df['stop_fail_rate'] = 1 - df['stop_inhibition_success_rate']

    # Dual task stop trial failed inhibition rates by IM load
    # Experiment 2 uses IM loads 2, 4, 6 (no zero-load condition)
    if 'dual_task_stop_im2_inhibition_success_rate' in df.columns:
        df['dual_stop_fail_rate_im2'] = 1 - df['dual_task_stop_im2_inhibition_success_rate']

    if 'dual_task_stop_im4_inhibition_success_rate' in df.columns:
        df['dual_stop_fail_rate_im4'] = 1 - df['dual_task_stop_im4_inhibition_success_rate']

    if 'dual_task_stop_im6_inhibition_success_rate' in df.columns:
        df['dual_stop_fail_rate_im6'] = 1 - df['dual_task_stop_im6_inhibition_success_rate']

    return df


def check_exclusion(row, criteria):
    """Check if a participant should be excluded based on criteria.

    Args:
        row: DataFrame row with participant metrics
        criteria: Dictionary of exclusion criteria with min/max values

    Returns:
        tuple: (should_exclude, reasons) where reasons is a list of failed criteria
    """
    reasons = []

    # Define binomial test metrics for special labeling
    binomial_metrics = {
        'stop_fail_rate',
        'dual_stop_fail_rate_im2',
        'dual_stop_fail_rate_im4',
        'dual_stop_fail_rate_im6'
    }

    for metric, bounds in criteria.items():
        # Skip if metric not in row (e.g., IM-specific metrics in stop-only data)
        if metric not in row.index:
            continue

        value = row[metric]

        # Skip NaN values
        if pd.isna(value):
            continue

        # Convert date strings to numeric format for comparison (YYYY.MM.DD -> YYYYMMDD)
        if metric == 'completion_date':
            value = float(str(value).replace('.', ''))

        # Check if value is outside bounds
        # For metrics where min == max (like trial counts), we want exact matches
        if bounds['min'] == bounds['max']:
            # Exact match required (e.g., n_go_trials should be exactly 120)
            if value != bounds['min']:
                reasons.append(f"{metric} ({value:.3f}) != required ({bounds['min']})")
        else:
            # For binomial test metrics: Use <= and >= (boundaries excluded)
            # For other metrics: Use < and > (boundaries included in acceptable range)
            if metric in binomial_metrics:
                # Strict boundaries for binomial tests
                if value <= bounds['min']:
                    reasons.append(f"{metric} [BINOMIAL TEST] ({value:.3f}) <= min ({bounds['min']})")
                elif value >= bounds['max']:
                    reasons.append(f"{metric} [BINOMIAL TEST] ({value:.3f}) >= max ({bounds['max']})")
            else:
                # Standard boundaries for other metrics
                if value < bounds['min']:
                    reasons.append(f"{metric} ({value:.3f}) < min ({bounds['min']})")
                elif value > bounds['max']:
                    reasons.append(f"{metric} ({value:.3f}) > max ({bounds['max']})")

    should_exclude = len(reasons) > 0
    return should_exclude, reasons

# ============================================================================
# Main
# ============================================================================
def main():
    """Flag participants who fail exclusion criteria."""

    # Initialize config
    config = ProjectConfig()

    # Parse exclusion criteria from file
    criteria_file = Path(__file__).parent / "exclusion_criteria.txt"
    raw_criteria = parse_exclusion_criteria(criteria_file)

    # Map criteria names to actual CSV column names
    criteria = {}
    for old_name, bounds in raw_criteria.items():
        new_name = METRIC_NAME_MAPPING.get(old_name, old_name)
        criteria[new_name] = bounds

        # Apply memory_accuracy criteria to each IM level
        if old_name == 'memory_accuracy':
            for level in ['im2', 'im4', 'im6']:
                level_name = f'memory_accuracy_{level}'
                criteria[METRIC_NAME_MAPPING[level_name]] = bounds

    print(f"\nLoaded exclusion criteria from: {criteria_file}")
    print("\nCriteria:")
    binomial_metrics = {
        'stop_fail_rate',
        'dual_stop_fail_rate_im2',
        'dual_stop_fail_rate_im4',
        'dual_stop_fail_rate_im6'
    }
    for metric, bounds in criteria.items():
        if metric in binomial_metrics:
            print(f"  {metric} [BINOMIAL TEST]: {bounds['min']} - {bounds['max']}")
        else:
            print(f"  {metric}: {bounds['min']} - {bounds['max']}")

    # Load metrics
    stop_signal_metrics = pd.read_csv(
        config.results_dir / "stop_signal_metrics.csv"
    )
    im_task_metrics = pd.read_csv(
        config.results_dir / "stop_signal_im_task_metrics.csv"
    )

    # Calculate derived binomial rate metrics
    stop_signal_metrics = calculate_binomial_rates(stop_signal_metrics)
    im_task_metrics = calculate_binomial_rates(im_task_metrics)

    # Check for participants who only completed one task
    stop_ids = set(stop_signal_metrics['prolific_id'])
    im_ids = set(im_task_metrics['prolific_id'])
    only_stop = stop_ids - im_ids
    only_im = im_ids - stop_ids

    print(f"\n### Task Completion Check ###")
    print(f"Stop Signal participants: {len(stop_ids)}")
    print(f"IM Task participants: {len(im_ids)}")
    print(f"Participants in both: {len(stop_ids & im_ids)}")
    if only_stop:
        print(f"\n⚠️  {len(only_stop)} participant(s) completed ONLY Stop Signal task:")
        for pid in sorted(only_stop):
            print(f"   - {pid}")
    if only_im:
        print(f"\n⚠️  {len(only_im)} participant(s) completed ONLY IM task:")
        for pid in sorted(only_im):
            print(f"   - {pid}")

    # Create flagged dataframes
    stop_signal_flagged = []
    im_task_flagged = []

    # Initialize criterion counters
    stop_signal_criterion_counts = {metric: 0 for metric in criteria.keys()}
    im_criterion_counts = {metric: 0 for metric in criteria.keys()}

    print("\n" + "=" * 80)
    print("FLAGGING PARTICIPANTS FOR EXCLUSION")
    print("=" * 80)

    # Add incomplete task completion to counters
    stop_signal_criterion_counts['incomplete_task'] = 0
    im_criterion_counts['incomplete_task'] = 0

    # Process stop signal data
    print("\n### STOP SIGNAL TASK ###")
    for index, row in stop_signal_metrics.iterrows():
        participant_id = row['prolific_id']
        should_exclude, reasons = check_exclusion(row, criteria)

        # Check if participant didn't complete IM task
        if participant_id in only_stop:
            reasons.append("incomplete_task (did not complete IM task)")
            should_exclude = True

        if should_exclude:
            print(f"\n⚠️  {participant_id}")
            for reason in reasons:
                print(f"   - {reason}")
                metric_name = reason.split('[BINOMIAL TEST]')[0].strip() if '[BINOMIAL TEST]' in reason else reason.split('(')[0].strip()
                if metric_name in stop_signal_criterion_counts:
                    stop_signal_criterion_counts[metric_name] += 1

            flagged_row = row.copy()
            flagged_row['exclusion_reasons'] = '; '.join(reasons)
            stop_signal_flagged.append(flagged_row)

    # Process integrated memory task data
    print("\n\n### STOP SIGNAL + INTEGRATED MEMORY TASK ###")
    for index, row in im_task_metrics.iterrows():
        participant_id = row['prolific_id']
        should_exclude, reasons = check_exclusion(row, criteria)

        # Check if participant didn't complete Stop Signal task
        if participant_id in only_im:
            reasons.append("incomplete_task (did not complete Stop Signal task)")
            should_exclude = True

        if should_exclude:
            print(f"\n⚠️  {participant_id}")
            for reason in reasons:
                print(f"   - {reason}")
                metric_name = reason.split('[BINOMIAL TEST]')[0].strip() if '[BINOMIAL TEST]' in reason else reason.split('(')[0].strip()
                if metric_name in im_criterion_counts:
                    im_criterion_counts[metric_name] += 1

            flagged_row = row.copy()
            flagged_row['exclusion_reasons'] = '; '.join(reasons)
            im_task_flagged.append(flagged_row)

    # Save flagged participants
    if stop_signal_flagged:
        flagged_df = pd.DataFrame(stop_signal_flagged)
        output_path = config.results_dir / "stop_signal_metrics__flagged.csv"
        flagged_df.to_csv(output_path, index=False)
        print(f"\n✓ Saved {len(flagged_df)} flagged stop signal participants to:")
        print(f"  {output_path}")
    else:
        print("\n✓ No stop signal participants flagged for exclusion")

    if im_task_flagged:
        flagged_df = pd.DataFrame(im_task_flagged)
        output_path = config.results_dir / "stop_signal_im_task_metrics__flagged.csv"
        flagged_df.to_csv(output_path, index=False)
        print(f"\n✓ Saved {len(flagged_df)} flagged IM task participants to:")
        print(f"  {output_path}")
    else:
        print("\n✓ No IM task participants flagged for exclusion")

    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    ss_total = len(stop_signal_metrics)
    im_total = len(im_task_metrics)
    print(f"\nStop Signal: {len(stop_signal_flagged)}/{ss_total} flagged")
    print(f"IM Task: {len(im_task_flagged)}/{im_total} flagged")

    # Print counts by criterion for Stop Signal task
    print("\n### Stop Signal Task - Exclusions by Criterion ###")
    for metric, count in sorted(stop_signal_criterion_counts.items()):
        if count > 0:
            if metric in binomial_metrics:
                print(f"  {metric} [BINOMIAL TEST]: {count}")
            else:
                print(f"  {metric}: {count}")
    if sum(stop_signal_criterion_counts.values()) == 0:
        print("  (No participants excluded)")

    # Print counts by criterion for IM task
    print("\n### IM Task - Exclusions by Criterion ###")
    for metric, count in sorted(im_criterion_counts.items()):
        if count > 0:
            if metric in binomial_metrics:
                print(f"  {metric} [BINOMIAL TEST]: {count}")
            else:
                print(f"  {metric}: {count}")
    if sum(im_criterion_counts.values()) == 0:
        print("  (No participants excluded)")



if __name__ == "__main__":
    main()
