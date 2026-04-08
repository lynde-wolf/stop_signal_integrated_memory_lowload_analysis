# This script calculates the subjectwise metrics for the stop + integrated memory experiment
# calls reshaped data csv, groups by prolific_id, and calculates the metrics
# the output is a csv where row is a prolific_id and the columns are the metrics

# Metrics for stop + integrated memory include 3 levels of memory load (im2, im4, im6)
# Simple stop is the non-memory trials

# Core metrics:
# prolific_id,
# completion_date,
# go_accuracy,
# go_mean_correct_rt,
# go_omission_rate,
# stop_success_rate,
# stop_fail_mean_rt,
# min_SSD,max_SSD,mean_SSD,final_SSD

# for IM metrics each level has the same stats + the following:
# im_rt_(im2, im4, im6),
# im_omission_rate_(im2, im4, im6),
# im_accuracy_(im2, im4, im6)


# ============================================================================
# Imports
# ============================================================================

from datetime import datetime

import numpy as np
import pandas as pd

from experiment_2.config import ProjectConfig

# Initialize config
config = ProjectConfig()

# ============================================================================
# Functions
# ============================================================================
def calculate_ssrt_integration(go_rts, go_omission_count, stop_success_rate, mean_ssd,
                                response_deadline):
    """
    Calculate SSRT using the integration method with replacement of go omissions.

    The integration method:
    1. Takes all Go trial RTs and replaces omissions with the response deadline
    2. Finds the nth percentile of this distribution, where n = P(respond|signal) * 100
    3. SSRT = nth percentile Go RT - mean SSD

    Args:
        go_rts: Series/array of Go trial RTs (may include NaN for omissions)
        go_omission_count: Number of go omissions (trials with no response)
        stop_success_rate: Proportion of successful stop trials (P(inhibit))
        mean_ssd: Mean stop signal delay
        response_deadline: Maximum RT allowed (trial duration from task data)

    Returns:
        SSRT calculated via integration method, or NaN if cannot be calculated

    References:
        Verbruggen, F., et al. (2019). A consensus guide to capturing the ability
        to inhibit actions and impulsive behaviors in the stop-signal task.
        eLife, 8, e46323.
    """
    if np.isnan(mean_ssd) or np.isnan(stop_success_rate) or np.isnan(response_deadline):
        return np.nan

    # Get valid (non-NaN) Go RTs
    valid_go_rts = go_rts.dropna() if hasattr(go_rts, 'dropna') else go_rts[~np.isnan(go_rts)]

    if len(valid_go_rts) == 0:
        return np.nan

    # Calculate omission rate from go_omission_count and total go trials
    total_go_trials = len(valid_go_rts) + go_omission_count
    omission_rate = go_omission_count / total_go_trials if total_go_trials > 0 else 0

    # P(respond|signal) = 1 - P(inhibit) = probability of responding on stop trials
    p_respond = 1 - stop_success_rate

    # Correct P(respond) for go omission rate
    # This accounts for trials where participants may not have been attending
    if omission_rate >= 1:
        return np.nan
    corrected_p_respond = p_respond / (1 - omission_rate)

    # Handle edge cases where SSRT cannot be estimated
    if corrected_p_respond <= 0 or corrected_p_respond >= 1:
        return np.nan

    # Create RT distribution with omissions replaced by response deadline
    replacement_rts = np.full(go_omission_count, response_deadline)
    all_rts = np.concatenate([valid_go_rts.values, replacement_rts])

    # Sort the RT distribution
    sorted_rts = np.sort(all_rts)

    # Find the nth percentile where n = corrected P(respond|signal) * 100
    # This is the RT at which corrected P(respond|signal) proportion of Go responses have occurred
    nth_rt = np.percentile(sorted_rts, corrected_p_respond * 100)

    # SSRT = nth percentile Go RT - mean SSD
    ssrt = nth_rt - mean_ssd

    return ssrt


def calculate_stop_signal_metrics(group):
    """Calculate the metrics for the stop signal task experiment."""
    # Extract participant info — group.name is the groupby key (participant_id)
    # when called via groupby().apply(); falls back to column lookup for tests.
    if hasattr(group, 'name') and group.name is not None:
        participant_id = group.name
    else:
        participant_id = group['participant_id'].iloc[0]

    completion_date = participant_id

    # Go trial metrics
    go_trials = group[group['trial_SS_trial_type'] == 'go']
    go_choice_correct = go_trials[go_trials['trial_correct_trial'] == 1.0] #note, a successful go trial is one where the choice response matched the correct go response
    go_no_response = go_trials[go_trials['trial_rt'].isna()]  # Omissions
    go_commission = go_trials[(go_trials['trial_correct_trial'] == 0) & (go_trials['trial_rt'].notna())]  # Commission errors (wrong key pressed)

    # Stop trial metrics
    stop_trials = group[group['trial_SS_trial_type'] == 'stop']
    stop_inhibition_success = stop_trials[stop_trials['trial_correct_trial'] == 1]  # Successful stops (no response)
    stop_failed_inhibition = stop_trials[stop_trials['trial_correct_trial'] == 0]  # Failed stops (any response)

    number_of_go_trials = go_trials.shape[0]
    number_of_go_correct_trials = go_choice_correct.shape[0]
    number_of_go_omission_trials = go_no_response.shape[0]
    number_of_go_commission_trials = go_commission.shape[0]
    number_of_stop_trials = stop_trials.shape[0]
    print(f"number of stop trials: {number_of_stop_trials}")
    number_of_successful_stop_trials = stop_inhibition_success.shape[0]
    print(f"number of successful stop trials: {number_of_successful_stop_trials}")
    number_of_stop_failed_inhibition = stop_failed_inhibition.shape[0]

    # Calculate metrics using the same style as analyze.py
    go_accuracy = (number_of_go_correct_trials / number_of_go_trials) if number_of_go_trials > 0 else np.nan
    go_mean_correct_rt = go_choice_correct['trial_rt'].mean() if len(go_choice_correct) > 0 else np.nan
    go_omission_rate = (number_of_go_omission_trials / number_of_go_trials) if number_of_go_trials > 0 else np.nan
    go_commission_rate = (number_of_go_commission_trials / number_of_go_trials) if number_of_go_trials > 0 else np.nan
    stop_success_rate = (number_of_successful_stop_trials / number_of_stop_trials) if number_of_stop_trials > 0 else np.nan
    stop_fail_mean_rt = stop_failed_inhibition['trial_rt'].mean() if len(stop_failed_inhibition) > 0 else np.nan

    # SSD metrics
    ssd_values = group['trial_SSD'].dropna()
    min_ssd = ssd_values.min() if len(ssd_values) > 0 else np.nan
    max_ssd = ssd_values.max() if len(ssd_values) > 0 else np.nan
    mean_ssd = ssd_values.mean() if len(ssd_values) > 0 else np.nan
    final_ssd = ssd_values.iloc[-1] if len(ssd_values) > 0 else np.nan

    # SSRT (Stop Signal Reaction Time) - Integration method with replacement
    # Uses all Go trial RTs, replacing omissions with response deadline
    # Response deadline is extracted from trial_trial_duration in the task data
    go_rts_for_ssrt = go_trials['trial_rt']
    response_deadline = group['trial_trial_duration'].iloc[0]
    ssrt = calculate_ssrt_integration(
        go_rts=go_rts_for_ssrt,
        go_omission_count=number_of_go_omission_trials,
        stop_success_rate=stop_success_rate,
        mean_ssd=mean_ssd,
        response_deadline=response_deadline
    )

    return pd.Series({
        'prolific_id': participant_id,
        'completion_date': participant_id,
        'go_choice_accuracy': go_accuracy,
        'go_mean_rt': go_mean_correct_rt,
        'go_omission_rate': go_omission_rate,
        'go_commission_rate': go_commission_rate,
        'n_go_trials': number_of_go_trials,
        'n_go_omissions': number_of_go_omission_trials,
        'n_go_commissions': number_of_go_commission_trials,
        'stop_inhibition_success_rate': stop_success_rate,
        'stop_failed_mean_rt': stop_fail_mean_rt,
        'n_stop_trials': number_of_stop_trials,
        'min_SSD': min_ssd,
        'max_SSD': max_ssd,
        'mean_SSD': mean_ssd,
        'final_SSD': final_ssd,
        'SSRT': ssrt
    })


def calculate_im_metrics(group):
    """Calculate the metrics for the integrated memory task experiment."""
    if hasattr(group, 'name') and group.name is not None:
        participant_id = group.name
    else:
        participant_id = group['participant_id'].iloc[0]

    # Overall dual task metrics (all trials aggregated)
    dual_task_go_trials = group[group['stop_trial_SS_trial_type'] == 'go']
    dual_task_go_choice_correct = dual_task_go_trials[
        dual_task_go_trials['stop_trial_correct_trial'] == 1.0]
    dual_task_go_no_response = dual_task_go_trials[
        dual_task_go_trials['stop_trial_rt'].isna()]  # Omissions
    dual_task_go_commission = dual_task_go_trials[
        (dual_task_go_trials['stop_trial_correct_trial'] == 0) &
        (dual_task_go_trials['stop_trial_rt'].notna())]  # Commission errors (wrong key pressed)

    # Overall dual task stop trials
    dual_task_stop_trials = group[group['stop_trial_SS_trial_type'] == 'stop']
    dual_task_stop_inhibition_success = dual_task_stop_trials[
        dual_task_stop_trials['stop_trial_correct_trial'] == 1]  # Successful stops (no response)
    dual_task_stop_failed_inhibition = dual_task_stop_trials[
        dual_task_stop_trials['stop_trial_correct_trial'] == 0]  # Failed stops (any response)

    number_of_dual_task_go_trials = dual_task_go_trials.shape[0]
    number_of_dual_task_go_correct_trials = dual_task_go_choice_correct.shape[0]
    number_of_dual_task_go_omission_trials = dual_task_go_no_response.shape[0]
    number_of_dual_task_go_commission_trials = dual_task_go_commission.shape[0]
    number_of_dual_task_stop_trials = dual_task_stop_trials.shape[0]
    number_of_dual_task_successful_stop_trials = dual_task_stop_inhibition_success.shape[0]
    number_of_dual_task_stop_failed_inhibition = dual_task_stop_failed_inhibition.shape[0]

    # Calculate metrics using the same style as analyze.py
    dual_task_go_choice_accuracy = (number_of_dual_task_go_correct_trials / number_of_dual_task_go_trials) if number_of_dual_task_go_trials > 0 else np.nan
    dual_task_go_mean_rt = dual_task_go_choice_correct['stop_trial_rt'].mean() if len(dual_task_go_choice_correct) > 0 else np.nan
    dual_task_go_omission_rate = (number_of_dual_task_go_omission_trials / number_of_dual_task_go_trials) if number_of_dual_task_go_trials > 0 else np.nan
    dual_task_go_commission_rate = (number_of_dual_task_go_commission_trials / number_of_dual_task_go_trials) if number_of_dual_task_go_trials > 0 else np.nan

    dual_task_stop_inhibition_success_rate = (number_of_dual_task_successful_stop_trials / number_of_dual_task_stop_trials) if number_of_dual_task_stop_trials > 0 else np.nan
    dual_task_stop_failed_mean_rt = dual_task_stop_failed_inhibition['stop_trial_rt'].mean() if len(dual_task_stop_failed_inhibition) > 0 else np.nan

    # Integrated memory load specific metrics
    im_metrics = {}
    for im_load in [2, 4, 6]:
        im_trials = group[group['memory_trial_stimLength'] == im_load]

        # Dual task go trials for this IM load
        dual_task_go_im_trials = im_trials[
            im_trials['stop_trial_SS_trial_type'] == 'go']
        dual_task_go_im_choice_correct = dual_task_go_im_trials[
            dual_task_go_im_trials['stop_trial_correct_trial'] == 1.0]
        dual_task_go_im_no_response = dual_task_go_im_trials[
            dual_task_go_im_trials['stop_trial_rt'].isna()]  # Omissions
        dual_task_go_im_commission = dual_task_go_im_trials[
            (dual_task_go_im_trials['stop_trial_correct_trial'] == 0) &
            (dual_task_go_im_trials['stop_trial_rt'].notna())]  # Commission errors (wrong key pressed)

        # Dual task stop trials for this IM load
        dual_task_stop_im_trials = im_trials[
            im_trials['stop_trial_SS_trial_type'] == 'stop']
        dual_task_stop_im_inhibition_success = dual_task_stop_im_trials[
            dual_task_stop_im_trials['stop_trial_correct_trial'] == 1]  # Successful stops (no response)
        dual_task_stop_im_failed_inhibition = dual_task_stop_im_trials[
            dual_task_stop_im_trials['stop_trial_correct_trial'] == 0]  # Failed stops (any response)
        # Failed stops where the choice response matched the correct go response
        dual_task_stop_im_failed_choice_correct = dual_task_stop_im_trials[
            (dual_task_stop_im_trials['stop_trial_correct_trial'] == 0) &
            (dual_task_stop_im_trials['stop_trial_response'] == dual_task_stop_im_trials['stop_trial_correct_response'])
        ]  # Failed stops with correct choice

        number_of_dual_task_go_im_trials = dual_task_go_im_trials.shape[0]
        number_of_dual_task_go_im_correct_trials = dual_task_go_im_choice_correct.shape[0]
        number_of_dual_task_go_im_omission_trials = dual_task_go_im_no_response.shape[0]
        number_of_dual_task_go_im_commission_trials = dual_task_go_im_commission.shape[0]
        number_of_dual_task_stop_im_trials = dual_task_stop_im_trials.shape[0]
        number_of_dual_task_successful_stop_im_trials = dual_task_stop_im_inhibition_success.shape[0]
        number_of_dual_task_stop_im_failed_inhibition = dual_task_stop_im_failed_inhibition.shape[0]
        number_of_dual_task_stop_im_failed_choice_correct = dual_task_stop_im_failed_choice_correct.shape[0]

        # Calculate metrics using the same style
        im_metrics[f'dual_task_go_im{im_load}_choice_accuracy'] = (
            number_of_dual_task_go_im_correct_trials / number_of_dual_task_go_im_trials
            if number_of_dual_task_go_im_trials > 0 else np.nan)
        im_metrics[f'dual_task_go_im{im_load}_mean_rt'] = (
            dual_task_go_im_choice_correct['stop_trial_rt'].mean()
            if len(dual_task_go_im_choice_correct) > 0 else np.nan)
        im_metrics[f'dual_task_go_im{im_load}_omission_rate'] = (
            number_of_dual_task_go_im_omission_trials / number_of_dual_task_go_im_trials
            if number_of_dual_task_go_im_trials > 0 else np.nan)
        im_metrics[f'dual_task_go_im{im_load}_commission_rate'] = (
            number_of_dual_task_go_im_commission_trials / number_of_dual_task_go_im_trials
            if number_of_dual_task_go_im_trials > 0 else np.nan)
        im_metrics[f'dual_task_go_im{im_load}_n_trials'] = number_of_dual_task_go_im_trials
        im_metrics[f'dual_task_go_im{im_load}_n_omissions'] = number_of_dual_task_go_im_omission_trials
        im_metrics[f'dual_task_go_im{im_load}_n_commissions'] = number_of_dual_task_go_im_commission_trials

        im_metrics[f'dual_task_stop_im{im_load}_inhibition_success_rate'] = (
            number_of_dual_task_successful_stop_im_trials / number_of_dual_task_stop_im_trials
            if number_of_dual_task_stop_im_trials > 0 else np.nan)
        im_metrics[f'dual_task_stop_im{im_load}_failed_choice_accuracy'] = (
            number_of_dual_task_stop_im_failed_choice_correct / number_of_dual_task_stop_im_failed_inhibition
            if number_of_dual_task_stop_im_failed_inhibition > 0 else np.nan)
        im_metrics[f'dual_task_stop_im{im_load}_failed_mean_rt'] = (
            dual_task_stop_im_failed_inhibition['stop_trial_rt'].mean()
            if len(dual_task_stop_im_failed_inhibition) > 0 else np.nan)
        im_metrics[f'dual_task_stop_im{im_load}_n_trials'] = number_of_dual_task_stop_im_trials

        # SSD metrics for this IM load
        im_ssd_values = im_trials['stop_trial_SSD'].dropna()
        im_metrics[f'min_SSD_im{im_load}'] = (
            im_ssd_values.min() if len(im_ssd_values) > 0 else np.nan)
        im_metrics[f'max_SSD_im{im_load}'] = (
            im_ssd_values.max() if len(im_ssd_values) > 0 else np.nan)
        im_metrics[f'mean_SSD_im{im_load}'] = (
            im_ssd_values.mean() if len(im_ssd_values) > 0 else np.nan)
        im_metrics[f'final_SSD_im{im_load}'] = (
            im_ssd_values.iloc[-1] if len(im_ssd_values) > 0 else np.nan)

        # SSRT for this IM load - Integration method with replacement
        # Response deadline extracted from stop_trial_trial_duration in task data
        im_go_rts = dual_task_go_im_trials['stop_trial_rt']
        im_stop_success_rate = im_metrics[f'dual_task_stop_im{im_load}_inhibition_success_rate']
        im_mean_ssd = im_metrics[f'mean_SSD_im{im_load}']
        im_trial_dur = im_trials['stop_trial_trial_duration'].dropna()
        im_response_deadline = im_trial_dur.iloc[0] if len(im_trial_dur) > 0 else np.nan
        im_metrics[f'SSRT_im{im_load}'] = calculate_ssrt_integration(
            go_rts=im_go_rts,
            go_omission_count=number_of_dual_task_go_im_omission_trials,
            stop_success_rate=im_stop_success_rate,
            mean_ssd=im_mean_ssd,
            response_deadline=im_response_deadline
        )

    # Probe response metrics
    # Keep only trials where a probe response was made, so successful stop
    # trials (no response expected/recorded) do not deflate probe accuracy.
    # Experiment 2 has only 'in memory set' and 'not in memory set'
    # (no zero-load 'no memory set' condition).
    probe_trials = group[group['memory_recognition_condition'].isin(
        ['in memory set', 'not in memory set'])]
    probe_trials = probe_trials[probe_trials['memory_recognition_rt'].notna()]
    probe_choice_correct = probe_trials[
        probe_trials['memory_recognition_correct_trial'] == 1.0]

    number_of_probe_trials = probe_trials.shape[0]
    number_of_probe_correct_trials = probe_choice_correct.shape[0]

    # Calculate metrics using the same style as analyze.py
    probe_response_accuracy = (number_of_probe_correct_trials / number_of_probe_trials
                               if number_of_probe_trials > 0 else np.nan)
    probe_mean_rt = (probe_choice_correct['memory_recognition_rt'].mean()
                     if len(probe_choice_correct) > 0 else np.nan)

    # =========================================================================
    # Probe accuracy conditional on stop signal outcome
    # =========================================================================
    # Trials with successful stops (inhibition success)
    successful_stop_trials = group[
        (group['stop_trial_SS_trial_type'] == 'stop') &
        (group['stop_trial_correct_trial'] == 1)]
    # Trials with failed stops (inhibition failure)
    failed_stop_trials = group[
        (group['stop_trial_SS_trial_type'] == 'stop') &
        (group['stop_trial_correct_trial'] == 0)]
    # Go trials (no stop signal)
    go_trials_for_probe = group[group['stop_trial_SS_trial_type'] == 'go']

    # Overall probe accuracy on successful stop trials
    successful_stop_probe_correct = successful_stop_trials[
        successful_stop_trials['memory_recognition_correct_trial'] == 1.0]
    n_successful_stop_trials = successful_stop_trials.shape[0]
    n_successful_stop_probe_correct = successful_stop_probe_correct.shape[0]
    im_metrics['probe_accuracy_on_successful_stop'] = (
        n_successful_stop_probe_correct / n_successful_stop_trials
        if n_successful_stop_trials > 0 else np.nan)
    im_metrics['n_successful_stop_trials_with_probe'] = n_successful_stop_trials

    # Overall probe accuracy on failed stop trials
    failed_stop_probe_correct = failed_stop_trials[
        failed_stop_trials['memory_recognition_correct_trial'] == 1.0]
    n_failed_stop_trials = failed_stop_trials.shape[0]
    n_failed_stop_probe_correct = failed_stop_probe_correct.shape[0]
    im_metrics['probe_accuracy_on_failed_stop'] = (
        n_failed_stop_probe_correct / n_failed_stop_trials
        if n_failed_stop_trials > 0 else np.nan)
    im_metrics['n_failed_stop_trials_with_probe'] = n_failed_stop_trials

    # Overall probe accuracy on go trials (no stop signal)
    go_probe_correct = go_trials_for_probe[
        go_trials_for_probe['memory_recognition_correct_trial'] == 1.0]
    n_go_trials_for_probe = go_trials_for_probe.shape[0]
    n_go_probe_correct = go_probe_correct.shape[0]
    im_metrics['probe_accuracy_on_go_trials'] = (
        n_go_probe_correct / n_go_trials_for_probe
        if n_go_trials_for_probe > 0 else np.nan)
    im_metrics['n_go_trials_with_probe'] = n_go_trials_for_probe

    # Probe metrics by IM load
    for im_load in [2, 4, 6]:
        im_probe_trials = probe_trials[
            probe_trials['memory_trial_stimLength'] == im_load]
        im_probe_choice_correct = im_probe_trials[
            im_probe_trials['memory_recognition_correct_trial'] == 1.0]

        number_of_im_probe_trials = im_probe_trials.shape[0]
        number_of_im_probe_correct_trials = im_probe_choice_correct.shape[0]

        # Calculate metrics using the same style as analyze.py
        im_metrics[f'probe_im{im_load}_response_accuracy'] = (
            number_of_im_probe_correct_trials / number_of_im_probe_trials
            if number_of_im_probe_trials > 0 else np.nan)
        im_metrics[f'probe_im{im_load}_mean_rt'] = (
            im_probe_choice_correct['memory_recognition_rt'].mean()
            if len(im_probe_choice_correct) > 0 else np.nan)
        im_metrics[f'probe_im{im_load}_n_trials'] = number_of_im_probe_trials

        # Probe accuracy conditional on stop outcome BY IM LOAD
        # Successful stops at this IM load
        im_successful_stop_trials = successful_stop_trials[
            successful_stop_trials['memory_trial_stimLength'] == im_load]
        im_successful_stop_probe_correct = im_successful_stop_trials[
            im_successful_stop_trials['memory_recognition_correct_trial'] == 1.0]
        n_im_successful_stop = im_successful_stop_trials.shape[0]
        n_im_successful_stop_correct = im_successful_stop_probe_correct.shape[0]
        im_metrics[f'probe_im{im_load}_accuracy_on_successful_stop'] = (
            n_im_successful_stop_correct / n_im_successful_stop
            if n_im_successful_stop > 0 else np.nan)
        im_metrics[f'probe_im{im_load}_n_successful_stop_trials'] = n_im_successful_stop

        # Failed stops at this IM load
        im_failed_stop_trials = failed_stop_trials[
            failed_stop_trials['memory_trial_stimLength'] == im_load]
        im_failed_stop_probe_correct = im_failed_stop_trials[
            im_failed_stop_trials['memory_recognition_correct_trial'] == 1.0]
        n_im_failed_stop = im_failed_stop_trials.shape[0]
        n_im_failed_stop_correct = im_failed_stop_probe_correct.shape[0]
        im_metrics[f'probe_im{im_load}_accuracy_on_failed_stop'] = (
            n_im_failed_stop_correct / n_im_failed_stop
            if n_im_failed_stop > 0 else np.nan)
        im_metrics[f'probe_im{im_load}_n_failed_stop_trials'] = n_im_failed_stop

        # Go trials at this IM load
        im_go_trials = go_trials_for_probe[
            go_trials_for_probe['memory_trial_stimLength'] == im_load]
        im_go_probe_correct = im_go_trials[
            im_go_trials['memory_recognition_correct_trial'] == 1.0]
        n_im_go_trials = im_go_trials.shape[0]
        n_im_go_correct = im_go_probe_correct.shape[0]
        im_metrics[f'probe_im{im_load}_accuracy_on_go_trials'] = (
            n_im_go_correct / n_im_go_trials
            if n_im_go_trials > 0 else np.nan)
        im_metrics[f'probe_im{im_load}_n_go_trials'] = n_im_go_trials

    # SSD metrics
    ssd_values = group['stop_trial_SSD'].dropna()
    min_ssd = ssd_values.min() if len(ssd_values) > 0 else np.nan
    max_ssd = ssd_values.max() if len(ssd_values) > 0 else np.nan
    mean_ssd = ssd_values.mean() if len(ssd_values) > 0 else np.nan
    final_ssd = ssd_values.iloc[-1] if len(ssd_values) > 0 else np.nan

    # SSRT (Stop Signal Reaction Time) - Integration method with replacement
    # Uses all Go trial RTs, replacing omissions with response deadline
    # Response deadline extracted from stop_trial_trial_duration in task data
    go_rts_for_ssrt = dual_task_go_trials['stop_trial_rt']
    trial_dur = group['stop_trial_trial_duration'].dropna()
    response_deadline = trial_dur.iloc[0] if len(trial_dur) > 0 else np.nan
    ssrt = calculate_ssrt_integration(
        go_rts=go_rts_for_ssrt,
        go_omission_count=number_of_dual_task_go_omission_trials,
        stop_success_rate=dual_task_stop_inhibition_success_rate,
        mean_ssd=mean_ssd,
        response_deadline=response_deadline
    )

    # Combine all metrics
    result = {
        'prolific_id': participant_id,
        #'completion_date': participant_id,
        # Overall aggregated dual task metrics
        'dual_task_go_choice_accuracy': dual_task_go_choice_accuracy,
        'dual_task_go_mean_rt': dual_task_go_mean_rt,
        'dual_task_go_omission_rate': dual_task_go_omission_rate,
        'dual_task_go_commission_rate': dual_task_go_commission_rate,
        'dual_task_n_go_trials': number_of_dual_task_go_trials,
        'dual_task_n_go_omissions': number_of_dual_task_go_omission_trials,
        'dual_task_n_go_commissions': number_of_dual_task_go_commission_trials,
        'dual_task_stop_inhibition_success_rate': (
            dual_task_stop_inhibition_success_rate),
        'dual_task_stop_failed_mean_rt': dual_task_stop_failed_mean_rt,
        'dual_task_n_stop_trials': number_of_dual_task_stop_trials,
        # Overall probe metrics
        'probe_response_accuracy': probe_response_accuracy,
        'probe_mean_rt': probe_mean_rt,
        'n_probe_trials': number_of_probe_trials,
        # SSD metrics
        'min_SSD': min_ssd,
        'max_SSD': max_ssd,
        'mean_SSD': mean_ssd,
        'final_SSD': final_ssd,
        'SSRT': ssrt,
        'total_stop_trials': number_of_dual_task_stop_trials,
        'total_probe_trials': number_of_probe_trials
    }

    # Add IM load specific metrics
    result.update(im_metrics)

    return pd.Series(result)

# ============================================================================
# Helper Functions
# ============================================================================
def extract_completion_dates(preprocessed_dir, task_name):
    """Extract completion dates from preprocessed data filenames.

    Args:
        preprocessed_dir: Path to preprocessed data directory
        task_name: Name of the task (e.g., 'stop_signal_with_integrated_memory')

    Returns:
        Dictionary mapping prolific_id to completion_date in YYYY.MM.DD format
    """
    participant_dates = {}

    for participant_dir in preprocessed_dir.iterdir():
        if not participant_dir.is_dir():
            continue

        prolific_id = participant_dir.name

        # Look for task directory
        task_dir = participant_dir / task_name
        if task_dir.exists():
            csv_files = list(task_dir.glob('*.csv'))
            if csv_files:
                filename = csv_files[0].name
                # Extract timestamp from filename: sub-{id}_task-{task}_date-{timestamp}.csv
                if '_date-' in filename:
                    timestamp_str = filename.split('_date-')[1].replace('.csv', '')
                    # Convert Unix milliseconds timestamp to readable date format
                    timestamp_ms = int(timestamp_str)
                    timestamp_s = timestamp_ms / 1000  # Convert milliseconds to seconds
                    date_obj = datetime.fromtimestamp(timestamp_s)
                    readable_date = date_obj.strftime('%Y.%m.%d')
                    participant_dates[prolific_id] = readable_date

    return participant_dates


# ============================================================================
# Main
# ============================================================================
def main():
    """Main function to calculate the subjectwise metrics for the stop + integrated memory experiment."""
    # Define file paths
    stop_signal_csv = (config.data_dir / "results" /
                       "all_participants_reshaped_data_stop_signal.csv")
    im_task_csv = (config.data_dir / "results" /
                   "all_participants_reshaped_data_stop_signal_im_task.csv")

    # Extract completion dates from preprocessed data
    print("Extracting completion dates...")
    # Experiment 2 uses a single combined task for both
    stop_signal_dates = extract_completion_dates(
        config.preprocessed_data_dir, 'stop_signal_with_integrated_memory')
    im_task_dates = extract_completion_dates(
        config.preprocessed_data_dir, 'stop_signal_with_integrated_memory')

    # Process stop signal data
    print("Processing stop signal data...")
    stop_signal_data = pd.read_csv(stop_signal_csv)
    stop_signal_metrics = (stop_signal_data.groupby('participant_id')
                          .apply(calculate_stop_signal_metrics, include_groups=False)
                          .reset_index(drop=True))

    # Update completion dates
    stop_signal_metrics['completion_date'] = stop_signal_metrics['prolific_id'].map(stop_signal_dates)

    # Save stop signal metrics
    stop_signal_output = config.data_dir / "results" / "stop_signal_metrics.csv"
    stop_signal_metrics.to_csv(stop_signal_output, index=False)
    print(f"Stop signal metrics saved to: {stop_signal_output}")

    # Process integrated memory task data
    print("Processing integrated memory task data...")
    im_task_data = pd.read_csv(im_task_csv)
    im_task_metrics = (im_task_data.groupby('participant_id')
                      .apply(calculate_im_metrics, include_groups=False)
                      .reset_index(drop=True))

    # Update completion dates
    im_task_metrics['completion_date'] = im_task_metrics['prolific_id'].map(im_task_dates)

    # Save integrated memory task metrics
    im_task_output = (config.data_dir / "results" /
                     "stop_signal_im_task_metrics.csv")
    im_task_metrics.to_csv(im_task_output, index=False)
    print(f"Integrated memory task metrics saved to: {im_task_output}")

    print("All metrics calculated successfully!")


if __name__ == "__main__":
    main()
