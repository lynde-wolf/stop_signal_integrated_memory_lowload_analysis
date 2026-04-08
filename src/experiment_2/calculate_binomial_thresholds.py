#!/usr/bin/env python3
"""Calculate binomial test thresholds for stop signal tasks.

This script calculates the critical values (min and max) for binomial tests
with null hypothesis p = 0.5, to identify participants whose stop trial
response rates deviate significantly from chance.

These thresholds are used in exclusion_criteria.txt to flag participants
who may not be following task instructions or whose staircase isn't working.

Trial counts derived from experiment_2_task/stop_signal_with_integrated_memory/:
  Simple stop: 3 blocks × 60 trials/block, 1/3 stop → 60 stop trials
  Integrated:  12 blocks × 36 trials/block, 1/3 stop → 144 stop total
    Per IM load (2, 4, 6): 12 blocks × 4 stop/block → 48 stop each
"""

from scipy.stats import binom

# Task parameters — simple stop signal task
STOP_SIGNAL_N_STOP = 60  # 3 blocks × 20 stop trials/block

# Task parameters — integrated memory (IM) task (dual task)
DUAL_TASK_N_STOP = 144     # 12 blocks × 12 stop trials/block (total)
DUAL_TASK_IM2_N_STOP = 48  # IM load 2: 12 blocks × 4 stop trials/block
DUAL_TASK_IM4_N_STOP = 48  # IM load 4: 12 blocks × 4 stop trials/block
DUAL_TASK_IM6_N_STOP = 48  # IM load 6: 12 blocks × 4 stop trials/block

# Test parameters
P = 0.5  # Null hypothesis (chance level)
ALPHA = 0.05  # Significance level (two-tailed)


def calculate_threshold_rate(n_trials, p=P, alpha=ALPHA):
    """Calculate binomial test threshold as a rate.

    Args:
        n_trials: Number of trials
        p: Null hypothesis probability (0.5)
        alpha: Significance level (0.05)

    Returns:
        tuple: (min_rate, max_rate) rounded to 3 decimal places
    """
    min_count = int(binom.ppf(alpha/2, n_trials, p))
    max_count = int(binom.ppf(1 - alpha/2, n_trials, p))
    min_rate = round(min_count / n_trials, 3)
    max_rate = round(max_count / n_trials, 3)
    return min_rate, max_rate


def main():
    """Calculate and display all binomial test thresholds."""

    print("=" * 80)
    print("BINOMIAL TEST THRESHOLDS FOR STOP TRIALS")
    print("=" * 80)
    print(f"\nNull Hypothesis: p = {P} (chance level)")
    print(f"Significance Level: α = {ALPHA} (two-tailed, 95% CI)")
    print("\nThese test whether participants' FAILED INHIBITION rates on stop")
    print("trials deviate significantly from 50%, which would indicate:")
    print("  - Too low: Always stopping (not following staircase)")
    print("  - Too high: Never stopping (always responding)")

    print("\n" + "=" * 80)
    print("SIMPLE STOP SIGNAL TASK")
    print("=" * 80)

    min_rate, max_rate = calculate_threshold_rate(STOP_SIGNAL_N_STOP)
    print(f"\nStop trials: n = {STOP_SIGNAL_N_STOP}")
    print(f"  Expected failed inhibitions (50%): {STOP_SIGNAL_N_STOP * P:.0f}")
    print(f"  Acceptable range: {int(binom.ppf(ALPHA/2, STOP_SIGNAL_N_STOP, P))} - {int(binom.ppf(1 - ALPHA/2, STOP_SIGNAL_N_STOP, P))} responses")
    print(f"  Rate thresholds: {min_rate:.4f} - {max_rate:.4f}")

    print("\n" + "=" * 80)
    print("INTEGRATED MEMORY (IM) TASK — BY IM LOAD")
    print("=" * 80)
    print("\nNote: We test each IM load separately (not overall) to detect")
    print("load-specific performance issues.")

    # IM Load 2
    print(f"\n### IM Load 2 ###")
    min_rate, max_rate = calculate_threshold_rate(DUAL_TASK_IM2_N_STOP)
    print(f"Stop trials: n = {DUAL_TASK_IM2_N_STOP}")
    print(f"  Expected failed inhibitions (50%): {DUAL_TASK_IM2_N_STOP * P:.0f}")
    print(f"  Acceptable range: {int(binom.ppf(ALPHA/2, DUAL_TASK_IM2_N_STOP, P))} - {int(binom.ppf(1 - ALPHA/2, DUAL_TASK_IM2_N_STOP, P))} responses")
    print(f"  Rate thresholds: {min_rate:.4f} - {max_rate:.4f}")

    # IM Load 4
    print(f"\n### IM Load 4 ###")
    min_rate, max_rate = calculate_threshold_rate(DUAL_TASK_IM4_N_STOP)
    print(f"Stop trials: n = {DUAL_TASK_IM4_N_STOP}")
    print(f"  Expected failed inhibitions (50%): {DUAL_TASK_IM4_N_STOP * P:.0f}")
    print(f"  Acceptable range: {int(binom.ppf(ALPHA/2, DUAL_TASK_IM4_N_STOP, P))} - {int(binom.ppf(1 - ALPHA/2, DUAL_TASK_IM4_N_STOP, P))} responses")
    print(f"  Rate thresholds: {min_rate:.4f} - {max_rate:.4f}")

    # IM Load 6
    print(f"\n### IM Load 6 ###")
    min_rate, max_rate = calculate_threshold_rate(DUAL_TASK_IM6_N_STOP)
    print(f"Stop trials: n = {DUAL_TASK_IM6_N_STOP}")
    print(f"  Expected failed inhibitions (50%): {DUAL_TASK_IM6_N_STOP * P:.0f}")
    print(f"  Acceptable range: {int(binom.ppf(ALPHA/2, DUAL_TASK_IM6_N_STOP, P))} - {int(binom.ppf(1 - ALPHA/2, DUAL_TASK_IM6_N_STOP, P))} responses")
    print(f"  Rate thresholds: {min_rate:.4f} - {max_rate:.4f}")

    print("\n" + "=" * 80)
    print("SUMMARY FOR exclusion_criteria.txt")
    print("=" * 80)

    print("\nCopy these values to exclusion_criteria.txt:")
    print("\nMetric names (header):")
    print("stop_fail_rate | dual_stop_fail_rate_im2 | dual_stop_fail_rate_im4 | dual_stop_fail_rate_im6")

    # Calculate all thresholds
    stop_min, stop_max = calculate_threshold_rate(STOP_SIGNAL_N_STOP)
    im2_min, im2_max = calculate_threshold_rate(DUAL_TASK_IM2_N_STOP)
    im4_min, im4_max = calculate_threshold_rate(DUAL_TASK_IM4_N_STOP)
    im6_min, im6_max = calculate_threshold_rate(DUAL_TASK_IM6_N_STOP)

    print("\nMin values:")
    print(f"{stop_min:.3f} | {im2_min:.3f} | {im4_min:.3f} | {im6_min:.3f}")

    print("\nMax values:")
    print(f"{stop_max:.3f} | {im2_max:.3f} | {im4_max:.3f} | {im6_max:.3f}")

    print("\n" + "=" * 80)


if __name__ == "__main__":
    main()
