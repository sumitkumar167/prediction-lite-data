"""
Multi-Subject Risk Comparison (ALL subjects, 2 h pre-onset to +20 min post-onset)
=================================================================================

One curve per subject in SUBJECTS, aligned to seizure onset (t = 0).

Risk curve and alerts follow the Prediction-Lite logic of 4_prediction_lite2.py,
applied to the Edge Impulse model's seizure probability:
  smooth  = rolling mean of P(seizure)
  slope   = gradient of smooth
  trend   = diff of rolling mean of smooth
  warning = smooth > threshold AND (slope or trend rising), 3 of last 4 points
  alert   = warning + cooldown

The seizure shown per subject is chosen from the summary file only (clean,
well covered), never from the model output, so no subject is dropped for
having weak alerts. The curve is the absolute model probability (no
per-subject min-max stretching), so a flat or saturated subject looks flat or
saturated.
"""

import os
import sys
import types
import re
import numpy as np
import pandas as pd
import pyedflib
import matplotlib

# WSL without a display: fall back to a file-only backend instead of crashing
if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d, median_filter

# Fix EI deps
sys.modules["pyaudio"] = types.ModuleType("pyaudio")
from edge_impulse_linux.runner import ImpulseRunner

# ================= CONFIG =================

MODEL_PATH = "/home/yashvi/seizure_models/krutika_project1_v7.eim"

SUBJECTS = ["chb20", "chb21", "chb22", "chb23", "chb24"]

DATASET_ROOT = "/mnt/c/Users/kruti/Music/pictures/A_UTD/II/Seizure_5_subs/records"

CHANNELS = ["F3-C3", "C3-P3", "F4-C4", "C4-P4"]

# Model output used as the signal (matched case-insensitively, stray spaces ignored)
PROB_LABEL = "seizure"

# "interleaved": w.flatten()  (ch1..ch4 at t0, then at t1, ...)  <- Edge Impulse order for CSVs
#                               written as rows = time, columns = channels (build_balanced_dataset.py)
# "channel_major": w.T.flatten() (all of ch1, then ch2, ...)  <- scrambles that input
FLATTEN_ORDER = "interleaved"

FS = 256
WINDOW_SIZE = 1024                  # 4 s, must equal model input_features_count / n_channels
STEP_SIZE = 128
SAMPLE_DT = STEP_SIZE / FS          # 0.5 s between samples (same stride as 4_prediction_lite2.py)

# ---- Prediction-Lite alert logic (values from 4_prediction_lite2.py) ----
SMOOTH_WINDOW = 10                  # samples
TREND_WINDOW = 8                    # samples
ALERT_THRESH = 0.5                 # smooth must exceed this
SLOPE_THRESH = 0.0015               # instant slope
TREND_THRESH = 0.0008               # slow upward trend
PERSIST_WINDOW = 4                  # need PERSIST_MIN of the last PERSIST_WINDOW points warning
PERSIST_MIN = 3
COOLDOWN = 300                       # samples (~15 s at 0.5 s stride)
GAP_BREAK_S = 30                    # a time gap larger than this restarts the rolling windows

# ---- Plot window ----
PRE_WINDOW = 2 * 3600               # seconds before onset
POST_WINDOW = 20 * 60               # seconds after onset (20 min)
MAX_LOOKBACK = PRE_WINDOW
MIN_COVERAGE_S = 120                # a subject needs at least this much pre-onset data to be drawn

# ---- What gets drawn ----
# No min-max / per-subject normalization is applied anywhere: the y-axis is the model's probability.
# Two figures are written on every run from the same model run (inference is the slow part):
#   *_raw.png      : the series as computed (5 s rolling mean / raw), no extra smoothing
#   *_smoothed.png : same data, smoothed for display (10 s Gaussian + median); it flattens short seizures
PLOT_SERIES = "smooth"              # "smooth" = 5 s rolling mean (the series that drives the alerts)
                                    # "prob"   = raw per-window probability (noisier)
COMMON_GRID_SIZE = 3000             # smoothed figure only
SMOOTH_SIGMA_S = 10                 # smoothed figure only (seconds); lower it (e.g. 10) for lighter smoothing
SMOOTHED_YMAX = 0.8                 # smoothed figure only: top of the y-axis (raw figure stays 0 to 1)
MAX_GAP_S = 60                      # a time gap longer than this breaks the line instead of being bridged

SUBJECT_COLORS = {
    "chb01": "#1f77b4", "chb02": "#ff7f0e", "chb03": "#2ca02c",
    "chb04": "#8c564b", "chb05": "#d62728", "chb06": "#e377c2",
    "chb07": "#7f7f7f", "chb08": "#9467bd", "chb09": "#bcbd22",
    "chb10": "#17becf", "chb11": "#222222", "chb12": "#006d77",
    "chb13": "#e0a100", "chb14": "#1b1f8a", "chb15": "#8e0b5e",
    "chb16": "#ff9896", "chb17": "#98df8a", "chb18": "#aec7e8",
    "chb19": "#c5b0d5", "chb20": "#ffbb78", "chb21": "#c49c94",
    "chb22": "#f7b6d2", "chb23": "#c7c7c7", "chb24": "#dbdb8d",
    "chb25": "#9edae5",
}

# file names follow the window, e.g. multi_subject_risk_comparison_pre2h_post20m_raw.png
_BASE = f"msr_test_New_{PRE_WINDOW // 3600}h_post{POST_WINDOW // 60}m"
OUTPUT_RAW = _BASE + "_raw.png"
OUTPUT_SMOOTH = _BASE + "_smoothed.png"


def _span_text():
    return f"{PRE_WINDOW / 3600:g} h pre-onset to +{POST_WINDOW // 60} min"

# ================= SUMMARY PARSING / SEIZURE CHOICE =================


def _hms(m):
    h, mi, s = map(int, m.groups())
    return h * 3600 + mi * 60 + s


def parse_summary(summary_file):
    """
    Parse a CHB-MIT summary file into a list of files on ONE continuous
    timeline (seconds, midnight rollover handled):
      {"name", "start", "end", "seizures": [(start_s, end_s) local to the file]}
    """
    try:
        with open(summary_file, "r", encoding="latin-1", errors="ignore") as f:
            text = f.read()
    except FileNotFoundError:
        return []

    files = []
    day_offset = 0
    prev_clock = None
    for block in re.split(r"File Name:", text)[1:]:
        m_name = re.match(r"\s*(\S+\.edf)", block)
        m_start = re.search(r"File Start Time:\s*(\d+):(\d+):(\d+)", block)
        m_end = re.search(r"File End Time:\s*(\d+):(\d+):(\d+)", block)
        if not (m_name and m_start and m_end):
            continue

        t0, t1 = _hms(m_start), _hms(m_end)
        if prev_clock is not None and t0 < prev_clock:
            day_offset += 86400
        prev_clock = t0

        start = t0 + day_offset
        end = t1 + day_offset
        if end < start:                       # file crosses midnight
            end += 86400

        # handles both "Seizure Start Time:" and "Seizure 1 Start Time:"
        starts = re.findall(r"Seizure\s*\d*\s*Start Time:\s*(\d+)", block)
        ends = re.findall(r"Seizure\s*\d*\s*End Time:\s*(\d+)", block)
        files.append({
            "name": m_name.group(1),
            "start": start,
            "end": end,
            "seizures": [(int(s), int(e)) for s, e in zip(starts, ends)],
        })
    return files


def choose_seizure(files, available):
    """
    Pick ONE seizure for a subject using only the summary + which EDFs exist.
    Preference: no earlier seizure inside the window > ~full pre-onset coverage
    > more coverage. The model output is never consulted.
    """
    avail_files = [f for f in files if f["name"] in available]
    all_sz = [(f["start"] + s, f["start"] + e) for f in files for s, e in f["seizures"]]

    best, best_key = None, None
    for f in avail_files:
        for s, e in f["seizures"]:
            onset = f["start"] + s
            lo = onset - PRE_WINDOW

            coverage = sum(
                max(0.0, min(g["end"], onset) - max(g["start"], lo)) for g in avail_files
            )
            if coverage < MIN_COVERAGE_S:
                continue

            contaminated = any(o2 < onset and e2 > lo for o2, e2 in all_sz)
            key = (not contaminated, coverage >= 0.9 * PRE_WINDOW, coverage)

            if best_key is None or key > best_key:
                best_key = key
                needed = [
                    g for g in avail_files
                    if min(g["end"], onset + POST_WINDOW) - max(g["start"], lo) > 0
                ]
                best = {
                    "onset": onset,
                    "seizure_file": f["name"],
                    "coverage": coverage,
                    "contaminated": contaminated,
                    "files": needed,
                }
    return best


# ================= MODEL / FEATURES =================


def make_features(w):
    arr = w.flatten() if FLATTEN_ORDER == "interleaved" else w.T.flatten()
    return arr.astype(np.float32).tolist()


def process_edf_file(edf_path, runner, label_key):
    """Run the model over one EDF file. Returns DataFrame(time, prob) in file-local seconds."""
    try:
        edf = pyedflib.EdfReader(edf_path)
        names = edf.getSignalLabels()
        idx = [names.index(ch) for ch in CHANNELS]
        signals = np.array([edf.readSignal(i) for i in idx]).T
        edf.close()
    except Exception as e:
        print(f"  ⚠ Error reading {edf_path}: {e}")
        return None

    times, probs = [], []
    for i in range(0, len(signals) - WINDOW_SIZE, STEP_SIZE):
        w = signals[i: i + WINDOW_SIZE]
        res = runner.classify(make_features(w))
        probs.append(res["result"]["classification"][label_key])
        times.append((i + WINDOW_SIZE // 2) / FS)

    df = pd.DataFrame({"time": times, "prob": probs})
    return None if df.empty else df


def compute_prediction_lite(df):
    """
    Prediction-Lite features on the stitched, time-sorted series
    (same logic as 4_prediction_lite2.py). Rolling windows restart after
    any time gap > GAP_BREAK_S so they never straddle missing data.
    """
    brk = (df["time"].diff() > GAP_BREAK_S).cumsum()

    df["smooth"] = df.groupby(brk)["prob"].transform(
        lambda s: s.rolling(SMOOTH_WINDOW).mean()
    )

    def _gradient(s):
        v = s.values
        return pd.Series(np.gradient(v) if len(v) > 1 else np.zeros(len(v)), index=s.index)

    df["slope"] = df.groupby(brk)["smooth"].transform(_gradient)
    df["trend"] = df.groupby(brk)["smooth"].transform(
        lambda s: s.rolling(TREND_WINDOW).mean().diff()
    )

    raw = (
        (df["smooth"] > ALERT_THRESH)
        & ((df["slope"] > SLOPE_THRESH) | (df["trend"] > TREND_THRESH))
    )
    df["warning_raw"] = raw
    df["warning"] = (
        raw.astype(float).groupby(brk).transform(lambda s: s.rolling(PERSIST_WINDOW).sum())
        >= PERSIST_MIN
    )
    return df


def compute_alerts(df):
    """Cooldown logic from 4_prediction_lite2.py. Alerts before onset are early warnings
    (or false alarms); alerts after onset are detections."""
    t = df["time"].values
    eligible = df["warning"].values & (t >= -MAX_LOOKBACK) & (t <= POST_WINDOW)

    alerts = []
    last_alert = -COOLDOWN
    for i in np.where(eligible)[0]:
        if i - last_alert > COOLDOWN:
            alerts.append(i)
            last_alert = i

    df["alert"] = False
    if alerts:
        df.loc[df.index[alerts], "alert"] = True
    return df


def build_subject_segment(plan, subject_path, runner, label_key):
    """Run the model on the needed files and stitch them, time relative to onset."""
    dfs = []
    for g in plan["files"]:
        print(f"  Processing {g['name']}...")
        df = process_edf_file(os.path.join(subject_path, g["name"]), runner, label_key)
        if df is None:
            continue
        df["time"] = df["time"] + (g["start"] - plan["onset"])
        dfs.append(df)

    if not dfs:
        return None

    full = pd.concat(dfs, ignore_index=True).sort_values("time").reset_index(drop=True)
    full = compute_prediction_lite(full)               # on the full stitched series
    full = full[(full["time"] >= -PRE_WINDOW) & (full["time"] <= POST_WINDOW)].reset_index(drop=True)
    if len(full) < 10:
        return None
    return compute_alerts(full)


# ================= GRID / PLOT =================


def interpolate_to_grid(segment):
    """Interpolate the smoothed probability to a common grid, smooth for display, mask gaps."""
    seg = segment.dropna(subset=[PLOT_SERIES])         # drop rolling-window warm-up rows
    t = seg["time"].values
    risk = seg[PLOT_SERIES].values.astype(float)
    alert_mask = seg["alert"].values

    if len(t) < 2:
        return None

    grid = np.linspace(-PRE_WINDOW, POST_WINDOW, COMMON_GRID_SIZE)
    dt = grid[1] - grid[0]

    y = np.interp(grid, t, risk)

    # mask grid points with no nearby data (before recording start / real gaps)
    j = np.clip(np.searchsorted(t, grid), 1, len(t) - 1)
    nearest = np.minimum(np.abs(grid - t[j - 1]), np.abs(grid - t[j]))
    valid = nearest <= MAX_GAP_S

    y = gaussian_filter1d(y, sigma=max(SMOOTH_SIGMA_S / dt, 1))
    y = median_filter(y, size=5)
    y = gaussian_filter1d(y, sigma=2)
    y = np.clip(y, 0, 1)
    y[~valid] = np.nan

    alert_times = t[alert_mask]
    alert_times = alert_times[(alert_times >= -PRE_WINDOW) & (alert_times <= POST_WINDOW)]
    return grid, y, alert_times


def raw_series(segment):
    """Plot the series exactly as computed (no grid, no extra smoothing); break the line at real gaps."""
    seg = segment.dropna(subset=[PLOT_SERIES])
    t = seg["time"].values
    y = seg[PLOT_SERIES].values.astype(float)
    alert_mask = seg["alert"].values

    if len(t) < 2:
        return None

    alert_times = t[alert_mask]
    alert_times = alert_times[(alert_times >= -PRE_WINDOW) & (alert_times <= POST_WINDOW)]

    gaps = np.where(np.diff(t) > MAX_GAP_S)[0]
    if len(gaps):
        t = np.insert(t, gaps + 1, t[gaps])
        y = np.insert(y, gaps + 1, np.nan)
    return t, y, alert_times


def plot_multi_subject_comparison(subject_segments, smoothed):
    fig, ax = plt.subplots(figsize=(16, 8))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    ax.axhspan(0, 0.3, color="green", alpha=0.1, label="Low Risk", zorder=0)
    ax.axhspan(0.3, 0.6, color="yellow", alpha=0.1, label="Medium Risk", zorder=0)
    ax.axhspan(0.6, 1.0, color="red", alpha=0.1, label="High Risk", zorder=0)
    ax.axvspan(0, POST_WINDOW / 60, color="gray", alpha=0.12, zorder=0, label="Post-onset")
    ax.axhline(ALERT_THRESH, color="gray", linestyle=":", linewidth=1.2, zorder=1,
               label=f"Alert threshold ({ALERT_THRESH})")

    first_alert_label = True
    for subject in SUBJECTS:                      # fixed order, all subjects
        if subject not in subject_segments:
            continue
        d = subject_segments[subject]
        t_key, y_key = ("smooth_times", "smooth_risk") if smoothed else ("common_times", "risk")
        t_min = d[t_key] / 60.0
        color = SUBJECT_COLORS.get(subject, "#000000")
        label = f"{subject.upper()} ({d['coverage_min']:.0f} min of data)"

        ax.plot(t_min, d[y_key], linewidth=1.8 if smoothed else 1.0, label=label,
                color=color, alpha=0.85, zorder=3)

        valid = ~np.isnan(d[y_key])
        if len(d["alert_times"]) > 0 and valid.any():
            risk_at = np.interp(d["alert_times"], d[t_key][valid], d[y_key][valid])
            ax.scatter(d["alert_times"] / 60.0, risk_at, s=30, marker="*",
                       color=color, edgecolors="darkred", linewidth=0.5,
                       label="Alerts" if first_alert_label else None,
                       zorder=5, alpha=0.9)
            first_alert_label = False

    ax.axvline(0, color="darkred", linestyle="--", linewidth=2, alpha=0.7,
               zorder=2, label="Seizure Onset")

    ax.set_xlabel("Time to Seizure (minutes)", fontsize=12, fontweight="bold")
    if smoothed:
        ylabel = "Seizure probability (smoothed for display)"
    elif PLOT_SERIES == "smooth":
        ylabel = "Seizure probability (5 s rolling mean, no extra smoothing)"
    else:
        ylabel = "Seizure probability (raw, per 4 s window)"
    ax.set_ylabel(ylabel, fontsize=12, fontweight="bold")
    ax.set_title(
        f"Multi-Subject Risk Comparison: {_span_text()} (all subjects, one seizure each)",
        fontsize=14, fontweight="bold", pad=20,
    )

    ax.set_xlim(-PRE_WINDOW / 60, POST_WINDOW / 60)
    ticks = list(np.arange(-(PRE_WINDOW // 60), 1, 10)) + list(np.arange(5, POST_WINDOW // 60 + 1, 5))
    ax.set_xticks(ticks)
    if smoothed:
        ax.set_ylim(-0.03, SMOOTHED_YMAX)               # zoomed in for clarity; peaks above are clipped
        ax.text(0.995, 0.985, f"y-axis cut at {SMOOTHED_YMAX:g}", transform=ax.transAxes,
                ha="right", va="top", fontsize=9, color="dimgray")
    else:
        ax.set_ylim(-0.05, 1.05)
    ax.grid(True, alpha=0.2, linewidth=0.5)
    ax.set_axisbelow(True)

    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=10,
              framealpha=0.95, edgecolor="black", fancybox=True)
    plt.tight_layout()
    return fig, ax


# ================= MAIN =================


def resolve_label(labels, wanted):
    norm = lambda s: s.strip().lower()
    for l in labels:
        if norm(l) == norm(wanted):
            return l
    raise SystemExit(f"Label {wanted!r} not found in model labels {labels}. Set PROB_LABEL.")


def main():
    print("\n" + "=" * 70)
    print(f"MULTI-SUBJECT RISK COMPARISON ({_span_text()}, all subjects)")
    print("=" * 70)

    print("\n🔧 Initializing model...")
    runner = ImpulseRunner(MODEL_PATH)
    info = runner.init()
    params = info.get("model_parameters", {})
    labels = params.get("labels", [])
    n_feat = params.get("input_features_count")
    print(f"  labels   : {labels}")
    print(f"  features : {n_feat} | axes: {params.get('axis_count')} | freq: {params.get('frequency')}")
    print(f"  flatten  : {FLATTEN_ORDER}")

    expected = WINDOW_SIZE * len(CHANNELS)
    if n_feat is not None and n_feat != expected:
        runner.stop()
        raise SystemExit(f"Model expects {n_feat} features but script sends {expected}. "
                         f"Check WINDOW_SIZE / CHANNELS.")
    try:
        label_key = resolve_label(labels, PROB_LABEL)
    except SystemExit:
        runner.stop()
        raise
    print(f"  using    : P({label_key!r}) as the model signal")

    subject_segments = {}
    try:
        for subject in SUBJECTS:
            subject_path = os.path.join(DATASET_ROOT, subject)
            summary_file = os.path.join(subject_path, f"{subject}-summary.txt")

            if not os.path.isdir(subject_path):
                print(f"\n⚠ {subject}: folder not found: {subject_path}")
                continue

            print(f"\n📁 {subject}")
            files = parse_summary(summary_file)
            available = {f for f in os.listdir(subject_path) if f.endswith(".edf")}
            plan = choose_seizure(files, available)
            if plan is None:
                print(f"  ⚠ No seizure with >= {MIN_COVERAGE_S}s of pre-onset data "
                      f"(check summary file / downloaded EDFs)")
                continue

            print(f"  seizure in {plan['seizure_file']} | coverage {plan['coverage']/60:.1f} min"
                  f"{' | earlier seizure inside window!' if plan['contaminated'] else ''}")

            seg = build_subject_segment(plan, subject_path, runner, label_key)
            if seg is None:
                print("  ⚠ No usable model output")
                continue

            raw_res = raw_series(seg)
            smooth_res = interpolate_to_grid(seg)
            if raw_res is None or smooth_res is None:
                print("  ⚠ Not enough data to plot")
                continue
            common_times, risk, alert_times = raw_res
            smooth_times, smooth_risk, _ = smooth_res

            pre = seg[seg["time"] < 0]
            near = pre.loc[pre["time"] >= -1800, "prob"].mean()
            far = pre.loc[pre["time"] < -1800, "prob"].mean()
            n_near = int(((alert_times >= -1800) & (alert_times <= 0)).sum())
            n_far = int((alert_times < -1800).sum())
            post_alerts = alert_times[alert_times > 0]
            first_post = f"+{post_alerts.min():.0f}s" if len(post_alerts) else "none"

            subject_segments[subject] = {
                "common_times": common_times,
                "risk": risk,
                "alert_times": alert_times,
                "smooth_times": smooth_times,
                "smooth_risk": smooth_risk,
                "coverage_min": plan["coverage"] / 60.0,
            }
            print(f"  ✓ alerts before onset: {n_near} in last 30 min | {n_far} earlier | "
                  f"after onset: {len(post_alerts)} (first at {first_post})")
            print(f"  sanity: mean P({label_key}) last 30 min = {near:.3f} | earlier = {far:.3f}")
    finally:
        runner.stop()

    if not subject_segments:
        print("\n❌ No valid subject data found.")
        return

    print(f"\n✓ Plotting {len(subject_segments)}/{len(SUBJECTS)} subjects\n")
    for smoothed, path in ((False, OUTPUT_RAW), (True, OUTPUT_SMOOTH)):
        fig, ax = plot_multi_subject_comparison(subject_segments, smoothed)
        fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
        print(f"✓ Figure saved to {path}")
    plt.show()


if __name__ == "__main__":
    main()