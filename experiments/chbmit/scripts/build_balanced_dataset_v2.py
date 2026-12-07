import os
import re
import random
import shutil

import numpy as np
import pyedflib

# ----------------------------------------
# CONFIG
# ----------------------------------------

DATASET_PATH = r"C:\Users\kruti\Music\pictures\A_UTD\II\Seizure_5_subs\records"
OUTPUT_PATH = r"C:\Users\kruti\Music\pictures\A_UTD\II\Seizure_5_subs\Calibration\balanced_1_6789"

# 4-second windows at 256 Hz = 1024 samples per channel.
# Step of 512 samples (2 s) -> consecutive windows overlap by 2 seconds.
WINDOW_SIZE = 1024
STEP_SIZE = 512
CHANNELS_TO_USE = [5, 6, 9, 10]
DEFAULT_FS = 256  # CHB-MIT sampling rate (used if the file doesn't report one)

TARGET_SUBJECTS = [
    "chb16", "chb17", "chb18", "chb19"
]

# Channel names (same order as CHANNELS_TO_USE) -> written as the CSV header
CHANNEL_NAMES = ["F3-C3", "C3-P3", "F4-C4", "C4-P4"]
HEADER = ",".join(CHANNEL_NAMES)

# Lead-up context: ALL non-seizure windows in the PRE_ONSET_SEC before every seizure
# onset are always kept in the non_seizure folder (labels are NOT changed). The stretch
# can reach back into the previous EDF file when the recordings are contiguous.
PRE_ONSET_SEC = 30 * 60   # 30 minutes
GAP_TOLERANCE_SEC = 60    # a gap longer than this between files breaks the "previous file" link

# non-seizure windows kept = max(RATIO * number of seizure windows, all lead-up windows)
RATIO = 1
RANDOM_SEED = 42        # set to None for a different sample each run
CLEAN_OUTPUT = True     # delete old seizure/ and non_seizure/ folders in OUTPUT_PATH first

# Post-processing buffer: an event is only a detected seizure when this many
# consecutive windows are all classified ictal (Class 1).
CONSECUTIVE_WINDOWS = 3

out_seizure = os.path.join(OUTPUT_PATH, "seizure")
out_non = os.path.join(OUTPUT_PATH, "non_seizure")


# ----------------------------------------
# Parse summary file (with absolute clock times)
# ----------------------------------------

def hms_to_sec(text):
    h, m, s = (int(x) for x in text.strip().split(":"))
    return h * 3600 + m * 60 + s


def parse_summary_with_times(summary_file):
    """Returns {file_name: {"start": abs_sec or None, "seizures": [(s, e), ...]}}.

    start/seizure times: seizures are seconds from the file start; start is the file's
    clock time converted to absolute seconds (continuing across midnight), so windows
    from different files can be placed on one timeline.
    """
    files, cur, start = [], None, None

    with open(summary_file, "r", encoding="latin-1") as f:
        for line in f:
            line = line.strip()

            if line.startswith("File Name:"):
                cur = {"name": line.split(":", 1)[1].strip(), "start": None, "end": None, "seizures": []}
                files.append(cur)
            elif cur is None:
                continue
            elif line.startswith("File Start Time:"):
                cur["start"] = hms_to_sec(line.split(":", 1)[1])
            elif line.startswith("File End Time:"):
                cur["end"] = hms_to_sec(line.split(":", 1)[1])
            # Matches "Seizure Start Time:" and "Seizure 2 Start Time:"
            elif re.match(r"Seizure(\s\d+)?\s+Start Time:", line):
                start = int(re.findall(r"\d+", line)[-1])  # last number = timestamp
            elif re.match(r"Seizure(\s\d+)?\s+End Time:", line):
                cur["seizures"].append((start, int(re.findall(r"\d+", line)[-1])))

    # make clock times absolute across midnight rollovers
    offset, last_end = 0, None
    for fl in files:
        if fl["start"] is None or fl["end"] is None:
            continue
        s, e = fl["start"] + offset, fl["end"] + offset
        if last_end is not None and s < last_end - GAP_TOLERANCE_SEC:
            offset += 86400
            s, e = fl["start"] + offset, fl["end"] + offset
        if e < s:
            e += 86400
            offset += 86400
        fl["start"], fl["end"] = s, e
        last_end = e

    return {fl["name"]: fl for fl in files}


def is_seizure_window(start_sec, end_sec, seizure_ranges):
    """A window is 'seizure' only if it overlaps a seizure's start-to-end time."""
    for s, e in seizure_ranges:
        if not (end_sec < s or start_sec > e):
            return True
    return False


def in_lead_up(start_sec, end_sec, lead_ranges):
    """True if the whole window lies inside one of the (range_start, onset) lead-up ranges."""
    for ps, onset in lead_ranges:
        if start_sec >= ps and end_sec <= onset:
            return True
    return False


# ----------------------------------------
# Post-processing buffer (event-level alarm)
# ----------------------------------------

def apply_alarm_buffer(window_preds, n_consecutive=CONSECUTIVE_WINDOWS):
    """Event-level alarm rule for a continuous, time-ordered stream of windows.

    window_preds: per-window classes in time order (1 = ictal, 0 = non-ictal),
                  windows spaced STEP_SIZE apart (4 s windows, 2 s overlap).
    A single ictal window is NOT enough. A run of ictal windows only becomes a
    detected seizure if it is at least `n_consecutive` windows long.

    Returns a list of events (start_window, end_window, alarm_window):
      start_window / end_window = first and last window index of the ictal run
      alarm_window              = window at which the alarm fires
                                  (the n_consecutive-th ictal window in the run)
    """
    events = []
    run_start = None

    for idx, pred in enumerate(list(window_preds) + [0]):  # trailing 0 closes the last run
        if pred == 1:
            if run_start is None:
                run_start = idx
        else:
            if run_start is not None:
                run_len = idx - run_start
                if run_len >= n_consecutive:
                    events.append((run_start, idx - 1, run_start + n_consecutive - 1))
                run_start = None

    return events


# ----------------------------------------
# PASS 1: scan EDF headers, label every window (no signal data loaded)
# ----------------------------------------

def scan_patient_folder(folder_path):
    """Returns (seizure_windows, non_seizure_windows, lead_up_windows).

    Each item is (edf_path, file_name, start_index). lead_up_windows is the subset of
    non_seizure_windows that lies within PRE_ONSET_SEC before a seizure onset.
    """
    seizure_windows, non_windows, lead_windows = [], [], []

    summary_file = None
    for file in os.listdir(folder_path):
        if file.endswith("summary.txt"):
            summary_file = os.path.join(folder_path, file)

    if summary_file is None:
        print("❌ No summary file in:", folder_path)
        return seizure_windows, non_windows, lead_windows

    info = parse_summary_with_times(summary_file)

    # seizure ranges and lead-up ranges on one absolute timeline (files with clock times)
    ictal_abs, lead_abs = [], []
    for fl in info.values():
        if fl["start"] is None:
            continue
        for s, e in fl["seizures"]:
            ictal_abs.append((fl["start"] + s, fl["start"] + e))
            lead_abs.append((fl["start"] + s - PRE_ONSET_SEC, fl["start"] + s))

    for file in sorted(os.listdir(folder_path)):
        if file.startswith("._") or not file.endswith(".edf"):
            continue

        edf_path = os.path.join(folder_path, file)
        fl = info.get(file, {"start": None, "seizures": []})

        if fl["start"] is not None:
            base, ictal, lead = fl["start"], ictal_abs, lead_abs
        else:
            # no clock time for this file: only times inside the file itself are known
            base = 0
            ictal = list(fl["seizures"])
            lead = [(s - PRE_ONSET_SEC, s) for s, _ in fl["seizures"]]
            if fl["seizures"]:
                print(f"   ⚠ {file}: no clock times, lead-up limited to this file")

        try:
            f = pyedflib.EdfReader(edf_path)
            total_samples = int(f.getNSamples()[CHANNELS_TO_USE[0]])
            fs = f.getSampleFrequency(CHANNELS_TO_USE[0]) or DEFAULT_FS
            f.close()
        except Exception as e:
            print(f"❌ Error scanning {file}: {e}")
            continue

        for i in range(0, total_samples - WINDOW_SIZE, STEP_SIZE):
            start_sec = base + i / fs
            end_sec = base + (i + WINDOW_SIZE) / fs
            item = (edf_path, file, i)

            # ORIGINAL labeling: overlaps a seizure's start-to-end time -> seizure
            if is_seizure_window(start_sec, end_sec, ictal):
                seizure_windows.append(item)
            else:
                non_windows.append(item)
                if in_lead_up(start_sec, end_sec, lead):
                    lead_windows.append(item)

    return seizure_windows, non_windows, lead_windows


# ----------------------------------------
# PASS 2: read each EDF once, write only the selected windows
# ----------------------------------------

def write_windows(selected):
    """selected: list of (edf_path, file_name, start_index, label_name)"""
    by_file = {}
    for edf_path, file, i, label_name in selected:
        by_file.setdefault((edf_path, file), []).append((i, label_name))

    for n, ((edf_path, file), windows) in enumerate(by_file.items(), 1):
        print(f"[{n}/{len(by_file)}] Writing windows from: {edf_path}")
        try:
            f = pyedflib.EdfReader(edf_path)
            signals = np.array([f.readSignal(ch) for ch in CHANNELS_TO_USE]).T
            f.close()
        except Exception as e:
            print(f"❌ Error reading {file}: {e}")
            continue

        for i, label_name in windows:
            out_dir = out_seizure if label_name == "seizure" else out_non
            out_file = os.path.join(out_dir, f"{file}_{i}.csv")

            # header written exactly once -> no double-header cleanup needed
            np.savetxt(
                out_file,
                signals[i:i + WINDOW_SIZE],
                delimiter=",",
                header=HEADER,
                comments="",
            )


# ----------------------------------------
# MAIN
# ----------------------------------------

def main():
    if RANDOM_SEED is not None:
        random.seed(RANDOM_SEED)

    if CLEAN_OUTPUT:
        for d in (out_seizure, out_non):
            if os.path.isdir(d):
                shutil.rmtree(d)
    os.makedirs(out_seizure, exist_ok=True)
    os.makedirs(out_non, exist_ok=True)

    all_seizure, all_non, all_lead = [], [], []

    for folder in sorted(os.listdir(DATASET_PATH)):
        if folder not in TARGET_SUBJECTS:
            continue
        folder_path = os.path.join(DATASET_PATH, folder)
        if not os.path.isdir(folder_path):
            continue

        print("\n📁 Scanning folder:", folder)
        s, n, l = scan_patient_folder(folder_path)
        all_seizure.extend(s)
        all_non.extend(n)
        all_lead.extend(l)

    print("\nSeizure windows found:       ", len(all_seizure))
    print("Non-seizure windows found:   ", len(all_non))
    print(f"  of which lead-up ({PRE_ONSET_SEC // 60} min before onset, always kept):", len(all_lead))

    # 1) always keep every non-seizure window from the lead-up before each onset
    # 2) fill the rest randomly, aiming for RATIO x seizure count
    #    (if the lead-up alone exceeds that, non_seizure ends up larger than seizure)
    lead_set = set(all_lead)
    rest = [w for w in all_non if w not in lead_set]

    target_non = min(len(all_non), len(all_seizure) * RATIO)
    extra = max(0, target_non - len(all_lead))
    non_sampled = list(all_lead) + random.sample(rest, min(extra, len(rest)))

    selected = [(p, f, i, "seizure") for p, f, i in all_seizure]
    selected += [(p, f, i, "non_seizure") for p, f, i in non_sampled]

    print("\nWriting balanced dataset...")
    write_windows(selected)

    print("\n✅ Balanced dataset created!")
    print(f"Seizure: {len(all_seizure)}")
    print(f"Non-seizure: {len(non_sampled)}  (lead-up {len(all_lead)} + random {len(non_sampled) - len(all_lead)})")
    print(f"Output: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
