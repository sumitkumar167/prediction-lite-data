"""
Diagnose why subjects behave differently, and verify the model input order.

Per subject (same seizure the plot uses) it samples windows from
  FAR   = -120..-90 min before onset (interictal)
  NEAR  = -10..0 min before onset    (interictal)
  ICTAL = windows overlapping the annotated seizure (the model's positive class)
and prints the model's mean P(seizure) for two input orders:
  interleaved    (ch1..ch4 at t0, then t1, ...)  how Edge Impulse reads the training CSVs
  channel-major  (all ch1, then all ch2, ...)    what the plotting script used before

A correct setup gives LOW P on FAR/NEAR and HIGH P on ICTAL, for every subject.
It also checks that the training script's channel INDICES (5, 6, 9, 10) are the
same channels as the names used at inference.

Run next to Multi_risk_subs_v3.py (same folder):
    python Diagnose_subjects.py
"""

import os
import numpy as np
import Multi_risk_subs as M
from edge_impulse_linux.runner import ImpulseRunner

TRAIN_CHANNEL_IDX = [5, 6, 9, 10]          # CHANNELS_TO_USE in build_balanced_dataset.py
FAR = (-120 * 60, -90 * 60)                # seconds relative to onset
NEAR = (-10 * 60, 0)
STRIDE_S = 20                              # interictal: one window every 20 s
ICTAL_STRIDE_S = 2                         # ictal: every 2 s (same step as training)
WIN_S = M.WINDOW_SIZE / M.FS


def read_header_names(path):
    try:
        edf = M.pyedflib.EdfReader(path)
        names = edf.getSignalLabels()
        edf.close()
        return names
    except Exception as e:
        print(f"  ⚠ cannot read header of {path}: {e}")
        return None


def read_signals(path):
    try:
        edf = M.pyedflib.EdfReader(path)
        names = edf.getSignalLabels()
        idx = [names.index(ch) for ch in M.CHANNELS]
        sig = np.array([edf.readSignal(i) for i in idx]).T
        edf.close()
        return sig
    except Exception as e:
        print(f"  ⚠ cannot read {path}: {e}")
        return None


def orders(w):
    """w: (WINDOW_SIZE, n_channels), microvolts."""
    return {
        "interleaved": w.flatten(),
        "channel-major": w.T.flatten(),
    }


def seizure_end(files, plan):
    for f in files:
        if f["name"] == plan["seizure_file"]:
            for s, e in f["seizures"]:
                if f["start"] + s == plan["onset"]:
                    return f["start"] + e
    return None


def collect(plan, end_abs, subject_path):
    segs = {"FAR  -120..-90 min": [], "NEAR  -10..0 min": [], "ICTAL (seizure)": []}
    for g in plan["files"]:
        sig = read_signals(os.path.join(subject_path, g["name"]))
        if sig is None:
            continue
        rel_ranges = [
            ("FAR  -120..-90 min", np.arange(FAR[0], FAR[1] - WIN_S, STRIDE_S)),
            ("NEAR  -10..0 min", np.arange(NEAR[0], NEAR[1] - WIN_S, STRIDE_S)),
        ]
        if end_abs is not None:
            dur = end_abs - plan["onset"]
            # windows that overlap [onset, onset+dur]
            rel_ranges.append(("ICTAL (seizure)", np.arange(-WIN_S + 1, dur, ICTAL_STRIDE_S)))
        for name, rel in rel_ranges:
            for ts in rel + plan["onset"] - g["start"]:          # window start, file-local seconds
                i = int(ts * M.FS)
                if i >= 0 and i + M.WINDOW_SIZE <= len(sig):
                    segs[name].append(sig[i: i + M.WINDOW_SIZE])
    return segs


def main():
    runner = ImpulseRunner(M.MODEL_PATH)
    info = runner.init()
    label_key = M.resolve_label(info["model_parameters"]["labels"], M.PROB_LABEL)

    try:
        for subject in M.SUBJECTS:
            subject_path = os.path.join(M.DATASET_ROOT, subject)
            files = M.parse_summary(os.path.join(subject_path, f"{subject}-summary.txt"))
            available = {f for f in os.listdir(subject_path) if f.endswith(".edf")}
            plan = M.choose_seizure(files, available)
            print("\n" + "=" * 72)
            if plan is None:
                print(f"{subject}: no usable seizure")
                continue
            print(f"{subject}: seizure in {plan['seizure_file']}, coverage {plan['coverage']/60:.0f} min")

            # 1) do the training channel indices point at the channels used at inference?
            names = read_header_names(os.path.join(subject_path, plan["seizure_file"]))
            if names:
                by_idx = [names[i] if i < len(names) else "?" for i in TRAIN_CHANNEL_IDX]
                ok = by_idx == M.CHANNELS
                print(f"  channels at training indices {TRAIN_CHANNEL_IDX}: {by_idx} "
                      f"{'OK' if ok else '<-- MISMATCH vs ' + str(M.CHANNELS)}")

            # 2) model response by segment and input order
            segs = collect(plan, seizure_end(files, plan), subject_path)
            for name, W in segs.items():
                if not W:
                    print(f"  {name}: no data")
                    continue
                probs = {}
                for w in W:
                    for order, flat in orders(w).items():
                        res = runner.classify(flat.astype(np.float32).tolist())
                        probs.setdefault(order, []).append(res["result"]["classification"][label_key])
                arr = np.stack(W)
                amp = np.round(arr.std(axis=1).mean(axis=0), 0)
                cells = " | ".join(
                    f"{k}: mean {np.mean(v):.2f}, >0.5 in {np.mean(np.array(v) > 0.5):.0%}"
                    for k, v in probs.items()
                )
                print(f"  {name}  (n={len(W)}, std/ch uV {amp})")
                print(f"      P({label_key}): {cells}")
    finally:
        runner.stop()


if __name__ == "__main__":
    main()

