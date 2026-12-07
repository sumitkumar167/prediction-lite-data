"""
How much data exists AFTER onset for the seizure each subject's plot uses?

For every subject it prints (minutes after the annotated onset):
  in this file   : data left in the same EDF
  contiguous     : data you can chain together from files on YOUR disk (gaps <= 60 s)
  next seizure   : time until the subject's next annotated seizure (data after that is ictal again)
  max clean      : the longest post-onset window with no later seizure, i.e. min(contiguous, next seizure)

Run next to Multi_risk_subs.py, in WSL or in Windows Python:
    python Check_post_onset.py
"""

import os
import Multi_risk_subs as M

GAP_OK = 60   # seconds; a bigger gap between files breaks the chain


def fix_path(p):
    """Config uses the WSL path (/mnt/c/...); on Windows Python turn it into C:/..."""
    if os.name == "nt" and p.startswith("/mnt/") and len(p) > 6:
        return p[5].upper() + ":" + p[6:]
    return p


def mins(x):
    return "none" if x is None else f"{x / 60:6.1f}"


def main():
    M.DATASET_ROOT = fix_path(M.DATASET_ROOT)
    print(f"\n{'subject':8}{'seizure file':16}{'in this file':>13}{'contiguous':>12}{'next seizure':>14}{'max clean':>11}   note")
    for subject in M.SUBJECTS:
        path = os.path.join(M.DATASET_ROOT, subject)
        files = M.parse_summary(os.path.join(path, f"{subject}-summary.txt"))
        available = {f for f in os.listdir(path) if f.endswith(".edf")}
        plan = M.choose_seizure(files, available)
        if plan is None:
            print(f"{subject:8}no usable seizure")
            continue

        onset = plan["onset"]
        by_name = {f["name"]: f for f in files}
        cur = by_name[plan["seizure_file"]]
        in_file = cur["end"] - onset

        end = cur["end"]
        for f in sorted((f for f in files if f["name"] in available), key=lambda f: f["start"]):
            if f["start"] > cur["start"] and f["start"] - end <= GAP_OK:
                end, cur = f["end"], f
            elif f["start"] > cur["start"]:
                break
        contiguous = end - onset

        nxt = next((f for f in sorted(files, key=lambda f: f["start"]) if f["start"] >= end - 1), None)
        if nxt is None:
            note = "end of recording"
        elif nxt["start"] - end > GAP_OK:
            note = f"recording gap of {(nxt['start'] - end) / 60:.0f} min after {cur['name']}"
        elif nxt["name"] not in available:
            note = f"{nxt['name']} is not on disk"
        else:
            note = ""

        later = sorted(f["start"] + s for f in files for s, e in f["seizures"] if f["start"] + s > onset)
        next_sz = (later[0] - onset) if later else None
        clean = contiguous if next_sz is None else min(contiguous, next_sz)

        print(f"{subject:8}{plan['seizure_file']:16}{mins(in_file):>13}{mins(contiguous):>12}"
              f"{mins(next_sz):>14}{mins(clean):>11}   {note}")
    print()


if __name__ == "__main__":
    main()