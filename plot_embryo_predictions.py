"""
Plot GT vs prediction for n patients: 2 rows per patient (GT top, Pred bottom),
x-axis = time (hours), colored by embryo class.
Run after evaluation has produced prediction/*.csv files.
"""
import os
import argparse
import csv
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.collections import PatchCollection

from embryo_dataset import EMBRYO_CLASS_NAMES


def get_class_to_color():
    n = len(EMBRYO_CLASS_NAMES)
    try:
        cmap = plt.cm.get_cmap("tab20", max(n, 20))
    except Exception:
        cmap = plt.cm.tab20
    return {name: cmap(i) for i, name in enumerate(EMBRYO_CLASS_NAMES)}


def load_patient_csv(csv_path):
    """Return (times, gt_list, pred_list) as lists."""
    times, gt_list, pred_list = [], [], []
    with open(csv_path, newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            try:
                t = float(row["time_hours"])
            except (ValueError, KeyError):
                t = np.nan
            times.append(t)
            gt_list.append(row.get("gt", "").strip())
            pred_list.append(row.get("pred", "").strip())
    return times, gt_list, pred_list


def segments_from_sequence(times, class_list, class_to_color):
    """Convert (times, class_list) into list of (t_start, width, color) for horizontal bars."""
    if not times or not class_list:
        return []
    valid_t = [t for t in times if not np.isnan(t)]
    t_span = (max(valid_t) - min(valid_t)) * 0.02 if len(valid_t) > 1 else 0.1
    out = []
    i = 0
    while i < len(class_list):
        c = class_list[i]
        j = i
        while j + 1 < len(class_list) and class_list[j + 1] == c:
            j += 1
        t_start = times[i] if i < len(times) and not np.isnan(times[i]) else i
        t_end = times[j] if j < len(times) and not np.isnan(times[j]) else (j + 1)
        width = t_end - t_start if (j > i and not np.isnan(t_start) and not np.isnan(t_end)) else max(t_span, 0.05)
        if width <= 0:
            width = max(t_span, 0.05)
        color = class_to_color.get(c, (0.9, 0.9, 0.9, 1.0))
        out.append((t_start, width, color))
        i = j + 1
    return out


def plot_patient_gt_pred(ax_gt, ax_pred, times, gt_list, pred_list, class_to_color, patient_id, show_xticks=False):
    segs_gt = segments_from_sequence(times, gt_list, class_to_color)
    segs_pred = segments_from_sequence(times, pred_list, class_to_color)

    for k, (ax, segs, title) in enumerate([(ax_gt, segs_gt, "GT"), (ax_pred, segs_pred, "Pred")]):
        ax.set_ylabel(title, fontsize=10)
        for t_start, width, color in segs:
            rect = Rectangle((t_start, 0), width, 1)
            ax.add_patch(rect)
            rect.set_facecolor(color)
            rect.set_edgecolor("none")
        ax.set_xlim(min(times) if times else 0, max(times) if times else 1)
        ax.set_ylim(0, 1)
        ax.set_yticks([])
        if not (show_xticks and k == 1):
            ax.set_xticks([])

    ax_gt.set_title(patient_id, fontsize=11)


def main():
    parser = argparse.ArgumentParser(description="Plot GT vs prediction for n patients")
    parser.add_argument("--prediction_dir", type=str, default="result_embryo/embryo_time_only/prediction",
                        help="Directory containing patient CSV files")
    parser.add_argument("--n", type=int, default=6, help="Number of patients to plot")
    parser.add_argument("--seed", type=int, default=42, help="Random seed to choose which n patients")
    parser.add_argument("--output", type=str, default=None, help="Save figure to this path (default: show only)")
    args = parser.parse_args()

    if not os.path.isdir(args.prediction_dir):
        print(f"Directory not found: {args.prediction_dir}")
        return

    csv_files = [f for f in os.listdir(args.prediction_dir) if f.endswith(".csv")]
    if not csv_files:
        print(f"No CSV files in {args.prediction_dir}")
        return

    np.random.seed(args.seed)
    n = min(args.n, len(csv_files))
    chosen = np.random.choice(len(csv_files), size=n, replace=False)
    chosen_files = [csv_files[i] for i in chosen]

    class_to_color = get_class_to_color()

    fig, axes = plt.subplots(2 * n, 1, figsize=(14, 2 * n), sharex=True)
    if n == 1:
        axes = [axes]
    for i, fname in enumerate(chosen_files):
        patient_id = fname.replace(".csv", "")
        csv_path = os.path.join(args.prediction_dir, fname)
        times, gt_list, pred_list = load_patient_csv(csv_path)
        if not times:
            times = list(range(len(gt_list)))
        plot_patient_gt_pred(
            axes[2 * i], axes[2 * i + 1],
            times, gt_list, pred_list,
            class_to_color, patient_id,
            show_xticks=(i == n - 1),
        )

    axes[-1].set_xlabel("Time (hours)", fontsize=10)
    plt.tight_layout()

    # Legend: one row of patches for all classes
    legend_handles = [Rectangle((0, 0), 1, 1, facecolor=class_to_color[name], edgecolor="gray", label=name)
                     for name in EMBRYO_CLASS_NAMES]
    fig.legend(handles=legend_handles, ncol=6, loc="lower center", fontsize=7)
    plt.subplots_adjust(bottom=0.12)

    if args.output:
        plt.savefig(args.output, dpi=150, bbox_inches="tight")
        print(f"Saved to {args.output}")
    else:
        plt.show()
    plt.close()


if __name__ == "__main__":
    main()
