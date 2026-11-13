# -------------------------------------------------------------------------
# Name: fix_prefix_and_summary.py
# Coding: utf8
# Intro:
#   1. Fix missing positive_/negative_ prefixes in processed TSV files
#      by matching sample_id against an existing split directory.
#   2. Rename sibling NPZ files accordingly.
#   3. Fix sample_label and sample_file in existing summary CSVs.
#   4. Keep the current processed suffix unchanged.
# -------------------------------------------------------------------------

import os
import csv
import argparse


def correct_path(path):
    return path.replace("\\", "/")


def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)


def split_label_and_rest(fname):
    """
    Input examples:
        positive_xxx_processed.tsv
        negative_xxx_processed_TCRD.tsv
        xxx_processed.tsv
    Output:
        (label, rest)
    """
    if fname.startswith("positive_"):
        return "Cancer", fname[len("positive_"):]
    if fname.startswith("negative_"):
        return "Healthy", fname[len("negative_"):]
    return "Unknown", fname


def split_suffix(name):
    """
    Split a processed file name into:
        sample_id, suffix

    Examples:
        HUMRNEQKHPEI-125_random.tsv_processed_TCRD.tsv
        -> ("HUMRNEQKHPEI-125_random.tsv", "_processed_TCRD.tsv")

        HUMRNEQKHPEI-125_random.tsv_processed.tsv
        -> ("HUMRNEQKHPEI-125_random.tsv", "_processed.tsv")
    """
    suffix_candidates = [
        "_processed_TCRD.tsv",
        "_processed.tsv"
    ]
    for suffix in suffix_candidates:
        if name.endswith(suffix):
            return name[:-len(suffix)], suffix
    return name, ""


def parse_filename(fname):
    """
    Parse filename into:
        label, sample_id, suffix, full_name
    """
    label, rest = split_label_and_rest(fname)
    sample_id, suffix = split_suffix(rest)
    return {
        "label": label,
        "sample_id": sample_id,
        "suffix": suffix,
        "full_name": fname
    }


def build_label_map(split_root):
    """
    Build:
        label_map[(group, fold, sample_id)] = "Cancer" / "Healthy"
    """
    label_map = {}

    for group in os.listdir(split_root):
        group_dir = os.path.join(split_root, group)
        if not os.path.isdir(group_dir):
            continue

        for fold in os.listdir(group_dir):
            fold_dir = os.path.join(group_dir, fold)
            if not os.path.isdir(fold_dir):
                continue

            for fname in os.listdir(fold_dir):
                if not fname.endswith(".tsv"):
                    continue

                parsed = parse_filename(fname)
                key = (group, fold, parsed["sample_id"])

                if key in label_map and label_map[key] != parsed["label"]:
                    print(f"[Warn] Conflicting labels for key={key}: {label_map[key]} vs {parsed['label']}")

                label_map[key] = parsed["label"]

    return label_map


def add_prefix_only(fname, label):
    """
    Only add or correct the prefix.
    Keep the current suffix unchanged.
    """
    _, rest = split_label_and_rest(fname)

    if label == "Cancer":
        return "positive_" + rest
    elif label == "Healthy":
        return "negative_" + rest
    else:
        return rest


def rename_processed_files(processed_root, label_map, dry_run=False):
    renamed = 0
    skipped = 0
    missed = 0

    for group in os.listdir(processed_root):
        group_dir = os.path.join(processed_root, group)
        if not os.path.isdir(group_dir):
            continue
        if group == "scmap_group_summary":
            continue

        for fold in os.listdir(group_dir):
            fold_dir = os.path.join(group_dir, fold)
            if not os.path.isdir(fold_dir):
                continue

            for fname in os.listdir(fold_dir):
                if not fname.endswith(".tsv"):
                    continue

                parsed = parse_filename(fname)
                key = (group, fold, parsed["sample_id"])

                if key not in label_map:
                    print(f"[Miss] No reference label for key={key}, file={fname}")
                    missed += 1
                    continue

                correct_label = label_map[key]
                new_fname = add_prefix_only(fname, correct_label)

                # Already correct
                if new_fname == fname:
                    skipped += 1
                    continue

                old_tsv = os.path.join(fold_dir, fname)
                new_tsv = os.path.join(fold_dir, new_fname)

                old_npz = old_tsv + ".scmap_map.npz"
                new_npz = new_tsv + ".scmap_map.npz"

                print(f"[Rename] {old_tsv} -> {new_tsv}")
                if not dry_run:
                    os.rename(old_tsv, new_tsv)

                    if os.path.exists(old_npz):
                        print(f"[Rename] {old_npz} -> {new_npz}")
                        os.rename(old_npz, new_npz)
                    else:
                        print(f"[Warn] Missing sibling NPZ: {old_npz}")

                renamed += 1

    print(f"[Rename Summary] renamed={renamed}, skipped={skipped}, missed={missed}")


def infer_group_from_csv_name(csv_name):
    """
    Example:
        THCA_scmap_sample_summary.csv -> THCA
    """
    if csv_name.endswith("_scmap_sample_summary.csv"):
        return csv_name[:-len("_scmap_sample_summary.csv")]
    return ""


def infer_sample_id_from_row(row):
    """
    Prefer sample_id column.
    Fall back to sample_file basename.
    """
    if "sample_id" in row and row["sample_id"].strip() != "":
        return row["sample_id"].strip()

    if "sample_file" in row and row["sample_file"].strip() != "":
        base = os.path.basename(row["sample_file"].strip())
        parsed = parse_filename(base)
        return parsed["sample_id"]

    return ""


def fix_summary_csv(csv_file, group_name, label_map, output_file=None):
    rows = []
    with open(csv_file, "r", encoding="utf8") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames

        for row in reader:
            sample_id = infer_sample_id_from_row(row)
            fold = row["fold"].strip() if "fold" in row else ""

            key = (group_name, fold, sample_id)
            if key not in label_map:
                print(f"[Miss] Summary row not found in reference: key={key}")
                rows.append(row)
                continue

            correct_label = label_map[key]

            # Fix sample_label
            row["sample_label"] = correct_label

            # Fix sample_file prefix only, keep its current suffix
            if "sample_file" in row and row["sample_file"].strip() != "":
                old_path = row["sample_file"].strip()
                old_dir = os.path.dirname(old_path)
                old_base = os.path.basename(old_path)

                new_base = add_prefix_only(old_base, correct_label)
                row["sample_file"] = os.path.join(old_dir, new_base).replace("\\", "/")

            rows.append(row)

    if output_file is None:
        output_file = csv_file

    with open(output_file, "w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"[Summary Fix] Saved: {output_file}")


def fix_all_summary_csvs(summary_root, label_map, inplace=False, output_root=None):
    if not inplace:
        if output_root is None:
            output_root = os.path.join(summary_root, "fixed_summary")
        ensure_dir(output_root)

    for fname in os.listdir(summary_root):
        if not fname.endswith("_scmap_sample_summary.csv"):
            continue

        csv_file = os.path.join(summary_root, fname)
        group_name = infer_group_from_csv_name(fname)

        if inplace:
            out_file = csv_file
        else:
            out_file = os.path.join(output_root, fname)

        fix_summary_csv(csv_file, group_name, label_map, output_file=out_file)


def main():
    parser = argparse.ArgumentParser(
        description="Fix processed file prefixes and summary CSV labels together."
    )
    parser.add_argument(
        "--processed_root",
        type=str,
        required=True,
        help="Root of processed fold data, e.g. ./Geneplus/"
    )
    parser.add_argument(
        "--split_root",
        type=str,
        required=True,
        help="Reference split directory with correct prefixed filenames."
    )
    parser.add_argument(
        "--summary_root",
        type=str,
        default=None,
        help="Directory containing existing summary CSVs. Default: <processed_root>/scmap_group_summary/"
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Only print rename actions without executing."
    )
    parser.add_argument(
        "--summary_inplace",
        action="store_true",
        help="Modify summary CSVs in place."
    )
    parser.add_argument(
        "--summary_output_root",
        type=str,
        default=None,
        help="Optional output directory for fixed summary CSVs if not inplace."
    )

    args = parser.parse_args()

    processed_root = correct_path(args.processed_root)
    split_root = correct_path(args.split_root)

    if args.summary_root is None:
        summary_root = os.path.join(processed_root, "scmap_group_summary")
    else:
        summary_root = correct_path(args.summary_root)

    label_map = build_label_map(split_root)
    print(f"[Info] label_map size = {len(label_map)}")

    rename_processed_files(processed_root, label_map, dry_run=args.dry_run)

    if not args.dry_run:
        fix_all_summary_csvs(
            summary_root,
            label_map,
            inplace=args.summary_inplace,
            output_root=args.summary_output_root
        )


if __name__ == "__main__":
    main()