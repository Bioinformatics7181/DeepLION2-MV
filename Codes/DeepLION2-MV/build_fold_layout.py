# -------------------------------------------------------------------------
# Name: build_fold_layout.py
# Coding: utf8
# Intro: Rebuild fold layout from an existing split directory using newly
#        processed files.
# -------------------------------------------------------------------------

import argparse
import os
import shutil


def correct_path(path):
    path = path.replace("\\", "/")
    if os.path.isdir(path) and not path.endswith("/"):
        path += "/"
    return path


def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)


def parse_processed_name(fname):
    base = os.path.basename(fname)

    if base.startswith("negative_"):
        label = "negative"
        core = base[len("negative_"):]
    elif base.startswith("positive_"):
        label = "positive"
        core = base[len("positive_"):]
    else:
        raise ValueError(f"Unknown label prefix in file name: {base}")

    suffix_candidates = [
        "_processed_TCRD.tsv",
        "_processed.tsv"
    ]

    matched_suffix = None
    for suffix in suffix_candidates:
        if core.endswith(suffix):
            matched_suffix = suffix
            break

    if matched_suffix is None:
        raise ValueError(f"Unknown processed suffix in file name: {base}")

    raw_name = core[:-len(matched_suffix)]
    return label, raw_name, matched_suffix


def find_processed_file(processed_root, cancer_type, label, raw_name):
    if label == "negative":
        source_dir = os.path.join(processed_root, "Healthy")
    else:
        source_dir = os.path.join(processed_root, cancer_type)

    candidates = [
        os.path.join(source_dir, raw_name + "_processed_TCRD.tsv"),
        os.path.join(source_dir, raw_name + "_processed.tsv"),
    ]

    for c in candidates:
        if os.path.exists(c):
            return c

    return None


def build_layout(split_root, processed_root, output_root):
    split_root = split_root.rstrip("/\\")
    processed_root = processed_root.rstrip("/\\")
    output_root = output_root.rstrip("/\\")

    for cancer_type in os.listdir(split_root):
        cancer_split_dir = os.path.join(split_root, cancer_type)
        if not os.path.isdir(cancer_split_dir):
            continue

        print(f"\n[*] Processing cancer type: {cancer_type}")

        for fold_name in os.listdir(cancer_split_dir):
            fold_dir = os.path.join(cancer_split_dir, fold_name)
            if not os.path.isdir(fold_dir):
                continue

            out_fold_dir = os.path.join(output_root, cancer_type, fold_name)
            ensure_dir(out_fold_dir)

            copied = 0
            missed = 0

            for fname in os.listdir(fold_dir):
                if not (fname.endswith("_processed_TCRD.tsv") or fname.endswith("_processed.tsv")):
                    continue

                try:
                    label, raw_name, _ = parse_processed_name(fname)
                except ValueError as e:
                    print(f"[Skip] {e}")
                    continue

                src_file = find_processed_file(processed_root, cancer_type, label, raw_name)
                if src_file is None:
                    print(f"[Miss] {cancer_type}/{fold_name}/{fname} -> cannot find processed file for raw sample: {raw_name}")
                    missed += 1
                    continue

                dst_file = os.path.join(out_fold_dir, os.path.basename(src_file))
                shutil.copy2(src_file, dst_file)
                copied += 1

            print(f"    Fold {fold_name}: copied {copied}, missed {missed}")


def create_parser():
    parser = argparse.ArgumentParser(
        description="Rebuild fold layout from an existing split directory."
    )
    parser.add_argument(
        "--split_root",
        type=str,
        required=True,
        help="The existing split root directory, e.g. old THCA/0~4 layout root."
    )
    parser.add_argument(
        "--processed_root",
        type=str,
        required=True,
        help="The root directory of newly processed files, e.g. ProcessedData/RawData/"
    )
    parser.add_argument(
        "--output_root",
        type=str,
        required=True,
        help="The output root directory of rebuilt fold layout."
    )
    return parser.parse_args()


def main():
    args = create_parser()
    build_layout(args.split_root, args.processed_root, args.output_root)


if __name__ == "__main__":
    main()
    