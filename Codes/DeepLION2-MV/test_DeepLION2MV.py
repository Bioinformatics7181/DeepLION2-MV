# -------------------------------------------------------------------------
# Name: test_DeepLION2MV.py
# Coding: utf8
# Intro: 5-4-fold nested cross-validation for DeepLION2MV with ablation modes.
# -------------------------------------------------------------------------

import os
import csv
import argparse
import numpy as np

import utils
from network_mv import DeepLION2MV


def create_parser():
    parser = argparse.ArgumentParser(
        description="Nested cross-validation for DeepLION2MV."
    )
    parser.add_argument("--data_dir", type=str, required=True, help="Root directory of one cancer task, e.g. THCA/")
    parser.add_argument("--aa_file", type=str, required=True, help="AA feature file.")
    parser.add_argument("--model_dir", type=str, required=True, help="Directory to save trained models.")
    parser.add_argument("--tcr_num", type=int, default=100)
    parser.add_argument("--epoch", type=int, default=500)
    parser.add_argument("--learning_rate", type=float, default=0.001)
    parser.add_argument("--dropout", type=float, default=0.4)
    parser.add_argument("--log_interval", type=int, default=100)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--validation", type=int, default=1, help="1 for nested CV, 0 for plain CV.")
    parser.add_argument("--k", type=float, default=0.05, help="Top-k ratio.")
    parser.add_argument("--hidden_num", type=int, default=10, help="Attention hidden dimension.")
    parser.add_argument("--head_num", type=int, default=1, help="Attention head number.")
    parser.add_argument(
        "--ablation_mode",
        type=str,
        default="seq_vj_fun",
        choices=["seq", "seq_vj_fun", "seq_vj", "seq_fun"],
        help="Ablation mode."
    )
    return parser.parse_args()


def get_task_name(path):
    path = path.replace("\\", "/").rstrip("/")
    return path.split("/")[-1]


def to_gene_family(gene_name):
    gene_name = str(gene_name).strip()
    if gene_name == "" or gene_name.lower() == "nan":
        return ""
    return gene_name.split("*")[0]


def build_vj_vocab(sample_dirs):
    v_set = set()
    j_set = set()

    if type(sample_dirs) != list:
        sample_dirs = [sample_dirs]

    for d in sample_dirs:
        for sp in os.listdir(d):
            sp_path = os.path.join(d, sp)
            if not os.path.isfile(sp_path):
                continue
            if not sp.endswith(".tsv"):
                continue

            with open(sp_path, "r", encoding="utf8") as f:
                reader = csv.DictReader(f, delimiter="\t")
                for row in reader:
                    v_set.add(to_gene_family(row["v_gene"]))
                    j_set.add(to_gene_family(row["j_gene"]))

    v_dict = {v: i + 1 for i, v in enumerate(sorted(v_set))}
    j_dict = {j: i + 1 for i, j in enumerate(sorted(j_set))}
    return v_dict, j_dict


def read_samples_mv(sp_dir, tcr_num, v_dict, j_dict, npz_suffix=".scmap_map.npz"):
    sp_names = []
    sps = []
    labels = []

    if type(sp_dir) != list:
        sp_dir = [sp_dir]

    for d in sp_dir:
        for sp in os.listdir(d):
            sp_path = os.path.join(d, sp)
            if not os.path.isfile(sp_path):
                continue
            if not sp.endswith(".tsv"):
                continue

            if "negative" in sp:
                labels.append(0)
            elif "positive" in sp:
                labels.append(1)
            else:
                continue

            sp_names.append(sp)

            with open(sp_path, "r", encoding="utf8") as f:
                reader = csv.DictReader(f, delimiter="\t")
                rows = list(reader)

            npz_path = sp_path + npz_suffix
            if not os.path.exists(npz_path):
                raise FileNotFoundError("Missing function feature file: {0}".format(npz_path))

            feat = np.load(npz_path, allow_pickle=True)
            mu = feat["mu"]
            uncertainty = feat["uncertainty"]

            if len(rows) != mu.shape[0]:
                raise ValueError("Row mismatch between TSV and NPZ: {0}".format(sp_path))

            sample_tcrs = []
            for i, row in enumerate(rows):
                amino_acid = row["amino_acid"].strip()
                v_gene = to_gene_family(row["v_gene"])
                freq = float(row["frequency"])
                target_seq = row["target_seq"].strip()
                j_gene = to_gene_family(row["j_gene"])
                v_score = float(row["v_score"])
                j_score = float(row["j_score"])

                sample_tcrs.append([
                    amino_acid,
                    v_dict.get(v_gene, 0),
                    freq,
                    target_seq,
                    j_dict.get(j_gene, 0),
                    v_score,
                    j_score,
                    mu[i].tolist(),
                    float(uncertainty[i])
                ])

            sample_tcrs = sorted(sample_tcrs, key=lambda x: float(x[2]), reverse=True)
            if len(sample_tcrs) > tcr_num:
                sample_tcrs = sample_tcrs[:tcr_num]
            sps.append(sample_tcrs)

    return sps, labels, sp_names


def cross_validation(
    data,
    aa_f,
    lr,
    ep,
    dropout,
    log_inr,
    model_f,
    device,
    k,
    hidden_num,
    head_num,
    tcr_num=100,
    validation=False,
    ablation_mode="seq_vj_fun"
):
    datasets = []
    for d in sorted(os.listdir(data)):
        fold_dir = os.path.join(data, d)
        if os.path.isdir(fold_dir):
            datasets.append(utils.correct_path(fold_dir))

    all_test_probs = []
    all_test_labels = []

    task_name = get_task_name(data)

    for test_ind, test_sp in enumerate(datasets):
        outer_train_dirs = datasets[:test_ind] + datasets[test_ind + 1:]
        v_dict, j_dict = build_vj_vocab(outer_train_dirs)

        if validation:
            valid_set = []
            test_sps, test_labels, _ = read_samples_mv(test_sp, tcr_num, v_dict, j_dict)

            for valid_ind, valid_sp in enumerate(outer_train_dirs):
                train_dirs = outer_train_dirs[:valid_ind] + outer_train_dirs[valid_ind + 1:]

                print(
                    "{0} DeepLION2MV-{1} Test {2} Valid {3} k {4} hidden {5} head {6}".format(
                        task_name,
                        ablation_mode,
                        test_ind,
                        datasets.index(valid_sp),
                        k,
                        hidden_num,
                        head_num
                    )
                )

                temp_model_name = "{0}_DeepLION2MV_{1}_Test{2}_Valid{3}_k{4}_hidden{5}_head{6}.pth".format(
                    task_name,
                    ablation_mode,
                    test_ind,
                    datasets.index(valid_sp),
                    k,
                    hidden_num,
                    head_num
                )
                temp_model_f = os.path.join(model_f, temp_model_name)

                training_sps, training_labels, _ = read_samples_mv(train_dirs, tcr_num, v_dict, j_dict)
                valid_sps, valid_labels, _ = read_samples_mv(valid_sp, tcr_num, v_dict, j_dict)

                DeepLION2MV.training(
                    training_sps,
                    training_labels,
                    tcr_num,
                    lr,
                    ep,
                    dropout,
                    log_inr,
                    temp_model_f,
                    aa_f,
                    device,
                    v_vocab_size=len(v_dict) + 1,
                    j_vocab_size=len(j_dict) + 1,
                    valid_sps=valid_sps,
                    valid_lbs=valid_labels,
                    attention_head_num=head_num,
                    attention_hidden_size=hidden_num,
                    topk=k,
                    ablation_mode=ablation_mode
                )

                valid_probs = DeepLION2MV.prediction(
                    valid_sps,
                    temp_model_f,
                    aa_f,
                    tcr_num,
                    device,
                    v_vocab_size=len(v_dict) + 1,
                    j_vocab_size=len(j_dict) + 1,
                    attention_head_num=head_num,
                    attention_hidden_size=hidden_num,
                    topk=k,
                    ablation_mode=ablation_mode
                )

                valid_set.append((valid_probs, valid_labels, temp_model_f))

            final_model = utils.select_model(valid_set)
            print("Test\n")

            test_probs = DeepLION2MV.prediction(
                test_sps,
                final_model,
                aa_f,
                tcr_num,
                device,
                v_vocab_size=len(v_dict) + 1,
                j_vocab_size=len(j_dict) + 1,
                attention_head_num=head_num,
                attention_hidden_size=hidden_num,
                topk=k,
                ablation_mode=ablation_mode
            )

            utils.evaluation(test_probs, test_labels)
            all_test_probs += test_probs
            all_test_labels += test_labels

    if validation:
        print("Overall\n")
        utils.evaluation(all_test_probs, all_test_labels)


if __name__ == "__main__":
    args = create_parser()
    args.data_dir = utils.correct_path(args.data_dir)
    args.model_dir = utils.correct_path(args.model_dir)

    if not os.path.exists(args.model_dir):
        os.makedirs(args.model_dir, exist_ok=True)

    cross_validation(
        args.data_dir,
        args.aa_file,
        args.learning_rate,
        args.epoch,
        args.dropout,
        args.log_interval,
        args.model_dir,
        args.device,
        args.k,
        args.hidden_num,
        args.head_num,
        tcr_num=args.tcr_num,
        validation=args.validation,
        ablation_mode=args.ablation_mode
    )