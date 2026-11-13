# -------------------------------------------------------------------------
# Name: test_DeepLION2MV_fair_ratio.py
# Coding: utf8
# Intro: Fair nested cross-validation with ratio-based perturbation controls.
# -------------------------------------------------------------------------

import os
import csv
import json
import argparse
import copy
import math
import numpy as np

import utils
from network_mv_fair_ctrl import DeepLION2MVFair


def create_parser():
    parser = argparse.ArgumentParser(
        description="Fair nested cross-validation for DeepLION2MV fusion comparison with ratio-based perturbations."
    )
    parser.add_argument("--data_dir", type=str, required=True, help="Root directory of one cancer task, e.g. THCA/")
    parser.add_argument("--aa_file", type=str, required=True, help="AA feature file.")
    parser.add_argument("--model_dir", type=str, required=True, help="Directory to save trained models.")
    parser.add_argument("--tcr_num", type=int, default=100)
    parser.add_argument("--epoch", type=int, default=500)
    parser.add_argument("--learning_rate", type=float, default=0.001)
    parser.add_argument("--dropout", type=float, default=0.4, help="Backbone output dropout.")
    parser.add_argument("--branch_dropout", type=float, default=0.2, help="Auxiliary branch dropout.")
    parser.add_argument("--gate_hidden_dim", type=int, default=16, help="Hidden dimension for all gates.")
    parser.add_argument("--log_interval", type=int, default=10)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--validation", type=int, default=1, help="1 for nested CV.")
    parser.add_argument("--k", type=float, default=0.05, help="Top-k ratio.")
    parser.add_argument("--hidden_num", type=int, default=10, help="Attention hidden dimension.")
    parser.add_argument("--head_num", type=int, default=1, help="Attention head number.")
    parser.add_argument(
        "--ablation_mode",
        type=str,
        default="seq_vj_fun",
        choices=["seq", "seq_vj", "seq_fun", "seq_vj_fun"],
        help="Ablation mode."
    )
    parser.add_argument(
        "--fusion_mode",
        type=str,
        default="residual_pre",
        choices=["hard_pre", "residual_pre", "residual_after", "concat_pre"],
        help="Fusion mode under the same backbone."
    )
    parser.add_argument(
        "--vj_shuffle_ratio",
        type=float,
        default=0.0,
        help="Ratio of TCRs whose V/J bundles are shuffled within each sample across train/valid/test. 0 means no shuffle."
    )
    parser.add_argument(
        "--fun_shuffle_ratio",
        type=float,
        default=0.0,
        help="Ratio of TCRs whose function bundles are shuffled within each sample across train/valid/test. 0 means no shuffle."
    )
    parser.add_argument(
        "--save_by",
        type=str,
        default="auc",
        choices=["acc", "auc"],
        help="Metric used to save the best inner checkpoint and choose among inner models."
    )
    parser.add_argument("--seed", type=int, default=2026, help="Base random seed.")
    parser.add_argument("--summary_json", type=str, default="", help="Optional path to save overall metrics in JSON.")
    args = parser.parse_args()
    if not (0.0 <= args.vj_shuffle_ratio <= 1.0):
        raise ValueError("vj_shuffle_ratio must be in [0, 1].")
    if not (0.0 <= args.fun_shuffle_ratio <= 1.0):
        raise ValueError("fun_shuffle_ratio must be in [0, 1].")
    return args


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


def _select_positions_for_shuffle(n, ratio, rng):
    if ratio <= 0.0 or n <= 1:
        return None
    if ratio >= 1.0:
        k = n
    else:
        k = int(math.ceil(n * ratio))
        k = max(2, k)
        k = min(n, k)
    positions = rng.choice(n, size=k, replace=False)
    perm = rng.permutation(k)
    if k > 1 and np.all(perm == np.arange(k)):
        perm = np.roll(np.arange(k), 1)
    return positions, perm


def _shuffle_sample_vj_ratio(sample_tcrs, ratio, rng):
    if ratio <= 0.0 or len(sample_tcrs) <= 1:
        return sample_tcrs
    new_sample = [list(x) for x in sample_tcrs]
    selected = _select_positions_for_shuffle(len(new_sample), ratio, rng)
    if selected is None:
        return new_sample
    positions, perm = selected
    source = [(new_sample[i][1], new_sample[i][4], new_sample[i][5], new_sample[i][6]) for i in positions]
    for local_i, src_idx in enumerate(perm):
        dst = positions[local_i]
        new_sample[dst][1], new_sample[dst][4], new_sample[dst][5], new_sample[dst][6] = source[src_idx]
    return new_sample


def _shuffle_sample_fun_ratio(sample_tcrs, ratio, rng):
    if ratio <= 0.0 or len(sample_tcrs) <= 1:
        return sample_tcrs
    new_sample = [list(x) for x in sample_tcrs]
    selected = _select_positions_for_shuffle(len(new_sample), ratio, rng)
    if selected is None:
        return new_sample
    positions, perm = selected
    source = [(copy.deepcopy(new_sample[i][7]), new_sample[i][8]) for i in positions]
    for local_i, src_idx in enumerate(perm):
        dst = positions[local_i]
        new_sample[dst][7] = copy.deepcopy(source[src_idx][0])
        new_sample[dst][8] = source[src_idx][1]
    return new_sample


def maybe_shuffle_aux_views_ratio(sps, vj_ratio=0.0, fun_ratio=0.0, seed=0):
    if vj_ratio <= 0.0 and fun_ratio <= 0.0:
        return sps

    rng = np.random.RandomState(seed)
    perturbed = []
    for sp in sps:
        new_sp = sp
        if vj_ratio > 0.0:
            new_sp = _shuffle_sample_vj_ratio(new_sp, vj_ratio, rng)
        if fun_ratio > 0.0:
            new_sp = _shuffle_sample_fun_ratio(new_sp, fun_ratio, rng)
        perturbed.append(new_sp)
    return perturbed


def compute_binary_metrics(probs, labels, thres=0.5):
    return DeepLION2MVFair._compute_binary_metrics(probs, labels, thres=thres)


def print_metric_block(prefix, metrics):
    print(
        "{0} ACC = {1:.6f} | SEN = {2:.6f} | SPE = {3:.6f} | MCC = {4:.6f} | AUC = {5:.6f}".format(
            prefix,
            metrics["acc"],
            metrics["sen"],
            metrics["spe"],
            metrics["mcc"],
            metrics["auc"]
        )
    )


def select_best_inner_record(inner_records, save_by="auc"):
    best = None
    for rec in inner_records:
        if best is None:
            best = rec
            continue

        if save_by == "auc":
            if rec["valid_metrics"]["auc"] > best["valid_metrics"]["auc"]:
                best = rec
            elif rec["valid_metrics"]["auc"] == best["valid_metrics"]["auc"]:
                if rec["valid_metrics"]["acc"] > best["valid_metrics"]["acc"]:
                    best = rec
        else:
            if rec["valid_metrics"]["acc"] > best["valid_metrics"]["acc"]:
                best = rec
            elif rec["valid_metrics"]["acc"] == best["valid_metrics"]["acc"]:
                if rec["valid_metrics"]["auc"] > best["valid_metrics"]["auc"]:
                    best = rec

    return best


def cross_validation(
    data,
    aa_f,
    lr,
    ep,
    dropout,
    branch_dropout,
    gate_hidden_dim,
    log_inr,
    model_f,
    device,
    k,
    hidden_num,
    head_num,
    tcr_num=100,
    validation=False,
    ablation_mode="seq_vj_fun",
    fusion_mode="residual_pre",
    save_by="auc",
    seed=2026,
    vj_shuffle_ratio=0.0,
    fun_shuffle_ratio=0.0
):
    datasets = []
    for d in sorted(os.listdir(data)):
        fold_dir = os.path.join(data, d)
        if os.path.isdir(fold_dir):
            datasets.append(utils.correct_path(fold_dir))

    all_test_probs = []
    all_test_labels = []
    outer_results = []

    task_name = get_task_name(data)

    for test_ind, test_sp in enumerate(datasets):
        outer_train_dirs = datasets[:test_ind] + datasets[test_ind + 1:]
        v_dict, j_dict = build_vj_vocab(outer_train_dirs)

        if validation:
            inner_records = []
            test_sps, test_labels, _ = read_samples_mv(test_sp, tcr_num, v_dict, j_dict)

            print("\n" + "=" * 100)
            print("[Outer Fold] task = {0} | fusion = {1} | mode = {2} | test_fold = {3} | vj_ratio = {4:.2f} | fun_ratio = {5:.2f}".format(
                task_name, fusion_mode, ablation_mode, test_ind, vj_shuffle_ratio, fun_shuffle_ratio
            ))
            print("=" * 100)

            for valid_ind, valid_sp in enumerate(outer_train_dirs):
                train_dirs = outer_train_dirs[:valid_ind] + outer_train_dirs[valid_ind + 1:]
                inner_seed = seed + test_ind * 100 + valid_ind

                print(
                    "{0} DeepLION2MVFairCtrl-{1}-{2} Test {3} Valid {4} k {5} hidden {6} head {7} seed {8}".format(
                        task_name,
                        fusion_mode,
                        ablation_mode,
                        test_ind,
                        datasets.index(valid_sp),
                        k,
                        hidden_num,
                        head_num,
                        inner_seed
                    )
                )

                temp_model_name = "{0}_DeepLION2MVFairCtrl_{1}_{2}_Test{3}_Valid{4}_k{5}_hidden{6}_head{7}.pth".format(
                    task_name,
                    fusion_mode,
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

                training_sps = maybe_shuffle_aux_views_ratio(
                    training_sps,
                    vj_ratio=vj_shuffle_ratio,
                    fun_ratio=fun_shuffle_ratio,
                    seed=inner_seed + 101
                )
                valid_sps = maybe_shuffle_aux_views_ratio(
                    valid_sps,
                    vj_ratio=vj_shuffle_ratio,
                    fun_ratio=fun_shuffle_ratio,
                    seed=inner_seed + 202
                )

                train_info = DeepLION2MVFair.training(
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
                    ablation_mode=ablation_mode,
                    fusion_mode=fusion_mode,
                    save_by=save_by,
                    branch_dropout=branch_dropout,
                    gate_hidden_dim=gate_hidden_dim,
                    seed=inner_seed
                )

                valid_probs = DeepLION2MVFair.prediction(
                    valid_sps,
                    train_info["model_f"],
                    aa_f,
                    tcr_num,
                    device,
                    v_vocab_size=len(v_dict) + 1,
                    j_vocab_size=len(j_dict) + 1,
                    attention_head_num=head_num,
                    attention_hidden_size=hidden_num,
                    topk=k,
                    ablation_mode=ablation_mode,
                    fusion_mode=fusion_mode,
                    branch_dropout=branch_dropout,
                    gate_hidden_dim=gate_hidden_dim
                )
                valid_metrics = compute_binary_metrics(valid_probs, valid_labels)

                print_metric_block(
                    "[Inner-BestSaved][test_fold={0} valid_fold={1} epoch={2}]".format(
                        test_ind,
                        datasets.index(valid_sp),
                        train_info["epoch"]
                    ),
                    valid_metrics
                )

                inner_records.append({
                    "model_f": train_info["model_f"],
                    "valid_probs": valid_probs,
                    "valid_labels": valid_labels,
                    "valid_metrics": valid_metrics,
                    "best_epoch": train_info["epoch"],
                    "valid_fold": datasets.index(valid_sp),
                    "seed": inner_seed
                })

            final_record = select_best_inner_record(inner_records, save_by=save_by)

            print("-" * 100)
            print(
                "[Outer-Select] chosen inner model: valid_fold = {0} | best_epoch = {1} | save_by = {2} | seed = {3}".format(
                    final_record["valid_fold"],
                    final_record["best_epoch"],
                    save_by,
                    final_record["seed"]
                )
            )
            print_metric_block("[Outer-Select][Validation]", final_record["valid_metrics"])
            print("-" * 100)

            test_sps = maybe_shuffle_aux_views_ratio(
                test_sps,
                vj_ratio=vj_shuffle_ratio,
                fun_ratio=fun_shuffle_ratio,
                seed=seed + test_ind * 1000 + 303
            )

            test_probs = DeepLION2MVFair.prediction(
                test_sps,
                final_record["model_f"],
                aa_f,
                tcr_num,
                device,
                v_vocab_size=len(v_dict) + 1,
                j_vocab_size=len(j_dict) + 1,
                attention_head_num=head_num,
                attention_hidden_size=hidden_num,
                topk=k,
                ablation_mode=ablation_mode,
                fusion_mode=fusion_mode,
                branch_dropout=branch_dropout,
                gate_hidden_dim=gate_hidden_dim
            )

            test_metrics = compute_binary_metrics(test_probs, test_labels)
            print_metric_block("[Outer-Test][SelectedModel]", test_metrics)
            print("-" * 100)
            utils.evaluation(test_probs, test_labels)

            all_test_probs += test_probs
            all_test_labels += test_labels
            outer_results.append({
                "test_fold": test_ind,
                "selected_valid_fold": final_record["valid_fold"],
                "selected_epoch": final_record["best_epoch"],
                "metrics": test_metrics
            })

    overall_metrics = None
    if validation:
        print("\n" + "#" * 100)
        print("[Overall] task = {0} | fusion = {1} | mode = {2} | vj_ratio = {3:.2f} | fun_ratio = {4:.2f}".format(
            task_name, fusion_mode, ablation_mode, vj_shuffle_ratio, fun_shuffle_ratio
        ))
        print("#" * 100)
        utils.evaluation(all_test_probs, all_test_labels)
        overall_metrics = compute_binary_metrics(all_test_probs, all_test_labels)
        print_metric_block("[Overall-Metrics]", overall_metrics)

    return {
        "task": task_name,
        "fusion_mode": fusion_mode,
        "ablation_mode": ablation_mode,
        "vj_shuffle_ratio": vj_shuffle_ratio,
        "fun_shuffle_ratio": fun_shuffle_ratio,
        "outer_results": outer_results,
        "overall_metrics": overall_metrics
    }


if __name__ == "__main__":
    args = create_parser()
    args.data_dir = utils.correct_path(args.data_dir)
    args.model_dir = utils.correct_path(args.model_dir)

    if not os.path.exists(args.model_dir):
        os.makedirs(args.model_dir, exist_ok=True)

    result = cross_validation(
        args.data_dir,
        args.aa_file,
        args.learning_rate,
        args.epoch,
        args.dropout,
        args.branch_dropout,
        args.gate_hidden_dim,
        args.log_interval,
        args.model_dir,
        args.device,
        args.k,
        args.hidden_num,
        args.head_num,
        tcr_num=args.tcr_num,
        validation=args.validation,
        ablation_mode=args.ablation_mode,
        fusion_mode=args.fusion_mode,
        save_by=args.save_by,
        seed=args.seed,
        vj_shuffle_ratio=args.vj_shuffle_ratio,
        fun_shuffle_ratio=args.fun_shuffle_ratio
    )

    if args.summary_json:
        with open(args.summary_json, "w", encoding="utf8") as f:
            json.dump(result, f, indent=2)
        print("Summary JSON saved to: {0}".format(args.summary_json))
