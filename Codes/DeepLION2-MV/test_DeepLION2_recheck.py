# -------------------------------------------------------------------------
# Name: test_DeepLION2_recheck.py
# Coding: utf8
# Intro: Recheck original DeepLION2 under the same nested CV protocol
#        used by the previous validation wrapper.
# -------------------------------------------------------------------------

import os
import argparse

import utils
import caRepertoire_prediction
from network import DeepLION2


def create_parser():
    parser = argparse.ArgumentParser(
        description="Nested cross-validation recheck for original DeepLION2."
    )
    parser.add_argument(
        "--data_dir",
        dest="data_dir",
        type=str,
        help="The root directory of one cancer task, e.g. ./Geneplus/THCA/",
        required=True
    )
    parser.add_argument(
        "--model_dir",
        dest="model_dir",
        type=str,
        help="The directory to save trained models.",
        required=True
    )
    parser.add_argument(
        "--aa_file",
        dest="aa_file",
        type=str,
        help="The file recording amino acid vectors.",
        required=True
    )
    parser.add_argument(
        "--tcr_num",
        dest="tcr_num",
        type=int,
        help="The number of TCRs in each repertoire.",
        default=100,
    )
    parser.add_argument(
        "--epoch",
        dest="epoch",
        type=int,
        help="The number of training epochs.",
        default=500,
    )
    parser.add_argument(
        "--learning_rate",
        dest="learning_rate",
        type=float,
        help="The learning rate used to train DeepLION2.",
        default=0.001,
    )
    parser.add_argument(
        "--dropout",
        dest="dropout",
        type=float,
        help="The dropout value used to train DeepLION2.",
        default=0.4,
    )
    parser.add_argument(
        "--log_interval",
        dest="log_interval",
        type=int,
        help="The fixed number of intervals to print training conditions.",
        default=100,
    )
    parser.add_argument(
        "--device",
        dest="device",
        type=str,
        help="The device used to make prediction.",
        default="cpu",
    )
    parser.add_argument(
        "--validation",
        dest="validation",
        type=int,
        help="Whether to use nested cross validation.",
        default=1,
    )
    parser.add_argument(
        "--k",
        dest="k",
        type=float,
        help="Top-k ratio in DeepLION2 sparse attention.",
        default=0.05,
    )
    parser.add_argument(
        "--hidden_num",
        dest="hidden_num",
        type=int,
        help="Attention hidden size in DeepLION2.",
        default=10,
    )
    parser.add_argument(
        "--head_num",
        dest="head_num",
        type=int,
        help="Attention head number in DeepLION2.",
        default=1,
    )
    return parser.parse_args()


def get_task_name(path):
    path = path.replace("\\", "/").rstrip("/")
    return path.split("/")[-1]


def cross_validation(data, aa_f, lr, ep, dropout, log_inr, model_dir, device,
                     k, hidden_num, head_num, tcr_num=100, validation=False):
    # Expect data_dir structure:
    # data_dir/
    #   0/
    #   1/
    #   2/
    #   3/
    #   4/
    datasets = []
    for d in sorted(os.listdir(data)):
        fold_dir = os.path.join(data, d)
        if os.path.isdir(fold_dir):
            datasets.append(utils.correct_path(fold_dir))

    if len(datasets) == 0:
        raise ValueError("No fold directories found under: {0}".format(data))

    task_name = get_task_name(data)

    all_test_probs = []
    all_test_labels = []

    for test_ind, test_sp in enumerate(datasets):
        training_sps = datasets[:test_ind] + datasets[test_ind + 1:]

        if validation:
            valid_set = []

            # Outer test fold
            test_sps, test_labels, test_spnames, test_mask = \
                caRepertoire_prediction.read_samples(test_sp, tcr_num, False, 0)

            # Inner validation fold
            for valid_ind, valid_sp in enumerate(training_sps):
                temp_training_sps = training_sps[:valid_ind] + training_sps[valid_ind + 1:]

                print(
                    "{0} DeepLION2 Test {1} Valid {2} k {3} hidden {4} head {5}".format(
                        task_name, test_ind, datasets.index(valid_sp), k, hidden_num, head_num
                    )
                )

                temp_model_name = "{0}_DeepLION2_Test{1}_Valid{2}_k{3}_hidden{4}_head{5}.pth".format(
                    task_name, test_ind, datasets.index(valid_sp), k, hidden_num, head_num
                )
                temp_model_f = os.path.join(model_dir, temp_model_name)

                train_sps, train_labels, train_spnames, train_mask = \
                    caRepertoire_prediction.read_samples(temp_training_sps, tcr_num, False, 0)
                valid_sps, valid_labels, valid_spnames, valid_mask = \
                    caRepertoire_prediction.read_samples(valid_sp, tcr_num, False, 0)

                DeepLION2.training(
                    train_sps,
                    train_labels,
                    tcr_num,
                    lr,
                    ep,
                    dropout,
                    log_inr,
                    temp_model_f,
                    aa_f,
                    device,
                    shuffle=False,
                    valid_sps=valid_sps,
                    valid_lbs=valid_labels,
                    attention_head_num=head_num,
                    attention_hidden_size=hidden_num,
                    topk=k
                )

                valid_probs = DeepLION2.prediction(
                    valid_sps,
                    temp_model_f,
                    aa_f,
                    tcr_num,
                    device,
                    attention_head_num=head_num,
                    attention_hidden_size=hidden_num,
                    topk=k
                )

                valid_set.append((valid_probs, valid_labels, temp_model_f))

            final_model = utils.select_model(valid_set)
            print("Test\n")

            test_probs = DeepLION2.prediction(
                test_sps,
                final_model,
                aa_f,
                tcr_num,
                device,
                attention_head_num=head_num,
                attention_hidden_size=hidden_num,
                topk=k
            )

            utils.evaluation(test_probs, test_labels)
            all_test_probs += test_probs
            all_test_labels += test_labels

        else:
            # Plain CV without inner validation
            temp_model_name = "{0}_DeepLION2_Test{1}.pth".format(task_name, test_ind)
            temp_model_f = os.path.join(model_dir, temp_model_name)

            train_sps, train_labels, train_spnames, train_mask = \
                caRepertoire_prediction.read_samples(training_sps, tcr_num, False, 0)
            test_sps, test_labels, test_spnames, test_mask = \
                caRepertoire_prediction.read_samples(test_sp, tcr_num, False, 0)

            DeepLION2.training(
                train_sps,
                train_labels,
                tcr_num,
                lr,
                ep,
                dropout,
                log_inr,
                temp_model_f,
                aa_f,
                device,
                shuffle=False,
                valid_sps=None,
                valid_lbs=None,
                attention_head_num=head_num,
                attention_hidden_size=hidden_num,
                topk=k
            )

            test_probs = DeepLION2.prediction(
                test_sps,
                temp_model_f,
                aa_f,
                tcr_num,
                device,
                attention_head_num=head_num,
                attention_hidden_size=hidden_num,
                topk=k
            )

            utils.evaluation(test_probs, test_labels)
            all_test_probs += test_probs
            all_test_labels += test_labels

    print("Overall\n")
    utils.evaluation(all_test_probs, all_test_labels)


if __name__ == "__main__":
    args = create_parser()
    args.data_dir = utils.correct_path(args.data_dir)
    args.model_dir = utils.correct_path(args.model_dir)
    args.aa_file = utils.correct_path(args.aa_file)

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
        validation=bool(args.validation)
    )