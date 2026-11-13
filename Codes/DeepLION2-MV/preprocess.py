# -------------------------------------------------------------------------
# Name: preprocess.py
# Coding: utf8
# Author: Xinyang Qian
# Intro: Extracting information (TCRb CDR3 sequence, V/J allele, frequency)
#        from raw TCR sequencing files, and predicting each TCR.
#        The processed file's format is:
#        amino_acid  v_gene  frequency  target_seq  j_gene  v_score  j_score [caTCR_score]
# -------------------------------------------------------------------------

import argparse
import os

import utils


def create_parser():
    parser = argparse.ArgumentParser(
        description='Script to preprocess raw TCR sequencing files.'
    )
    parser.add_argument(
        "--sample_dir",
        dest="sample_dir",
        type=str,
        help="The directory of raw samples for preprocessing.",
        required=True
    )
    parser.add_argument(
        "--info_index",
        dest="info_index",
        type=str,
        help="The index list of information in raw files: [CDR3, V_hits, J_hits, frequency].",
        required=True
    )
    parser.add_argument(
        "--tcr_num",
        dest="tcr_num",
        type=int,
        help="The number of top TCRs extracted from each raw file.",
        default=-1
    )
    parser.add_argument(
        "--crop_num",
        dest="crop_num",
        type=int,
        help="The number of amino acids discarded at the beginning/end of the TCR sequences.",
        default=0
    )
    parser.add_argument(
        "--filters_num",
        dest="filters_num",
        type=int,
        help="The number of the filter set in DeepLION.",
        default=1
    )
    parser.add_argument(
        "--aa_file",
        dest="aa_file",
        type=str,
        help="The file recording amino acid vectors.",
        default=None
    )
    parser.add_argument(
        "--model_file",
        dest="model_file",
        type=str,
        help="The pre-trained TCRD model file in .pth format. Default None means no TCR scoring.",
        default=None
    )
    parser.add_argument(
        "--save_dir",
        dest="save_dir",
        type=str,
        help="The directory to save processed files.",
        required=True
    )
    parser.add_argument(
        "--device",
        dest="device",
        type=str,
        help="The device used to make prediction.",
        default="cpu",
    )
    args = parser.parse_args()
    return args


def process_gene_hits(gene_hits):
    # Parse MiXCR-style hits and return the best allele with its confidence score.
    gene_hits = str(gene_hits).strip()
    if not gene_hits or gene_hits.lower() == "nan":
        return "", 0.0

    hit_list = gene_hits.split(",")
    best_gene = ""
    best_score = -1e18

    for hit in hit_list:
        hit = hit.strip()
        if "(" not in hit or not hit.endswith(")"):
            continue
        gene, score = hit.rsplit("(", 1)
        score = score[:-1]
        try:
            score = float(score)
        except ValueError:
            continue
        if score > best_score:
            best_score = score
            best_gene = gene.strip()

    if best_score < -1e17:
        return "", 0.0
    return best_gene, best_score


def preprocess_file(fname, info_i, tcr_n, crop_n, filters_n, aa_f, model_f, device, sv_dir):
    if model_f:
        from network import TCRD

    extract_info = utils.read_tsv(fname, info_i, True)

    filtered_info = []
    for tcr in extract_info:
        if len(tcr) < 4:
            continue

        cdr3 = tcr[0]
        if not utils.check_tcr(cdr3):
            continue

        v_gene, v_score = process_gene_hits(tcr[1])
        j_gene, j_score = process_gene_hits(tcr[2])
        freq = str(tcr[3]).strip()

        if not v_gene or not j_gene or not freq:
            continue

        target_seq = cdr3[crop_n: -crop_n] if crop_n != 0 else cdr3

        filtered_info.append([
            cdr3,
            v_gene,
            freq,
            target_seq,
            j_gene,
            str(v_score),
            str(j_score)
        ])

    filtered_info = sorted(filtered_info, key=lambda x: float(x[2]), reverse=True)
    if 0 < tcr_n < len(filtered_info):
        filtered_info = filtered_info[:tcr_n]

    tcr_scores = []
    if model_f:
        print(TCRD.prediction(["CASALGTGDYEQYF"], filters_n, model_f, aa_f, device))
        input_tcrs = [tcr[3] for tcr in filtered_info]
        tcr_scores = TCRD.prediction(input_tcrs, filters_n, model_f, aa_f, device)

    sv_fname = os.path.join(sv_dir, utils.get_last_path(fname))
    if model_f:
        sv_fname += "_processed_TCRD.tsv"
    else:
        sv_fname += "_processed.tsv"

    with open(sv_fname, "w", encoding="utf8") as wf:
        if not model_f:
            wf.write("amino_acid\tv_gene\tfrequency\ttarget_seq\tj_gene\tv_score\tj_score\n")
        else:
            wf.write("amino_acid\tv_gene\tfrequency\ttarget_seq\tj_gene\tv_score\tj_score\tcaTCR_score\n")

        for ind, tcr in enumerate(filtered_info):
            wf.write("\t".join(tcr))
            if tcr_scores:
                wf.write("\t{0}".format(tcr_scores[ind]))
            wf.write("\n")


def preprocess_files(sp_dir, info_i, tcr_n, crop_n, filters_n, aa_f, model_f, device, sv_dir):
    current_save_dir = os.path.join(sv_dir, utils.get_last_path(sp_dir))
    current_save_dir = utils.correct_path(current_save_dir)
    utils.create_directory(current_save_dir)

    for e in os.listdir(sp_dir):
        e_path = utils.correct_path(os.path.join(sp_dir, e))
        if os.path.isdir(e_path):
            preprocess_files(e_path, info_i, tcr_n, crop_n, filters_n, aa_f, model_f, device, current_save_dir)
        else:
            preprocess_file(e_path, info_i, tcr_n, crop_n, filters_n, aa_f, model_f, device, current_save_dir)


def main():
    args = create_parser()
    args.sample_dir = utils.correct_path(args.sample_dir)
    if args.aa_file:
        args.aa_file = utils.correct_path(args.aa_file)
    if args.model_file:
        args.model_file = utils.correct_path(args.model_file)
    args.save_dir = utils.correct_path(args.save_dir)

    while isinstance(args.info_index, str):
        args.info_index = eval(args.info_index)
    if not isinstance(args.info_index, list) or len(args.info_index) != 4:
        print("Wrong parameter 'info_index' set! Expected [CDR3, V_hits, J_hits, frequency].")
        return -1

    utils.create_directory(args.save_dir)
    preprocess_files(
        args.sample_dir,
        args.info_index,
        args.tcr_num,
        args.crop_num,
        args.filters_num,
        args.aa_file,
        args.model_file,
        args.device,
        args.save_dir
    )


if __name__ == "__main__":
    main()
