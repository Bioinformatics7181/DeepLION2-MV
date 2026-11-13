#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
从 nested cross-validation 日志中提取每组实验的外层各折(Test i)结果，
并保存为 CSV。

适配的日志特征示例：
    THCA DeepLION2MV-seq_vj_fun Test 0 Valid 1 k 0.05 hidden 10 head 1
    Accuracy: 0.8123
    Sensitivity: 0.7900
    Specificity: 0.8300
    MCC: 0.6200
    AUC: 0.9001
    ...
    Overall
    Accuracy: 0.8200
    ...

其中：
- Test i    -> 外层折
- Valid j   -> 内层折（忽略，不作为最终折列）
- 每个实验组按 “数据集 + 模型/实验名” 分组，例如：
    THCA DeepLION2MV-seq_vj_fun

输出：
1. 每个组一个 CSV
2. 所有组一个总汇总 CSV

用法：
    python extract_nested_cv.py logs.log -o csv_results
"""

import os
import re
import csv
import math
import argparse
from collections import OrderedDict


def safe_float(x):
    try:
        return float(x)
    except Exception:
        return None


def mean_std(values):
    vals = [v for v in values if v is not None]
    if not vals:
        return None, None
    mean_v = sum(vals) / len(vals)
    if len(vals) == 1:
        std_v = 0.0
    else:
        var = sum((v - mean_v) ** 2 for v in vals) / (len(vals) - 1)
        std_v = math.sqrt(var)
    return mean_v, std_v


def format_mean_std(mean_v, std_v, digits=4):
    if mean_v is None or std_v is None:
        return ""
    return f"{mean_v:.{digits}f}±{std_v:.{digits}f}"


def sanitize_filename(name):
    name = name.strip()
    name = re.sub(r"[^\w\-\.]+", "_", name)
    name = re.sub(r"_+", "_", name).strip("_")
    return name or "unnamed"


def is_metric_line(line):
    """
    匹配指标行，例如：
        Accuracy: 0.8123
        AUC = 0.9001
        MCC: 6.21e-01
    """
    m = re.match(
        r"^\s*([A-Za-z][A-Za-z0-9_\-/() %]*[A-Za-z0-9)])?\s*[:=]\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s*$",
        line
    )
    return m is not None


def parse_metric_line(line):
    m = re.match(
        r"^\s*([A-Za-z][A-Za-z0-9_\-/() %]*[A-Za-z0-9)])?\s*[:=]\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s*$",
        line
    )
    if not m:
        return None
    metric = m.group(1).strip()
    value = safe_float(m.group(2))
    if value is None:
        return None
    return metric, value


def parse_outer_test_header(line):
    """
    从如下长行中提取：
        THCA DeepLION2MV-seq_vj_fun Test 0 Valid 1 k 0.05 hidden 10 head 1

    提取：
        group_name = "THCA DeepLION2MV-seq_vj_fun"
        outer_fold = 0

    注意：
    - Valid 1 是内层折，忽略
    - 只要出现 "... Test <数字> ..." 就认为是外层折起始行
    """
    s = line.strip()

    # 非贪婪匹配，保证 group_name 截止到 Test 前
    m = re.match(r"^(.*?)\s+Test\s+(\d+)\b.*$", s, flags=re.IGNORECASE)
    if not m:
        return None

    group_name = m.group(1).strip()
    outer_fold = int(m.group(2))

    # 过滤掉明显不是实验头的情况
    if not group_name:
        return None

    return group_name, outer_fold


def is_overall_header(line):
    s = line.strip()
    patterns = [
        r"^Overall\s*$",
        r"^Overall\s+Results?\s*$",
        r"^Final\s+Overall\s*$",
        r"^Average\s+Results?\s*$",
        r"^Overall\s*[:\-]?\s*$",
    ]
    return any(re.match(p, s, flags=re.IGNORECASE) for p in patterns)


def parse_log(log_path):
    """
    解析日志，返回 groups:
    OrderedDict({
        group_name: {
            "group_index": 1,
            "group_name": "...",
            "folds": OrderedDict({
                0: {"Accuracy": ...},
                1: {...},
            }),
            "logged_overall": OrderedDict({...}),
            "headers": [原始header行...]
        }
    })
    """
    with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()

    groups = OrderedDict()
    current_group_name = None
    current_section = None   # ("test", fold_idx) or ("overall", None)

    for raw_line in lines:
        line = raw_line.rstrip("\n")
        stripped = line.strip()

        if not stripped:
            continue

        # 1) 检测外层折起始行
        outer_info = parse_outer_test_header(stripped)
        if outer_info is not None:
            group_name, outer_fold = outer_info

            if group_name not in groups:
                groups[group_name] = {
                    "group_index": len(groups) + 1,
                    "group_name": group_name,
                    "folds": OrderedDict(),
                    "logged_overall": OrderedDict(),
                    "headers": [],
                }

            groups[group_name]["headers"].append(stripped)
            if outer_fold not in groups[group_name]["folds"]:
                groups[group_name]["folds"][outer_fold] = OrderedDict()

            current_group_name = group_name
            current_section = ("test", outer_fold)
            continue

        # 2) 检测 Overall
        if is_overall_header(stripped):
            if current_group_name is not None:
                current_section = ("overall", None)
            continue

        # 3) 提取指标
        metric_item = parse_metric_line(stripped)
        if metric_item is not None and current_group_name is not None and current_section is not None:
            metric_name, value = metric_item
            sec_type, fold_idx = current_section

            if sec_type == "test":
                groups[current_group_name]["folds"][fold_idx][metric_name] = value
            elif sec_type == "overall":
                groups[current_group_name]["logged_overall"][metric_name] = value
            continue

    return list(groups.values())


def build_group_table(group, digits=4):
    fold_indices = sorted(group["folds"].keys())

    metrics = []
    seen = set()

    for fi in fold_indices:
        for m in group["folds"][fi].keys():
            if m not in seen:
                seen.add(m)
                metrics.append(m)

    for m in group["logged_overall"].keys():
        if m not in seen:
            seen.add(m)
            metrics.append(m)

    header = ["Metric"] + [str(fi) for fi in fold_indices] + ["Overall", "LoggedOverall"]
    rows = []

    for metric in metrics:
        row = [metric]
        fold_values = []

        for fi in fold_indices:
            val = group["folds"].get(fi, {}).get(metric, None)
            fold_values.append(val)
            row.append("" if val is None else f"{val:.{digits}f}")

        mean_v, std_v = mean_std(fold_values)
        row.append(format_mean_std(mean_v, std_v, digits=digits))

        logged = group["logged_overall"].get(metric, None)
        row.append("" if logged is None else f"{logged:.{digits}f}")

        rows.append(row)

    return header, rows


def write_group_csv(group, out_dir, digits=4):
    header, rows = build_group_table(group, digits=digits)
    filename = f"group_{group['group_index']:02d}_{sanitize_filename(group['group_name'])}.csv"
    out_path = os.path.join(out_dir, filename)

    with open(out_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["Group", group["group_name"]])

        if group["headers"]:
            writer.writerow(["ExampleHeader", group["headers"][0]])

        writer.writerow([])
        writer.writerow(header)
        writer.writerows(rows)

    return out_path


def write_all_groups_summary(groups, out_dir, digits=4):
    out_path = os.path.join(out_dir, "all_groups_summary.csv")

    with open(out_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)

        for idx, group in enumerate(groups):
            header, rows = build_group_table(group, digits=digits)

            writer.writerow(["Group", group["group_name"]])
            if group["headers"]:
                writer.writerow(["ExampleHeader", group["headers"][0]])
            writer.writerow(header)
            writer.writerows(rows)

            if idx != len(groups) - 1:
                writer.writerow([])
                writer.writerow([])

    return out_path


def print_summary(groups):
    print(f"解析到 {len(groups)} 组实验：")
    for g in groups:
        fold_indices = sorted(g["folds"].keys())
        print(
            f"  - Group {g['group_index']:02d}: {g['group_name']}, "
            f"outer_folds={fold_indices}, "
            f"logged_overall_metrics={list(g['logged_overall'].keys())}"
        )


def main():
    parser = argparse.ArgumentParser(description="提取 nested CV 日志结果并导出 CSV")
    parser.add_argument("log_path", help="日志文件路径")
    parser.add_argument("-o", "--out_dir", default="csv_results", help="输出目录")
    parser.add_argument("--digits", type=int, default=4, help="保留小数位数，默认 4")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    groups = parse_log(args.log_path)
    if not groups:
        print("未检测到任何实验组或外层折，请检查日志格式。")
        return

    print_summary(groups)

    out_files = []
    for g in groups:
        out_files.append(write_group_csv(g, args.out_dir, digits=args.digits))

    summary_path = write_all_groups_summary(groups, args.out_dir, digits=args.digits)

    print("\n已生成文件：")
    for p in out_files:
        print("  ", p)
    print("  ", summary_path)


if __name__ == "__main__":
    main()