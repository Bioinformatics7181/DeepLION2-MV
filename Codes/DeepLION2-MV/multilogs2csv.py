import os
import re
import csv
import math
import argparse
from statistics import mean, stdev


METRICS = ["ACC", "SEN", "SPE", "MCC", "AUC"]


def format_sig(x, sig=3):
    """
    保留 sig 位有效数字，四舍五入
    例如：
    0.881395 -> 0.881
    0.035269 -> 0.0353
    1.000000 -> 1
    """
    if x is None:
        return ""
    if x == 0:
        return "0"
    return f"{x:.{sig}g}"


def format_mean_std(values, sig=3):
    """
    输出  平均值±标准差
    标准差使用样本标准差（statistics.stdev）
    若只有 1 个值，则 std = 0
    """
    vals = [v for v in values if v is not None]
    if len(vals) == 0:
        return ""
    m = mean(vals)
    s = stdev(vals) if len(vals) > 1 else 0.0
    return f"{format_sig(m, sig)}±{format_sig(s, sig)}"


def parse_log_file(log_path):
    """
    解析单个日志文件，只提取：
    - 数据集信息：DATASET / FUSION / ABLATION(mode)
    - 5 个外折 test_fold=0~4 对应的 [Outer-Test][SelectedModel] 指标

    返回：
    {
        "exp_name": ...,
        "dataset": ...,
        "fusion": ...,
        "mode": ...,
        "folds": {
            0: {"ACC":..., "SEN":..., ...},
            1: {...},
            ...
        }
    }
    """
    filename = os.path.basename(log_path)
    exp_name = os.path.splitext(filename)[0]
    if exp_name.startswith("log_"):
        exp_name = exp_name[4:]

    # 从文件名先给默认值，后面若从日志头解析到更准确内容则覆盖
    dataset = ""
    fusion = ""
    mode = ""

    # 文件名一般形如：log_THCA_residual_pre_seq_vj_fun.log
    # 这里只做保底拆分，不作为主要来源
    parts = exp_name.split("_")
    if len(parts) >= 3:
        dataset = parts[0]

    # 正则
    meta_pattern = re.compile(
        r"DATASET=(?P<dataset>[^|]+)\s*\|\s*FUSION=(?P<fusion>[^|]+)\s*\|\s*ABLATION=(?P<mode>.+)"
    )

    outer_fold_pattern = re.compile(
        r"\[Outer Fold\].*?test_fold\s*=\s*(\d+)"
    )

    selected_pattern = re.compile(
        r"\[Outer-Test\]\[SelectedModel\]\s*"
        r"ACC\s*=\s*([0-9.]+)\s*\|\s*"
        r"SEN\s*=\s*([0-9.]+)\s*\|\s*"
        r"SPE\s*=\s*([0-9.]+)\s*\|\s*"
        r"MCC\s*=\s*([0-9.]+)\s*\|\s*"
        r"AUC\s*=\s*([0-9.]+)"
    )

    folds = {}
    current_outer_fold = None

    with open(log_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            # 读取元信息
            m_meta = meta_pattern.search(line)
            if m_meta:
                dataset = m_meta.group("dataset").strip()
                fusion = m_meta.group("fusion").strip()
                mode = m_meta.group("mode").strip()

            # 当前外折编号
            m_outer = outer_fold_pattern.search(line)
            if m_outer:
                current_outer_fold = int(m_outer.group(1))
                continue

            # 只读取外折最终选择模型结果
            m_sel = selected_pattern.search(line)
            if m_sel and current_outer_fold is not None:
                folds[current_outer_fold] = {
                    "ACC": float(m_sel.group(1)),
                    "SEN": float(m_sel.group(2)),
                    "SPE": float(m_sel.group(3)),
                    "MCC": float(m_sel.group(4)),
                    "AUC": float(m_sel.group(5)),
                }

    # 若日志头没成功解析，则尽量从文件名推断
    if not fusion or not mode:
        # 这里默认第一个字段是 dataset
        # 其余字段尽量切分成 fusion + mode
        # 如果你的文件命名始终固定，可自行改得更严格
        if len(parts) >= 4:
            dataset = parts[0]
            # 一个常见情况是 fusion 两段，mode 剩余全部
            fusion = "_".join(parts[1:3])
            mode = "_".join(parts[3:])
        elif len(parts) >= 3:
            dataset = parts[0]
            fusion = parts[1]
            mode = "_".join(parts[2:])

    return {
        "exp_name": exp_name,
        "dataset": dataset,
        "fusion": fusion,
        "mode": mode,
        "folds": folds,
    }


def build_block_rows(result, sig=3):
    """
    把单个实验结果整理成你想要的 CSV block 形式，例如：

    THCA_residual_pre_seq_vj_fun
    THCA,residual_pre,seq_vj_fun
    ,0,1,2,3,4,Overall
    ACC,xxx,xxx,xxx,xxx,xxx,xxx±xxx
    SEN,...
    """
    exp_name = result["exp_name"]
    dataset = result["dataset"]
    fusion = result["fusion"]
    mode = result["mode"]
    folds = result["folds"]

    rows = []

    # 第一行：实验名
    rows.append([exp_name])

    # 第二行：数据集、融合方式、模式
    rows.append([dataset, fusion, mode])

    # 第三行：折号表头
    rows.append(["", "0", "1", "2", "3", "4", "Overall"])

    # 每个指标一行
    for metric in METRICS:
        fold_values = []
        row = [metric]

        for fold_idx in range(5):
            if fold_idx in folds and metric in folds[fold_idx]:
                v = folds[fold_idx][metric]
                row.append(format_sig(v, sig))
                fold_values.append(v)
            else:
                row.append("")
                fold_values.append(None)

        row.append(format_mean_std(fold_values, sig))
        rows.append(row)

    # 空行分隔不同实验
    rows.append([])
    return rows


def save_summary_csv(results, output_csv, sig=3):
    """
    保存为整体 CSV
    """
    all_rows = []
    for result in results:
        all_rows.extend(build_block_rows(result, sig=sig))

    with open(output_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerows(all_rows)


def scan_log_dir(log_dir):
    """
    扫描目录下所有 .log 文件
    """
    log_files = []
    for fname in os.listdir(log_dir):
        if fname.endswith(".log"):
            log_files.append(os.path.join(log_dir, fname))
    log_files.sort()
    return log_files


def main():
    parser = argparse.ArgumentParser(description="Parse nested CV log files and summarize outer-fold metrics.")
    parser.add_argument("log_dir", type=str, help="包含日志文件的目录")
    parser.add_argument("--output", type=str, default="nested_cv_summary.csv", help="输出CSV文件名")
    parser.add_argument("--sig", type=int, default=3, help="有效数字位数，默认3")
    args = parser.parse_args()

    log_dir = args.log_dir
    output_csv = args.output
    sig = args.sig

    if not os.path.isdir(log_dir):
        raise NotADirectoryError(f"目录不存在: {log_dir}")

    log_files = scan_log_dir(log_dir)
    if not log_files:
        raise FileNotFoundError(f"目录下未找到 .log 文件: {log_dir}")

    results = []
    for log_path in log_files:
        try:
            result = parse_log_file(log_path)
            results.append(result)
            print(f"[OK] Parsed: {os.path.basename(log_path)} | outer folds found = {sorted(result['folds'].keys())}")
        except Exception as e:
            print(f"[ERROR] Failed to parse {log_path}: {e}")

    save_summary_csv(results, output_csv, sig=sig)
    print(f"\nSummary saved to: {output_csv}")


if __name__ == "__main__":
    main()