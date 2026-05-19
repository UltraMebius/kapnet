#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# 这个脚本是用来把图像进行分类的，从一整个文件夹里把图片的image_name与excel配对，自动筛选diag_name中进含有"黄斑", "糖尿病性", "静脉阻塞"这三个关键词的，
# 并把每个分类分入AMD，DR，RVO三个文件夹中。

import argparse
import difflib
import re
import shutil
from pathlib import Path

import pandas as pd

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


# 你的中文关键词 -> 输出大类文件夹名
KW2FOLDER = {
    "黄斑": "AMD",
    "糖尿病性": "DR",
    "静脉阻塞": "RVO",
}
KW_ORDER = ["黄斑", "糖尿病性", "静脉阻塞"]  # 匹配优先级（以防万一）


def sanitize_folder_name(name: str) -> str:
    """Windows 文件夹名清理：替换非法字符"""
    s = str(name).strip()
    s = re.sub(r'[<>:"/\\|?*\n\r\t]+', "_", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s if s else "UNKNOWN"


def pick_excel_file(base_dir: Path, excel_path: str | None):
    if excel_path:
        p = Path(excel_path)
        if not p.is_absolute():
            p = base_dir / p
        if not p.exists():
            raise FileNotFoundError(f"Excel not found: {p}")
        return p

    candidates = sorted([*base_dir.glob("*.xlsx"), *base_dir.glob("*.xls")])
    if not candidates:
        raise FileNotFoundError(f"No excel file found in {base_dir}. Please pass --excel xxx.xlsx")
    return candidates[0]


def resolve_column(df: pd.DataFrame, want: str):
    """大小写/符号无关 + difflib 模糊匹配，找到最接近的列名"""
    cols = [str(c) for c in df.columns]

    def norm(s: str) -> str:
        return str(s).strip().lower().replace(" ", "").replace("_", "").replace("-", "")

    want_n = norm(want)
    norm_map = {norm(c): c for c in cols}

    if want_n in norm_map:
        return norm_map[want_n]

    close = difflib.get_close_matches(want_n, list(norm_map.keys()), n=1, cutoff=0.6)
    if close:
        return norm_map[close[0]]

    # 找不到就报错并打印列
    print(f"\n[ERROR] Cannot resolve column: {want}")
    print("[INFO] Available columns:")
    for c in cols:
        print(f"  - {c}")
    raise ValueError(f"Missing column: {want}")


def detect_group(diag_name: str):
    """只在 diag_name 中检测关键词，返回 AMD/DR/RVO 或 None"""
    text = str(diag_name)
    for kw in KW_ORDER:
        if kw in text:
            return KW2FOLDER[kw]
    return None


#p1和p2两个文件夹，汇集为一个映射，并只与一个excel进行配对
def build_index_two_dirs(p1: Path, p2: Path, prefer: str = "p1"):
    """
    返回:
      by_filename: dict filename -> Path
      dups: list of dict for reporting duplicates across dirs
    prefer='p1' 表示 p1 优先；p2 同名只记录不覆盖
    """
    by_filename = {}
    dups = []

    def scan_dir(d: Path, tag: str):
        for p in d.iterdir():
            if p.is_file() and p.suffix.lower() in IMG_EXTS:
                if p.name in by_filename:
                    dups.append({
                        "filename": p.name,
                        "kept_path": str(by_filename[p.name]),
                        "dup_path": str(p),
                        "kept_size": Path(by_filename[p.name]).stat().st_size,
                        "dup_size": p.stat().st_size,
                    })
                else:
                    by_filename[p.name] = p

    if prefer == "p1":
        scan_dir(p1, "p1")
        scan_dir(p2, "p2")
    else:
        scan_dir(p2, "p2")
        scan_dir(p1, "p1")

    return by_filename,dups

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p1_dir", default="/data/team/huchengwei/data/merged_p1", help="image folder 1")
    ap.add_argument("--p2_dir", default="/data/team/huchengwei/data/merged_p2", help="image folder 2")
    ap.add_argument("--prefer", choices=["p1", "p2"], default="p1", help="which folder wins when filename duplicates")
    ap.add_argument("--excel", default="/data/team/huchengwei/data/excel/paired_oct_image_dramdrvo.xlsx", help="excel filename or path (default: auto pick in image_dir)")
    ap.add_argument("--out_root", default=r"/data/team/huchengwei/data/paired_image", help="output root folder")
    ap.add_argument("--name_col", default="image_name", help="image name column (will auto-resolve)")
    ap.add_argument("--diag_col", default="diag_name", help="diag name column (will auto-resolve)")
    ap.add_argument("--notes_col", default="notes_clean", help="notes column (will auto-resolve)")
    ap.add_argument("--mode", choices=["copy", "hardlink", "move"], default="copy", help="file placing mode")
    args = ap.parse_args()

    p1 = Path(args.p1_dir).resolve()
    p2 = Path(args.p2_dir).resolve()
    if not p1.exists():
        raise FileNotFoundError(f"p1_dir not found: {p1}")
    if not p2.exists():
        raise FileNotFoundError(f"p2_dir not found: {p2}")

    excel_path = Path(args.excel).resolve()
    if not excel_path.exists():
        raise FileNotFoundError(f"excel not found: {excel_path}")
    out_root = Path(args.out_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] image_dir: {p1}")
    print(f"[INFO] image_dir: {p2}")
    print(f"[INFO] prefer   : {args.prefer}")
    print(f"[INFO] excel    : {excel_path}")
    print(f"[INFO] out_root : {out_root}")
    print(f"[INFO] mode     : {args.mode}\n")

    # 统一索引 + 冲突报告
    by_filename, dups = build_index_two_dirs(p1, p2, prefer=args.prefer)
    print(f"[INFO] Indexed unique filenames: {len(by_filename)}")
    print(f"[WARN] Duplicate filenames across folders: {len(dups)}")

    dup_report = out_root / "duplicate_report.csv"
    if dups:
        pd.DataFrame(dups).to_csv(dup_report, index=False, encoding="utf-8-sig")
        print(f"[INFO] Wrote duplicate report: {dup_report}\n")
    else:
        print("")

    # 自动解析三列真实列名
    df = pd.read_excel(excel_path)
    real_name_col = resolve_column(df, args.name_col)
    real_diag_col = resolve_column(df, args.diag_col)
    real_notes_col = resolve_column(df, args.notes_col)

    print(f"[INFO] Resolved columns:")
    print(f"  image_name  -> {real_name_col}")
    print(f"  diag_name   -> {real_diag_col}")
    print(f"  notes_clean -> {real_notes_col}\n")

    # 保证excel的列属性不会出现重复值
    # 只按 image_name 去重，保留第一次出现
    before = len(df)
    # 先保证三列不为空（否则长度比较没意义）
    df = df.dropna(subset=[real_name_col, real_diag_col]).copy()

    # 计算 diag_name 的长度，用于挑选“最具体/最长”的诊断文本
    df["_diag_len"] = df[real_diag_col].astype(str).str.len()

    # 对每个 image_name，选 diag_name 最长的那一行
    # idxmax 返回每组最大值所在的行索引
    idx = df.groupby(real_name_col)["_diag_len"].idxmax()
    df = df.loc[idx].drop(columns=["_diag_len"]).reset_index(drop=True)

    after = len(df)
    print(f"[INFO] Dedup by image_name (keep longest diag_name): {before} -> {after}")

    # 预创建三个大类文件夹
    for folder in ["AMD", "DR", "RVO"]:
        (out_root / folder).mkdir(parents=True, exist_ok=True)

    def place_file(src: Path, dst: Path):
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            return "exists"
        if args.mode == "copy":
            shutil.copy2(src, dst)
        elif args.mode == "hardlink":
            # 需要同一磁盘分区才行
            dst.hardlink_to(src)
        elif args.mode == "move":
            shutil.move(str(src), str(dst))
        else:
            raise ValueError(args.mode)
        return "ok"

    # 主循环：筛选 + 配对 + 拷贝/分类
    rows_by_group = {"AMD": [], "DR": [], "RVO": []}
    stats = {k: {"rows": 0, "placed": 0, "exists": 0} for k in ["AMD", "DR", "RVO"]}
    skipped_no_kw = 0
    skipped_no_img = 0
    missing_rows = []

    for _, r in df.iterrows():
        image_name = str(r[real_name_col])  # 与文件名完全一致
        diag_name = str(r[real_diag_col])
        notes_clean = r.get(real_notes_col)  # 保留原始值（可能是 NaN/None）

        group = detect_group(diag_name)
        if group is None:
            skipped_no_kw += 1
            continue

        src = by_filename.get(image_name)
        if src is None:
            skipped_no_img += 1
            missing_rows.append({
                "image_name": image_name,
                "diag_name": diag_name,
                "notes_clean": notes_clean
            })
            continue

        diag_folder = sanitize_folder_name(diag_name)
        dst = out_root / group / diag_folder / src.name

        status = place_file(src, dst)
        stats[group]["rows"] += 1
        if status == "ok":
            stats[group]["placed"] += 1
        else:
            stats[group]["exists"] += 1

        # 只保留三列输出
        rows_by_group[group].append({
            "image_name": image_name,
            "diag_name": diag_name,
            "notes_clean": notes_clean
        })

    # 输出 Excel：三类各一个 + 额外一个总表（方便你后续检查）
    for group in ["AMD", "DR", "RVO"]:
        out_xlsx = out_root / f"pair_excel_data_{group}.xlsx"
        pd.DataFrame(rows_by_group[group]).to_excel(out_xlsx, index=False)

    out_all = out_root / "paired_excel/pair_excel_data_ALL.xlsx"
    pd.concat([pd.DataFrame(rows_by_group[g]) for g in ["AMD", "DR", "RVO"]], ignore_index=True).to_excel(out_all, index=False)

    print("========== SUMMARY ==========")
    for group in ["AMD", "DR", "RVO"]:
        print(f"[{group}] rows: {stats[group]['rows']}, placed({args.mode}): {stats[group]['placed']}, exists: {stats[group].get('exists', 0)}, excel rows: {len(rows_by_group[group])}")
    print(f"[SKIP] no keyword matched: {skipped_no_kw}")
    if dups:
        print(f"[DUP] see report:{dup_report}")
    if missing_rows:
        missing_csv = out_root / "missing_images.csv"
        pd.DataFrame(missing_rows).to_csv(missing_csv, index=False, encoding="utf-8-sig")
        print(f"[MISS] wrote missing report: {missing_csv}")
    print(f"[SKIP] image not found: {skipped_no_img}")
    print(f"[OUT ] {out_root}\\paired_excel\\pair_excel_data_AMD.xlsx / DR / RVO + pair_excel_data_ALL.xlsx")
    print("[DONE]")



if __name__ == "__main__":
    main()
