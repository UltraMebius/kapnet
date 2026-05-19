#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import os
import shutil
from pathlib import Path

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def iter_filenames(directory: Path):
    """只遍历一层文件名（不递归），返回 Path 对象"""
    with os.scandir(directory) as it:
        for entry in it:
            if entry.is_file():
                yield Path(entry.path)


def build_json_name_set(label_dir: Path):
    """
    读取 label_dir 下所有 .json 文件名（不含后缀）
    返回：
      - json_stems: set(str)  # 去掉 .json 的文件名
    """
    json_stems = set()
    for p in iter_filenames(label_dir):
        if p.suffix.lower() == ".json":
            json_stems.add(p.stem)  # 文件名去掉 .json
    return json_stems


def build_image_index(p1: Path, p2: Path, prefer: str = "p1"):
    """
    建索引：filename -> full path
    同名冲突：先扫到的优先（由 prefer 决定扫描顺序）
    返回：
      - by_filename: dict[str, Path]
      - by_stem: dict[str, Path]    # 同一个 stem 若多后缀，也按优先策略保留一个
      - dup_count: int              # 两目录同名冲突数量
      - total_seen: int             # 见到的图片文件数量（含重复）
    """
    by_filename = {}
    by_stem = {}
    dup_count = 0
    total_seen = 0

    def scan_dir(d: Path):
        nonlocal dup_count, total_seen
        with os.scandir(d) as it:
            for entry in it:
                if not entry.is_file():
                    continue
                p = Path(entry.path)
                if p.suffix.lower() not in IMG_EXTS:
                    continue

                total_seen += 1
                name = p.name
                stem = p.stem

                if name in by_filename:
                    dup_count += 1
                else:
                    by_filename[name] = p

                # stem 索引：只保留第一个遇到的
                if stem not in by_stem:
                    by_stem[stem] = p

    if prefer == "p1":
        scan_dir(p1)
        scan_dir(p2)
    else:
        scan_dir(p2)
        scan_dir(p1)

    return by_filename, by_stem, dup_count, total_seen


def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def place_file(src: Path, dst: Path, mode: str):
    """
    mode:
      - copy: 复制
      - hardlink: 硬链接（省空间，要求同一磁盘分区）
      - skip: 已存在就跳过（默认行为）
    """
    if dst.exists():
        return "exists"

    ensure_dir(dst.parent)

    if mode == "copy":
        shutil.copy2(src, dst)
        return "copied"
    elif mode == "hardlink":
        os.link(src, dst)
        return "hardlinked"
    else:
        raise ValueError(f"Unknown mode: {mode}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label_dir", default="/data/team/huchengwei/data/paired_image/label",
                    help="Folder containing .json label files")
    ap.add_argument("--p1", default="/data/team/huchengwei/data/merged_p1",
                    help="Image folder merged_p1")
    ap.add_argument("--p2", default="/data/team/huchengwei/data/merged_p2",
                    help="Image folder merged_p2")
    ap.add_argument("--prefer", choices=["p1", "p2"], default="p1",
                    help="Which folder wins when duplicate filenames occur")
    ap.add_argument("--out_dir", default=None,
                    help="Output image folder. Default: <label_dir>/image")
    ap.add_argument("--mode", choices=["copy", "hardlink"], default="copy",
                    help="How to store matched images into out_dir")
    ap.add_argument("--print_limit", type=int, default=-1,
                    help="How many matched items to print. -1 = print all")
    args = ap.parse_args()

    label_dir = Path(args.label_dir).resolve()
    p1 = Path(args.p1).resolve()
    p2 = Path(args.p2).resolve()

    if args.out_dir is None:
        out_dir = label_dir / "image"
    else:
        out_dir = Path(args.out_dir).resolve()

    if not label_dir.exists():
        raise FileNotFoundError(f"label_dir not found: {label_dir}")
    if not p1.exists():
        raise FileNotFoundError(f"p1 not found: {p1}")
    if not p2.exists():
        raise FileNotFoundError(f"p2 not found: {p2}")

    ensure_dir(out_dir)

    # Step 1: 读取 label_dir 下所有 json 文件名（不含 .json）
    json_names = build_json_name_set(label_dir)
    print(f"[INFO] label_dir: {label_dir}")
    print(f"[INFO] json labels found: {len(json_names)}")

    # Step 2: 扫描 merged_p1 + merged_p2，仅读取图片名，构建索引
    by_filename, by_stem, dup_count, total_seen = build_image_index(p1, p2, prefer=args.prefer)
    print(f"[INFO] image folders: {p1} + {p2}")
    print(f"[INFO] images seen (with duplicates): {total_seen}")
    print(f"[INFO] unique image filenames indexed: {len(by_filename)}")
    print(f"[WARN] duplicate filenames across folders (ignored by prefer={args.prefer}): {dup_count}")
    print("")

    # Step 3: 一一对应生成 list（输出用：匹配到的“图片文件名列表”）
    matched_list = []
    missing_list = []

    for key in sorted(json_names):
        # key 可能是 "xxx.png" 或 "xxx"；两种都支持
        src = by_filename.get(key)
        if src is None:
            src = by_stem.get(key)

        if src is None:
            missing_list.append(key)
            continue

        matched_list.append(src.name)

    # Step 4: 打印 list，并把对应图片存到 label/image 下
    print(f"[RESULT] matched: {len(matched_list)}")
    print(f"[RESULT] missing: {len(missing_list)}")
    print(f"[INFO] output image dir: {out_dir}")
    print("")

    # 打印 matched_list（可能很大）
    limit = args.print_limit
    if limit == -1:
        to_print = matched_list
    else:
        to_print = matched_list[:max(0, limit)]

    print("========== MATCHED LIST ==========")
    for name in to_print:
        print(name)
    if limit != -1 and len(matched_list) > limit:
        print(f"... (printed {limit}/{len(matched_list)}; use --print_limit -1 to print all)")
    print("")

    # 复制/硬链接
    copied = 0
    existed = 0

    # 为了快速查找源路径：用 filename -> Path
    for img_name in matched_list:
        src = by_filename[img_name]  # 一定存在
        dst = out_dir / img_name
        status = place_file(src, dst, args.mode)
        if status == "exists":
            existed += 1
        else:
            copied += 1

    print("========== COPY SUMMARY ==========")
    print(f"[INFO] mode: {args.mode}")
    print(f"[INFO] newly stored: {copied}")
    print(f"[INFO] already existed: {existed}")

    # 额外：把 missing 写个文件，方便你对照（不影响主需求）
    if missing_list:
        miss_path = label_dir / "missing_from_images.txt"
        with open(miss_path, "w", encoding="utf-8") as f:
            for k in missing_list:
                f.write(k + "\n")
        print(f"[WARN] missing list saved to: {miss_path}")

    print("[DONE]")


if __name__ == "__main__":
    main()
