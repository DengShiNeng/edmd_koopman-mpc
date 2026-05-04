"""
将 CSV 中 thrust_left、thrust_right 两列做一步延迟对齐：
  第 1 行推力置 0；原第 i 行推力移到第 i+1 行；原最后一行推力丢弃。
行数不变，其余列不修改。
默认处理目录：3.29c、3.29l、3.29s
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

THRUST_COLS = ("thrust_left", "thrust_right")


def apply_thrust_shift(df: pd.DataFrame) -> pd.DataFrame:
    """仅修改两列推力，其它列原位保留。"""
    missing = [c for c in THRUST_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"缺少列: {missing}，当前列名为 {list(df.columns)}")

    out = df.copy()
    n = len(out)
    if n == 0:
        return out

    for c in THRUST_COLS:
        s = pd.to_numeric(out[c], errors="coerce")
        new_vals = [0.0] + s.iloc[:-1].tolist()
        out[c] = new_vals

    return out


def process_csv(path: Path, dry_run: bool) -> None:
    df = pd.read_csv(path)
    new_df = apply_thrust_shift(df)
    if dry_run:
        print(f"[dry-run] {path}: {len(df)} 行，首行推力将变为 0,0")
        return
    new_df.to_csv(path, index=False)
    print(f"已写入: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="推力列下移一行，首行填 0，末行推力丢弃")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="项目根目录（3.20data）",
    )
    parser.add_argument(
        "--dirs",
        nargs="*",
        default=["3.20data"],
        help="要处理的子文件夹名",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只检查不写入",
    )
    args = parser.parse_args()

    root: Path = args.root
    for sub in args.dirs:
        folder = root / sub
        if not folder.is_dir():
            print(f"跳过（非目录）: {folder}")
            continue
        for csv_path in sorted(folder.glob("*.csv")):
            process_csv(csv_path, args.dry_run)


if __name__ == "__main__":
    main()
