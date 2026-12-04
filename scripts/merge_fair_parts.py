#!/usr/bin/env python
"""Concatenate dataset-sharded CSVs into one fair / ablation / Aminian file."""
from __future__ import print_function

import argparse
import glob
import os
import sys

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--expect_rows", type=int, default=0)
    args = ap.parse_args()

    paths = sorted(glob.glob(os.path.join(args.parts_dir, "*.csv")))
    if not paths:
        print("ERROR: no CSVs in %s" % args.parts_dir)
        return 1
    frames = [pd.read_csv(p) for p in paths]
    df = pd.concat(frames, ignore_index=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    df.to_csv(args.out, index=False)
    print("wrote %s rows=%d files=%d methods=%s datasets=%s"
          % (args.out, len(df), len(paths),
             ",".join(sorted(df["method"].unique())),
             ",".join(sorted(df["dataset"].unique()))))
    if args.expect_rows and len(df) != args.expect_rows:
        print("WARNING: expected %d rows, got %d" % (args.expect_rows, len(df)))
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
