"""MP-GCN 官方程序入口。"""
import os
from pathlib import Path

from mpgcn.cli import main


if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parent)
    main()
