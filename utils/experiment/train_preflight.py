"""独立的训练计划入口。不加载 MP-GCN，也没有训练分派。"""

from .preflight import dispatch


def main():
    dispatch("train")


if __name__ == "__main__":
    main()
