"""默认静态核对。--installed 另核验已安装模型和三个阶段的冻结接口，不调用执行入口。"""

import argparse
import json

from . import check


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--installed", action="store_true")
    args = parser.parse_args()
    result = check(installed=args.installed)
    if args.installed:
        from ..runner.protocol import FROZEN, require_frozen

        for stage in ("train", "predict", "score"):
            require_frozen(FROZEN, stage)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
