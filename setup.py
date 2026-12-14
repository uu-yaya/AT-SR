"""构建发布用 wheel 时排除本地以往构建留下的产物。"""
import sys
from tempfile import TemporaryDirectory

from setuptools import setup


if "bdist_wheel" in sys.argv:
    with TemporaryDirectory(prefix="atsr-wheel-") as staging:
        setup(options={"build": {"build_base": staging}})
else:
    setup()
