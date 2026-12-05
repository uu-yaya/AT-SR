"""Keep release wheels independent of artifacts left by earlier local builds."""
import sys
from tempfile import TemporaryDirectory

from setuptools import setup


if "bdist_wheel" in sys.argv:
    with TemporaryDirectory(prefix="atsr-wheel-") as staging:
        setup(options={"build": {"build_base": staging}})
else:
    setup()
