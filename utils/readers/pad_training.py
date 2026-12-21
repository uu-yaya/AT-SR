"""按数据集登记 PAD 标定协议，不改变 P0 读取器及生成器指纹。"""

from pathlib import Path
from hashlib import sha256
import yaml
from .anatomy import COCO
from .registry import reader_type


def calibration_profile(adapter):
    if adapter != "volleyball_hrnet":
        return reader_type(adapter).pad_calibration_profile()
    path = (
        Path(__file__).resolve().parents[2] / "config/volleyball/pad-calibration.yaml"
    )
    data = path.read_bytes()
    digest = sha256(data).hexdigest()
    if digest != "d976be8474e369bb9fa83f2e9c1b13298f2aad30334ce32b42ebc74163e4aab0":
        raise ValueError("Changed calibration profile")
    return dict(yaml.safe_load(data), sha256=digest, joints=list(COCO))
