"""建立公开的合成特征及单独存储的评分绑定，均不引用真实名册。"""

from utils.io import save, sha
from .build import fingerprint
from ..mpgcn_validation import ticket, FORMAT
from ..mpgcn_verify import version


def synthetic_binding():
    rows = []
    for i, member in enumerate(ticket()["members"]):
        label = i % 8 if i < 700 else (7 if i == 768 else (i + 1) % 8)
        rows.append(dict(member=member, label=label))
    # 评分须按键连接，不能依赖存储顺序。
    return dict(schema=FORMAT, rows=rows[::-1])


def prepare(*, out):
    data = ticket()
    public = out / "public" / (fingerprint(data) + ".json")
    public.parent.mkdir()
    private = out / "private.json"
    save(public, data)
    save(private, synthetic_binding())
    return dict(
        public=str(public),
        binding=str(private),
        public_sha256=sha(public),
        binding_sha256=sha(private),
        members=len(data["members"]),
        version=version(
            "utils/experiment/mpgcn_validation.py",
            "utils/experiment/inputs/mpgcn_validation.py",
        ),
    )
