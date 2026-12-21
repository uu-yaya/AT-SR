"""准备端按已核验的用途登记分支权限。预测端只核对摘要。"""

from . import sor as prep
from .build import fingerprint
from ..pad_contract import checked_ref, checked_json

PURPOSE = {"offsets": "2.1", "blce": "2.2A"}


def prepare(experiment):
    ticket = prep.prepare(experiment)
    if ticket.name == "plan.json":
        return ticket
    base = ticket.parents[1]
    digest = checked_ref(base / "prepared.ref")
    reg = checked_json(base / "prepared.json", digest)
    cfg = checked_json(base / "private.json", reg["private_sha256"])["config"]
    for stage, purpose in PURPOSE.items():
        if cfg["purpose"] == purpose:
            with (base / "stage.ref").open("x") as f:
                f.write(fingerprint([stage, digest]) + "\n")
    return ticket
