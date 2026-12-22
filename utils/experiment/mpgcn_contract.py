"""V13 合成运行登记中的含球推理约定，不加载历史检查点。"""

from atsr.recognizers.profiles import default_mpgcn
from utils.io import need
from utils.readers.volleyball_roster import CLASSES
from .inputs.build import fingerprint
from .mpgcn_verify import CONFIG_SHA, version
from .predict import mpgcn_direct as direct


def contract():
    cfg, provenance = direct.network_spec()
    args = cfg["dataset_args"]
    old = default_mpgcn()
    need(
        old["id"] == "mpgcn_epoch50"
        and old["epoch"] == 50
        and old["weight_sha256"] == provenance["epoch50_weight_sha256"]
        and old["model_config_sha256"] == CONFIG_SHA,
        "Historical profile differs from registered provenance",
    )
    need(
        args["ball"] is True
        and args["graph"] == "coco_ball-12"
        and args["person_id"] == list(range(12))
        and args["window"] == [10, 30]
        and args["inputs"] == "JVBM"
        and list(args["inputs"]) == old["features"]
        and tuple(old["feature_shape"]) == direct.mpgcn_direct.SHAPE
        and tuple(old["classes"]) == CLASSES,
        "Incompatible graph, feature layout or classes",
    )
    graph = direct.graph_check()
    return dict(
        config_sha256=CONFIG_SHA,
        effective_sha256=fingerprint(cfg),
        upstream=provenance["upstream_git"],
        graph=dict(
            name=args["graph"],
            nodes=len(graph["center"]),
            topology_sha256=fingerprint(graph),
        ),
        persons=args["person_id"],
        ball_window=args["window"],
        features=list(args["inputs"]),
        shape=list(direct.mpgcn_direct.SHAPE),
        classes=list(CLASSES),
        implementation=fingerprint(
            version(
                direct.PROVENANCE,
                "atsr/observations.py",
                "atsr/recognizers/mpgcn_direct.py",
                "models/mpgcn/dataset/atsr_feeders/volleyball.py",
                "utils/experiment/predict/mpgcn_direct.py",
                "utils/experiment/mpgcn_contract.py",
            )
        ),
    )
