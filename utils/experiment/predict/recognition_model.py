"""下游只接收只读交接件与独立身份摘要，没有账本和标签参数。"""

from utils.io import need
from .mpgcn_frozen import receive


def open_probe(source, identity_sha256, *, require_formal=False):
    need(not require_formal, "No approved Formal P5 registration")
    path = source.absolute()
    for file in (path, path.with_name("model.json")):
        need(
            file.resolve() == file
            and file.is_file()
            and not file.stat().st_mode & 0o222,
            f"Expected read-only handoff: {file.name}",
        )
    model, info = receive(path, identity_sha256, purpose="Verify")
    need(
        not model.training and not any(p.requires_grad for p in model.parameters()),
        "Not read-only",
    )
    return model, info


def verify(source, *, identity_sha256, require_formal=False, out=None):
    _, info = open_probe(source, identity_sha256, require_formal=require_formal)
    return dict(
        identity_sha256=identity_sha256,
        model_sha256=info["model_sha256"],
        approval=info["approval"],
        epoch=info["epoch"],
        formal_eligible=False,
        use="Synthetic probe only",
        read_only=True,
    )
