"""版本化出包。只接受有独立摘要的合成 P6 联合签收或本版合成校样包。"""

import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from uuid import uuid4

from utils.io import need, now, read, save, sha
from . import presentation as p
from . import presentation_bundle as bundle
from .scoring.presentation_archive import document

SCHEMA = "atsr.presentation.package.v1"
TEMPLATE = (
    "SZUthesis.cls",
    "gbt7714.sty",
    "gbt7714-numerical.bst",
    "SimHei.ttf",
    "SimHei-Bold.ttf",
    "KaiTi.ttf",
    "SimSun.ttf",
    "STZhongsong.ttf",
    "HuaWenXingKai.ttf",
)
STEPS = {"presentation_package", "presentation_bundle", "presentation_proof"}
ROOT = Path(__file__).resolve().parents[2]


def inventory(root):
    """清单只允许包内的普通文件。先核路径，拒绝链接和额外项。"""
    need(root.resolve() == root and root.is_dir(), f"缺少完整目录 {root}")
    result = {}
    for file in sorted(root.rglob("*")):
        need(not file.is_symlink(), f"包内不接受链接 {file}")
        if file.is_dir():
            continue
        need(file.is_file(), f"非法文件 {file}")
        result[file.relative_to(root).as_posix()] = sha(file)
    return result


def compare(root, pins):
    actual = inventory(root)
    for k in sorted(set(pins) | set(actual)):
        need(
            k in actual and k in pins and actual[k] == pins[k],
            f"版本缺件、多件或内容变化 {k}",
        )


def verify(receipt, pin):
    stamp = document(receipt, pin)
    need(
        stamp["schema"] == SCHEMA
        and stamp["mode"] == "synthetic-Verify"
        and stamp["formal"] is False
        and stamp["formal_eligible"] is False
        and stamp["ok"] is True
        and stamp["automatic"] == "passed"
        and stamp["school_copy"] == "compiled"
        and stamp["visual"] == "pending"
        and stamp["thesis"] == stamp["printing"] == "not_run"
        and stamp["entry"] == "--verify-presentation-package",
        "非本版合成校样回执",
    )
    validate_bundle(receipt.parent / "bundle", stamp)
    return stamp


def validate_bundle(root, stamp):
    """在封包前及恢复后核版面、所有登记件、同一来源和实际校样，拒收半套文件。"""
    compare(root, stamp["files"])
    plan = read(root / "layout.json")
    records = [
        bundle.record(r["id"], r["kind"], omit=r["omitted"], parts=r["parts"])
        for r in plan["items"]
    ]
    expected = bundle.layout(records)
    need(
        plan == stamp["layout"]
        and all(plan[k] == v for k, v in expected.items())
        and (root / "body.tex").read_text() == bundle.body(plan)
        and (root / "proof.tex").read_text() == bundle.proof_tex(plan),
        "编排版本不符",
    )
    planned = {r["id"]: r for r in plan["items"]}
    need(planned.keys() == stamp["details"].keys(), "缺明细或未登记明细")
    files = {
        "body.tex",
        "proof.tex",
        "layout.json",
        "proof/proof.pdf",
        "proof/proof.log",
        "proof/proof.aux",
        "proof/readings.json",
    }
    for page in range(1, plan["pages"] + 1):
        files.update(f"proof/page-{page}-{color}.png" for color in ("color", "gray"))
    items = {}
    for key, row in planned.items():
        files.update(
            f"{key}/{f}" for f in ["detail.json", "caption.json", *row["parts"]]
        )
        if not row["omitted"]:
            files.add(f"{key}/{row['kind']}.tex")
            if row["kind"] == "figure":
                files.update([f"{key}/figure.pdf", f"{key}/figure.svg"])
        info = document(root / key / "detail.json", stamp["details"][key])
        need(info["source"]["receipt_sha256"] == stamp["source"], "混入其他来源 " + key)
        items[key] = info
    need(
        files <= stamp["files"].keys(),
        f"缺少校样件 {sorted(files - stamp['files'].keys())}",
    )
    # 新类型可单独接入。只有同批识别的三项执行以下专项核对。
    if bundle.KINDS.keys() <= items.keys():
        matched = {k: items[k] for k in bundle.KINDS}
        bundle.cross_check(matched, stamp["source"])
        for k, data in matched.items():
            bundle.verify_source(root, k, data)
        case = matched[bundle.CASE]
        need(
            plan["examples"] == len(case["examples"])
            and plan["omitted_groups"] == case["selection"]["omitted"]
            and bool(planned[bundle.CASE]["omitted"]) == (not case["examples"])
            and plan["fixture"] == case.get("fixture", {}).get("kind"),
            "省略案例或反例标记错误",
        )
        if plan["split_after"] is not None:
            folder = root / bundle.TABLE
            pages = bundle.split_table(
                (folder / "table.tex").read_text(), plan["split_after"]
            )
            need(
                pages
                == [
                    (folder / name).read_text()
                    for name in planned[bundle.TABLE]["parts"]
                ],
                "续表与原表不符",
            )
    proof = read(root / "proof" / "readings.json")["pages"]
    need(
        [(x["id"], x["number"], x["page"]) for x in proof]
        == [(r["id"], r["number"], n) for r in plan["items"] for n in r["pages"]],
        "缺少整页核查结果",
    )


def code_pins():
    names = p.ENTRY | STEPS | set.union(*(p.dependencies(k) for k in bundle.KINDS))
    pins = p.hashes(names)
    need(pins.keys() == names, "缺出包程序")
    return pins


def template_files(folder):
    pins = {}
    for name in TEMPLATE:
        f = folder / name
        need(not f.is_symlink(), "模板不接受链接 " + name)
        if not f.is_file():
            raise FileNotFoundError("缺模板文件 " + name)
        pins[name] = sha(f)
    return pins


def run(args, cwd, env, log):
    with log.open("w", encoding="utf-8") as out:
        job = subprocess.run(
            args, cwd=cwd, env=env, stdout=out, stderr=subprocess.STDOUT, timeout=300
        )
    need(
        job.returncode == 0,
        f"{log.name} 失败\n" + log.read_text(errors="replace")[-1200:],
    )


def compile_proof(root, template, proof_python, env, logs):
    proof = root / "proof"
    proof.mkdir()
    src = inventory(root)
    files = template_files(template)
    tex = shutil.which("xelatex")
    if not tex:
        raise FileNotFoundError("缺少 xelatex")
    # 仅复制校样所需模板资源，不打包模板、字体、论文内容或用户附件。
    with TemporaryDirectory(dir=logs) as d:
        school = Path(d)
        for name in files:
            shutil.copyfile(template / name, school / name)
        need(template_files(school) == files, "模板副本变化")
        for name in src:
            if Path(name).suffix in (".tex", ".pdf"):
                dest = school / name
                dest.parent.mkdir(exist_ok=True, parents=True)
                shutil.copyfile(root / name, dest)
                need(sha(dest) == src[name], "校样输入变化 " + name)
        for n in range(1, 4):
            run(
                [
                    tex,
                    "-no-shell-escape",
                    "-halt-on-error",
                    "-interaction=nonstopmode",
                    "proof.tex",
                ],
                school,
                env,
                logs / f"xelatex-{n}.log",
            )
        for ext in ("pdf", "log", "aux"):
            shutil.copyfile(school / ("proof." + ext), proof / ("proof." + ext))
        log = (proof / "proof.log").read_text()
        need(
            not re.search(
                r"Overfull|Missing character|undefined references|multiply defined|Rerun to get|Font shape .*undefined",
                log,
            ),
            "校样溢出、缺字、字体替换或引用错误",
        )
        width = float(re.search(r"ATSR-WIDTH=([\d.]+)pt", log)[1]) * 25.4 / 72.27
        need(abs(width - 148) < 0.02, "学校模板版心不符")
    need(template_files(template) == files, "原模板变化")
    run(
        [
            proof_python,
            "-I",
            "-B",
            Path(__file__).with_name("presentation_proof.py"),
            root,
        ],
        logs,
        env,
        logs / "readings.log",
    )
    need(all(sha(root / k) == v for k, v in src.items()), "校样运行期间源发生变化")
    return dict(
        template=files,
        textwidth_mm=width,
        engine=log.splitlines()[0],
        reader=read(proof / "readings.json")["pymupdf"],
    )


def build(out, args, state):
    need(
        all(
            (
                args.receipt,
                args.receipt_sha256,
                args.template,
                args.drawing_python,
                args.proof_python,
            )
        ),
        "重建需要 P6 回执和独立摘要、模板、绘图及校样解释器",
    )
    root = out / "staging"
    root.mkdir()
    logs = out / "logs"
    logs.mkdir()
    state.update(step="source")
    code = code_pins()
    pins = bundle.collect(
        root,
        args.receipt,
        args.receipt_sha256,
        args.seal,
        args.binding,
        args.empty_candidates,
    )
    state.update(step="drawing")
    task = dict(parent=sys.prefix, pins=pins, source=args.receipt_sha256, code=code)
    save(root / "drawing.json", task)
    env = os.environ | dict(
        MPLCONFIGDIR=str(logs / "mpl"),
        MPLBACKEND="Agg",
        TMPDIR=str(logs),
        SOURCE_DATE_EPOCH="1735689600",
        PYTHONDONTWRITEBYTECODE="1",
    )
    env.setdefault("ATSR_FONT_DIR", str(args.template))
    draw = "import runpy,sys;sys.path.insert(0,sys.argv.pop(1));runpy.run_module('utils.experiment.presentation_bundle',run_name='__main__')"
    run(
        [
            args.drawing_python,
            "-I",
            "-B",
            "-c",
            draw,
            ROOT,
            root,
            sha(root / "drawing.json"),
        ],
        logs,
        env,
        logs / "drawing.log",
    )
    draw_info = read(root / "drawn.json")
    for name in ("drawn.json", "drawing.json"):
        (root / name).rename(logs / name)
    state.update(step="assemble")
    layout = bundle.assemble(root, args.receipt_sha256, pins, args.split_after)
    state.update(step="proof")
    proof = compile_proof(root, args.template, args.proof_python, env, logs)
    need(code == code_pins(), "出包期间代码变化")
    return dict(
        layout=layout,
        files=inventory(root),
        source=args.receipt_sha256,
        details=pins,
        code=code,
        lock=sha(ROOT / "uv.lock"),
        proof=proof,
        drawing=draw_info,
        automatic="passed",
        school_copy="compiled",
        visual="pending",
        thesis="not_run",
        printing="not_run",
    )


def publish(out, args, state):
    if args.check:
        state.update(step="check")
        old = verify(args.check, args.check_sha256)
        return "checked.json", dict(checked=args.check_sha256, layout=old["layout"])
    if args.recover:
        state.update(step="recover")
        old = verify(args.recover, args.recover_sha256)
        shutil.copytree(args.recover.parent / "bundle", out / "staging", symlinks=True)
        result = {
            k: old[k]
            for k in (
                "layout",
                "files",
                "source",
                "details",
                "code",
                "lock",
                "proof",
                "drawing",
                "automatic",
                "school_copy",
                "visual",
                "thesis",
                "printing",
            )
        }
        result.update(recovered_from=args.recover_sha256)
    else:
        result = build(out, args, state)
    state.update(step="seal")
    validate_bundle(out / "staging", result)
    (out / "staging").rename(out / "bundle")
    compare(out / "bundle", result["files"])
    return "verification.json", result


def transaction(args):
    out = args.output_root / "demo" / "Verify" / uuid4().hex
    out.mkdir(parents=True)
    stamp = dict(
        schema=SCHEMA,
        mode="synthetic-Verify",
        formal=False,
        formal_eligible=False,
        entry="--verify-presentation-package",
        started=now(),
        request={k: str(v) for k, v in vars(args).items() if v is not None},
    )
    state = dict(step="start")
    save(out / "started.json", stamp)
    try:
        name, result = publish(out, args, state)
        target = out / name
        save(target, dict(**stamp, **result, ok=True, finished=now()))
        return target
    except (Exception, KeyboardInterrupt) as error:
        path = out / "failure.json"
        save(
            path,
            dict(
                **stamp,
                **state,
                ok=False,
                finished=now(),
                error=f"{type(error).__name__} {error}",
            ),
        )
        return path


def main(argv):
    parser = argparse.ArgumentParser(
        allow_abbrev=False, description="P7 同一合成签收的整套试排和版本核验"
    )
    parser.add_argument(
        "--verify-presentation-package", action="store_true", required=True
    )

    def path(x):
        return Path(os.path.abspath(x))

    parser.add_argument("--output-root", type=path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    for field in ("receipt", "check", "recover"):
        mode.add_argument("--" + field, type=path)
        parser.add_argument("--" + field + "-sha256")
    for field in ("seal", "binding", "template", "drawing-python", "proof-python"):
        parser.add_argument("--" + field, type=path)
    parser.add_argument("--split-after", type=int)
    parser.add_argument(
        "--empty-candidates",
        action="store_true",
        help="仅在候选层移除全部案例的合成反例",
    )
    args = parser.parse_args(argv)
    if not args.receipt and any(
        [
            args.template,
            args.drawing_python,
            args.proof_python,
            args.binding,
            args.seal,
            args.split_after is not None,
            args.empty_candidates,
        ]
    ):
        parser.error("核查或恢复时不接受重建参数")
    for field in ("receipt", "check", "recover"):
        if not getattr(args, field) and getattr(args, field + "_sha256"):
            parser.error("独立摘要与请求不匹配")
    for f in (
        args.template,
        args.receipt,
        args.check,
        args.recover,
        args.seal,
        args.binding,
    ):
        if f and args.output_root.resolve().is_relative_to(
            f.resolve() if f == args.template else f.resolve().parent
        ):
            parser.error("请在模板、来源或旧包之外选择输出目录")
    target = transaction(args)
    print(target)
    if target.name == "failure.json":
        parser.error(read(target)["error"])
