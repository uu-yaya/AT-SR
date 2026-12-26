"""从作者发布的压缩包安装独立原件。先核对路径，再解压、校验 CRC 和回读摘要。"""

from hashlib import sha256
from pathlib import Path, PurePosixPath
from stat import S_IFMT, S_IFDIR, S_IFREG
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from utils.io import need, now, save, sha

ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT = ROOT / "experiments/volleyball-weak"
DATA = ROOT / "data/raw/volleyball-weak"
ARCHIVE = DATA.with_suffix(".zip")
SOURCE = "https://drive.google.com/file/d/1fIfQWNZzDBiLqoMJVW4qxJOQNZ97NSjs/view"


def entries(z):
    names = set()
    files = []
    for info in z.infolist():
        name = info.filename.rstrip("/")
        path = PurePosixPath(name)
        need(
            name == str(path)
            and path.parts
            and path.parts[0] == "volleyball-weak"
            and ".." not in path.parts
            and "\\" not in name
            and S_IFMT(info.external_attr >> 16)
            in (0, S_IFDIR if info.is_dir() else S_IFREG)
            and name.casefold() not in names
            and not (info.flag_bits & 1),
            f"Invalid or duplicate archive member {name}",
        )
        names.add(name.casefold())
        if info.is_dir():
            continue
        need(
            len(path.parts) > 1 and info.file_size <= 16 * 1024**2,
            f"Invalid file {name}",
        )
        files.append((info, path.relative_to("volleyball-weak")))
    need(
        files and sum(i.file_size for i, _ in files) <= 30 * 1024**3,
        "Unexpected archive size",
    )
    return files


def protect(out, *sources):
    target = out.resolve()
    for folder in (ROOT / "data", *sources):
        need(
            not target.is_relative_to(folder.resolve()),
            "Output inside source directory",
        )


def install(archive, destination, out):
    """已安装时仅校验，绝不覆盖已存在的原件。清单记录原始文件，供分区绑定。"""
    protect(out, destination)
    out.mkdir(parents=True, exist_ok=False)
    need(not destination.is_symlink(), "Unexpected destination alias")
    existing = destination.exists()
    digest = sha(archive)
    with (
        ZipFile(archive) as z,
        TemporaryDirectory(dir=destination.parent, prefix=".ws-") as tmp,
    ):
        files = entries(z)
        folder = destination if existing else Path(tmp) / "volleyball-weak"
        if existing:
            need(
                folder.is_dir() and not any(p.is_symlink() for p in folder.rglob("*")),
                "Unexpected source directory",
            )
            actual = {
                str(p.relative_to(folder)) for p in folder.rglob("*") if p.is_file()
            }
            need(actual == {str(rel) for _, rel in files}, "Source members differ")
        with (out / "members.sha256").open("x", encoding="utf-8") as stream:
            for info, rel in files:
                path = folder / rel
                raw = z.read(info)
                if not existing:
                    path.parent.mkdir(exist_ok=True, parents=True)
                    with path.open("xb") as f:
                        f.write(raw)
                expected = sha256(raw).hexdigest()
                need(sha(path) == expected, f"Readback mismatch for {rel}")
                print(expected, rel, sep="  ", file=stream)
        need(sha(archive) == digest, "Source changed during verification")
        if not existing:
            need(not destination.exists(), "Source installed concurrently")
            folder.rename(destination)
    record = dict(
        source=SOURCE,
        archive_sha256=digest,
        bytes=archive.stat().st_size,
        files=len(files),
        uncompressed_bytes=sum(i.file_size for i, _ in files),
        members_sha256=sha(out / "members.sha256"),
        verified_at=now(),
        crc_and_readback=True,
        official_test_evaluated=False,
    )
    save(out / "archive.json", record)
    return record
