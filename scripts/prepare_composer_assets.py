"""Acquire the pinned author files and the two native observations for the acceptance clip."""
import base64
from collections import OrderedDict
import hashlib
import io
import os
from pathlib import Path
import re
import tempfile
import zipfile

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import yaml

from atsr.recognizers.profiles import artifact, digest, resource, verify
from evaluation.paired.pose_metadata import joint_metadata_root, prepare_metadata

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_ARCHIVE = "1mtxdGH9ae8nCnbD3RPCoGw9_hsmNqVn6"
DATA_ARCHIVE = "1iey8R5ZgDLGMqWdJ9vJBb3VH6dT5joMY"


class RangeReader(io.RawIOBase):
    """Seekable Google Drive ZIP reader. Refuse a full-body response to a ranged request."""
    block = 4 * 1024 * 1024

    def __init__(self, session, file_id):
        self.session = session
        self.file_id = file_id
        self.pos = 0
        _,self.size = self.get_range(0,0)
        self.cache = OrderedDict()

    def get_range(self, start, end):
        url = "https://drive.usercontent.google.com/download"
        params = dict(id=self.file_id,export="download",confirm="t",range_start=start,range_end=end)
        with self.session.get(url,params=params,headers={"Range":f"bytes={start}-{end}"},stream=True,timeout=(12,90)) as r:
            r.raise_for_status()
            bounds = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)",r.headers.get("Content-Range",""))
            if r.status_code!=206 or not bounds or tuple(map(int,bounds.groups()[:2]))!=(start,end):
                raise IOError("Drive did not honor byte ranges; download the author archive manually")
            data = r.content
            if len(data)!=end-start+1:
                raise IOError("Incomplete archive range")
            return data,int(bounds.group(3))

    def seek(self, offset, whence=os.SEEK_SET):
        position = {os.SEEK_SET:0,os.SEEK_CUR:self.pos,os.SEEK_END:self.size}[whence]+offset
        if position<0:
            raise OSError("Negative archive offset")
        self.pos = position
        return self.pos

    def tell(self):
        return self.pos

    def read(self, size=-1):
        end = self.size if size<0 else min(self.pos+size,self.size)
        parts = []
        while self.pos<end:
            start = self.pos//self.block*self.block
            if start not in self.cache:
                self.cache[start] = self.get_range(start,min(start+self.block,self.size)-1)[0]
                if len(self.cache)>3:
                    self.cache.popitem(last=False)
            chunk = self.cache[start][self.pos-start:min(end,start+self.block)-start]
            parts.append(chunk)
            self.pos += len(chunk)
        return b"".join(parts)


def save_verified(path, expected, source):
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as tmp:
        staging = Path(tmp.name)
        try:
            sha = hashlib.sha256()
            while chunk := source.read(1024*1024):
                tmp.write(chunk)
                sha.update(chunk)
            if sha.hexdigest()!=expected:
                raise ValueError(f"Unexpected author file checksum: {path.name}")
            tmp.flush()
            if path.exists():
                verify(path,expected)
            else:
                staging.replace(path)
        finally:
            staging.unlink(missing_ok=True)


def acquire_zip(session, archive_id, members):
    needed = []
    for member,path,sha in members:
        if path.exists():
            verify(path,sha)
        else:
            needed.append((member,path,sha))
    if needed:
        with zipfile.ZipFile(RangeReader(session,archive_id)) as archive:
            for member,path,sha in needed:
                with archive.open(member) as stream:
                    save_verified(path,sha,stream)


def prepare_sample_observations(session, dataset):
    raw = artifact(ROOT,dataset,"raw_root")
    members = [("volleyball/tracks_normalized.pkl",ROOT/dataset["boxes_file"],dataset["boxes_sha256"])]
    for rel,sha in (("joints/3/25020.pickle","73e307a49e0fdda974f90b9cb233f1b33429b0453b0874a89025a48fbb72e088"),
                    ("volleyball_ball_annotation/3/25020.txt","0edd5aad5e9ff95237d708d6a849e2da76c40dc913c3ac60a4bacf3851f71c01")):
        members.append(("volleyball/"+rel,raw/rel,sha))
    acquire_zip(session,DATA_ARCHIVE,members)
    metadata_root = joint_metadata_root(ROOT, dataset)
    prepare_metadata(raw/"joints/3/25020.pickle", metadata_root/"3/25020.npz", range(25010, 25030), 12)


def main():
    model = yaml.safe_load(resource("composer_original.yaml").read_bytes())
    dataset = yaml.safe_load((ROOT/"config/datasets/volleyball_group.yaml").read_bytes())
    session = requests.Session()
    session.mount("https://",HTTPAdapter(max_retries=Retry(total=3,backoff_factor=1,status_forcelist=[429,502,503,504])))
    source = artifact(ROOT,model,"source")
    hashes = dict(model["source_hashes"])
    hashes[model["model_config"]] = model["model_config_sha256"]
    hashes["configs/volleyball_stage_1.yml"] = "4b8d87092d720ce9b970fbc5d91387bf644dd8c9f9cbc0f6e3f53360974a6413"
    for rel,sha in hashes.items():
        path = source/rel
        if path.exists():
            verify(path,sha)
            continue
        url = "https://api.github.com/repos/hongluzhou/composer/contents/"+rel
        response = session.get(url,params={"ref":model["commit"]},timeout=(12,45))
        response.raise_for_status()
        save_verified(path,sha,io.BytesIO(base64.b64decode(response.json()["content"])))
    acquire_zip(session,CHECKPOINT_ARCHIVE,[("checkpoints/composer_volleyball.pth",artifact(ROOT,model,"weight"),model["weight_sha256"])])
    prepare_sample_observations(session, dataset)
    print("Sample 3-25020 ready (COMPOSER source, observations and weight). Weight SHA-256:",digest(artifact(ROOT,model,"weight")))


if __name__=="__main__":
    main()
