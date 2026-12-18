from __future__ import annotations
import hashlib, json
from pathlib import Path, PurePosixPath
import numpy as np

def _file_for(data_root: Path, relative: str) -> Path:
    parts = PurePosixPath(relative.replace("\\", "/")).parts
    if not parts or parts[0] != "data" or ".." in parts:
        raise ValueError(f"Ruta inválida en manifiesto: {relative}")
    return data_root.joinpath(*parts[1:])

def _sha(path: Path) -> str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(8*1024*1024),b""): h.update(block)
    return h.hexdigest()

def validate(data_root: str | Path) -> dict:
    data=Path(data_root)
    manifest=json.loads((data/"manifest.json").read_text(encoding="utf-8"))
    splits=json.loads((data/"splits.json").read_text(encoding="utf-8"))
    assert len(manifest["songs"])==108 and len(manifest["charts"])==537
    assert len(splits)==5 and len({s["song_id"] for s in manifest["songs"]})==108
    song_groups={s["song_id"]:s["artist_group"] for s in manifest["songs"]}
    assert len(set(song_groups.values()))==53
    all_songs=set(song_groups)
    held_out=[]
    for split in splits:
        train=set(split["train"]); val=set(split["validation"]); test=set(split["test"])
        assert train|val|test==all_songs and not train&val and not train&test and not val&test
        gs=[{song_groups[s] for s in split[k]} for k in ("train","validation","test")]
        assert not gs[0]&gs[1] and not gs[0]&gs[2] and not gs[1]&gs[2]
        held_out.extend(test)
    assert len(held_out)==108 and len(set(held_out))==108
    assert len({c["chart_id"] for c in manifest["charts"]})==537
    for song in manifest["songs"]:
        feature=_file_for(data,song["feature_path"])
        assert _sha(feature)==song["feature_sha256"], f"SHA incorrecto: {feature.name}"
        with np.load(feature,allow_pickle=False) as z:
            assert z["audio"].shape[1]==244 and z["pose"].shape[1]==127 and z["rhythm"].shape[1]==12
            assert len(z["times"])==len(z["audio"])==len(z["pose"])==len(z["rhythm"])
            assert all(np.isfinite(z[k]).all() for k in ("audio","pose","rhythm","times","beats"))
    for chart in manifest["charts"]:
        for field, hash_field in (("label_path","label_sha256"),("truth_path","truth_sha256")):
            path=_file_for(data,chart[field])
            assert _sha(path)==chart[hash_field], f"SHA incorrecto: {path.name}"
    return {"songs":108,"charts":537,"artists":53,"folds":5,"features_verified":108,"labels_and_truth_verified":1074}

if __name__=="__main__":
    root=Path(__file__).resolve().parents[1]
    print("OK:",json.dumps(validate(root/"data"),ensure_ascii=False))
