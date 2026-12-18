from __future__ import annotations
import argparse, hashlib, json, shutil, tempfile, zipfile
from pathlib import Path, PurePosixPath
import sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/"src"))
from verify_dataset import validate

def digest(path: Path) -> str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(8*1024*1024),b""): h.update(block)
    return h.hexdigest()

def main():
    cfg=json.loads((ROOT/"data_source.json").read_text(encoding="utf-8"))
    ap=argparse.ArgumentParser(description="Descarga y valida los datos procesados v3 desde Drive.")
    ap.add_argument("--file-id",default=cfg.get("drive_file_id") or None,help="ID del ZIP subido a Drive")
    args=ap.parse_args()
    if not args.file_id:
        ap.error("Primero sube el ZIP procesado a Drive y ejecuta: python download_dataset.py --file-id ID_DEL_ARCHIVO")
    target=ROOT/"data"
    if target.exists():
        raise SystemExit("Ya existe la carpeta data. Verifícala con python src/verify_dataset.py; no se sobrescribe.")
    archive=ROOT/cfg["archive_filename"]
    temp=None
    try:
        import gdown
        result=gdown.download(id=args.file_id,output=str(archive),quiet=False,resume=True,fuzzy=True)
        if not result: raise RuntimeError("Drive no devolvió el archivo; revisa el ID y el permiso de lectura.")
        actual=digest(archive)
        if actual.lower()!=cfg["sha256"].lower(): raise RuntimeError(f"SHA-256 distinto. Esperado {cfg['sha256']}; obtenido {actual}.")
        temp=Path(tempfile.mkdtemp(prefix="dataset_v3_",dir=ROOT))
        with zipfile.ZipFile(archive) as z:
            for item in z.infolist():
                name=item.filename.replace("\\","/")
                parts=PurePosixPath(name).parts
                if PurePosixPath(name).is_absolute() or ".." in parts or (parts and ":" in parts[0]):
                    raise RuntimeError(f"Ruta insegura dentro del ZIP: {item.filename}")
            z.extractall(temp)
        staged=temp/"data"
        report=validate(staged)
        shutil.move(str(staged),str(target))
        print("Datos descargados y validados:",json.dumps(report,ensure_ascii=False))
    finally:
        if temp: shutil.rmtree(temp,ignore_errors=True)

if __name__=="__main__": main()
