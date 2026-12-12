"""Private Hugging Face repo for the FF artifacts (the fitted tagger). The token comes from the environment (bot-injected
HF_TOKEN, given only to the jobs flagged `token`), is passed explicitly to every call and is never printed.

Safety: the repo must be PRIVATE. `ensure_private_repo` creates it private if missing and refuses (exception) to use
an existing repo that is public. Every upload is verified by a fresh download into an empty folder and a sha256
comparison of every file against the local MANIFEST.json."""
import json
import os
import shutil
import time
from pathlib import Path

from .inputs import sha256_file

MANIFEST = "MANIFEST.json"


class HubError(RuntimeError):
    pass


def token():
    t = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not t:
        raise HubError("no HF_TOKEN in the job environment (manifest secrets: [\"HF_TOKEN\"])")
    return t


def _api():
    from huggingface_hub import HfApi
    return HfApi()


def ensure_private_repo(repo, tok, create=True):
    """Create the model repo private if missing; raise if it exists and is public (never upload weights publicly)."""
    api = _api()
    try:
        info = api.repo_info(repo, repo_type="model", token=tok)
    except Exception as e:
        if not create or not any(x in f"{type(e).__name__} {e}" for x in ("RepositoryNotFound", "404")):
            raise HubError(f"repo_info {repo}: {type(e).__name__}: {str(e)[:200]}")
        api.create_repo(repo, repo_type="model", private=True, exist_ok=True, token=tok)
        info = api.repo_info(repo, repo_type="model", token=tok)
    if getattr(info, "private", None) is not True:
        raise HubError(f"{repo} exists but is not private (private={getattr(info, 'private', None)}): refusing")
    return info


def manifest_for(folder, extra=None):
    """{"files": {relpath: {"sha256", "size"}}, ...extra} for every file of a local folder (MANIFEST.json excluded)."""
    folder = Path(folder)
    files = {}
    for p in sorted(folder.rglob("*")):
        if p.is_file() and p.name != MANIFEST:
            rel = str(p.relative_to(folder)).replace(os.sep, "/")
            files[rel] = {"sha256": sha256_file(p), "size": p.stat().st_size}
    return {"files": files, **(extra or {})}


def verify_folder(folder, manifest):
    """Problems of a downloaded folder against a manifest (missing files, size or sha256 mismatch)."""
    folder = Path(folder)
    probs = []
    for rel, meta in sorted(manifest["files"].items()):
        p = folder / rel
        if not p.is_file():
            probs.append(f"missing {rel}")
            continue
        if p.stat().st_size != meta["size"]:
            probs.append(f"size {rel}: {p.stat().st_size} != {meta['size']}")
        elif sha256_file(p) != meta["sha256"]:
            probs.append(f"sha256 {rel} differs")
    return probs


def remote_files(repo, tok, prefix=""):
    api = _api()
    try:
        files = api.list_repo_files(repo, repo_type="model", token=tok)
    except AttributeError:  # a hub release without list_repo_files
        files = [e.path for e in api.list_repo_tree(repo, repo_type="model", token=tok, recursive=True)
                 if type(e).__name__ == "RepoFile"]
    return sorted(f for f in files if f.startswith(prefix))


def download(repo, tok, prefix, dest, retries=3, log=print):
    """Fresh download of <prefix>/** into dest (emptied first). Returns the local folder of <prefix>."""
    from huggingface_hub import snapshot_download
    dest = Path(dest)
    last = None
    for attempt in range(retries):
        shutil.rmtree(dest, ignore_errors=True)
        dest.mkdir(parents=True, exist_ok=True)
        try:
            snapshot_download(repo_id=repo, repo_type="model", token=tok, local_dir=str(dest),
                              allow_patterns=[f"{prefix}/*", f"{prefix}/**"], force_download=True)
            return dest / prefix
        except Exception as e:
            last = f"{type(e).__name__}: {str(e)[:300]}"
            log(f"[hub] download attempt {attempt + 1} failed: {last}")
            time.sleep(15)
    raise HubError(f"download of {repo}/{prefix} failed: {last}")


def upload_verified(repo, tok, folder, prefix, extra, scratch, retries=3, log=print):
    """Write MANIFEST.json into `folder`, upload it to <repo>/<prefix>/, list the remote files, download them again
    into `scratch` and compare every sha256. Returns the manifest. Raises HubError on any failure."""
    ensure_private_repo(repo, tok)
    man = manifest_for(folder, extra)
    (Path(folder) / MANIFEST).write_text(json.dumps(man, indent=1, ensure_ascii=False), encoding="utf-8")
    api = _api()
    last = None
    for attempt in range(retries):
        try:
            t = time.time()
            api.upload_folder(repo_id=repo, repo_type="model", folder_path=str(folder), path_in_repo=prefix,
                              token=tok, commit_message=f"FF upload {prefix} ({extra.get('git_sha', '?')})")
            log(f"[hub] upload {prefix}: {len(man['files']) + 1} files in {time.time() - t:.0f}s")
            break
        except Exception as e:
            last = f"{type(e).__name__}: {str(e)[:300]}"
            log(f"[hub] upload attempt {attempt + 1} failed: {last}")
            time.sleep(30)
    else:
        raise HubError(f"upload failed: {last}")
    rem = remote_files(repo, tok, prefix + "/")
    want = sorted([f"{prefix}/{r}" for r in man["files"]] + [f"{prefix}/{MANIFEST}"])
    miss = [w for w in want if w not in rem]
    if miss:
        raise HubError(f"remote listing lacks {miss}")
    got = download(repo, tok, prefix, scratch, log=log)
    probs = verify_folder(got, man)
    if probs:
        raise HubError(f"downloaded copy differs: {probs[:5]}")
    log(f"[hub] verified {repo}/{prefix}: {len(man['files'])} files, sha256 equal after a fresh download")
    return man


def fetch_verified(repo, tok, prefix, dest, log=print):
    """Download <repo>/<prefix>/ into dest and check it against its own MANIFEST.json. Returns (folder, manifest)."""
    ensure_private_repo(repo, tok, create=False)
    got = download(repo, tok, prefix, dest, log=log)
    mf = got / MANIFEST
    if not mf.is_file():
        raise HubError(f"{repo}/{prefix}/{MANIFEST} missing")
    man = json.loads(mf.read_text(encoding="utf-8"))
    probs = verify_folder(got, man)
    if probs:
        raise HubError(f"{repo}/{prefix} does not match its manifest: {probs[:5]}")
    return got, man


def smoke(repo, tok, scratch, stamp, log=print):
    """Upload a tiny file to <repo>/_smoke/, list it, download it, compare, delete it. Proves write scope + privacy
    in about a minute, before any training."""
    ensure_private_repo(repo, tok)
    d = Path(scratch) / "up"
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    name = f"smoke_{stamp}.txt"
    (d / name).write_text(f"ff smoke {stamp}\n", encoding="utf-8")
    api = _api()
    api.upload_file(path_or_fileobj=str(d / name), path_in_repo=f"_smoke/{name}", repo_id=repo, repo_type="model",
                    token=tok, commit_message=f"FF smoke {stamp}")
    if f"_smoke/{name}" not in remote_files(repo, tok, "_smoke/"):
        raise HubError("smoke file not listed after upload")
    got = download(repo, tok, "_smoke", Path(scratch) / "down", log=log)
    if sha256_file(got / name) != sha256_file(d / name):
        raise HubError("smoke file differs after download")
    api.delete_file(f"_smoke/{name}", repo_id=repo, repo_type="model", token=tok, commit_message="FF smoke cleanup")
    log(f"[hub] smoke OK: {repo} is private, upload/list/download/delete work")
    return True
