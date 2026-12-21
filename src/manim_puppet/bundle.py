"""``.pupp`` puppet bundles: one character, its takes and audio, in one place.

A bundle is a folder named ``Name.pupp``, or the same contents zipped into a
single file named ``Name.pupp``. :class:`~manim_puppet.Puppet` opens either.
Use the folder while you work (it diffs well in git) and the zipped file to
hand the character to someone else::

    Name.pupp/
    ├── puppet.toml      required: rig settings (format = 1)
    ├── artwork.svg      required: the layered artwork
    ├── takes/           recorded takes: <take>.motion.json, plus the
    │                    studio's <take>.wav and <take>.visemes.json
    ├── audio/           sound files, with their <file>.visemes.json caches
    └── source/          originals kept for reference (e.g. Character
                         Animator's .ai and .arf); never read when loading

    manim-puppet pack Name.pupp          # folder -> dist/Name.pupp (zip)
    manim-puppet unpack Name.pupp        # zip -> Name.pupp/ (folder)
"""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

SUFFIX = ".pupp"
FORMAT = 1
MANIFEST = "puppet.toml"
ARTWORK = "artwork.svg"
TAKES = "takes"
AUDIO = "audio"
SOURCE = "source"

#: left out when packing
_JUNK = {".DS_Store", "Thumbs.db", "desktop.ini", "__pycache__", ".git"}
#: limits when opening a zipped bundle from someone else
_MAX_FILES = 10_000
_MAX_BYTES = 2 * 1024 ** 3


class BundleError(ValueError):
    """A ``.pupp`` bundle is missing a required file or is malformed."""


def is_bundle(path) -> bool:
    """Is ``path`` a bundle folder (has a ``puppet.toml``) or a zipped ``.pupp`` file?"""
    p = Path(path)
    if p.is_dir():
        return (p / MANIFEST).is_file()
    return p.suffix.lower() == SUFFIX and p.is_file() and zipfile.is_zipfile(p)


def check_folder(folder) -> Path:
    """Raise :class:`BundleError` unless ``folder`` holds the required files."""
    folder = Path(folder)
    for name in (MANIFEST, ARTWORK):
        if not (folder / name).is_file():
            raise BundleError(f"{folder.name}: no {name} (a .pupp bundle needs {MANIFEST} and {ARTWORK})")
    return folder


def _members(z: zipfile.ZipFile):
    """Safe (name, info) pairs of a zip: no absolute paths, no '..', no links."""
    infos = [i for i in z.infolist() if not i.is_dir()]
    if len(infos) > _MAX_FILES:
        raise BundleError(f"bundle has too many files ({len(infos)})")
    if sum(i.file_size for i in infos) > _MAX_BYTES:
        raise BundleError("bundle is too large to unpack")
    out = []
    for info in infos:
        name = PurePosixPath(info.filename.replace("\\", "/"))
        if name.is_absolute() or ".." in name.parts or not name.parts:
            raise BundleError(f"unsafe path in bundle: {info.filename!r}")
        if (info.external_attr >> 16) & 0o170000 == 0o120000:
            raise BundleError(f"bundle contains a link: {info.filename!r}")
        out.append((name, info))
    return out


def _root(names) -> PurePosixPath:
    """The folder inside the zip that holds puppet.toml ('' or 'Name.pupp')."""
    for n in names:
        if n.name == MANIFEST and len(n.parts) <= 2:
            return n.parent
    raise BundleError(f"no {MANIFEST} in the zipped bundle")


def _extract(src: Path, dest: Path) -> Path:
    with zipfile.ZipFile(src) as z:
        members = _members(z)
        root = _root([n for n, _ in members])
        dest.mkdir(parents=True, exist_ok=True)
        for name, info in members:
            if root.parts and name.parts[:len(root.parts)] != root.parts:
                continue
            target = dest.joinpath(*name.parts[len(root.parts):])
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as fin, open(target, "wb") as fout:
                shutil.copyfileobj(fin, fout)
    return check_folder(dest)


def _cache_dir() -> Path:
    base = os.environ.get("MANIM_PUPPET_CACHE") or os.environ.get("XDG_CACHE_HOME")
    return Path(base) / "manim-puppet" if base else Path.home() / ".cache" / "manim-puppet"


def open_bundle(path) -> Path:
    """The folder of a bundle. A zipped bundle is unpacked into a cache first.

    Files written into an unpacked cache copy (lip-sync caches) are not
    saved back into the zip: unpack the bundle to edit it.
    """
    path = Path(path)
    if path.is_dir():
        return check_folder(path)
    if not is_bundle(path):
        raise BundleError(f"{path} is not a .pupp bundle")
    digest = hashlib.sha1(path.read_bytes()).hexdigest()[:16]
    dest = _cache_dir() / "bundles" / digest / path.name
    if (dest / MANIFEST).is_file():
        return dest
    tmp = Path(tempfile.mkdtemp(dir=_mkdir(dest.parent.parent)))
    try:
        _extract(path, tmp / path.name)
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            (tmp / path.name).rename(dest)
        except OSError:  # another process unpacked it meanwhile
            pass
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return check_folder(dest)


def _mkdir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


def pack(folder, output=None) -> Path:
    """Zip a bundle folder into a single ``.pupp`` file (default ``dist/<name>``)."""
    folder = check_folder(folder)
    name = folder.name if folder.name.lower().endswith(SUFFIX) else folder.name + SUFFIX
    output = Path(output) if output else Path("dist") / name
    if output.resolve() == folder.resolve():
        raise BundleError("the packed file would replace the folder: choose another output with -o")
    files = sorted(f for f in folder.rglob("*")
                   if f.is_file() and not f.is_symlink()
                   and not any(part in _JUNK for part in f.relative_to(folder).parts))
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_name(output.name + ".partial")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for f in files:
            z.write(f, f.relative_to(folder).as_posix())
    tmp.replace(output)
    return output


def unpack(file, output=None, *, overwrite: bool = False) -> Path:
    """Unzip a ``.pupp`` file into a bundle folder (default ``<name>`` in the current folder)."""
    file = Path(file)
    if file.is_dir():
        raise BundleError(f"{file} is already a folder")
    output = Path(output) if output else Path(file.name)
    if output.resolve() == file.resolve():
        raise BundleError(f"{file.name} is in this folder already: unpack it elsewhere with -o")
    if output.exists():
        if not overwrite:
            raise BundleError(f"{output} exists (use --overwrite to replace it)")
        if not is_bundle(output):
            raise BundleError(f"{output} exists and is not a .pupp bundle: not replacing it")
        shutil.rmtree(output) if output.is_dir() else output.unlink()
    tmp = Path(tempfile.mkdtemp(dir=_mkdir(output.resolve().parent)))
    try:
        _extract(file, tmp / "bundle")
        (tmp / "bundle").rename(output)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return output
