"""Prepare the twelve benchmark MAT files. See docs/datasets.md for provenance."""

import argparse
import hashlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import numpy as np
from scipy.io import loadmat, savemat
from scipy.sparse import csr_matrix

TOOLBOX = ("https://raw.githubusercontent.com/futuresun912/MLC_toolbox/"
           "b8f081678669539c90b90ac78e957cb7c7306eec/dataset/matfile/")
MULAN = "https://downloads.sourceforge.net/project/mulan/datasets/"
MEKA = "https://downloads.sourceforge.net/project/meka/Datasets/"

# Fingerprints of unmodified downloads, checked before decoding or decompression.
SHA256 = {
    "emotions.mat": "54f72a7926be5953ac2bc51c5e77912069f677a6e7f0b37e3afd9d7ffd119ab1",
    "scene.mat": "ddf6dd4541b3d47c5d85a4e77d92ad2e5fe7b8751f59ec60679cb4bd0a43c282",
    "yeast.mat": "63dbee5a121de2dfc6f69aa47cf9a21f54fa466883da2e7280506aedc8c0a312",
    "birds.rar": "0940fadbeb1be8050404f18da8b0f038b62680153c7b3db4f49f372623d032c0",
    "genbase.mat": "b5c71adeab8aae3c683f418d776a8a9612a76792fcb8dcb03ae87c4681ec8805",
    "medical.mat": "dfc9f45d4810e56e62169d7783ec2c9aa81059ae8fc45b8ea7ecbee5332716e2",
    "enron.mat": "83d60db8bc260624eef6469cbfad48d89583ff1ee3cb51780d0e4eea3794b36f",
    "LLOG-F.arff": "9cc0fbf7669d3bf4e9de3905459f320dbb96bddacccafee45d6f443ea59fdf42",
    "rcv1s1.mat": "b2ee886a52fc33753a246afd5025e5e1bc91be8bc95533798e9abf87974f8495",
    "rcv1subset1.rar": "4af29df2dc00fa7b0843e9fd98fea62781ec5cc92dff0aabb87ef0cc25e396fe",
    "corel16k1.mat": "2412babc3b217db8e00aaaa15942c4afdfb3f4e1a3da447d5cdaa893f6f32eb7",
    "bibtex.mat": "23e5e02f7f4af6b60a961f5ef3fd1c73297fae9b59d42951bb6537a4e85729b8",
    "corel5k.mat": "04e44f8079103bf8486d7060493ed000769e2411e8f723f97252fcb275736fc3",
}

# Instances, features, labels, positive assignments, distinct label sets.
EXPECTED = {
    "emotions": (593, 72, 6, 1108, 27),
    "scene": (2407, 294, 6, 2585, 15),
    "yeast": (2417, 103, 14, 10241, 198),
    "birds": (645, 260, 19, 654, 133),
    "genbase": (662, 1185, 27, 829, 32),
    "medical": (978, 1449, 45, 1218, 94),
    "enron": (1702, 1001, 53, 5750, 753),
    "languagelog": (1460, 1004, 75, 1723, 304),
    "rcv1s1": (6000, 944, 101, 17278, 1028),
    "corel16k1": (13766, 500, 153, 39353, 4803),
    "bibtex": (7395, 1836, 159, 17762, 2856),
    "corel5k": (5000, 499, 374, 17610, 3175),
}


def download(cache, offline, filename):
    path = cache / filename
    if path.is_file() or offline:
        raw = path.read_bytes()
    else:
        base = {".mat": TOOLBOX, ".rar": MULAN, ".arff": MEKA}[path.suffix]
        with urlopen(base + filename, timeout=120) as response:
            raw = response.read()
    if hashlib.sha256(raw).hexdigest() != SHA256[filename]:
        raise ValueError(f"SHA-256 mismatch for {filename}. Check the source or cache.")
    if not path.exists():
        path.write_bytes(raw)
    return raw


def arff_files(raw, *names):
    """Read selected members in memory without unpacking archive paths."""
    import libarchive

    with libarchive.memory_reader(raw) as archive:
        return {e.name: b"".join(e.get_blocks()) for e in archive if e.name in names}


def sparse_arff(raw, width):
    """Read Weka's zero-based sparse rows in the two pinned ARFF files."""
    indices, values, pointers = [], [], [0]
    for row in raw.splitlines():
        if row.startswith(b"{"):
            for entry in row.strip()[1:-1].split(b","):
                if entry:
                    index, value = entry.split()
                    indices.append(int(index))
                    values.append(float(value))
            pointers.append(len(values))
    return csr_matrix((values, indices, pointers), shape=(len(pointers) - 1, width))


def rcv_features(raw, binary, labels):
    # Restore real-valued columns using exact document membership. A lookup is
    # valid only when there is one matching source column per toolbox column.
    source = sparse_arff(raw, 47236 + 101)
    if not np.array_equal(source[:, 47236:].toarray(), labels):
        raise ValueError("RCV1 labels or row order differ between sources")
    x = source[:, :47236].tocsc()
    lookup = {}
    for j in range(x.shape[1]):
        documents = tuple(x.indices[x.indptr[j]:x.indptr[j + 1]])
        lookup[documents] = j if documents not in lookup else None
    columns = [lookup.get(tuple(np.flatnonzero(col))) for col in binary.T]
    if None in columns or len(set(columns)) != 944:
        raise ValueError("Ambiguous RCV1 feature mapping")
    return x[:, columns].toarray()


def prepare(name, fetch):
    if name == "birds":
        names = ["birds-train.arff", "birds-test.arff"]
        files = arff_files(fetch("birds.rar"), *names)
        rows = [np.loadtxt(io.BytesIO(files[n]), delimiter=",", comments=b"@") for n in names]
        a = np.vstack(rows)
        return a[:, :260], a[:, 260:]
    if name == "languagelog":
        a = sparse_arff(fetch("LLOG-F.arff"), 1079).toarray()
        return a[:, 75:], a[:, :75]  # MEKA places labels first.
    mat = loadmat(io.BytesIO(fetch(name + ".mat")))
    x, y = mat["data"].astype(float), mat["target"].T.astype(float)
    if name == "rcv1s1":
        member = "rcv1subset1.arff"
        source = arff_files(fetch("rcv1subset1.rar"), member)
        x = rcv_features(source[member], x, y)
    return x, y


def validate(name, x, y):
    n, m, labels, positives, combinations = EXPECTED[name]
    if x.shape != (n, m) or y.shape != (n, labels) or not np.isfinite(x).all():
        raise ValueError(f"Invalid dimensions or features in {name}")
    if not np.logical_or(y == 0, y == 1).all() or y.sum() != positives:
        raise ValueError(f"Invalid label values or positive count in {name}")
    if np.unique(np.packbits(y.astype(bool), axis=1), axis=0).shape[0] != combinations:
        raise ValueError(f"Unexpected label sets in {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="*", help="space-separated names, default all")
    parser.add_argument("--out", type=Path, default=Path("data"))
    parser.add_argument("--cache", type=Path, help="folder for the original downloads")
    parser.add_argument("--offline", action="store_true", help="only read the cache")
    args = parser.parse_args()
    if args.offline and not args.cache:
        parser.error("--offline requires --cache")
    datasets = args.datasets or list(EXPECTED)
    if any(d not in EXPECTED for d in datasets):
        parser.error("available datasets are " + ", ".join(EXPECTED))
    args.out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as tmp:
        cache = args.cache or Path(tmp)
        if cache.resolve() == args.out.resolve():
            parser.error("the cache and output folders must differ")
        if not args.offline:
            cache.mkdir(parents=True, exist_ok=True)
        for name in datasets:
            path = args.out / (name + ".mat")
            x, y = prepare(name, lambda filename: download(cache, args.offline, filename))
            validate(name, x, y)
            if path.exists():
                old = loadmat(path)
                if not (np.array_equal(old.get("data"), x) and np.array_equal(old.get("target"), y.T)):
                    raise FileExistsError(f"Different data already exists at {path}")
            else:
                with path.open("xb") as stream:
                    savemat(stream, {"data": x, "target": y.T}, do_compression=True)
            print(f"{path} verified ({x.shape[0]} rows, {x.shape[1]} features, {y.shape[1]} labels)")


if __name__ == "__main__":
    main()
