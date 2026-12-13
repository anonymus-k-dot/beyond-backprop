"""Read the aggregated ATOMIC event graph without extracting files."""
import csv
import hashlib
import io
import json
import tarfile

from demos.learned_chat_ncn import ROOT, words


ATOMIC = ROOT / "data/atomic_data.tgz"
DIGEST = "f22779944e6613044d530875dd9592a333be2e3cb83d25493b36bba7c59b2ba9"


def read_atomic(path=ATOMIC):
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Expected the original ATOMIC v4 archive")
    splits = {s: [] for s in ("trn", "dev", "tst")}
    seen = set()
    with tarfile.open(path, "r:gz") as archive:
        with archive.extractfile("v4_atomic_all_agg.csv") as stream:
            for row in csv.DictReader(io.TextIOWrapper(stream, encoding="utf8")):
                event = row["event"]
                if event in seen:
                    raise ValueError("Duplicate ATOMIC event")
                seen.add(event)
                # 'none' is the dataset's empty annotation marker.
                targets = [sorted({w for text in json.loads(row[field])
                                   if text.strip().lower() != "none" for w in words(text) if w.isalpha()})
                           for field in ("xEffect", "xReact")]
                splits[row["split"]].append((words(event), *targets))
    return splits
