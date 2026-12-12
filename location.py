"""Read-only checkpoint location and CC preview for the private PCC lab."""

import argparse
import concurrent.futures
import json
import subprocess
import fleet_config
from move_quote import quote

# Only hosts with verified readers for the synthetic two-pass CUDA profile.
READERS = fleet_config.load().readers
# Hashes from the separately verified LAN transfer. This delta byte count applies
# only to this exact source + child pair and the tested STRSESS-1 stream layout.
ROOT = "347310115f6f3fed2413cb76ec1030cceba1d1949225b9d3bd7e0086e9bee861"
CHILD = "7ec025b99dd65031f4f8acf62473e103b7afdac9c8d5066a456ee19172b79f7d"
SAMPLE = {"parent": (ROOT, 2497184668), "branch": (CHILD, 2497671296)}
PATCH = 93552660
# Measured throughput of the 128K LAN copy. This estimates wire time only.
WIRE_BPS = 2497184668 / 21.252


def plan(
    target,
    worker,
    *,
    readers,
    copies,
    checkpoint,
    full_bytes,
    parent=None,
    patch_bytes=None,
):
    """Use only verified inventories scoped to one owner and one engine identity."""
    result = dict(target=target, worker=worker, preview=True, charged_cc=0, options=[])
    if worker not in readers.get(target, ()):
        return dict(result, status="incompatible")
    if target not in copies:
        return dict(result, status="target_unknown")
    if checkpoint in copies[target]:
        return dict(result, status="local", transfer_cc=0)
    shared = parent is not None and parent in copies[target]
    for host in sorted(copies):
        if host == target or checkpoint not in copies[host]:
            continue
        use_patch = (
            shared
            and parent in copies[host]
            and patch_bytes is not None
            and 0 < patch_bytes < full_bytes
        )
        amount = patch_bytes if use_patch else full_bytes
        cost = quote(host, target, amount)
        result["options"].append(
            dict(
                source=host,
                method="changes" if use_patch else "full",
                payload_bytes=amount,
                transfer_cc=cost["transfer_cc"],
                estimated_wire_seconds=round(amount / WIRE_BPS, 2),
            )
        )
    result["options"].sort(key=lambda x: (x["payload_bytes"], x["source"]))
    return dict(
        result, status="approval_required" if result["options"] else "unavailable"
    )


# The remote helper knows only the two synthetic filenames. It returns digests of
# known matches, never paths, checkpoint contents or arbitrary account data.
PROBE = """
from pathlib import Path
import hashlib,json,os,stat,sys
folder=Path.home()/".local/state/number-lab/research/lan-8020"
valid=[]
mismatch=[]
for label,name in (("parent","long.slot"),("branch","long-reply.slot")):
    if label not in sample: continue
    expected,size=sample[label]
    p=folder/name
    try:
        st=p.lstat()
        if (not stat.S_ISREG(st.st_mode) or st.st_uid!=os.getuid() or st.st_nlink!=1 or
            st.st_size!=size or st.st_mode & 0o077):
            mismatch.append(label)
            continue
        with p.open("rb") as f:
            actual=hashlib.file_digest(f,"sha256").hexdigest()
        now=p.lstat()
        if actual==expected and (st.st_dev,st.st_ino,st.st_ctime_ns)==(now.st_dev,now.st_ino,now.st_ctime_ns):
            valid.append(actual)
        else:
            mismatch.append(label)
    except FileNotFoundError:
        continue
print(json.dumps(dict(valid=valid,mismatch=mismatch)))
"""


def probe(host, sample):
    if host not in READERS:
        raise ValueError("Host outside lab")
    r = subprocess.run(
        [
            "ssh",
            "-T",
            "-oBatchMode=yes",
            "-oStrictHostKeyChecking=yes",
            "-oConnectTimeout=5",
            host,
            "python3 -",
        ],
        input="sample=" + repr(sample) + "\n" + PROBE,
        text=True,
        capture_output=True,
        timeout=60,
        check=True,
    )
    row = json.loads(r.stdout)
    if not set(row["valid"]) <= {v[0] for v in sample.values()}:
        raise ValueError("Unexpected response")
    return row


def locate(target, worker, label):
    selected = SAMPLE if label == "branch" else {"parent": SAMPLE["parent"]}
    checkpoint, size = selected[label]
    copies = {}
    failed = []
    mismatches = {}

    def preview():
        result = plan(
            target,
            worker,
            readers=READERS,
            copies=copies,
            checkpoint=checkpoint,
            full_bytes=size,
            parent=ROOT if label == "branch" else None,
            patch_bytes=PATCH,
        )
        result.update(
            fixture=label,
            checked=sorted(copies),
            unreachable=sorted(failed),
            invalid=mismatches,
        )
        if result["status"] == "unavailable" and failed:
            result["status"] = "incomplete_inventory"
        return result

    def inspect(host):
        try:
            return probe(host, selected)
        except (ValueError, subprocess.SubprocessError, OSError):
            return None

    def add(host, row):
        if row is None:
            failed.append(host)
        else:
            copies[host] = row["valid"]
            if row["mismatch"]:
                mismatches[host] = row["mismatch"]

    if worker not in READERS.get(target, ()):
        return preview()
    add(target, inspect(target))
    if target not in copies or checkpoint in copies[target]:
        return preview()
    peers = sorted(set(READERS) - {target})
    if not peers:
        return preview()
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(peers)) as pool:
        for host, row in zip(peers, pool.map(inspect, peers)):
            add(host, row)
    return preview()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=sorted(READERS))
    parser.add_argument("--worker", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument(
        "--fixture",
        choices=("parent", "branch"),
        required=True,
        help="Synthetic 128K test files only. This does not check live service availability.",
    )
    args = parser.parse_args()
    print(json.dumps(locate(args.target, args.worker, args.fixture), indent=2))


if __name__ == "__main__":
    main()
