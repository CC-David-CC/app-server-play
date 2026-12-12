"""Preview a checkpoint move. No network access, preparation or charge."""

import argparse
import json
from pathlib import Path

MIB = 1 << 20


def quote(source, target, payload_bytes):
    if (
        not source
        or not target
        or type(payload_bytes) is not int
        or not 0 <= payload_bytes <= 64 << 30
    ):
        raise ValueError(
            "Use host names and an integer payload between zero and 64 GiB"
        )
    return dict(
        source=source,
        target=target,
        payload_bytes=payload_bytes,
        transfer_cc=(payload_bytes + MIB - 1) // MIB if source != target else 0,
        rate="1 CC/MiB",
        preview=True,
        includes_inference=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="Source machine")
    parser.add_argument("target", help="Destination machine")
    payload = parser.add_mutually_exclusive_group(required=True)
    payload.add_argument(
        "--bytes", type=int, dest="payload", help="Bytes actually transferred"
    )
    payload.add_argument("--file", type=Path, help="Full checkpoint or prepared patch")
    args = parser.parse_args()
    try:
        n = args.file.stat().st_size if args.file else args.payload
        data = quote(args.source, args.target, n)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
