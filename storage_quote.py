"""Compare daily checkpoint storage rates offline. No account access or charges."""

import argparse
from dataclasses import dataclass
from decimal import Decimal, localcontext
import json

GIB_DAY = (1 << 30) * 86400
# One synthetic 128K parent with ten independent answers. Sizes exclude scratch
# files and catalog bookkeeping. The full alternative extrapolates a restored child.
ROOT = 2499858760
EXTENSIONS = (93740104,) * 7 + (93755948,) + (93740104,) * 2
FULL = 2500564196


def natural(value):
    if type(value) is not int or value < 0:
        raise ValueError("Use whole nonnegative byte counts, rates and durations")
    return value


@dataclass(frozen=True)
class Rates:
    parent: int = 10
    compact: int = 10
    full: int = 15

    def __post_init__(self):
        for rate in (self.parent, self.compact, self.full):
            natural(rate)


def exposure(*, parent, compact, full, seconds, rates):
    """Accumulate CC times GiB-seconds exactly. Add intervals before rounding."""
    return natural(seconds) * (
        natural(parent) * rates.parent
        + natural(compact) * rates.compact
        + natural(full) * rates.full
    )


def display(amount):
    with localcontext() as context:
        context.prec = max(32, len(str(amount)) + 6)
        return format(Decimal(amount) / GIB_DAY, ".4f")


def simulate(parent, compact, full, seconds, rates):
    # Each alternative has one shared root. The child totals exclude the root.
    def cost(c, f, s):
        return exposure(parent=parent, compact=c, full=f, seconds=s, rates=rates)

    def scenario(c, f):
        total = cost(c, f, seconds)
        return dict(
            bytes=parent + c + f,
            daily_cc=display(cost(c, f, 86400)),
            period_cc=display(total),
            whole_cc=total // GIB_DAY,
            remainder=total % GIB_DAY,
        )

    return dict(
        preview=True,
        charged_cc=0,
        seconds=seconds,
        rates_cc_per_gib_day=vars(rates),
        remainder_denominator=GIB_DAY,
        parent_cc_included_once=display(cost(0, 0, seconds)),
        compact=scenario(compact, 0),
        full=scenario(0, full),
        difference_cc=display(cost(0, full, seconds) - cost(compact, 0, seconds)),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent-bytes", type=int, help="Persistent root size")
    parser.add_argument(
        "--compact-bytes", type=int, help="Total extension bytes, excluding root"
    )
    parser.add_argument(
        "--full-bytes", type=int, help="Total full branch bytes, excluding root"
    )
    parser.add_argument("--parent-rate", type=int, default=10)
    parser.add_argument("--compact-rate", type=int, default=10)
    parser.add_argument("--full-rate", type=int, default=15)
    duration = parser.add_mutually_exclusive_group()
    duration.add_argument("--seconds", type=int)
    duration.add_argument("--days", type=int, default=1)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    sizes = (args.parent_bytes, args.compact_bytes, args.full_bytes)
    sample = all(x is None for x in sizes)
    if sample:
        sizes = ROOT, sum(EXTENSIONS), FULL * len(EXTENSIONS)
    elif None in sizes:
        parser.error(
            "Provide all three byte totals or omit them for the ten-branch example"
        )
    seconds = args.seconds if args.seconds is not None else args.days * 86400
    try:
        rates = Rates(args.parent_rate, args.compact_rate, args.full_rate)
        result = simulate(*sizes, seconds, rates)
    except ValueError as exc:
        parser.error(str(exc))
    result["example"] = sample
    if args.json:
        print(json.dumps(result, indent=2))
        return
    print("Storage preview only   ·   No charge")
    if sample:
        print("128K parent + ten branches   ·   measured compact, estimated full")
    print(
        f"CC/GiB/day   Parent {rates.parent}   Compact {rates.compact}   Full {rates.full}"
    )
    label = (
        ("1 day" if args.days == 1 else f"{args.days} days")
        if args.seconds is None
        else f"{seconds:,} s"
    )
    print(f"{'Mode':<9}{'GB':>9}{'CC/day':>14}{'CC for ' + label:>18}")
    for key in ("compact", "full"):
        row = result[key]
        print(
            f"{key:<9}{row['bytes'] / 1e9:>9.3f}{row['daily_cc']:>14}{row['period_cc']:>18}"
        )
    print(
        f"Shared parent included once in each estimate ({result['parent_cc_included_once']} CC)."
    )
    print("Inference, restores and LAN transfers are separate.")


if __name__ == "__main__":
    main()
