"""Compute the least reuse that could meet a prefill-only cap in whole CC."""


def minimum_restore(inputs, cap, restore, evaluate):
    if (
        any(type(x) is not int for x in (inputs, cap, restore, evaluate))
        or not 1 <= cap <= 2400000
        or not 1 <= inputs <= 400000
        or not 0 <= restore < evaluate
    ):
        raise ValueError("Invalid preparation quote")
    saving = evaluate - restore
    return max(0, (inputs * evaluate - 1000 * cap + saving - 1) // saving)
