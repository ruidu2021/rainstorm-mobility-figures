"""Align normalized IN and OUT arrays for the same directed city-day keys."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np


def paired_flows(outbound, inbound):
    if outbound.shape != inbound.shape:
        raise ValueError("IN and OUT arrays must have the same date and edge order")
    paired = np.isfinite(outbound) & np.isfinite(inbound) & (outbound >= 0) & (inbound >= 0)
    values = np.full(outbound.shape, np.nan, dtype=np.float32)
    values[paired] = (outbound[paired].astype(np.float64)+inbound[paired].astype(np.float64))/2
    return values, paired


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path,help="NPZ with outbound and inbound arrays on an identical key order")
    p.add_argument("output",type=Path)
    args = p.parse_args()
    with np.load(args.source,allow_pickle=False) as archive:
        flow, mask = paired_flows(archive["outbound"],archive["inbound"])
    np.savez_compressed(args.output,canonical_flow=flow,paired_mask=mask)
