"""Section 2 · stage 5b · how parcels are split across worker processes.  YOU EDIT THIS FILE.

Each worker process receives the FULL list of parcel ids and keeps only the ones where
shard_of(shard_key(parcel), n) == its rank. Run `python run.py s2 shard` and read the report:
every parcel must be processed exactly once, and no worker should carry most of the load.
There are two separate problems in the code below.

Problem 1 · unstable hash (only shows up when processes do not share memory).
    Python's built-in hash() of a str is salted per interpreter (PYTHONHASHSEED). Under
    spawn each worker is a new interpreter with its own salt, so hash("HCM") differs from
    process to process: two ranks can both claim a parcel (duplicate) or none (missing).
    Fix: a deterministic hash of the key's bytes (CRC32), identical in every process.

Problem 2 · skewed key.
    Keying on the depot alone gives at most 8 distinct keys, and HCM holds ~45 % of parcels,
    so whichever rank owns HCM carries ~45 % of the work (ideal is 25 % with 4 ranks).
    Fix: shard on the full parcel id, which is unique, so the hash spreads parcels evenly.
    Trade-off: parcels of one depot/route no longer land on the same worker (no locality).
"""
from __future__ import annotations

import zlib


def shard_key(parcel_id: str) -> str:
    # parcel ids look like "HCM-0042-0000137": depot - route - sequence
    return parcel_id


def shard_of(key: str, n: int) -> int:
    return zlib.crc32(key.encode("utf-8")) % n
