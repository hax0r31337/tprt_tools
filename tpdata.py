#!/usr/bin/env python3
"""Static decryptor for game data sealed by Tencent ACE (libanort / libtprt).

  tpdata.py global-metadata.dat                    check only, write nothing
  tpdata.py global-metadata.dat out.dat            decrypt
  tpdata.py Assembly-CSharp.dll out.dll --key K    K from unpack.py

The packer redirects some imports of the game engine into the runtime library,
which decrypts on the way through. This script does the same work offline. The
format is detected from the file. Function addresses are from libanort.so 3602.

Two keys are involved. SEAL_KEY is compiled into the runtime and was the same in
every libanort and libtprt checked. K is the 32-bit runtime key, which differs per
game build; it is the key unpack.py finds for the libraries.

global-metadata.dat (Unity IL2CPP), two layers
  Container (mmap hook sub_12B32C, sub_12ED94). An eight-byte header: magic, then
  the metadata version in byte 4. The rest uses SEAL_KEY only:

    under 1 MiB   everything from offset 8 XORed with (SEAL_KEY >> 16) & 0xFF
    1 MiB and up  [8, 0x1000)       XOR
                  [0x1000, 0x5000)  AES-128-CBC in 2 KiB blocks, same IV for each,
                                    key = the text "%08x%08x" % (SEAL_KEY, SEAL_KEY)
                  from 0x11000      XOR on the first 16 KiB of every 64 KiB, and on
                                    all of the last partial 64 KiB

  Records (sub_12C484 and the class it picks per version). Still encrypted after
  the container is gone; the runtime decrypts each record when IL2CPP asks for it.
  Only the low byte of K matters:

    string literal table   8-byte records, rolling XOR seeded with K ^ index
    string literal data    each string XORed with K ^ its data offset, 0x87 if zero
    metadata usage lists   as the literal table, versions 22 to 24 only
    metadata usage pairs   as the literal table, versions 22 to 24 only

  The low byte of K is measured: 256 candidates against the literal table, whose
  records have to stay in bounds and follow each other.

Assembly-CSharp.dll (Unity Mono, hook sub_3A678)
  Two 2 KiB AES-128-CBC blocks with the same IV each, then XOR 0x87 to the end. The
  key is "%08x" % K followed by 08 09 .. 0F, so this one needs all of K.

*.pak (Unreal, hook sub_12ECD4)
  Only the index offset and size in the footer are masked: the low half of each is
  XORed with a constant and the high half replaced by a tag.
"""

import argparse
import os
import shutil
import struct
import sys
from pathlib import Path

import numpy as np
from Crypto.Cipher import AES

AES_IV = bytes(range(0x02, 0x12))
AES_BLOCK = 0x800
FALLBACK_XOR = 0x87  # used wherever a derived XOR byte comes out as zero

# Metadata container.
SEAL_MAGIC = struct.pack("<I", 0x12724394)
SEAL_KEY = 0xD96603C0
SEAL_XOR = (SEAL_KEY >> 16) & 0xFF
SEAL_MIN = 0x108
HEADER = 8
LARGE = 1 << 20
WINDOW, WINDOW_SIZE = 0x1000, 0x4000
SAMPLES, SAMPLE_SIZE, SAMPLE_PERIOD = 0x11000, 0x4000, 0x10000

# Metadata itself.
IL2CPP_SANITY = 0xFAB11BAF
LITERALS, LITERAL_DATA = 0x08, 0x10  # header offsets of (offset, size) pairs
BOUNDED = (*range(2, 14), *range(22, 28), *range(34, 42))  # u32 indices, sub_12AF58
RECORD_VERSIONS = (22, 23, 24, 27, 29)
# Header offsets of the usage lists and usage pairs. 24.2 dropped a header field.
USAGE_LAYOUTS = {
    22: ((192, 200),),
    23: ((192, 200),),
    24: ((192, 200), (184, 192)),
}

# Mono assemblies.
DLL_KEY_TAIL = bytes(range(0x08, 0x10))
DLL_AES_SIZE = 2 * AES_BLOCK

# Pak footers.
PAK_TAG = struct.pack("<I", 0xFE754DBA)
PAK_XOR = 0x9D19ABC4
PAK_FOOTER = 0x400


class DataError(Exception):
    pass


def log(text):
    print(text, flush=True)


def decrypt_blocks(data, start, size, key):
    """AES-CBC in 2 KiB blocks, each starting from the same IV, in place."""
    for at in range(start, start + size, AES_BLOCK):
        block = bytes(data[at : at + AES_BLOCK])
        data[at : at + AES_BLOCK] = AES.new(key, AES.MODE_CBC, AES_IV).decrypt(block)


# --- metadata container ------------------------------------------------------


def undo_container(data):
    """Remove the container in place and put the IL2CPP header back."""
    version = data[4]
    view = np.frombuffer(data, np.uint8)
    size = len(data)
    if size < LARGE:
        view[HEADER:] ^= SEAL_XOR
    else:
        view[HEADER:WINDOW] ^= SEAL_XOR
        decrypt_blocks(data, WINDOW, WINDOW_SIZE, b"%08x%08x" % (SEAL_KEY, SEAL_KEY))
        at = SAMPLES
        while size - at >= SAMPLE_PERIOD:
            view[at : at + SAMPLE_SIZE] ^= SEAL_XOR
            at += SAMPLE_PERIOD
        view[at:] ^= SEAL_XOR

    fields = struct.unpack_from(f"<{BOUNDED[-1] + 1}i", data, 0)
    if any(fields[i] >= size for i in BOUNDED):
        raise DataError("the decrypted header points outside the file; unknown container variant")
    struct.pack_into("<II", data, 0, IL2CPP_SANITY, version)
    return version


# --- metadata records --------------------------------------------------------


def rolling_table():
    """table[seed] is the 8-byte keystream of a record (sub_12ED6C)."""
    table = np.zeros((256, 8), np.uint8)
    state = np.arange(256)
    for i in range(8):
        table[:, i] = state
        state = (state + 1) & 0xFF
        state = state >> 1 | (state & 1) << 7
    return table


ROLLING = rolling_table()


def region(data, field):
    """(offset, size) of a header field, checked against the file."""
    offset, size = struct.unpack_from("<ii", data, field)
    if offset < 0 or size < 0 or offset + size > len(data):
        raise DataError(f"metadata header field {field:#x} points outside the file")
    return offset, size


def records(data, field):
    """Writable (count, 8) byte view of a table of 8-byte records."""
    offset, size = region(data, field)
    return np.frombuffer(data, np.uint8, size & ~7, offset).reshape(-1, 8)


def decode(table, key):
    """Decrypted copy of a record table. A key of None means it is plain."""
    if key is None:
        return table.copy()
    return table ^ ROLLING[(np.arange(len(table)) ^ key) & 0xFF]


def columns(table):
    """The two u32 fields of each record, widened so sums cannot wrap."""
    pairs = table.reshape(-1).view("<u4").reshape(-1, 2).astype(np.int64)
    return pairs[:, 0], pairs[:, 1]


def literals_chain(table, key, data_size):
    """Share of literals that start where the one before ends; 0 if any is out of bounds."""
    length, start = columns(decode(table, key))
    if (start + length > data_size).any():
        return 0.0
    return float(np.mean(start[1:] == start[:-1] + length[:-1]))


def find_record_key(data):
    """The low byte of K, or None if the literal table is already plain."""
    table = records(data, LITERALS)[:0x10000]
    data_size = region(data, LITERAL_DATA)[1]
    if len(table) < 8:
        raise DataError("too few string literals to measure the record key; pass --key")
    scores = {key: literals_chain(table, key, data_size) for key in (None, *range(256))}
    best = max(scores, key=scores.get)
    if scores[best] < 0.9:
        raise DataError("no record key makes the string literal table consistent")
    return best


def undo_literals(data, key):
    table = records(data, LITERALS)
    offset, size = region(data, LITERAL_DATA)
    plain = decode(table, key)
    length, start = columns(plain)
    if (start + length > size).any():
        raise DataError(f"record key {key:#04x} does not fit the string literal table")
    table[:] = plain

    # One key byte per data byte. Assigning, not XORing, keeps shared strings right.
    value = (start ^ key) & 0xFF
    value[value == 0] = FALLBACK_XOR
    first = np.cumsum(length) - length
    where = np.arange(int(length.sum())) + np.repeat(start - first, length)
    mask = np.zeros(size, np.uint8)
    mask[where] = np.repeat(value, length)
    view = np.frombuffer(data, np.uint8, size, offset)
    view ^= mask
    return len(table)


def usages_fit(lists, pairs):
    """Do these decrypted usage tables make sense together?"""
    start, count = columns(lists)
    kind = columns(pairs)[1] >> 29
    return bool((start + count <= len(pairs)).all() and ((kind >= 1) & (kind <= 6)).all())


def undo_usages(data, version, key):
    """Decrypt the usage tables. Returns (lists, pairs), or None if there are none."""
    if version not in USAGE_LAYOUTS:
        return None
    fits = []
    for fields in USAGE_LAYOUTS[version]:
        try:
            tables = [records(data, field) for field in fields]
        except DataError:
            continue
        plain = [decode(table, key) for table in tables]
        if len(plain[0]) and len(plain[1]) and usages_fit(*plain):
            fits.append((tables, plain))
    if len(fits) != 1:
        raise DataError("cannot tell where the metadata usage tables are")
    for table, plain in zip(*fits[0]):
        table[:] = plain
    return tuple(len(plain) for plain in fits[0][1])


def readable_literals(data):
    """Share of string literals that are valid UTF-8."""
    offset, _ = region(data, LITERAL_DATA)
    length, start = columns(records(data, LITERALS).copy())
    good = 0
    for size, at in zip(length.tolist(), (start + offset).tolist()):
        try:
            data[at : at + size].decode("utf-8")
            good += 1
        except UnicodeDecodeError:
            pass
    return good / max(1, len(length))


def decrypt_metadata(data, key):
    version = undo_container(data)
    log(f"sealed IL2CPP metadata, version {version}")
    if version not in RECORD_VERSIONS:
        log(f"  warning: the runtime has no record handler for version {version}")

    record_key = find_record_key(data) if key is None else key & 0xFF
    if record_key is None:
        log("  records: not encrypted")
    else:
        log(f"  record key: {record_key:#04x} (low byte of the runtime key)")
        log(f"  string literals: {undo_literals(data, record_key)}")
        usages = undo_usages(data, version, record_key)
        if usages:
            log(f"  metadata usages: {usages[0]} lists, {usages[1]} pairs")
    share = readable_literals(data)
    log(f"  literals that are valid UTF-8: {share:.2%}")
    if share < 0.95:
        raise DataError("the string literals did not decrypt to text")


# --- Mono assemblies ---------------------------------------------------------


def decrypt_dll(data, key):
    if key is None:
        raise DataError("a Mono assembly needs the full runtime key; get it from unpack.py, pass --key")
    if len(data) < DLL_AES_SIZE:
        raise DataError("too small to be a sealed assembly")
    decrypt_blocks(data, 0, DLL_AES_SIZE, b"%08x" % key + DLL_KEY_TAIL)
    view = np.frombuffer(data, np.uint8)[DLL_AES_SIZE:]
    view ^= FALLBACK_XOR
    pe = struct.unpack_from("<I", data, 0x3C)[0]
    if data[:2] != b"MZ" or data[pe : pe + 4] != b"PE\0\0":
        raise DataError(f"key {key:#010x} does not give a PE file; wrong key or not sealed")
    log("sealed Mono assembly")


# --- pak footers -------------------------------------------------------------


def find_pak_fields(tail):
    """Position in `tail` of the masked index offset and size, or None."""
    at = tail.rfind(PAK_TAG)
    while at >= 0:
        if at >= 12 and tail[at - 8 : at - 4] == PAK_TAG:
            return at - 12
        at = tail.rfind(PAK_TAG, 0, at + 3)
    return None


def unmask_pak(tail, at, size):
    """The plain 16 bytes for the masked fields."""
    offset, _, length, _ = struct.unpack_from("<4I", tail, at)
    offset ^= PAK_XOR
    length ^= PAK_XOR
    if offset + length > size:
        raise DataError("the unmasked pak index lies outside the file")
    log("Unreal pak with a masked footer")
    log(f"  index: offset {offset:#x}, size {length:#x}")
    return struct.pack("<QQ", offset, length)


# --- command line ------------------------------------------------------------


def write_file(path, fill):
    """Write through a temporary file, so a failure leaves nothing half done."""
    temp = path.with_name(path.name + ".part")
    try:
        fill(temp)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
    log(f"wrote {path}")


def number(text):
    value = int(text, 0)
    if not 0 <= value <= 0xFFFFFFFF:
        raise argparse.ArgumentTypeError("not a 32-bit value")
    return value


def parse_args():
    parser = argparse.ArgumentParser(description="Decrypt game data sealed by Tencent ACE.")
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path, nargs="?", help="leave out to only check the input")
    parser.add_argument(
        "--key",
        type=number,
        help="32-bit runtime key from unpack.py; needed for Mono assemblies, otherwise measured",
    )
    return parser.parse_args()


def run(args):
    # A pak can be many gigabytes, so look at the ends before reading everything.
    size = args.input.stat().st_size
    tail_at = max(0, size - PAK_FOOTER)
    with args.input.open("rb") as f:
        head = f.read(4)
        f.seek(tail_at)
        tail = f.read()

    if head == SEAL_MAGIC and size >= SEAL_MIN:
        decrypt = decrypt_metadata
    elif (at := find_pak_fields(tail)) is not None:
        plain = unmask_pak(tail, at, size)

        def fill(path):
            shutil.copyfile(args.input, path)
            with path.open("r+b") as f:
                f.seek(tail_at + at)
                f.write(plain)

        if args.output:
            write_file(args.output, fill)
        return
    elif args.input.suffix.lower() == ".dll" and head[:2] != b"MZ":
        decrypt = decrypt_dll
    elif head == struct.pack("<I", IL2CPP_SANITY):
        # The runtime also leaves the records alone when it sees this (sub_12B714).
        raise DataError("this IL2CPP metadata is already plain, nothing to decrypt")
    else:
        raise DataError(f"not a sealed file (starts with {head.hex()})")

    data = bytearray(args.input.read_bytes())
    decrypt(data, args.key)
    if args.output:
        write_file(args.output, lambda path: path.write_bytes(data))


def main():
    try:
        run(parse_args())
    except (DataError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
