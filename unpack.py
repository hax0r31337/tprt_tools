#!/usr/bin/env python3
"""Static unpacker for arm64 libraries packed by Tencent ACE (libanort / libtprt).

  unpack.py game.apk out/                   unpack every packed library in the APK
  unpack.py game.apk                        check only, write nothing
  unpack.py base.apk out/                   split APKs: any one of them will do
  unpack.py splits/ out/                    or the directory that holds them
  unpack.py --key 0xCCAFC6DA game.apk out/  skip the key search
  unpack.py libUE4.so libUE4.unpacked.so    a single library also works

From an APK, libraries keep their path (out/lib/arm64-v8a/libUE4.so). They are
found by the packer's config block and compared with the packer's own list,
assets/__tpsinfo.t.p.sin or assets/__acsinfo.t.p.sin: magic, count, then
length-prefixed paths, all big-endian, each path XORed with "0123..XYZ".

Of split APKs, base.apk has that list and split_config.<abi>.apk the libraries, so
base.apk and every split_*.apk next to the input are read as one.

The packer appends a stub that DT_INIT points at. At load time the stub passes its
config to handlers in the runtime library (g_acf_array). This script does the same
work offline. Function addresses below are from libanort.so 3601/3602.

Sections (sub_31AF8, sub_1191DC)
  The config lists each scrambled section with the CRC32 of its plaintext, so a
  result is either exactly right or rejected. K is the 32-bit runtime key.

  under 1 MiB   every byte XORed with (K >> 16) & 0xFF, or 0x87 if that is zero
  1 MiB and up  "body" starts two pages after the page the section starts in
                before body         untouched
                body, 16 KiB        AES-128-CBC in 2 KiB blocks, same IV for each,
                                    key = the text "%08x%08x" % (K, K)
                mode 2, the rest    XOR
                mode 1, the rest    XOR on the first 16 KiB of every 64 KiB, and
                                    on all of the last partial 64 KiB. Those
                                    chunks are also shuffled in groups of eight,
                                    in the order given by the hex digits of
                                    segment_key in the runtime's own config

  K depends on values from the runtime's VM, so it is searched for. The XOR byte
  gives 8 bits. The other 24 are tried against the CRC, which takes seconds to
  minutes. Every library from one build shares K, so one search does a whole APK.

Everything else
  .rela.plt    symbol indices rotated by one, so imports have wrong names
  .dynsym      optionally, addresses byte-swapped and names off by one
  constructors DT_INIT_ARRAY removed; the stub calls them itself
  code patch   optionally, some original code is kept in the stub
"""

import argparse
import os
import re
import struct
import sys
import tempfile
import zipfile
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import numpy as np
from Crypto.Cipher import AES

PT_LOAD, PT_DYNAMIC = 1, 2
PF_X, PF_W = 1, 2
EM_AARCH64 = 183
SHT_DYNSYM = 11
STB_WEAK = 2

DT_NULL, DT_NEEDED, DT_PLTRELSZ = 0, 1, 2
DT_STRTAB, DT_SYMTAB, DT_RELA, DT_RELASZ = 5, 6, 7, 8
DT_INIT, DT_JMPREL, DT_INIT_ARRAY, DT_INIT_ARRAYSZ = 12, 23, 25, 27
DT_ANDROID_RELA, DT_ANDROID_RELASZ = 0x60000011, 0x60000012
R_AARCH64_RELATIVE = 1027

SYM = struct.Struct("<IBBHQQ")
RELA = struct.Struct("<QQq")
DYN = struct.Struct("<qQ")

RUNTIME_LIBS = ("libanort.so", "libtprt.so")
RUNTIME_TABLES = (b"g_acf_array", b"g_aco_array", b"g_tprt_pfn_array", b"g_tprt_ori_array")

# Stub config: magic, 8 records, a hash, the layout mode, other data, end marker.
CONFIG_OPEN = b"#U#I#N#F#P#A#F#\0"
CONFIG_CLOSE = b"*U*I*N*F*P*A*F*\0"
CONFIG_MAGIC = 0x12345678
CONFIG_RECORDS = 0x14
RECORD = struct.Struct("<16s4I")  # name, address, file offset, size, plaintext CRC32
RECORD_COUNT = 8
RECORD_STRIDES = {0x3F8: 48, 0x418: 52}  # by offset of the end marker; newer builds use 52
MODE_SHUFFLED, MODE_FLAT = 1, 2

# Runtime library config, for segment_key.
RUNTIME_CONFIG = b"Txy*#xP?@xxP6~C\0"
RUNTIME_SEGMENT_KEY = 0x60

# The packer's list of the libraries it packed, inside the APK.
PACKED_LISTS = ("assets/__tpsinfo.t.p.sin", "assets/__acsinfo.t.p.sin")
PACKED_LIST_MAGIC = 0x20150330
PACKED_LIST_KEY = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"

# The runtime restores original code from this block when the magic is set.
PATCH_BLOCK = re.compile(rb"OAE920BBZR0K91FU" + re.escape(struct.pack("<I", 0xE2031FAA)))

LARGE = 1 << 20
AES_SIZE, AES_BLOCK = 0x4000, 0x800
AES_IV = bytes(range(0x02, 0x12))
CHUNK, PERIOD, GROUP = 0x4000, 0x10000, 8


class UnpackError(Exception):
    pass


def log(text):
    print(text, flush=True)


# --- ELF ---------------------------------------------------------------------


@dataclass(frozen=True)
class Segment:
    type: int
    flags: int
    offset: int
    vaddr: int
    filesz: int
    memsz: int
    align: int


class Elf:
    def __init__(self, data):
        self.data = data
        if data[:6] != b"\x7fELF\x02\x01" or struct.unpack_from("<H", data, 18)[0] != EM_AARCH64:
            raise UnpackError("not a 64-bit little-endian ARM ELF file")
        phoff, self.shoff = struct.unpack_from("<QQ", data, 32)
        phentsize, phnum, self.shentsize, self.shnum = struct.unpack_from("<4H", data, 54)
        self.segments = []
        for i in range(phnum):
            kind, flags, off, vaddr, _, filesz, memsz, align = struct.unpack_from(
                "<IIQQQQQQ", data, phoff + i * phentsize
            )
            self.segments.append(Segment(kind, flags, off, vaddr, filesz, memsz, align))
        self.loads = [s for s in self.segments if s.type == PT_LOAD]

        self.dynamic_segment = next((s for s in self.segments if s.type == PT_DYNAMIC), None)
        if self.dynamic_segment is None:
            raise UnpackError("no dynamic segment")
        self.dynamic = []
        seg = self.dynamic_segment
        for at in range(seg.offset, seg.offset + seg.filesz, DYN.size):
            tag, value = DYN.unpack_from(data, at)
            if tag == DT_NULL:
                break
            self.dynamic.append((tag, value))

    def dyn(self, tag):
        return next((v for t, v in self.dynamic if t == tag), None)

    def segment_at(self, vaddr, size=1):
        for s in self.loads:
            if s.vaddr <= vaddr and vaddr + size <= s.vaddr + s.filesz:
                return s
        return None

    def offset(self, vaddr, size=1):
        seg = self.segment_at(vaddr, size)
        if seg is None:
            raise UnpackError(f"address {vaddr:#x} (+{size:#x}) is not in the file")
        return seg.offset + vaddr - seg.vaddr

    def string(self, index):
        start = self.offset(self.dyn(DT_STRTAB)) + index
        return bytes(self.data[start : self.data.index(b"\0", start)])

    def symbols(self):
        """[(file offset, fields)] for .dynsym. Only section headers give its size."""
        for i in range(self.shnum):
            at = self.shoff + i * self.shentsize
            kind, _, addr, off, size = struct.unpack_from("<IQQQQ", self.data, at + 4)
            if kind == SHT_DYNSYM and addr == self.dyn(DT_SYMTAB):
                return [(p, SYM.unpack_from(self.data, p)) for p in range(off, off + size, SYM.size)]
        raise UnpackError("no .dynsym section header")

    def write_dynamic(self, entries):
        seg = self.dynamic_segment
        blob = b"".join(DYN.pack(*e) for e in entries)
        if len(blob) + DYN.size > seg.filesz:
            raise UnpackError("no room left in .dynamic")
        self.data[seg.offset : seg.offset + seg.filesz] = blob.ljust(seg.filesz, b"\0")
        self.dynamic = list(entries)

    def stub_segments(self):
        """The packer's PT_LOADs: those after the first break in the PT_LOAD run."""
        out, started, broken = [], False, False
        for s in self.segments:
            if s.type != PT_LOAD:
                broken = started
            elif broken:
                out.append(s)
            else:
                started = True
        return out


def sleb128(raw):
    """Decode a whole buffer of SLEB128 values at once."""
    raw = np.frombuffer(raw, np.uint8)
    ends = np.flatnonzero(raw < 0x80)
    starts = np.concatenate(([0], ends[:-1] + 1))
    lengths = ends - starts + 1
    if lengths.max(initial=0) > 10:
        raise UnpackError("bad packed relocation table")
    values = np.zeros(len(ends), np.int64)
    for i in range(int(lengths.max(initial=0))):
        live = np.flatnonzero(lengths > i)
        values[live] |= (raw[starts[live] + i] & 0x7F).astype(np.int64) << (7 * i)
    negative = np.flatnonzero(((raw[ends] & 0x40) != 0) & (lengths < 10))
    values[negative] |= np.int64(-1) << (7 * lengths[negative])
    return values


def packed_relocations(raw, lo, hi):
    """Yield (address, info, addend) in [lo, hi) from an Android APS2 table."""
    if raw[:4] != b"APS2":
        raise UnpackError("unknown packed relocation format")
    v = sleb128(raw[4:])
    total, where, at, addend = int(v[0]), int(v[1]), 2, 0
    while total > 0:
        count, flags = int(v[at]), int(v[at + 1])
        at += 2
        by_info, by_offset, by_addend, has_addend = (flags & b for b in (1, 2, 4, 8))
        if count <= 0:
            raise UnpackError("bad packed relocation group")
        if by_offset:
            step = int(v[at])
            at += 1
        if by_info:
            info = int(v[at])
            at += 1
        if not has_addend:
            addend = 0
        elif by_addend:
            addend += int(v[at])
            at += 1
        columns = (not by_offset) + (not by_info) + bool(has_addend and not by_addend)
        table = v[at : at + count * columns].reshape(count, columns)
        at += count * columns

        col = 0
        if by_offset:
            places = where + step * np.arange(1, count + 1, dtype=np.int64)
        else:
            places = where + np.cumsum(table[:, 0])
            col = 1
        if not by_info:
            infos = table[:, col]
            col += 1
        if has_addend and not by_addend:
            addends = addend + np.cumsum(table[:, col])
            addend = int(addends[-1])
        else:
            addends = None
        for i in np.flatnonzero((places >= lo) & (places < hi)):
            yield (
                int(places[i]),
                info if by_info else int(infos[i]),
                addend if addends is None else int(addends[i]),
            )
        where = int(places[-1])
        total -= count


def relative_pointers(elf, lo, hi):
    """{address: target} for the relative relocations in [lo, hi)."""
    rows = []
    if elf.dyn(DT_RELA) is not None:
        size = elf.dyn(DT_RELASZ)
        at = elf.offset(elf.dyn(DT_RELA), size)
        rows += [r for r in RELA.iter_unpack(bytes(elf.data[at : at + size])) if lo <= r[0] < hi]
    if elf.dyn(DT_ANDROID_RELA) is not None:
        size = elf.dyn(DT_ANDROID_RELASZ)
        at = elf.offset(elf.dyn(DT_ANDROID_RELA), size)
        rows += packed_relocations(bytes(elf.data[at : at + size]), lo, hi)
    return {w: a for w, info, a in rows if info & 0xFFFFFFFF == R_AARCH64_RELATIVE}


# --- section decryption ------------------------------------------------------


@dataclass(frozen=True)
class Section:
    name: str
    addr: int
    offset: int
    size: int
    crc: int

    @property
    def large(self):
        return self.size >= LARGE

    @property
    def body(self):
        """Offset in the section of the AES window."""
        return 0x2000 - (self.addr & 0xFFF)

    def view(self, data):
        return np.frombuffer(data, np.uint8, self.size, self.offset)


def read_config(elf):
    """(sections, layout mode) from the stub's config block."""
    base = elf.data.find(CONFIG_OPEN)
    if base < 0:
        raise UnpackError("no packer config found; this file does not look packed")
    if struct.unpack_from("<I", elf.data, base + len(CONFIG_OPEN))[0] != CONFIG_MAGIC:
        raise UnpackError("unknown packer config format")
    length = elf.data.find(CONFIG_CLOSE, base) - base
    if length not in RECORD_STRIDES:
        raise UnpackError(f"unknown packer config length {length:#x}")
    stride = RECORD_STRIDES[length]
    sections = []
    for i in range(RECORD_COUNT):
        name, addr, off, size, crc = RECORD.unpack_from(
            elf.data, base + CONFIG_RECORDS + i * stride
        )
        if size == 0:
            break
        if elf.offset(addr, size) != off:
            raise UnpackError(f"config record {i} does not match the program headers")
        name = name.split(b"\0")[0].decode("ascii", "replace")
        sections.append(Section(name, addr, off, size, crc))
    mode_at = CONFIG_RECORDS + RECORD_COUNT * stride + 4
    mode = struct.unpack_from("<I", elf.data, base + mode_at)[0]
    if any(s.large for s in sections) and mode not in (MODE_SHUFFLED, MODE_FLAT):
        raise UnpackError(f"unknown layout mode {mode}")
    return sections, mode


def xor_byte(key):
    return (key >> 16) & 0xFF or 0x87


def chunk_order(segment_key):
    """order[i] is where in its group the chunk stored at position i belongs."""
    order = [(segment_key >> shift) & 0xF for shift in range(28, -4, -4)]
    if sorted(order) != list(range(GROUP)):
        raise UnpackError(f"segment key {segment_key:#010x} is not a permutation of 0..7")
    return order


def undo_xor(view, section, mode, value, order):
    """Undo everything except the AES window, in place."""
    if not section.large:
        view ^= value
        return
    if mode == MODE_FLAT:
        view[section.body + AES_SIZE :] ^= value
        return
    rest = view[section.body + PERIOD :]
    full = len(rest) // PERIOD
    chunks = [rest[i * PERIOD : i * PERIOD + CHUNK] for i in range(full)]
    for chunk in chunks:
        chunk ^= value
    rest[full * PERIOD :] ^= value
    for first in range(0, full - full % GROUP, GROUP):
        stored = [c.copy() for c in chunks[first : first + GROUP]]
        for i, place in enumerate(order):
            chunks[first + place][:] = stored[i]


def decrypt_window(window, key):
    """AES part of a large section: 2 KiB blocks, each starting from the same IV."""
    text = b"%08x%08x" % (key, key)
    return b"".join(
        AES.new(text, AES.MODE_CBC, AES_IV).decrypt(window[i : i + AES_BLOCK])
        for i in range(0, AES_SIZE, AES_BLOCK)
    )


def window_crc(view, body, wanted):
    """The CRC32 the plaintext window must have for the whole section to match.

    CRC32 is linear over GF(2). Changing the last four bytes of the window can
    reach any section CRC, so solve for the change that gives the wanted one.
    """
    head = zlib.crc32(view[:body])
    tail = view[body + AES_SIZE :]
    fill = bytes(AES_SIZE - 4)

    # Moving a CRC difference across the tail does not depend on the tail's bytes,
    # so zeros would do, but the real tail is needed once for the base value.
    base = zlib.crc32(tail, zlib.crc32(fill + bytes(4), head))
    shift = _zeros_operator(len(tail))
    pivots = {}
    for bit in range(32):
        patch = 1 << bit
        delta = zlib.crc32(struct.pack("<I", patch)) ^ zlib.crc32(bytes(4))
        delta = _apply(shift, delta)
        while delta:
            top = delta.bit_length()
            if top not in pivots:
                pivots[top] = delta, patch
                break
            delta ^= pivots[top][0]
            patch ^= pivots[top][1]
    need, patch = wanted ^ base, 0
    while need:
        row = pivots[need.bit_length()]
        need ^= row[0]
        patch ^= row[1]
    return zlib.crc32(fill + struct.pack("<I", patch))


def _apply(matrix, value):
    out = 0
    while value:
        low = value & -value
        out ^= matrix[low.bit_length() - 1]
        value ^= low
    return out


def _zeros_operator(length):
    """GF(2) matrix that carries a CRC32 difference across `length` bytes."""
    power = [0xEDB88320] + [1 << i for i in range(31)]  # one zero bit
    for _ in range(3):
        power = [_apply(power, c) for c in power]  # now one zero byte
    result = [1 << i for i in range(32)]
    while length:
        if length & 1:
            result = [_apply(power, c) for c in result]
        power = [_apply(power, c) for c in power]
        length >>= 1
    return result


def looks_random(blob):
    counts = np.bincount(np.frombuffer(blob, np.uint8), minlength=256)
    expected = len(blob) / 256
    return float(((counts - expected) ** 2).sum() / expected) < 500  # random data: about 255


def _search_part(window, target, value, high):
    """Try the 65536 keys with this top byte and XOR byte."""
    found = []
    middle = high << 24 | value << 16
    for low in range(1 << 16):
        key = middle | low
        plain = AES.new(b"%08x%08x" % (key, key), AES.MODE_CBC, AES_IV).decrypt(window)
        if zlib.crc32(plain) == target:
            found.append(key)
    return found


def search_key(window, target, value, jobs):
    """Find K from its XOR byte and the CRC32 the window must decrypt to."""
    # Decrypt all 16 KiB in one CBC call. That differs from the real layout only by
    # a fixed XOR where each 2 KiB block starts, which moves the CRC by a constant.
    fix = bytearray(AES_SIZE)
    for at in range(AES_BLOCK, AES_SIZE, AES_BLOCK):
        fix[at : at + 16] = bytes(a ^ b for a, b in zip(window[at - 16 : at], AES_IV))
    target ^= zlib.crc32(fix) ^ zlib.crc32(bytes(AES_SIZE))

    # An XOR byte of 0x87 can also mean that the key's own byte is zero.
    for byte in (value, 0) if value == 0x87 else (value,):
        with ProcessPoolExecutor(jobs) as pool:
            parts = [pool.submit(_search_part, window, target, byte, h) for h in range(256)]
            for part in as_completed(parts):
                for key in part.result():
                    # One wrong key in 256 searches fits a CRC32 by chance, but
                    # what it decrypts to is random.
                    if not looks_random(decrypt_window(window, key)):
                        pool.shutdown(cancel_futures=True)
                        return key
    return None


def find_xor_byte(data, sections, mode):
    """Exact from a small section's CRC, otherwise the most common byte.

    A wrong guess is harmless: no key can then match the CRC.
    """
    small = [s for s in sections if not s.large]
    if small:
        section = min(small, key=lambda s: s.size)
        view = section.view(data)
        for value in range(256):
            if zlib.crc32(view ^ np.uint8(value)) == section.crc:
                return value
        raise UnpackError(f"no XOR byte gives {section.name} its recorded CRC32")
    section = min(sections, key=lambda s: s.size)
    rest = section.view(data)[section.body + AES_SIZE :]
    if mode == MODE_SHUFFLED:
        rest = rest[PERIOD - AES_SIZE :]
        full = len(rest) // PERIOD
        parts = [rest[i * PERIOD : i * PERIOD + CHUNK] for i in range(full)]
        rest = np.concatenate([*parts, rest[full * PERIOD :]])
    return int(np.bincount(rest, minlength=256).argmax())


def decrypt_sections(data, sections, mode, key, order, jobs):
    """Decrypt every section in place, checking each CRC32. Returns K if known."""
    if key is not None:
        value = xor_byte(key)
    else:
        value = find_xor_byte(data, sections, mode)
        log(f"XOR byte {value:#04x}")

    for section in sorted(sections, key=lambda s: s.size):
        view = section.view(data)
        undo_xor(view, section, mode, value, order)
        if section.large:
            body = section.body
            window = view[body : body + AES_SIZE].tobytes()
            if key is None:
                log(f"searching for the key with {jobs} processes...")
                target = window_crc(view, body, section.crc)
                key = search_key(window, target, value, jobs)
                if key is None:
                    raise UnpackError(f"no key gives {section.name} its recorded CRC32")
                log(f"key {key:#010x} (the same for every library of this build)")
            view[body : body + AES_SIZE] = np.frombuffer(decrypt_window(window, key), np.uint8)
        crc = zlib.crc32(view)
        if crc != section.crc:
            raise UnpackError(
                f"{section.name}: CRC32 is {crc:08x}, expected {section.crc:08x}; wrong key?"
            )
        log(f"  {section.name:<9} {section.addr:#x} +{section.size:#x}  CRC32 {crc:08x} OK")
    return key


def find_chunk_order(args, siblings):
    """`siblings` yields (name, data) of runtime libraries found next to the input."""
    if args.segment_key is not None:
        return chunk_order(args.segment_key)
    if args.runtime:
        siblings = [(args.runtime, args.runtime.read_bytes())]
    for name, data in siblings:
        at = data.find(RUNTIME_CONFIG)
        if at < 0:
            raise UnpackError(f"{name}: no runtime config found")
        order = chunk_order(struct.unpack_from("<I", data, at + RUNTIME_SEGMENT_KEY)[0])
        log(f"chunk order {order} from {name}")
        return order
    raise UnpackError(
        "this file has shuffled chunks; pass --runtime with the libanort.so or "
        "libtprt.so of the same build, or --segment-key"
    )


# --- everything else the stub does -------------------------------------------


def marker_blocks(data, suffix):
    """Yield the contents of the stub's BB<tag>\\0 ... EE<tag>\\0 blocks."""
    for m in re.finditer(rb"BB([0-9A-Za-z]{0,24}" + suffix + rb")\0", data):
        end = data.find(b"EE" + m[1] + b"\0", m.end(), m.end() + 0x10000)
        if end >= 0:
            yield bytes(data[m.end() : end])


def restore_code(elf):
    """Put back code that the packer moved into the stub (sub_32AE4)."""
    m = PATCH_BLOCK.search(elf.data)
    if m is None:
        return
    half, half_at, code_at = struct.unpack_from("<3I", elf.data, m.start() + 44)
    size = struct.unpack_from("<I", elf.data, m.start() + 312)[0]
    if not 0 < size <= 256:
        raise UnpackError(f"bad code patch size {size}")
    code = elf.data[m.start() + 56 : m.start() + 56 + size]
    at = elf.offset(code_at, size)
    elf.data[at : at + size] = code
    struct.pack_into("<H", elf.data, elf.offset(half_at, 2), half & 0xFFFF)
    log(f"restored {size} bytes of code at {code_at:#x}")


def restore_symbols(elf):
    """Undo the .dynsym scrambling (sub_119238).

    The low seven address bytes are reversed and the top bit is set as a flag. No
    real address has that bit, so untouched tables are left alone.
    """
    fixed = 0
    for at, (name, info, other, shndx, value, size) in elf.symbols():
        if name and value >> 63:
            value = int.from_bytes((value & (1 << 56) - 1).to_bytes(7, "little"), "big")
            SYM.pack_into(elf.data, at, name + 1, info, other, shndx, value, size)
            fixed += 1
    log(f"symbols: {fixed} restored" if fixed else "symbols: not scrambled")


def restore_imports(elf):
    """Undo the rotation of symbol indices in .rela.plt (sub_33A54)."""
    if elf.dyn(DT_JMPREL) is None:
        log("imports: no PLT relocations")
        return
    count = elf.dyn(DT_PLTRELSZ) // RELA.size
    table = elf.offset(elf.dyn(DT_JMPREL), count * RELA.size)
    for body in marker_blocks(elf.data, b"IMP"):
        if len(body) < 20:
            continue
        rotated, symtab, jmprel, entries, pinned = struct.unpack_from("<5I", body)
        if (symtab, jmprel, entries) == (elf.dyn(DT_SYMTAB), elf.dyn(DT_JMPREL), count):
            break
    else:
        log("WARNING: imports: no matching stub record; names may be wrong")
        return
    if not rotated:
        log("imports: not rotated")
        return
    if 20 + 4 * pinned > len(body):
        raise UnpackError("bad import record in the stub")
    pins = set(struct.unpack_from(f"<{pinned}I", body, 20))

    # The packer's own symbols follow a nameless marker symbol and are not rotated.
    symbols = [s for _, s in elf.symbols()]
    names = [elf.string(s[0]) for s in symbols]
    end = next(
        (i for i, s in enumerate(symbols) if i and not s[3] and names[i] in (b"", b"xxxxXXXXxxxx")),
        len(symbols),
    )
    rows = []
    for at in range(table, table + count * RELA.size, RELA.size):
        where, info, _ = RELA.unpack_from(elf.data, at)
        index = info >> 32
        if 0 < index < end and not symbols[index][3] and where not in pins:
            rows.append((at + 8, index, info & 0xFFFFFFFF))
    if len(rows) != rotated:
        raise UnpackError(f"stub rotated {rotated} imports, but {len(rows)} were found")
    order = [index for _, index, _ in rows]
    for (at, _, kind), index in zip(rows, order[1:] + order[:1]):
        struct.pack_into("<Q", elf.data, at, index << 32 | kind)
    log(f"imports: {rotated} restored, {pinned} left as the packer left them")


def restore_constructors(elf):
    """Put DT_INIT_ARRAY back and drop the DT_INIT that runs the stub."""
    stub = elf.stub_segments()
    entries = [e for e in elf.dynamic if e[0] != DT_INIT]

    body = next(marker_blocks(elf.data, b"IAI"), b"")
    if elf.dyn(DT_INIT_ARRAY) is not None:
        log("constructors: DT_INIT_ARRAY is still present")
    elif len(body) < 8:
        log("WARNING: constructors: no stub record, DT_INIT_ARRAY not restored")
    else:
        addr, count = struct.unpack_from("<2I", body)
        if addr and count:
            pointers = relative_pointers(elf, addr, addr + 8 * count)
            targets = [elf.segment_at(t) for t in pointers.values()]
            code = sum(1 for s in targets if s and s.flags & PF_X and s not in stub)
            if elf.segment_at(addr, 8 * count) is None or not code:
                raise UnpackError(f"bad constructor array {addr:#x}, {count} entries")
            entries += [(DT_INIT_ARRAY, addr), (DT_INIT_ARRAYSZ, 8 * count)]
            log(f"constructors: {count} at {addr:#x}, {code} of them point to code")
        else:
            log("constructors: the library had none")
    elf.write_dynamic(entries)


def drop_runtime(elf):
    """Make the file loadable without the runtime library."""
    weak = 0
    for at, (name, info, *_) in elf.symbols():
        if name and elf.string(name) in RUNTIME_TABLES:
            elf.data[at + 4] = STB_WEAK << 4 | info & 0xF
            weak += 1
    keep = [
        (t, v)
        for t, v in elf.dynamic
        if t != DT_NEEDED or elf.string(v).decode("utf-8", "replace") not in RUNTIME_LIBS
    ]
    removed = len(elf.dynamic) - len(keep)
    elf.write_dynamic(keep)
    log(f"runtime: {removed} DT_NEEDED removed, {weak} symbols made weak")


def stub_elf(elf):
    """The stub's segments as an ELF file of their own, for a disassembler."""
    segments = elf.stub_segments()
    if not segments:
        raise UnpackError("no stub segments found")
    out = bytearray(64 + 56 * len(segments))
    out[:16] = b"\x7fELF\x02\x01\x01".ljust(16, b"\0")
    struct.pack_into(
        "<HHIQQQIHHHHHH", out, 16,
        3, EM_AARCH64, 1, elf.dyn(DT_INIT) or 0, 64, 0, 0, 64, 56, len(segments), 0, 0, 0,
    )  # fmt: skip
    for i, s in enumerate(segments):
        out += bytes((s.vaddr - len(out)) % max(s.align, 1))
        struct.pack_into(
            "<IIQQQQQQ", out, 64 + 56 * i,
            PT_LOAD, s.flags, len(out), s.vaddr, s.vaddr, s.filesz, s.memsz, s.align,
        )  # fmt: skip
        out += elf.data[s.offset : s.offset + s.filesz]
    return out


# --- APK ---------------------------------------------------------------------


def is_packed(data):
    at = data.find(CONFIG_OPEN)
    return at >= 0 and data.startswith(struct.pack("<I", CONFIG_MAGIC), at + len(CONFIG_OPEN))


def read_packed_list(data):
    """Archive paths of the libraries the packer says it packed."""
    if len(data) < 8 or struct.unpack_from(">I", data)[0] != PACKED_LIST_MAGIC:
        raise UnpackError("unknown format of the packer's library list")
    names, at = [], 8
    for _ in range(struct.unpack_from(">I", data, 4)[0]):
        size = int.from_bytes(data[at : at + 4], "big")
        raw = data[at + 4 : at + 4 + size]
        if at + 4 + size > len(data):
            raise UnpackError("the packer's library list is cut short")
        key = PACKED_LIST_KEY * (size // len(PACKED_LIST_KEY) + 1)
        names.append(bytes(a ^ b for a, b in zip(raw, key)).decode("utf-8", "replace"))
        at += 4 + size
    return names


def find_apks(path):
    """Every APK of the app that `path` belongs to, base.apk first."""
    if path.is_dir():
        found = list(path.glob("*.apk"))
        if not found:
            raise UnpackError(f"no APKs in {path}")
    elif path.name == "base.apk" or path.match("split_*.apk"):
        found = {path, *path.parent.glob("base.apk"), *path.parent.glob("split_*.apk")}
    else:
        found = [path]
    return sorted(found, key=lambda p: (p.name != "base.apk", p.name))


class Package:
    """One app's APKs, read as a single archive."""

    def __init__(self, paths):
        self.apks = [zipfile.ZipFile(p) for p in paths]
        self.entries = {}
        for apk in self.apks:
            for info in apk.infolist():
                apk_too, other = self.entries.setdefault(info.filename, (apk, info))
                if info.filename.endswith(".so") and other.CRC != info.CRC:
                    raise UnpackError(
                        f"{info.filename} differs between {apk_too.filename} and "
                        f"{apk.filename}; are these the same app?"
                    )

    def __enter__(self):
        return self

    def __exit__(self, *_):
        for apk in self.apks:
            apk.close()

    def __contains__(self, name):
        return name in self.entries

    def size(self, name):
        return self.entries[name][1].file_size

    def read(self, name):
        apk, info = self.entries[name]
        return apk.read(info)


def output_path(root, name):
    """Where an archive entry goes. Entry names are untrusted, so stay inside root."""
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or "\\" in name:
        raise UnpackError(f"unsafe path in the APK: {name}")
    return root / path


# --- command line ------------------------------------------------------------


def write_file(path, data):
    """Write through a temporary file, so a failure never leaves half a library."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.chmod(temp, 0o644)
        os.replace(temp, path)
    except BaseException:
        os.unlink(temp)
        raise
    log(f"wrote {path}")


def number(text):
    value = int(text, 0)
    if not 0 <= value < 1 << 32:
        raise argparse.ArgumentTypeError("must fit in 32 bits")
    return value


def parse_args():
    ap = argparse.ArgumentParser(description="Unpack arm64 libraries packed by Tencent ACE.")
    ap.add_argument("input", type=Path,
                    help="an APK, a directory of split APKs, or a single library")  # fmt: skip
    ap.add_argument("output", type=Path, nargs="?",
                    help="directory for an APK, file for a library; "
                         "omit to check without writing")  # fmt: skip
    ap.add_argument("--key", type=number, help="32-bit key; skips the search")
    ap.add_argument("--runtime", type=Path, metavar="LIB",
                    help="libanort.so or libtprt.so of the same build, only needed for "
                         "shuffled files (default: look next to the input)")  # fmt: skip
    ap.add_argument("--segment-key", type=number, help="chunk order, instead of --runtime")
    ap.add_argument("--drop-runtime", action="store_true",
                    help="also remove the dependency on the runtime library")  # fmt: skip
    ap.add_argument("--dump-stub", type=Path, metavar="FILE",
                    help="save the stub as an ELF file (single library only)")  # fmt: skip
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 1) - 2),
                    help="processes for the key search (default: %(default)s)")  # fmt: skip
    args = ap.parse_args()
    for out in (args.output, args.dump_stub):
        if out and out.exists() and args.input.exists() and out.samefile(args.input):
            ap.error("refusing to overwrite the input")
    return args


def unpack(args, name, data, key, siblings):
    """Unpack one library in place. Returns the key if it is known by then."""
    elf = Elf(data)
    sections, mode = read_config(elf)
    init = elf.dyn(DT_INIT)
    if init is None or not any(s.vaddr <= init < s.vaddr + s.memsz for s in elf.stub_segments()):
        raise UnpackError("DT_INIT does not point into the stub; already unpacked?")
    if args.dump_stub:
        write_file(args.dump_stub, stub_elf(elf))

    log(f"{name}: {len(sections)} scrambled sections, mode {mode}")
    if sections:
        shuffled = mode == MODE_SHUFFLED and any(s.large for s in sections)
        order = find_chunk_order(args, siblings) if shuffled else None
        key = decrypt_sections(elf.data, sections, mode, key, order, args.jobs)
    restore_code(elf)
    restore_symbols(elf)
    restore_imports(elf)
    restore_constructors(elf)
    if args.drop_runtime:
        drop_runtime(elf)
    return key


def run_library(args):
    data = bytearray(args.input.read_bytes())
    paths = [args.input.parent / n for n in RUNTIME_LIBS]
    siblings = ((p, p.read_bytes()) for p in paths if p.exists())
    unpack(args, args.input, data, args.key, siblings)
    if args.output:
        write_file(args.output, data)


def run_apk(args):
    if args.dump_stub:
        raise UnpackError("--dump-stub needs a single library, not an APK")
    if args.output and args.output.exists() and not args.output.is_dir():
        raise UnpackError(f"{args.output} is not a directory")

    apks = find_apks(args.input)
    if len(apks) > 1:
        log("reading as one app: " + ", ".join(p.name for p in apks))

    key, done, failed, skipped = args.key, [], [], []
    with Package(apks) as app:
        lists = [p for p in PACKED_LISTS if p in app]
        if not lists:
            log("no packer list found; relying on the libraries alone")
        listed = [n for p in lists for n in read_packed_list(app.read(p))]
        libraries = [n for n in app.entries if n.endswith(".so") or n in listed]
        folders = {PurePosixPath(n).parent for n in libraries}
        # Smallest first: the key search is the same work, but starts sooner.
        for name in sorted(libraries, key=app.size):
            data = app.read(name)
            if not is_packed(data):
                continue
            if data[:5] == b"\x7fELF\x01":
                log(f"\nskipped {name}: 32-bit libraries are not supported")
                skipped.append(name)
                continue
            data = bytearray(data)
            log("")
            paths = [str(PurePosixPath(name).with_name(n)) for n in RUNTIME_LIBS]
            siblings = ((p, app.read(p)) for p in paths if p in app)
            try:
                target = output_path(args.output, name) if args.output else None
                key = unpack(args, name, data, key, siblings)
            except UnpackError as e:
                log(f"FAILED {name}: {e}")
                failed.append(name)
                continue
            if target:
                write_file(target, data)
            done.append(name)

    if not done and not failed:
        hint = ""
        if any(n.endswith(".apk") for n in app.entries):
            hint = "; it holds other APKs, extract those first"
        elif listed:
            hint = "; the packer lists " + ", ".join(listed) + ", is a split missing?"
        raise UnpackError(f"no packed 64-bit libraries in {args.input}{hint}")
    log("")
    for name in listed:
        if name in done or name in failed or name in skipped:
            continue
        if PurePosixPath(name).parent in folders:
            log(f"WARNING: the packer lists {name}, but no packed library was found there")
        else:
            log(f"not here: {name} is on the packer's list, but its split is not present")
    log(f"{len(done)} unpacked, {len(failed)} failed" + (f", key {key:#010x}" if key else ""))
    if failed:
        raise UnpackError("could not unpack " + ", ".join(failed))


def run(args):
    if args.input.is_dir():
        run_apk(args)
    else:
        with args.input.open("rb") as f:
            is_library = f.read(4) == b"\x7fELF"
        run_library(args) if is_library else run_apk(args)
    if not args.output:
        log("no output path given, nothing written")


def main():
    args = parse_args()
    try:
        run(args)
    except (UnpackError, OSError, zipfile.BadZipFile) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
