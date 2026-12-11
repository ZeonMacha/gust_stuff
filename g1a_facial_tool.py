#!/usr/bin/env python3
"""
Unpacker / repacker for Gust .g1a facial morph-weight animation files (anim_type == 0x0410).

Unpack:
  g1a_facial_tool.py <file.g1a>
    - Writes <stem>.facial.json with target IDs and cubic Hermite spline segments

Repack:
  g1a_facial_tool.py <file.facial.json> [-o out.g1a]
    - Rebuilds the binary .g1a file with exact 16-byte block framing
"""

import argparse
import glob
import json
import os
import struct
import sys


def align16(val: int) -> int:
    return (val + 15) & ~15


def is_facial_g1a(g1a_path: str) -> bool:
    with open(g1a_path, "rb") as rf:
        hdr = rf.read(14)
    if len(hdr) < 14:
        return False
    if hdr[:4] == b"G1A_":
        return struct.unpack(">H", hdr[12:14])[0] == 0x0410
    if hdr[:4] == b"_A1G":
        return struct.unpack("<H", hdr[12:14])[0] == 0x0410
    return False


def unpack_facial_g1a(g1a_path: str, overwrite: bool = True) -> str | None:
    g1a_abs = os.path.abspath(g1a_path)
    out_path = os.path.splitext(g1a_abs)[0] + ".facial.json"
    if os.path.exists(out_path) and not overwrite:
        if sys.stdin and sys.stdin.isatty():
            if str(input(os.path.basename(out_path) + " exists! Overwrite? (y/N) ")).lower()[0:1] != "y":
                return None
        else:
            return None

    raw = open(g1a_abs, "rb").read()
    magic = raw[:4]
    if magic == b"G1A_":
        e = ">"
        big_endian = True
    elif magic == b"_A1G":
        e = "<"
        big_endian = False
    else:
        raise RuntimeError(f"Not a G1A file: {g1a_abs} (magic={magic!r})")

    version = raw[4:8].decode("ascii")
    _, atype, u1, alen, _ = struct.unpack(e + "IHHfI", raw[8:24])
    if atype != 0x0410:
        raise RuntimeError(
            f"{os.path.basename(g1a_abs)} has anim_type=0x{atype:04x} (expected 0x0410 facial morph animation)"
        )
    unk2 = list(struct.unpack(e + "6I", raw[24:48]))
    bcnt, bmax = struct.unpack(e + "2H", raw[48:52])

    targets = []
    for i in range(bcnt):
        bid, roff = struct.unpack(e + "2I", raw[52 + i * 8 : 60 + i * 8])
        pos = 48 + roff * 16
        op, kfc, kfo, pad4 = struct.unpack(e + "4I", raw[pos : pos + 16])
        dpos = pos + kfo * 16
        coeffs = [
            list(struct.unpack(e + "4f", raw[dpos + 16 * k : dpos + 16 * (k + 1)]))
            for k in range(kfc)
        ]
        times = list(struct.unpack(e + f"{kfc}f", raw[dpos + 16 * kfc : dpos + 20 * kfc]))
        segments = [{"end_time": times[k], "coeffs": coeffs[k]} for k in range(kfc)]
        targets.append(
            {
                "target_id": bid,
                "opcode": op,
                "pad": pad4,
                "segments": segments,
            }
        )

    out_obj = {
        "name": os.path.basename(g1a_abs),
        "magic": magic.decode("ascii"),
        "version": version,
        "big_endian": big_endian,
        "anim_type": atype,
        "unk1": u1,
        "duration": alen,
        "unk2": unk2,
        "max_target_id": bmax,
        "targets": targets,
    }
    with open(out_path, "w", encoding="utf-8") as wf:
        json.dump(out_obj, wf, indent=4)
    return out_path


def repack_facial_g1a(json_path: str, out_path: str | None = None) -> str:
    j_abs = os.path.abspath(json_path)
    doc = json.load(open(j_abs, "r", encoding="utf-8"))
    e = ">" if doc["big_endian"] else "<"
    if out_path is None:
        out_path = os.path.join(os.path.dirname(j_abs), doc["name"])
    else:
        out_path = os.path.abspath(out_path)

    targets = doc["targets"]
    bcnt = len(targets)
    toc_end = align16(4 + 8 * bcnt)
    hdrs_start = 48 + toc_end
    data_start = hdrs_start + 16 * bcnt

    toc_buf = bytearray(struct.pack(e + "2H", bcnt, doc["max_target_id"]))
    hdrs_buf = bytearray()
    data_buf = bytearray()

    for idx, tgt in enumerate(targets):
        t_hdr_off = hdrs_start + 16 * idx
        toc_buf.extend(struct.pack(e + "2I", tgt["target_id"], (t_hdr_off - 48) // 16))
        cur_data_abs = data_start + len(data_buf)
        kfo_p = (cur_data_abs - t_hdr_off) // 16
        segs = tgt["segments"]
        hdrs_buf.extend(struct.pack(e + "4I", tgt["opcode"], len(segs), kfo_p, tgt["pad"]))
        for seg in segs:
            hdr_c = seg["coeffs"]
            data_buf.extend(struct.pack(e + "4f", *hdr_c))
        times = [seg["end_time"] for seg in segs]
        data_buf.extend(struct.pack(e + f"{len(times)}f", *times))
        while len(data_buf) % 16 != 0:
            data_buf.append(0)

    while len(toc_buf) % 16 != 0:
        toc_buf.append(0)

    total_bytes = 48 + len(toc_buf) + len(hdrs_buf) + len(data_buf)
    re_hdr = (
        doc["magic"].encode("ascii")
        + doc["version"].encode("ascii")
        + struct.pack(
            e + "IHHfI6I",
            total_bytes // 16,
            doc["anim_type"],
            doc["unk1"],
            doc["duration"],
            data_start // 16,
            *doc["unk2"],
        )
    )

    with open(out_path, "wb") as wf:
        wf.write(re_hdr)
        wf.write(toc_buf)
        wf.write(hdrs_buf)
        wf.write(data_buf)
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Unpack or repack Gust facial morph-weight .g1a (0x0410) files.")
    parser.add_argument(
        "target",
        nargs="?",
        default=None,
        help="Path to a facial .g1a file (unpack) or .facial.json (repack); omit to unpack all facial *.g1a in script directory",
    )
    parser.add_argument("-o", "--output", default=None, help="Output .g1a path when repacking")
    args = parser.parse_args()

    if args.target is None:
        if getattr(sys, "frozen", False):
            os.chdir(os.path.dirname(sys.executable))
        else:
            os.chdir(os.path.abspath(os.path.dirname(__file__)))
        for g1a_file in sorted(glob.glob("*.g1a")):
            if is_facial_g1a(g1a_file):
                out = unpack_facial_g1a(g1a_file, overwrite=True)
                if out:
                    print(f"Unpacked {out}")
        return 0

    if args.target.endswith(".json"):
        out = repack_facial_g1a(args.target, args.output)
        print(f"Repacked {out}")
    else:
        out = unpack_facial_g1a(args.target, overwrite=True)
        if out:
            print(f"Unpacked {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
