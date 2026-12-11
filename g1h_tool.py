#!/usr/bin/env python3
"""
Unpacker / repacker for Gust PS3/PC .g1h (G1H_0020 / _H1G) morph target containers.

Unpack:
  g1h_tool.py <file.g1h>
    - Extracts embedded G1M morph targets and manifest into <stem>_g1h/
    - Exports Blender/3DMigoto-compatible morphed meshes into <stem>_g1h/meshes/
      (paired with sibling <stem>/<mesh_id>.{fmt,ib,vb} from g1m_export_meshes.py)
    - Exports <stem>_morphs.glb (glTF 2.0 with named Shape Keys / Morph Targets)

Repack:
  g1h_tool.py <dir_g1h> [-o out.g1h]
    - Rebuilds <stem>.g1h from <stem>_g1h/g1h.json and embedded .g1m files
    - Automatically applies any sculpt edits made to meshes/*.vb0 or meshes/*.vb
"""

import argparse
import glob
import json
import os
import re
import shutil
import struct
import sys

import numpy as np


def align16(val: int) -> int:
    return (val + 15) & ~15


def parse_fmt(fmt_path: str) -> dict:
    """Parse a 3DMigoto .fmt file for stride, index format, and element offsets."""
    text = open(fmt_path, "r", encoding="utf-8", errors="replace").read()
    stride_m = re.search(r"^\s*stride:\s*(\d+)", text, re.MULTILINE)
    fmt_m = re.search(r"^\s*format:\s*(\S+)", text, re.MULTILINE)
    stride = int(stride_m.group(1)) if stride_m else 0
    ib_format = fmt_m.group(1) if fmt_m else "DXGI_FORMAT_R16_UINT"

    elements = {}
    cur_sem = None
    cur_off = None
    cur_fmt = None
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("element["):
            if cur_sem is not None:
                elements[cur_sem] = (cur_off, cur_fmt)
            cur_sem = None
            cur_off = None
            cur_fmt = None
        elif s.startswith("SemanticName:"):
            cur_sem = s.split(":", 1)[1].strip()
        elif s.startswith("Format:"):
            cur_fmt = s.split(":", 1)[1].strip()
        elif s.startswith("AlignedByteOffset:"):
            cur_off = int(s.split(":", 1)[1].strip())
    if cur_sem is not None:
        elements[cur_sem] = (cur_off, cur_fmt)
    return {"stride": stride, "ib_format": ib_format, "elements": elements}


def find_g1mg_vb(g1m_bytes: bytes, endian: str) -> tuple[int, int, int, int]:
    """Locate (g1mg_offset, vb_data_offset, stride, vertex_count) in an embedded G1M."""
    gpos = g1m_bytes.find(b"G1MG")
    if gpos < 0:
        gpos = g1m_bytes.find(b"GM1G")
    if gpos < 0:
        raise RuntimeError("Missing G1MG/GM1G section in morph G1M")
    scnt = struct.unpack(endian + "I", g1m_bytes[gpos + 44 : gpos + 48])[0]
    sp = gpos + 48
    for _ in range(scnt):
        stype, ssz, cnt = struct.unpack(endian + "III", g1m_bytes[sp : sp + 12])
        if stype == 0x00010004:
            if cnt < 1:
                raise RuntimeError("Empty VERTEX_BUFFERS section in morph G1M")
            _, stride, vcnt, _ = struct.unpack(endian + "IIII", g1m_bytes[sp + 12 : sp + 28])
            return gpos, sp + 28, stride, vcnt
        sp += ssz
    raise RuntimeError("Missing VERTEX_BUFFERS section in morph G1M")


def write_migoto_fmt(fmt_path: str, ib_format: str) -> None:
    content = (
        "stride: 24\n"
        "topology: trianglelist\n"
        f"format: {ib_format}\n"
        "element[0]:\n"
        "  SemanticName: POSITION\n"
        "  SemanticIndex: 0\n"
        "  Format: R32G32B32_FLOAT\n"
        "  InputSlot: 0\n"
        "  AlignedByteOffset: 0\n"
        "  InputSlotClass: per-vertex\n"
        "  InstanceDataStepRate: 0\n"
        "element[1]:\n"
        "  SemanticName: NORMAL\n"
        "  SemanticIndex: 0\n"
        "  Format: R32G32B32_FLOAT\n"
        "  InputSlot: 0\n"
        "  AlignedByteOffset: 12\n"
        "  InputSlotClass: per-vertex\n"
        "  InstanceDataStepRate: 0\n"
    )
    with open(fmt_path, "w", encoding="utf-8", newline="\n") as wf:
        wf.write(content)


def build_morphs_glb(glb_path: str, group_records: list[dict]) -> None:
    """Write a glTF 2.0 .glb containing base facial submeshes and attached Morph Targets."""
    gltf = {
        "asset": {"version": "2.0", "generator": "gust_stuff g1h_tool.py"},
        "scene": 0,
        "scenes": [{"nodes": []}],
        "nodes": [],
        "meshes": [],
        "accessors": [],
        "bufferViews": [],
        "buffers": [],
    }
    blob = bytearray()

    def append_view(raw_bytes: bytes, target: int | None = None) -> int:
        while len(blob) % 4 != 0:
            blob.append(0)
        view_idx = len(gltf["bufferViews"])
        view = {
            "buffer": 0,
            "byteOffset": len(blob),
            "byteLength": len(raw_bytes),
        }
        if target is not None:
            view["target"] = target
        gltf["bufferViews"].append(view)
        blob.extend(raw_bytes)
        return view_idx

    for rec in group_records:
        pos = np.asarray(rec["base_pos"], dtype="<f4")
        nrm = np.asarray(rec["base_nrm"], dtype="<f4")
        idx = np.asarray(rec["indices"], dtype=rec["idx_dtype"])
        deltas = [np.asarray(d, dtype="<f4") for d in rec["deltas"]]
        target_names = rec["target_names"]

        pos_view = append_view(pos.tobytes(), 34962)
        pos_acc = len(gltf["accessors"])
        gltf["accessors"].append(
            {
                "bufferView": pos_view,
                "componentType": 5126,
                "count": int(len(pos)),
                "type": "VEC3",
                "min": [float(x) for x in pos.min(axis=0)],
                "max": [float(x) for x in pos.max(axis=0)],
            }
        )

        nrm_view = append_view(nrm.tobytes(), 34962)
        nrm_acc = len(gltf["accessors"])
        gltf["accessors"].append(
            {
                "bufferView": nrm_view,
                "componentType": 5126,
                "count": int(len(nrm)),
                "type": "VEC3",
            }
        )

        idx_view = append_view(idx.tobytes(), 34963)
        idx_acc = len(gltf["accessors"])
        gltf["accessors"].append(
            {
                "bufferView": idx_view,
                "componentType": 5123 if rec["idx_dtype"] == "<u2" else 5125,
                "count": int(len(idx)),
                "type": "SCALAR",
            }
        )

        morph_targets = []
        for d in deltas:
            d_view = append_view(d.tobytes(), 34962)
            d_acc = len(gltf["accessors"])
            gltf["accessors"].append(
                {
                    "bufferView": d_view,
                    "componentType": 5126,
                    "count": int(len(d)),
                    "type": "VEC3",
                    "min": [float(x) for x in d.min(axis=0)],
                    "max": [float(x) for x in d.max(axis=0)],
                }
            )
            morph_targets.append({"POSITION": d_acc})

        mesh_idx = len(gltf["meshes"])
        mesh_obj = {
            "name": f"submesh_{rec['mesh_index']}",
            "primitives": [
                {
                    "attributes": {"POSITION": pos_acc, "NORMAL": nrm_acc},
                    "indices": idx_acc,
                    "mode": 4,
                    "targets": morph_targets,
                }
            ],
            "weights": [0.0] * len(morph_targets),
            "extras": {"targetNames": target_names},
        }
        gltf["meshes"].append(mesh_obj)

        node_idx = len(gltf["nodes"])
        gltf["nodes"].append({"name": f"submesh_{rec['mesh_index']}", "mesh": mesh_idx})
        gltf["scenes"][0]["nodes"].append(node_idx)

    while len(blob) % 4 != 0:
        blob.append(0)
    gltf["buffers"].append({"byteLength": len(blob)})

    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    while len(json_bytes) % 4 != 0:
        json_bytes += b" "

    total_len = 12 + 8 + len(json_bytes) + 8 + len(blob)
    with open(glb_path, "wb") as wf:
        wf.write(struct.pack("<III", 0x46546C67, 2, total_len))
        wf.write(struct.pack("<II", len(json_bytes), 0x4E4F534A))
        wf.write(json_bytes)
        wf.write(struct.pack("<II", len(blob), 0x004E4942))
        wf.write(blob)


def load_base_submesh(base_dir: str, mesh_index: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, str, str]:
    """Load base submesh (pos, normal, indices, ib_bytes_path, ib_format) from <stem>/<mid>.{fmt,vb,ib}."""
    fmt_p = os.path.join(base_dir, f"{mesh_index}.fmt")
    vb_p = os.path.join(base_dir, f"{mesh_index}.vb")
    ib_p = os.path.join(base_dir, f"{mesh_index}.ib")
    fmt = parse_fmt(fmt_p)
    stride = fmt["stride"]
    pos_off, _ = fmt["elements"]["POSITION"]
    nrm_off, _ = fmt["elements"]["NORMAL"]
    vb_raw = open(vb_p, "rb").read()
    vcnt = len(vb_raw) // stride
    vb_u8 = np.frombuffer(vb_raw, dtype=np.uint8).reshape(vcnt, stride)
    base_pos = vb_u8[:, pos_off : pos_off + 12].view("<f4").copy()
    base_nrm = vb_u8[:, nrm_off : nrm_off + 12].view("<f4").copy()
    ib_raw = open(ib_p, "rb").read()
    idx_dtype = "<u2" if "R16_UINT" in fmt["ib_format"] else "<u4"
    indices = np.frombuffer(ib_raw, dtype=idx_dtype).copy()
    return base_pos, base_nrm, indices, ib_p, fmt["ib_format"]


def unpack_g1h(g1h_path: str, overwrite: bool = True, write_glb: bool = True) -> str:
    g1h_abs = os.path.abspath(g1h_path)
    parent_dir = os.path.dirname(g1h_abs)
    stem = os.path.splitext(os.path.basename(g1h_abs))[0]
    out_dir = os.path.join(parent_dir, f"{stem}_g1h")
    base_mesh_dir = os.path.join(parent_dir, stem)

    raw = open(g1h_abs, "rb").read()
    magic = raw[:4]
    if magic == b"G1H_":
        e = ">"
        big_endian = True
    elif magic == b"_H1G":
        e = "<"
        big_endian = False
    else:
        raise RuntimeError(f"Not a G1H file: {g1h_abs} (magic={magic!r})")

    version = raw[4:8].decode("ascii")
    tot_sz, hdr_sz, ngroups = struct.unpack(e + "IHH", raw[8:16])
    goffs = struct.unpack(e + f"{ngroups}I", raw[hdr_sz : hdr_sz + 4 * ngroups])

    if os.path.exists(out_dir) and not overwrite:
        raise FileExistsError(f"Output directory exists: {out_dir}")
    os.makedirs(out_dir, exist_ok=True)
    meshes_dir = os.path.join(out_dir, "meshes")
    has_base_meshes = os.path.isdir(base_mesh_dir)
    if has_base_meshes:
        os.makedirs(meshes_dir, exist_ok=True)

    manifest = {
        "name": os.path.basename(g1h_abs),
        "magic": magic.decode("ascii"),
        "version": version,
        "big_endian": big_endian,
        "header_size": hdr_sz,
        "groups": [],
    }
    glb_groups = []

    for gi, go in enumerate(goffs):
        gmag = raw[go : go + 4].decode("ascii")
        gver = raw[go + 4 : go + 8].decode("ascii")
        gsz, ghsz, mesh_idx, ntargets, flags = struct.unpack(e + "IHHHH", raw[go + 8 : go + 20])
        toffs = struct.unpack(e + f"{ntargets}I", raw[go + ghsz : go + ghsz + 4 * ntargets])

        group_entry = {
            "group_index": gi,
            "magic": gmag,
            "version": gver,
            "header_size": ghsz,
            "mesh_index": mesh_idx,
            "flags": flags,
            "targets": [],
        }

        base_loaded = None
        if has_base_meshes and os.path.exists(os.path.join(base_mesh_dir, f"{mesh_idx}.fmt")):
            base_loaded = load_base_submesh(base_mesh_dir, mesh_idx)
            base_pos, base_nrm, indices, ib_p, ib_format = base_loaded
            group_deltas = []
            group_target_names = []

        for ti, to in enumerate(toffs):
            ao = go + to
            msz = struct.unpack(e + "I", raw[ao + 8 : ao + 12])[0]
            mbytes = raw[ao : ao + msz]
            t_stem = f"g{gi}_m{mesh_idx}_t{ti:02d}"
            t_fname = f"{t_stem}.g1m"
            with open(os.path.join(out_dir, t_fname), "wb") as wf:
                wf.write(mbytes)
            group_entry["targets"].append(t_fname)

            if base_loaded is not None:
                _, vb_off, m_stride, m_vcnt = find_g1mg_vb(mbytes, e)
                if m_stride != 12 or m_vcnt != len(base_pos):
                    raise RuntimeError(
                        f"Morph target {t_fname} vertex mismatch: stride={m_stride}, "
                        f"morph_vcnt={m_vcnt}, base_vcnt={len(base_pos)}"
                    )
                delta = np.frombuffer(
                    mbytes[vb_off : vb_off + m_vcnt * 12], dtype=e + "f4"
                ).reshape(m_vcnt, 3).astype("<f4")
                morphed_pos = (base_pos + delta).astype("<f4")
                out_vb = np.empty((m_vcnt, 6), dtype="<f4")
                out_vb[:, 0:3] = morphed_pos
                out_vb[:, 3:6] = base_nrm
                with open(os.path.join(meshes_dir, f"{t_stem}.vb"), "wb") as wf:
                    wf.write(out_vb.tobytes())
                shutil.copy2(ib_p, os.path.join(meshes_dir, f"{t_stem}.ib"))
                write_migoto_fmt(os.path.join(meshes_dir, f"{t_stem}.fmt"), ib_format)
                group_deltas.append(delta)
                group_target_names.append(t_stem)

        manifest["groups"].append(group_entry)
        if base_loaded is not None and len(group_deltas) > 0:
            glb_groups.append(
                {
                    "mesh_index": mesh_idx,
                    "base_pos": base_pos,
                    "base_nrm": base_nrm,
                    "indices": indices,
                    "idx_dtype": "<u2" if "R16_UINT" in ib_format else "<u4",
                    "deltas": group_deltas,
                    "target_names": group_target_names,
                }
            )

    with open(os.path.join(out_dir, "g1h.json"), "w", encoding="utf-8") as wf:
        json.dump(manifest, wf, indent=4)

    if write_glb and len(glb_groups) > 0:
        glb_path = os.path.join(parent_dir, f"{stem}_morphs.glb")
        build_morphs_glb(glb_path, glb_groups)

    return out_dir


def repack_g1h(g1h_dir: str, out_path: str | None = None) -> str:
    dir_abs = os.path.abspath(g1h_dir)
    manifest = json.load(open(os.path.join(dir_abs, "g1h.json"), "r", encoding="utf-8"))
    e = ">" if manifest["big_endian"] else "<"
    parent_dir = os.path.dirname(dir_abs)
    if out_path is None:
        out_path = os.path.join(parent_dir, manifest["name"])
    else:
        out_path = os.path.abspath(out_path)

    stem_name = os.path.splitext(manifest["name"])[0]
    base_mesh_dir = os.path.join(parent_dir, stem_name)
    meshes_dir = os.path.join(dir_abs, "meshes")

    group_blobs = []
    for grp in manifest["groups"]:
        mesh_idx = grp["mesh_index"]
        base_pos = None
        if os.path.isdir(base_mesh_dir) and os.path.exists(os.path.join(base_mesh_dir, f"{mesh_idx}.fmt")):
            base_pos, _, _, _, _ = load_base_submesh(base_mesh_dir, mesh_idx)

        target_blobs = []
        for t_fname in grp["targets"]:
            mbytes = bytearray(open(os.path.join(dir_abs, t_fname), "rb").read())
            t_stem = os.path.splitext(t_fname)[0]
            edited_vb = None
            for cand in [f"{t_stem}.vb0", f"{t_stem}.vb"]:
                p = os.path.join(meshes_dir, cand)
                if os.path.exists(p):
                    edited_vb = p
                    break
            if edited_vb is not None and base_pos is not None:
                fmt_p = os.path.join(meshes_dir, f"{t_stem}.fmt")
                if os.path.exists(fmt_p):
                    efmt = parse_fmt(fmt_p)
                    estride = efmt["stride"]
                    epos_off, _ = efmt["elements"]["POSITION"]
                else:
                    estride = 24
                    epos_off = 0
                raw_evb = open(edited_vb, "rb").read()
                evcnt = len(raw_evb) // estride
                edited_pos = (
                    np.frombuffer(raw_evb, dtype=np.uint8)
                    .reshape(evcnt, estride)[:, epos_off : epos_off + 12]
                    .view("<f4")
                )
                gpos, vb_off, m_stride, m_vcnt = find_g1mg_vb(mbytes, e)
                if evcnt == m_vcnt and m_stride == 12:
                    orig_delta = np.frombuffer(
                        mbytes[vb_off : vb_off + m_vcnt * 12], dtype=e + "f4"
                    ).reshape(m_vcnt, 3).astype("<f4")
                    new_delta = (edited_pos - base_pos).astype("<f4")
                    if float(np.max(np.abs(new_delta - orig_delta))) > 1e-6:
                        mbytes[vb_off : vb_off + m_vcnt * 12] = new_delta.astype(e + "f4").tobytes()
                        bmin = new_delta.min(axis=0)
                        bmax = new_delta.max(axis=0)
                        mbytes[gpos + 20 : gpos + 44] = struct.pack(
                            e + "6f",
                            float(bmin[0]),
                            float(bmin[1]),
                            float(bmin[2]),
                            float(bmax[0]),
                            float(bmax[1]),
                            float(bmax[2]),
                        )
            target_blobs.append(bytes(mbytes))

        ghsz = grp["header_size"]
        nt = len(target_blobs)
        cur_rel = ghsz + 4 * nt
        toffs = []
        for tb in target_blobs:
            toffs.append(cur_rel)
            cur_rel += len(tb)
        gsz = cur_rel
        gbuf = bytearray()
        gbuf.extend(grp["magic"].encode("ascii"))
        gbuf.extend(grp["version"].encode("ascii"))
        gbuf.extend(struct.pack(e + "IHHHH", gsz, ghsz, mesh_idx, nt, grp["flags"]))
        if len(gbuf) < ghsz:
            gbuf.extend(b"\x00" * (ghsz - len(gbuf)))
        gbuf.extend(struct.pack(e + f"{nt}I", *toffs))
        for tb in target_blobs:
            gbuf.extend(tb)
        group_blobs.append(bytes(gbuf))

    hdr_sz = manifest["header_size"]
    ng = len(group_blobs)
    cur_off = align16(hdr_sz + 4 * ng)
    goffs = []
    for gb in group_blobs:
        goffs.append(cur_off)
        cur_off = align16(cur_off + len(gb))
    tot_sz = cur_off

    out = bytearray()
    out.extend(manifest["magic"].encode("ascii"))
    out.extend(manifest["version"].encode("ascii"))
    out.extend(struct.pack(e + "IHH", tot_sz, hdr_sz, ng))
    if len(out) < hdr_sz:
        out.extend(b"\x00" * (hdr_sz - len(out)))
    out.extend(struct.pack(e + f"{ng}I", *goffs))
    for go, gb in zip(goffs, group_blobs):
        if len(out) < go:
            out.extend(b"\x00" * (go - len(out)))
        out.extend(gb)
    if len(out) < tot_sz:
        out.extend(b"\x00" * (tot_sz - len(out)))

    with open(out_path, "wb") as wf:
        wf.write(out)
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Unpack or repack Gust .g1h morph target containers.")
    parser.add_argument(
        "target",
        nargs="?",
        default=None,
        help="Path to a .g1h file (unpack) or *_g1h directory (repack); omit to unpack all *.g1h in script directory",
    )
    parser.add_argument("-o", "--output", default=None, help="Output .g1h path when repacking")
    parser.add_argument("--no-glb", action="store_true", help="Skip generating *_morphs.glb on unpack")
    args = parser.parse_args()

    if args.target is None:
        if getattr(sys, "frozen", False):
            os.chdir(os.path.dirname(sys.executable))
        else:
            os.chdir(os.path.abspath(os.path.dirname(__file__)))
        for g1h_file in sorted(glob.glob("*.g1h")):
            out = unpack_g1h(g1h_file, overwrite=True, write_glb=not args.no_glb)
            print(f"Unpacked {out}")
        return 0

    if os.path.isdir(args.target):
        out = repack_g1h(args.target, args.output)
        print(f"Repacked {out}")
    else:
        out = unpack_g1h(args.target, overwrite=True, write_glb=not args.no_glb)
        print(f"Unpacked {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
