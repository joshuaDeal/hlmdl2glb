#!/usr/bin/env python3
"""
hlmdl2glb - Convert GoldSrc (Half-Life) .MDL models to glTF 2.0 (.glb)

Supports MDL v10 (all retail GoldSrc models), including:
  - Skeletal hierarchy (bones) exported as a glTF skin
  - All animation sequences, including sequences stored in external
    sequence-group files (<name>NN.mdl) and blends (each blend becomes
    its own animation "<seq>_blendN")
  - Textures, including external texture files (<name>t.mdl / <name>T.mdl)
  - Skin families (--skin) and bodygroup variants (--variant)
  - Palette transparency for STUDIO_NF_MASKED textures, additive blend mode
  - Embedded 8-bit -> RGBA PNG textures (each texture's own palette, as
    stored in the file)

Not converted (game-runtime data): bone controllers, hitboxes, attachments,
events. Chrome-flagged textures are exported with their stored UVs as a
best effort (in-game their UVs are computed from view normals).

Coordinate conversion: GoldSrc model space is X=forward, Y=left, Z=up.
glTF is Y-up. Models are rotated by the proper rotation (x,y,z)->(y,z,x)
so characters face +Z and stand upright on +Y.

Usage:
    python3 hlmdl2glb.py model.mdl             # -> ./model.glb
    python3 hlmdl2glb.py model.mdl out.glb     # -> out.glb
    python3 hlmdl2glb.py model.mdl outdir/     # -> outdir/model.glb

Options:
    --no-anim          skip animation sequences (static rest pose only)
    --skin N           skin family index to use (default 0)
    --variant N        bodygroup variant index for every bodypart (default 0)
    --uv-engine        use engine UV mapping (s/w) instead of the compiler
                       mapping (s/(w-1)); only matters for models compiled
                       by Sven Co-op-style StudioMDLs
    -v, --verbose      per-model details
"""

import argparse
import io
import json
import math
import struct
import sys
import zlib
from pathlib import Path

MAGIC_IDST = b'IDST'
MAGIC_IDSQ = b'IDSQ'
STUDIO_VERSION = 10

# texture flags
STUDIO_NF_ADDITIVE = 0x0020
STUDIO_NF_MASKED = 0x0040
STUDIO_NF_CHROME = 0x0002

HEADER_SIZE = 244
SEQDESC_SIZE = 176
BONE_SIZE = 112
TEXTURE_SIZE = 80
BODYPART_SIZE = 76
MODEL_SIZE = 112
MESH_SIZE = 20

# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------

def cstr(data, off, maxlen):
    """Read a NUL-terminated string, stripping stray control bytes."""
    raw = data[off:off + maxlen].split(b'\x00')[0]
    if raw and raw[-1] < 0x20:
        raw = raw[:-1]
    return raw.decode('ascii', errors='replace').strip()


def quat_mul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


def quat_normalize(q):
    l = math.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
    if l < 1e-12:
        return (0.0, 0.0, 0.0, 1.0)
    return (q[0] / l, q[1] / l, q[2] / l, q[3] / l)


# Conjugation by this quaternion implements the proper rotation
# HL(x, y, z) -> glTF(y, z, x): HL forward -> glTF +Z, left -> +X, up -> +Y.
HL2GLTF = (-0.5, -0.5, -0.5, 0.5)
HL2GLTF_INV = (0.5, 0.5, 0.5, 0.5)


def conv_quat(q):
    """Convert a rotation quaternion from GoldSrc axes to glTF axes."""
    return quat_normalize(quat_mul(quat_mul(HL2GLTF, q), HL2GLTF_INV))


def conv_pos(p):
    """Convert a position/normal from GoldSrc axes to glTF axes."""
    return (p[1], p[2], p[0])


def quat_from_euler(e):
    """GoldSrc bone Euler angles (radians) -> quaternion.

    Matches the engine's AngleQuaternion(angles, q, studio=true), i.e. the
    rotation R = Rz(a2) * Ry(a1) * Rx(a0).
    """
    a0, a1, a2 = e
    sr, cr = math.sin(a0 * 0.5), math.cos(a0 * 0.5)
    sp, cp = math.sin(a1 * 0.5), math.cos(a1 * 0.5)
    sy, cy = math.sin(a2 * 0.5), math.cos(a2 * 0.5)
    return (
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    )


def quat_to_mat3(q):
    x, y, z, w = q
    return (
        (1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)),
        (2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)),
        (2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)),
    )


def mat3_mul_mat3(a, b):
    return tuple(
        tuple(sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3))
        for i in range(3)
    )


def quat_from_mat3(m):
    """Rotation matrix (row-major 3x3) -> quaternion (standard method)."""
    tr = m[0][0] + m[1][1] + m[2][2]
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        return ((m[2][1] - m[1][2]) / s, (m[0][2] - m[2][0]) / s,
                (m[1][0] - m[0][1]) / s, 0.25 * s)
    if m[0][0] > m[1][1] and m[0][0] > m[2][2]:
        s = math.sqrt(1.0 + m[0][0] - m[1][1] - m[2][2]) * 2.0
        return (0.25 * s, (m[0][1] + m[1][0]) / s,
                (m[0][2] + m[2][0]) / s, (m[2][1] - m[1][2]) / s)
    if m[1][1] > m[2][2]:
        s = math.sqrt(1.0 + m[1][1] - m[0][0] - m[2][2]) * 2.0
        return ((m[0][1] + m[1][0]) / s, 0.25 * s,
                (m[1][2] + m[2][1]) / s, (m[0][2] - m[2][0]) / s)
    s = math.sqrt(1.0 + m[2][2] - m[0][0] - m[1][1]) * 2.0
    return ((m[0][2] + m[2][0]) / s, (m[1][2] + m[2][1]) / s,
            0.25 * s, (m[1][0] - m[0][1]) / s)


def mat4_rigid(r3, t):
    """3x3 rotation (row-major) + translation -> glTF node matrix (column-major)."""
    return (
        r3[0][0], r3[1][0], r3[2][0], 0.0,
        r3[0][1], r3[1][1], r3[2][1], 0.0,
        r3[0][2], r3[1][2], r3[2][2], 0.0,
        t[0], t[1], t[2], 1.0,
    )


def mat4_rigid_invert(m):
    """Invert a rigid (rotation + translation) mat4 in glTF column-major form."""
    return (
        m[0], m[4], m[8], 0.0,
        m[1], m[5], m[9], 0.0,
        m[2], m[6], m[10], 0.0,
        -(m[0] * m[12] + m[1] * m[13] + m[2] * m[14]),
        -(m[4] * m[12] + m[5] * m[13] + m[6] * m[14]),
        -(m[8] * m[12] + m[9] * m[13] + m[10] * m[14]),
        1.0,
    )


# ---------------------------------------------------------------------------
# PNG encoding (8-bit RGBA, no external dependencies)
# ---------------------------------------------------------------------------

def _png_chunk(ctype, data):
    c = ctype + data
    return struct.pack('>I', len(data)) + c + struct.pack('>I', zlib.crc32(c) & 0xFFFFFFFF)


def encode_png(width, height, rgba):
    raw = bytearray()
    stride = width * 4
    for y in range(height):
        raw.append(0)  # filter: none
        raw.extend(rgba[y * stride:(y + 1) * stride])
    out = io.BytesIO()
    out.write(b'\x89PNG\r\n\x1a\n')
    out.write(_png_chunk(b'IHDR', struct.pack('>IIBBBBB', width, height, 8, 6, 0, 0, 0)))
    out.write(_png_chunk(b'IDAT', zlib.compress(bytes(raw), 6)))
    out.write(_png_chunk(b'IEND', b''))
    return out.getvalue()


def texture_to_png(tex):
    w, h = tex['width'], tex['height']
    masked = bool(tex['flags'] & STUDIO_NF_MASKED)
    pal = tex['palette']
    rgba = bytearray(w * h * 4)
    j = 0
    for idx in tex['pixels']:
        rgba[j] = pal[idx * 3]
        rgba[j + 1] = pal[idx * 3 + 1]
        rgba[j + 2] = pal[idx * 3 + 2]
        rgba[j + 3] = 0 if (masked and idx == 255) else 255
        j += 4
    return encode_png(w, h, bytes(rgba))


# ---------------------------------------------------------------------------
# GLB building
# ---------------------------------------------------------------------------

class GLBBuilder:
    def __init__(self):
        self.blobs = []
        self.size = 0
        self.buffer_views = []
        self.accessors = []

    def add_blob(self, data, align=4):
        pad = (-self.size) % align
        if pad:
            self.blobs.append(b'\x00' * pad)
            self.size += pad
        off = self.size
        self.blobs.append(data)
        self.size += len(data)
        return off, len(data)

    def add_buffer_view(self, off, length):
        self.buffer_views.append({"buffer": 0, "byteOffset": off, "byteLength": length})
        return len(self.buffer_views) - 1

    def add_accessor(self, bv, component_type, count, acc_type,
                     min_val=None, max_val=None, normalized=False):
        acc = {
            "bufferView": bv,
            "componentType": component_type,
            "count": count,
            "type": acc_type,
        }
        if normalized:
            acc["normalized"] = True
        if min_val is not None:
            acc["min"] = min_val
        if max_val is not None:
            acc["max"] = max_val
        self.accessors.append(acc)
        return len(self.accessors) - 1

    def finish(self, gltf):
        gltf["bufferViews"] = self.buffer_views
        gltf["accessors"] = self.accessors
        bin_data = b''.join(self.blobs)
        gltf["buffers"] = [{"byteLength": len(bin_data)}]

        json_bytes = json.dumps(gltf, separators=(',', ':')).encode('utf-8')
        json_pad = json_bytes + b' ' * ((4 - len(json_bytes) % 4) % 4)
        bin_pad = bin_data + b'\x00' * ((4 - len(bin_data) % 4) % 4)
        total = 12 + 8 + len(json_pad) + 8 + len(bin_pad)

        out = io.BytesIO()
        out.write(struct.pack('<III', 0x46546C67, 2, total))       # magic, version, length
        out.write(struct.pack('<II', len(json_pad), 0x4E4F534A))   # JSON chunk
        out.write(json_pad)
        out.write(struct.pack('<II', len(bin_pad), 0x004E4942))    # BIN chunk
        out.write(bin_pad)
        return out.getvalue()


def pack_f32(values):
    return struct.pack('<%df' % len(values), *values)


def pack_u16(values):
    return struct.pack('<%dH' % len(values), *values)


def pack_u32(values):
    return struct.pack('<%dI' % len(values), *values)


# ---------------------------------------------------------------------------
# MDL parsing
# ---------------------------------------------------------------------------

HEADER_FIELDS = [
    'flags',
    'numbones', 'boneindex',
    'numbonecontrollers', 'bonecontrollerindex',
    'numhitboxes', 'hitboxindex',
    'numseq', 'seqindex',
    'numseqgroups', 'seqgroupindex',
    'numtextures', 'textureindex', 'texturedataindex',
    'numskinref', 'numskinfamilies', 'skinindex',
    'numbodyparts', 'bodypartindex',
    'numattachments', 'attachmentindex',
    'soundtable', 'soundtableindex', 'soundgroups', 'soundgroupsindex',
    'numtransitions', 'transitionindex',
]


def parse_header(data):
    if len(data) < HEADER_SIZE:
        raise ValueError('file too small for an MDL header')
    version, = struct.unpack_from('<i', data, 4)
    length, = struct.unpack_from('<i', data, 72)
    h = dict(zip(HEADER_FIELDS, struct.unpack_from('<27i', data, 136)))
    h['ident'] = data[0:4]
    h['version'] = version
    h['name'] = cstr(data, 8, 64)
    h['length'] = length
    return h


def parse_bones(data, h):
    bones = []
    for i in range(h['numbones']):
        o = h['boneindex'] + i * BONE_SIZE
        parent, = struct.unpack_from('<i', data, o + 32)
        bones.append({
            'name': cstr(data, o, 32),
            'parent': parent,
            'value': struct.unpack_from('<6f', data, o + 64),
            'scale': struct.unpack_from('<6f', data, o + 88),
        })
    return bones


def parse_textures(data, h):
    textures = []
    for i in range(h['numtextures']):
        o = h['textureindex'] + i * TEXTURE_SIZE
        name = cstr(data, o, 64)
        flags, width, height, index = struct.unpack_from('<4i', data, o + 64)
        if width <= 0 or height <= 0 or width > 4096 or height > 4096:
            raise ValueError('texture %d (%s) has bad dimensions %dx%d'
                             % (i, name, width, height))
        size = width * height
        if index < 0 or index + size + 768 > len(data):
            raise ValueError('texture %d (%s) data out of range' % (i, name))
        textures.append({
            'name': name,
            'flags': flags,
            'width': width,
            'height': height,
            'pixels': data[index:index + size],
            # each texture carries its own 768-byte RGB palette right after
            # the pixel data (the GoldSrc palette is NOT the Quake palette)
            'palette': data[index + size:index + size + 768],
        })
    return textures


def parse_skins(data, h):
    """Skin table (list of rows; each row maps skinref -> texture index).

    T-model headers occasionally carry bogus skinindex/numskinfamilies
    values, so the result is validated and heuristically repaired.
    """
    nref = h['numskinref']
    nfam = h['numskinfamilies']
    sidx = h['skinindex']
    ntex = h['numtextures']
    texdata = h['texturedataindex']

    def plausible(idx):
        return 0 < idx and idx % 2 == 0 and idx + max(nref, 1) * 2 <= len(data)

    if nref <= 0:
        return []
    if not plausible(sidx):
        # compilers write the skin table right after the texture structs
        sidx = h['textureindex'] + ntex * TEXTURE_SIZE if ntex > 0 else 0
    if not plausible(sidx):
        return []

    limit = len(data)
    if 0 < texdata <= limit and sidx < texdata < sidx + nref * nfam * 2:
        limit = texdata  # skin table lives just before the first texture's pixels
    max_fam = max((limit - sidx) // (nref * 2), 0)
    if max_fam == 0:
        return []
    nfam = min(max(nfam, 1), max_fam)

    return [list(struct.unpack_from('<%dH' % nref, data, sidx + f * nref * 2))
            for f in range(nfam)]


def parse_bodyparts(data, h):
    """Returns bodyparts; each bodypart is a list of submodels (variants)."""
    bodyparts = []
    for i in range(h['numbodyparts']):
        o = h['bodypartindex'] + i * BODYPART_SIZE
        bp_name = cstr(data, o, 64)
        nummodels, base, modelindex = struct.unpack_from('<3i', data, o + 64)
        models = []
        for j in range(nummodels):
            m = modelindex + j * MODEL_SIZE
            nummesh, meshindex, numverts, vertinfoindex, vertindex, \
                numnorms, norminfoindex, normindex = struct.unpack_from('<8i', data, m + 72)
            meshes = []
            for k in range(nummesh):
                mo = meshindex + k * MESH_SIZE
                numtris, triindex, skinref = struct.unpack_from('<3i', data, mo)
                meshes.append({'numtris': numtris, 'triindex': triindex, 'skinref': skinref})
            models.append({
                'name': cstr(data, m, 64),
                'numverts': numverts,
                'vertinfoindex': vertinfoindex,
                'vertindex': vertindex,
                'numnorms': numnorms,
                'norminfoindex': norminfoindex,
                'normindex': normindex,
                'meshes': meshes,
            })
        bodyparts.append({'name': bp_name, 'models': models})
    return bodyparts


def parse_sequences(data, h):
    seqs = []
    for i in range(h['numseq']):
        o = h['seqindex'] + i * SEQDESC_SIZE
        label = cstr(data, o, 32)
        fps, = struct.unpack_from('<f', data, o + 32)
        flags, = struct.unpack_from('<i', data, o + 36)
        numframes, = struct.unpack_from('<i', data, o + 56)
        linearmovement = struct.unpack_from('<3f', data, o + 76)
        numblends, animindex = struct.unpack_from('<2i', data, o + 120)
        seqgroup, = struct.unpack_from('<i', data, o + 156)
        seqs.append({
            'label': label, 'fps': fps, 'flags': flags,
            'numframes': numframes, 'linearmovement': linearmovement,
            'numblends': numblends, 'animindex': animindex,
            'seqgroup': seqgroup,
        })
    return seqs


# ---------------------------------------------------------------------------
# animation decoding (mirrors the engine's R_StudioCalcBones at s=0)
# ---------------------------------------------------------------------------

def decode_dof(data, anim_base, off, bone_value, bone_scale, frame):
    """Decode one DOF for `frame`. anim_base is the byte offset of this
    bone's mstudioanim_t (inside its sequence-group file); off is the
    mstudioanim_t's ushort offset for this DOF (0 = bone default)."""
    if off == 0:
        return bone_value
    av = anim_base + off
    n = len(data)
    if av + 2 > n:
        return bone_value
    j = frame
    while True:
        valid = data[av]
        total = data[av + 1]
        if total < valid:
            j = 0
        if total <= j:
            j -= total
            av += (valid + 1) * 2
            if av + 2 > n:
                return bone_value
            continue
        break
    vi = av + ((j + 1) if valid > j else valid) * 2
    if vi + 2 > n:
        return bone_value
    value, = struct.unpack_from('<h', data, vi)
    return bone_value + value * bone_scale


def decode_bone_pose(data, anim_base, bone, frame):
    """(pos(3), euler(3)) in GoldSrc model space for one bone/frame."""
    v = []
    for i in range(6):
        off, = struct.unpack_from('<H', data, anim_base + 2 * i)
        v.append(decode_dof(data, anim_base, off,
                            bone['value'][i], bone['scale'][i], frame))
    return (v[0], v[1], v[2]), (v[3], v[4], v[5])


def bone_has_data(data, anim_base):
    if anim_base + 12 > len(data):
        return False
    return any(struct.unpack_from('<6H', data, anim_base))


# ---------------------------------------------------------------------------
# model assembly
# ---------------------------------------------------------------------------

class GoldSrcModel:
    def __init__(self, path, skin=0, variant=0):
        self.path = Path(path)
        self.warnings = []
        self.data = self.path.read_bytes()
        self.h = parse_header(self.data)
        self.stem = self.path.stem

        self.bones = parse_bones(self.data, self.h)
        self.bodyparts = parse_bodyparts(self.data, self.h)
        self.sequences = parse_sequences(self.data, self.h)

        # textures (+ skin table) may live in an external T-model
        self.tex_data = self.data
        self.tex_h = self.h
        if self.h['numtextures'] == 0:
            companion = self._find_companion('t')
            if companion is None:
                self.tex_h = None
                self.warnings.append('no external texture file (<name>t.mdl) found; '
                                     'model will be untextured')
            else:
                self.tex_data, tname = companion
                self.tex_h = parse_header(self.tex_data)
                self.warnings.append('textures from %s' % tname)

        self.textures = []
        self.skins = []
        if self.tex_h is not None and self.tex_h['numtextures'] > 0:
            try:
                self.textures = parse_textures(self.tex_data, self.tex_h)
                self.skins = parse_skins(self.tex_data, self.tex_h)
            except ValueError as e:
                self.warnings.append(str(e))

        self.skin_family = 0
        if self.skins:
            if 0 <= skin < len(self.skins):
                self.skin_family = skin
            else:
                self.warnings.append('skin %d not available (%d families), using 0'
                                     % (skin, len(self.skins)))

        # external sequence-group files
        self.group_data = {0: self.data}
        for g in range(1, self.h['numseqgroups']):
            companion = self._find_companion('%02d' % g)
            if companion is None:
                self.warnings.append('missing sequence group file %s%02d.mdl; '
                                     'its sequences are skipped' % (self.stem, g))
            else:
                gdata, gname = companion
                if gdata[0:4] != MAGIC_IDSQ:
                    self.warnings.append('%s is not a sequence group file' % gname)
                else:
                    self.group_data[g] = gdata

        self.variant = variant

    def _find_companion(self, suffix):
        """Load <stem><suffix>.mdl (trying case variants). Returns (bytes, name)."""
        p = self.path
        for cand in (p.with_name(p.stem + suffix + '.mdl'),
                     p.with_name(p.stem + suffix.upper() + '.mdl'),
                     p.with_name(p.stem + suffix.lower() + '.mdl')):
            if cand.exists():
                return cand.read_bytes(), cand.name
        return None

    def texture_for_mesh(self, mesh):
        """Texture index for a mesh under the selected skin family."""
        if not self.textures:
            return None
        row = self.skins[self.skin_family] if self.skin_family < len(self.skins) else None
        t = mesh['skinref']
        if row is not None and 0 <= t < len(row):
            t = row[t]
        if not 0 <= t < len(self.textures):
            t = mesh['skinref']  # fall back to identity mapping
        return t if 0 <= t < len(self.textures) else None


# ---------------------------------------------------------------------------
# geometry
# ---------------------------------------------------------------------------

def expand_tri_stream(data, triindex):
    """Expand a GoldSrc triangle strip/fan stream into triangles of
    trivert tuples (vertindex, normindex, s, t)."""
    tris = []
    n = len(data)
    if triindex <= 0 or triindex >= n:
        return tris
    pos = triindex
    while pos + 2 <= n:
        count, = struct.unpack_from('<h', data, pos)
        pos += 2
        if count == 0:
            break
        fan = count < 0
        count = abs(count)
        if count < 3:
            pos += count * 8
            continue
        if pos + count * 8 > n:
            break  # truncated stream
        tv = [struct.unpack_from('<4h', data, pos + k * 8) for k in range(count)]
        pos += count * 8
        if fan:
            for k in range(2, count):
                tris.append((tv[0], tv[k - 1], tv[k]))
        else:
            for k in range(2, count):
                if k & 1:
                    tris.append((tv[k - 1], tv[k - 2], tv[k]))
                else:
                    tris.append((tv[k - 2], tv[k - 1], tv[k]))
    return tris


def collect_vertices(model, sub, verts_of_tex, rest_world):
    """Append a submodel's triangle corners, grouped by texture index, to
    verts_of_tex: tex_idx -> [(pos, norm, s, t, bone), ...].

    GoldSrc stores vertices in the rest-pose LOCAL space of their bone
    (vertinfo byte per vertex) and normals in the rest-pose local space of
    the normal's bone (norminfo byte per normal). Both are transformed by
    the corresponding bone's rest world matrix so the exported mesh lives
    in model space, which is what a glTF skin expects.
    """
    numverts = max(sub['numverts'], 0)
    numnorms = max(sub['numnorms'], 0)

    def raw_bytes(idx, count):
        if count and 0 <= idx <= len(model.data) - count:
            return model.data[idx:idx + count]
        return b''

    vertinfo = raw_bytes(sub['vertinfoindex'], numverts)
    norminfo = raw_bytes(sub['norminfoindex'], numnorms)
    positions = struct.unpack('<%df' % (numverts * 3),
                              raw_bytes(sub['vertindex'], numverts * 12)) \
        if numverts else ()
    normals = struct.unpack('<%df' % (numnorms * 3),
                            raw_bytes(sub['normindex'], numnorms * 12)) \
        if numnorms else ()

    vcache = {}

    def to_model_pos(vi):
        p = positions[vi * 3:vi * 3 + 3] if vi * 3 + 3 <= len(positions) else (0.0, 0.0, 0.0)
        bone = vertinfo[vi] if vi < len(vertinfo) else 0
        w = rest_world[bone] if 0 <= bone < len(rest_world) else None
        if w is not None:
            rr, tt = w
            p = tuple(rr[i][0] * p[0] + rr[i][1] * p[1] + rr[i][2] * p[2] + tt[i]
                      for i in range(3))
        return p, bone

    ncache = {}

    def to_model_norm(ni):
        n = normals[ni * 3:ni * 3 + 3] if ni * 3 + 3 <= len(normals) else (0.0, 0.0, 1.0)
        nb = norminfo[ni] if ni < len(norminfo) else 0
        w = rest_world[nb] if 0 <= nb < len(rest_world) else None
        if w is not None:
            rr = w[0]
            n = tuple(rr[i][0] * n[0] + rr[i][1] * n[1] + rr[i][2] * n[2]
                      for i in range(3))
            l = math.sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2])
            if l > 1e-12:
                n = (n[0] / l, n[1] / l, n[2] / l)
        return n

    for mesh in sub['meshes']:
        tris = expand_tri_stream(model.data, mesh['triindex'])
        if not tris:
            continue
        bucket = verts_of_tex.setdefault(model.texture_for_mesh(mesh), [])
        for tri in tris:
            for vi, ni, s, t in tri:
                vi = vi if 0 <= vi < numverts else 0
                if vi not in vcache:
                    vcache[vi] = to_model_pos(vi)
                p, bone = vcache[vi]
                if ni not in ncache:
                    ncache[ni] = to_model_norm(ni if 0 <= ni < numnorms else -1)
                bucket.append((p, ncache[ni], s, t, bone))


# ---------------------------------------------------------------------------
# GLB export
# ---------------------------------------------------------------------------

def build_rest_world(bones):
    """Rest-pose world matrices (rotation 3x3 row-major, translation) per bone."""
    world = [None] * len(bones)
    for i, b in enumerate(bones):
        r3 = quat_to_mat3(quat_from_euler(b['value'][3:6]))
        t = b['value'][0:3]
        p = b['parent']
        if 0 <= p < len(bones) and p != i and world[p] is not None:
            pr, pt = world[p]
            rr = mat3_mul_mat3(pr, r3)
            tt = tuple(pr[k][0] * t[0] + pr[k][1] * t[1] + pr[k][2] * t[2] + pt[k]
                       for k in range(3))
        else:
            rr, tt = r3, t
        world[i] = (rr, tt)
    return world


def build_glb(model, out_path, export_anims=True, uv_engine=False):
    g = GLBBuilder()
    numbones = len(model.bones)
    rest_world = build_rest_world(model.bones)

    # --- geometry ----------------------------------------------------------
    verts_of_tex = {}
    for bp in model.bodyparts:
        models = bp['models']
        if not models:
            continue
        idx = min(model.variant, len(models) - 1)
        sub = models[idx]

        def _empty(s):
            return (s['numverts'] == 0 or not s['meshes']
                    or s['name'].lower().startswith('blank'))

        if _empty(sub):
            # empty/placeholder variants are not viewable; fall back to the
            # first renderable variant of this bodypart
            for j, alt in enumerate(models):
                if not _empty(alt):
                    model.warnings.append(
                        'bodypart %r variant %d is empty, using variant %d'
                        % (bp['name'], idx, j))
                    sub = alt
                    break
        if _empty(sub):
            model.warnings.append('bodypart %r has no renderable variants'
                                  % bp['name'])
            continue
        collect_vertices(model, sub, verts_of_tex, rest_world)

    if not any(verts_of_tex.values()):
        raise ValueError('model has no renderable geometry '
                         '(all selected bodygroup variants are empty)')

    # --- textures / materials ---------------------------------------------
    images, tex_list, materials = [], [], []
    tex_mat = {}

    def material_for(tex_idx):
        """Return the material index for a texture index (None = untextured)."""
        if tex_idx in tex_mat:
            return tex_mat[tex_idx]
        if tex_idx is None:
            materials.append({
                "name": "untextured",
                "pbrMetallicRoughness": {"baseColorFactor": [0.6, 0.6, 0.6, 1.0],
                                         "metallicFactor": 0.0, "roughnessFactor": 1.0},
                "doubleSided": True,
            })
        else:
            tex = model.textures[tex_idx]
            off, ln = g.add_blob(texture_to_png(tex))
            bv = g.add_buffer_view(off, ln)
            images.append({"bufferView": bv, "mimeType": "image/png"})
            tex_list.append({"source": len(images) - 1, "sampler": 0})
            mat = {
                "name": tex['name'] or ('texture%d' % tex_idx),
                "pbrMetallicRoughness": {
                    "baseColorTexture": {"index": len(tex_list) - 1},
                    "metallicFactor": 0.0,
                    "roughnessFactor": 1.0,
                },
                "doubleSided": True,
            }
            if tex['flags'] & STUDIO_NF_MASKED:
                mat["alphaMode"] = "MASK"
                mat["alphaCutoff"] = 0.5
            elif tex['flags'] & STUDIO_NF_ADDITIVE:
                mat["alphaMode"] = "BLEND"
            materials.append(mat)
        tex_mat[tex_idx] = len(materials) - 1
        return tex_mat[tex_idx]

    # --- mesh primitives ---------------------------------------------------
    primitives = []
    tri_total = 0
    for tex_idx in sorted(verts_of_tex, key=lambda t: (t is None, t is None, t or 0)):
        corners = verts_of_tex[tex_idx]
        num = len(corners)
        if num == 0:
            continue
        tri_total += num // 3
        mat = material_for(tex_idx)

        positions, normals, uvs, joints = [], [], [], []
        pmin = [1e30] * 3
        pmax = [-1e30] * 3
        chrome = tex_idx is not None and bool(model.textures[tex_idx]['flags'] & STUDIO_NF_CHROME)
        if tex_idx is not None:
            tw = model.textures[tex_idx]['width']
            th = model.textures[tex_idx]['height']
            du = tw if uv_engine else max(tw - 1, 1)
            dv = th if uv_engine else max(th - 1, 1)
        for (p, nrm, s, t, bone) in corners:
            gp = conv_pos(p)
            gn = conv_pos(nrm)
            positions.extend(gp)
            normals.extend(gn)
            for i in range(3):
                if gp[i] < pmin[i]:
                    pmin[i] = gp[i]
                if gp[i] > pmax[i]:
                    pmax[i] = gp[i]
            if tex_idx is None:
                uvs.extend((0.0, 0.0))
            elif chrome:
                # stored chrome UVs are clamped to one texel by the compiler;
                # approximate the in-game matcap with spherical UVs from the
                # rest-pose model-space normal (static view down glTF -Z)
                uvs.extend((0.5 + 0.5 * gn[0], 0.5 - 0.5 * gn[1]))
            else:
                uvs.extend((s / du, t / dv))
            joints.extend((bone if 0 <= bone < max(numbones, 1) else 0, 0, 0, 0))

        if num <= 65535:
            idx_data, idx_ct = pack_u16(range(num)), 5123
        else:
            idx_data, idx_ct = pack_u32(range(num)), 5125

        off, ln = g.add_blob(idx_data)
        idx_acc = g.add_accessor(g.add_buffer_view(off, ln), idx_ct, num, "SCALAR")
        off, ln = g.add_blob(pack_f32(positions))
        pos_acc = g.add_accessor(g.add_buffer_view(off, ln), 5126, num, "VEC3", pmin, pmax)
        off, ln = g.add_blob(pack_f32(normals))
        norm_acc = g.add_accessor(g.add_buffer_view(off, ln), 5126, num, "VEC3")
        off, ln = g.add_blob(pack_f32(uvs))
        uv_acc = g.add_accessor(g.add_buffer_view(off, ln), 5126, num, "VEC2")
        off, ln = g.add_blob(bytes(joints))
        jnt_acc = g.add_accessor(g.add_buffer_view(off, ln), 5121, num, "VEC4")
        wts = bytes(([255, 0, 0, 0] * num))
        off, ln = g.add_blob(wts)
        w_acc = g.add_accessor(g.add_buffer_view(off, ln), 5121, num, "VEC4", normalized=True)

        primitives.append({
            "attributes": {
                "POSITION": pos_acc,
                "NORMAL": norm_acc,
                "TEXCOORD_0": uv_acc,
                "JOINTS_0": jnt_acc,
                "WEIGHTS_0": w_acc,
            },
            "indices": idx_acc,
            "material": mat,
            "mode": 4,
        })

    # --- skeleton nodes ------------------------------------------------------
    nodes = []
    for b in model.bones:
        nodes.append({
            "name": b['name'] or 'bone',
            "translation": list(conv_pos(b['value'][0:3])),
            "rotation": list(conv_quat(quat_from_euler(b['value'][3:6]))),
        })
    children_of = [[] for _ in range(numbones)]
    roots = []
    for i, b in enumerate(model.bones):
        p = b['parent']
        if 0 <= p < numbones and p != i:
            children_of[p].append(i)
        else:
            roots.append(i)
    for i, ch in enumerate(children_of):
        if ch:
            nodes[i]["children"] = ch

    mesh_node = {"name": model.stem, "mesh": 0}
    if numbones:
        mesh_node["skin"] = 0
    mesh_node_idx = len(nodes)
    nodes.append(mesh_node)
    meshes = [{"name": model.stem, "primitives": primitives}]

    skins = []
    if numbones:
        ibms = []
        for i in range(numbones):
            rr, tt = rest_world[i]
            r3g = quat_to_mat3(conv_quat(quat_from_mat3(rr)))  # rotate into glTF axes
            ibms.extend(mat4_rigid_invert(mat4_rigid(r3g, conv_pos(tt))))
        off, ln = g.add_blob(pack_f32(ibms))
        ibm_acc = g.add_accessor(g.add_buffer_view(off, ln), 5126, numbones, "MAT4")
        skin = {"joints": list(range(numbones)), "inverseBindMatrices": ibm_acc}
        if roots:
            skin["skeleton"] = roots[0]
        skins.append(skin)

    # --- animations -----------------------------------------------------------
    animations = []
    if export_anims and numbones:
        used_names = set()
        for si, seq in enumerate(model.sequences):
            nf = seq['numframes']
            if nf <= 0 or seq['animindex'] <= 0:
                continue
            group = seq['seqgroup']
            if not (0 <= group < len(model.group_data)):
                continue
            gdata = model.group_data[group]
            nb = max(min(seq['numblends'], 64), 1)
            fps = seq['fps'] if seq['fps'] > 0 else 15.0
            # keys for every frame; glTF loops jump from the last key back to
            # the first, which matches the engine (looping sequences are
            # authored so that frame nf-1 equals frame 0)
            last = nf - 1
            frames = list(range(last + 1))
            times = [f / fps for f in frames]
            lm = seq['linearmovement']
            has_lm = nf > 1 and any(abs(x) > 1e-6 for x in lm)

            for blend in range(nb):
                base0 = seq['animindex'] + blend * numbones * 12
                if base0 + numbones * 12 > len(gdata):
                    continue
                bone_channels = []  # (bone_index, translations, rotations)
                for bi in range(numbones):
                    abase = base0 + bi * 12
                    is_root = not (0 <= model.bones[bi]['parent'] < numbones)
                    if not bone_has_data(gdata, abase) and not (is_root and has_lm):
                        continue
                    trans, rots = [], []
                    for f in frames:
                        pos, euler = decode_bone_pose(gdata, abase, model.bones[bi], f)
                        if is_root and has_lm:
                            sc = f / (nf - 1)
                            pos = tuple(pos[k] + sc * lm[k] for k in range(3))
                        trans.extend(conv_pos(pos))
                        rots.extend(conv_quat(quat_from_euler(euler)))
                    # keep quaternions on the same hemisphere for LINEAR interpolation
                    prev = rots[0:4]
                    for k in range(4, len(rots), 4):
                        cur = rots[k:k + 4]
                        if sum(a * b for a, b in zip(prev, cur)) < 0.0:
                            rots[k:k + 4] = [-x for x in cur]
                        prev = rots[k:k + 4]
                    bone_channels.append((bi, trans, rots))

                if not bone_channels:
                    continue

                off, ln = g.add_blob(pack_f32(times))
                time_acc = g.add_accessor(g.add_buffer_view(off, ln), 5126, len(frames),
                                          "SCALAR", [times[0]], [times[-1]])
                channels, samplers_out = [], []
                for bi, trans, rots in bone_channels:
                    off, ln = g.add_blob(pack_f32(trans))
                    t_acc = g.add_accessor(g.add_buffer_view(off, ln), 5126,
                                           len(frames), "VEC3")
                    off, ln = g.add_blob(pack_f32(rots))
                    r_acc = g.add_accessor(g.add_buffer_view(off, ln), 5126,
                                           len(frames), "VEC4")
                    for path, acc in (("translation", t_acc), ("rotation", r_acc)):
                        samplers_out.append({
                            "input": time_acc, "output": acc,
                            "interpolation": "LINEAR",
                        })
                        channels.append({
                            "sampler": len(samplers_out) - 1,
                            "target": {"node": bi, "path": path},
                        })

                base = seq['label'] or 'seq%d' % si
                name = base if nb == 1 else '%s_blend%d' % (base, blend + 1)
                n2 = 2
                while name in used_names:
                    name = '%s_%d' % (base, n2)
                    n2 += 1
                used_names.add(name)
                animations.append({"name": name, "channels": channels,
                                   "samplers": samplers_out})

    # --- assemble glTF ----------------------------------------------------------
    gltf = {
        "asset": {"version": "2.0", "generator": "mdl2glb-goldsrc 1.0"},
        "scene": 0,
        "scenes": [{"name": model.stem, "nodes": roots + [mesh_node_idx]}],
        "nodes": nodes,
        "meshes": meshes,
        "materials": materials,
        "samplers": [{
            "magFilter": 9729, "minFilter": 9729,
            "wrapS": 10497, "wrapT": 10497,
        }],
    }
    if tex_list:
        gltf["textures"] = tex_list
    if images:
        gltf["images"] = images
    if skins:
        gltf["skins"] = skins
    if animations:
        gltf["animations"] = animations

    out_path.write_bytes(g.finish(gltf))
    return {
        'bones': numbones,
        'tris': tri_total,
        'primitives': len(primitives),
        'textures': len(model.textures),
        'animations': len(animations),
        'size': out_path.stat().st_size,
    }


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def convert_file(path, out_path, args):
    path = Path(path)
    data = path.read_bytes()
    if len(data) < 8:
        return ('skip', 'not an MDL file')
    ident, version = struct.unpack_from('<4si', data, 0)

    if ident == MAGIC_IDSQ:
        return ('skip', 'this is a sequence group data file; convert the '
                        'parent model (it is loaded automatically)')
    if ident != MAGIC_IDST:
        return ('skip', 'unknown file type %r' % ident)
    if version != STUDIO_VERSION:
        if version == 9:
            return ('skip', 'MDL v9 (legacy layout) is not supported')
        return ('skip', 'unsupported MDL version %d' % version)

    probe = parse_header(data)
    if probe['numbodyparts'] == 0:
        if probe['numtextures'] > 0:
            return ('skip', 'this is an external texture companion; convert '
                            'the parent model %s.mdl (it is loaded '
                            'automatically)' % path.stem[:-1])
        return ('skip', 'this file contains no geometry')

    model = GoldSrcModel(path, skin=args.skin, variant=args.variant)
    info = build_glb(model, out_path, export_anims=not args.no_anim,
                     uv_engine=args.uv_engine)
    msgs = []
    if args.verbose:
        msgs.append('bones=%d tris=%d prims=%d textures=%d anims=%d size=%.0fKB'
                    % (info['bones'], info['tris'], info['primitives'],
                       info['textures'], info['animations'], info['size'] / 1024.0))
    msgs.extend(model.warnings)
    return ('ok', '; '.join(msgs))


def main(argv=None):
    ap = argparse.ArgumentParser(
        description='Convert a GoldSrc (Half-Life) .MDL model to .glb')
    ap.add_argument('input', help='input .mdl file')
    ap.add_argument('output', nargs='?',
                    help='output .glb file or directory (default: '
                         '<input name>.glb in the current directory)')
    ap.add_argument('--no-anim', action='store_true', help='skip animation sequences')
    ap.add_argument('--skin', type=int, default=0, help='skin family index (default 0)')
    ap.add_argument('--variant', type=int, default=0,
                    help='bodygroup variant index for every bodypart (default 0)')
    ap.add_argument('--uv-engine', action='store_true',
                    help='use s/w UV mapping instead of s/(w-1)')
    ap.add_argument('-v', '--verbose', action='store_true')
    args = ap.parse_args(argv)

    in_path = Path(args.input)
    if not in_path.is_file():
        print('Error: input file %s does not exist' % in_path, file=sys.stderr)
        return 1

    if args.output:
        out = Path(args.output)
        if out.is_dir():
            out_path = out / (in_path.stem + '.glb')
        else:
            out_path = out
            if out_path.suffix.lower() != '.glb':
                out_path = out_path.with_suffix('.glb')
            parent = out_path.parent
            if str(parent):
                parent.mkdir(parents=True, exist_ok=True)
    else:
        out_path = Path(in_path.stem + '.glb')

    try:
        status, msg = convert_file(in_path, out_path, args)
    except Exception as e:
        print('Error converting %s: %s' % (in_path, e), file=sys.stderr)
        if args.verbose:
            import traceback
            traceback.print_exc()
        return 1

    if status == 'ok':
        print('Wrote %s%s' % (out_path, ('  [%s]' % msg) if msg else ''))
        return 0
    print('Skipped: %s' % msg, file=sys.stderr)
    return 1


if __name__ == '__main__':
    sys.exit(main())
