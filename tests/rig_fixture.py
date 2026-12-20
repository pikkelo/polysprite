"""Explicit rig fixtures for CPU tests; never an application rigging backend."""
from pathlib import Path
import json
import struct

import numpy as np

NAMES = ['Hips','Spine','Spine1','Spine2','Neck','Head','LeftShoulder','LeftArm','LeftForeArm','LeftHand',
         'RightShoulder','RightArm','RightForeArm','RightHand','LeftUpLeg','LeftLeg','LeftFoot','LeftToeBase',
         'RightUpLeg','RightLeg','RightFoot','RightToeBase']
PARENTS = [-1,0,1,2,3,4,3,6,7,8,3,10,11,12,0,14,15,16,0,18,19,20]
POSITIONS = [[0,.9,0],[0,1.1,0],[0,1.25,0],[0,1.4,0],[0,1.55,0],[0,1.65,0],
             [.12,1.4,0],[.2,1.4,0],[.4,1.4,0],[.62,1.4,0],[-.12,1.4,0],[-.2,1.4,0],[-.4,1.4,0],[-.62,1.4,0],
             [.12,.85,0],[.12,.47,0],[.12,.08,0],[.12,.02,.12],[-.12,.85,0],[-.12,.47,0],[-.12,.08,0],[-.12,.02,.12]]

def worker_reply(body):
    """Attach deterministic test weights while preserving the prepared mesh's vertex order."""
    if body["beams"] != 1:
        raise ValueError("The rig worker should receive one beam.")
    doc, binary = glb_chunks(Path(body["mesh_path"]).read_bytes())
    humanoid = body["humanoid"]
    names = ["mixamorig:" + name for name in NAMES] if humanoid else ["root", "middle", "tip"]
    parents = PARENTS if humanoid else [-1, 0, 1]
    positions = np.asarray(POSITIONS if humanoid else [[0, .3, 0], [0, .8, 0], [0, 1.3, 0]])
    if body.get("skeleton_path"):
        scaffold, _ = glb_chunks(Path(body["skeleton_path"]).read_bytes())
        ids = scaffold["skins"][0]["joints"]
        scaffold_nodes = [scaffold["nodes"][i] for i in ids]
        names = [node["name"] for node in scaffold_nodes]
        lookup = {i: parent for parent, node in enumerate(scaffold_nodes) for i in node.get("children", [])}
        parents = [lookup.get(i, -1) for i in ids]
        positions = np.asarray([node.get("translation", [0, 0, 0]) for node in scaffold_nodes], dtype=float)
        for i, parent in enumerate(parents):
            if parent >= 0:
                positions[i] += positions[parent]

    nodes = doc["nodes"]
    first = len(nodes)
    for i, (name, parent) in enumerate(zip(names, parents)):
        translation = positions[i] if parent < 0 else positions[i] - positions[parent]
        nodes.append({"name": name, "translation": translation.tolist()})
        if parent >= 0:
            nodes[first + parent].setdefault("children", []).append(first + i)
    doc["scenes"][doc.get("scene", 0)]["nodes"].append(first)
    doc["skins"] = [{"joints": list(range(first, len(nodes))), "skeleton": first}]
    for node in nodes[:first]:
        if "mesh" in node:
            node["skin"] = 0
    for mesh in doc["meshes"]:
        for primitive in mesh["primitives"]:
            attrs = primitive["attributes"]
            accessor = doc["accessors"][attrs["POSITION"]]
            view = doc["bufferViews"][accessor["bufferView"]]
            count = accessor["count"]
            vertices = np.ndarray((count, 3), dtype="<f4", buffer=binary,
                                  offset=view.get("byteOffset", 0) + accessor.get("byteOffset", 0),
                                  strides=(view.get("byteStride", 12), 4)).copy()
            nearest = np.argmin(((vertices[:, None, :] - positions[None, :, :]) ** 2).sum(2), axis=1)
            joints = np.zeros((count, 4), dtype="<u2")
            joints[:, 0] = nearest
            weights = np.zeros((count, 4), dtype="<f4")
            weights[:, 0] = 1
            attrs["JOINTS_0"] = append_weights(doc, binary, joints, 5123)
            attrs["WEIGHTS_0"] = append_weights(doc, binary, weights, 5126)
    doc["buffers"][0]["byteLength"] = len(binary)
    header = json.dumps(doc, separators=(",", ":")).encode()
    header += b" " * (-len(header) % 4)
    binary += b"\0" * (-len(binary) % 4)
    out = (struct.pack("<4sIII4s", b"glTF", 2, 28 + len(header) + len(binary), len(header), b"JSON")
           + header + struct.pack("<I4s", len(binary), b"BIN\0") + binary)
    Path(body["out_path"]).write_bytes(out)
    return {'ok':True}


def glb_chunks(raw):
    size, tag = struct.unpack_from("<I4s", raw, 12)
    assert tag == b"JSON"
    binary_size, binary_tag = struct.unpack_from("<I4s", raw, 20 + size)
    assert binary_tag == b"BIN\0"
    return json.loads(raw[20:20 + size]), bytearray(raw[28 + size:28 + size + binary_size])


def append_weights(doc, binary, rows, component_type):
    binary += b"\0" * (-len(binary) % 4)
    raw = rows.tobytes()
    view = len(doc["bufferViews"])
    doc["bufferViews"].append({"buffer": 0, "byteOffset": len(binary), "byteLength": len(raw), "target": 34962})
    binary.extend(raw)
    doc["accessors"].append({"bufferView": view, "componentType": component_type, "count": len(rows), "type": "VEC4"})
    return len(doc["accessors"]) - 1
