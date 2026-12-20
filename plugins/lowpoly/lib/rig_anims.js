import { decodeBase64Bytes } from "../shared-2d/images_2d.js";
import { patchVariantMeta, slugify } from "./common.js";
import { actionError } from "../shared-2d/common.js";
import { animationFiles, dropClipRecord, LOW_POLY_FILES, restoreClips, rigVariant, variantArgs } from "./rig_files.js";

export const ANIM_LIBRARY = [
  { id: "Idle_Breathe", label: "Idle", default: true, duration: 2.4 },
  { id: "Idle_Alert", label: "Ready", default: true, duration: 1.8 },
  { id: "Walk_Cycle", label: "Walk", default: true, duration: 1.2 },
  { id: "Run_Cycle", label: "Run", default: true, duration: 0.76 },
  { id: "Jump_Arc", label: "Jump", default: true, duration: 1.2 },
  { id: "Fall_Loop", label: "Fall", default: false, duration: 1.0 },
  { id: "Attack_Slash", label: "Attack", default: true, duration: 1.0 },
  { id: "Cast_Spell", label: "Cast", default: false, duration: 1.6 },
  { id: "Hurt_Flinch", label: "Hurt", default: false, duration: 0.8 },
  { id: "Sit_Pose", label: "Sit", default: false, duration: 2.4 },
  { id: "Wave_Hello", label: "Wave", default: true, duration: 2.0 },
];
export const CLIP_IDS = ANIM_LIBRARY.map(({ id }) => id);

export function selectedClips(raw) {
  return [...new Set(raw.map(value => value.trim()).filter(value => CLIP_IDS.includes(value)))];
}

function hasSource(files) {
  return ["textured_mesh.glb", ...LOW_POLY_FILES].some(file => files.exists(file));
}

function cleanClips(raw) {
  const bad = raw.filter(id => !CLIP_IDS.includes(id.trim()));
  if (bad.length) {
    const names = bad.map(id => "'" + id.replace(/'/g, "\\'") + "'").join(", ");
    throw actionError(`No clip ${names}. The clips are: ${CLIP_IDS.join(", ")}.`, "bad_request", { field: "selected_clips" });
  }
  return selectedClips(raw);
}

function findBytes(body, token, offset) {
  for (let i = offset; i <= body.length - token.length; i++) {
    if (body[i] === token[0] && token.every((byte, j) => body[i + j] === byte)) return i;
  }
  return -1;
}

export function formParts(contentType, incoming) {
  const fail = message => actionError(message, "bad_request", { field: "file" });
  if (!contentType?.toLowerCase().startsWith("multipart/form-data")) {
    throw fail("Send the animation as a file upload (multipart form, field 'file').");
  }
  const boundary = contentType.match(/;\s*boundary\s*=\s*(?:"([^"]+)"|([^;\s]+))/i);
  if (!boundary) throw fail("The upload has no multipart boundary.");
  const encoder = new TextEncoder();
  const decoder = new TextDecoder();
  const marker = encoder.encode("--" + (boundary[1] ?? boundary[2]));
  const delimiter = encoder.encode("\r\n--" + (boundary[1] ?? boundary[2]));
  const separator = encoder.encode("\r\n\r\n");
  const parts = new Map();
  if (!incoming) return parts;
  const body = incoming instanceof Uint8Array ? incoming : new Uint8Array(incoming);
  let start = findBytes(body, marker, 0);
  while (start >= 0) {
    const headersStart = start + marker.length;
    if (body[headersStart] === 45 && body[headersStart + 1] === 45) break;
    const next = findBytes(body, delimiter, headersStart);
    if (next < 0) break;
    const dataStart = findBytes(body, separator, headersStart);
    if (dataStart >= 0 && dataStart < next) {
      const headers = decoder.decode(body.subarray(headersStart, dataStart));
      const disposition = headers.split("\r\n").find(line => /^content-disposition:/i.test(line));
      const name = disposition?.match(/;\s*name="([^"]*)"/i)?.[1];
      const filename = disposition?.match(/;\s*filename="([^"]*)"/i)?.[1];
      if (name != null && !parts.has(name)) {
        parts.set(name, { filename, bytes: body.subarray(dataStart + separator.length, next) });
      }
    }
    start = next + 2;
  }
  return parts;
}

function hipsHeight(info) {
  const positions = info.joint_positions;
  const values = [0, 16, 20].map(i => positions?.[i]?.[1]);
  return values.every(Number.isFinite) ? Math.max(values[0] - Math.min(values[1], values[2]), 0.25) : 0.92;
}

function syncImported(ctx, variant) {
  const { clips } = ctx.kernels.mesh_anim_meta({ clips: animationFiles(variant.files) });
  patchVariantMeta(ctx, variant.id, { custom_anims: clips });
}

export async function importAnimation(ctx, request, rebake) {
  const parts = formParts(request.headers["content-type"], request.bodyBytes);
  const file = parts.get("file");
  const variant = new TextDecoder().decode(parts.get("variant")?.bytes ?? new Uint8Array()).trim();
  return { status: 200, body: await saveAnimation(ctx, variant, file, rebake) };
}

async function saveAnimation(ctx, id, file, rebake) {
  if (!file?.bytes.length) throw actionError("Uploaded animation file is empty.", "bad_request", { field: "file" });
  const variant = rigVariant(ctx, id);
  if (variant.preset === "free") throw actionError("Humanoid animation imports need a humanoid rig.");
  let clips;
  try {
    ({ clips } = ctx.kernels.mesh_anim_retarget({
      data: file.bytes, filename: file.filename?.trim() ? file.filename : "custom_anim.bvh", hips_y: hipsHeight(variant.info),
    }));
  } catch (e) {
    throw actionError(e.message, "bad_request", { field: "file" });
  }
  for (const clip of clips) {
    const id = slugify(clip.id || clip.name, "custom_anim", 48);
    const file = `anims/${id}.npz`;
    if (!variant.files.exists(file)) dropClipRecord(variant.files, id);
    variant.files.writeBlob(file, clip.blob);
  }
  syncImported(ctx, variant);
  const mesh_url = hasSource(variant.files) ? (await rebake(ctx, variant.id)).mesh_url : null;
  return { variant: variant.id, imported: clips.map(clip => clip.name), mesh_url };
}

export function buildAnimActions(rebake) {
  const edit = { effect: "project", undo: "snapshot", group: "rig", kinds: ["character"], agent: false };
  return {
    "anims.import": {
      ...edit, title: "Import an animation", doc: "Import a motion file and retarget it to the current rig.", http: "POST /anims/import",
      args: variantArgs({ filename: { type: "string" }, data: { type: "string" } }, ["data"]),
      run(ctx, args) {
        return saveAnimation(ctx, args.variant, { filename: args.filename, bytes: decodeBase64Bytes(args.data, "file") }, rebake);
      },
    },
    "anims.update": {
      doc: "Choose which humanoid library clips are baked into the rig; imported clips stay.",
      ...edit, title: "Change the baked clips", http: "POST /anims/update",
      args: variantArgs({ selected_clips: { type: "array", items: { type: "string" } }, include_test_anims: { type: "boolean" } }),
      async run(ctx, args) {
        const clips = cleanClips(args.selected_clips ?? []);
        const variant = rigVariant(ctx, args.variant);
        if (variant.preset === "free") throw actionError("Game clips need a humanoid rig.");
        restoreClips(variant.files, clips);
        if (hasSource(variant.files)) {
          return rebake(ctx, variant.id, { includeAnims: args.include_test_anims ?? true, selectedClips: clips });
        }
        patchVariantMeta(ctx, variant.id, { selected_clips: clips });
        return { variant: variant.id, mesh_url: null, rig_info: variant.meta.rig_info ?? null };
      },
    },
    "anims.delete": {
      doc: "Delete an imported animation and rebake the rig without it.",
      ...edit, title: "Delete an imported clip", http: "DELETE /anims/{anim_id}",
      args: variantArgs({ anim_id: { type: "string" } }, ["anim_id"]),
      async run(ctx, args) {
        const variant = rigVariant(ctx, args.variant);
        const id = slugify(args.anim_id, "", 48);
        const file = `anims/${id}.npz`;
        if (!id || !variant.files.exists(file)) {
          throw actionError(`Custom animation '${args.anim_id}' not found.`, "not_found");
        }
        variant.files.remove(file);
        dropClipRecord(variant.files, id);
        syncImported(ctx, variant);
        const mesh_url = variant.files.exists("rigged_mesh.glb")
          ? (await rebake(ctx, variant.id, { includeAnims: variant.bakesAnims })).mesh_url : null;
        return { variant: variant.id, mesh_url };
      },
    },
  };
}
