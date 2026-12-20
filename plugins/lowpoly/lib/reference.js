import { removeBgIfOpaque } from "../shared-2d/generate2d.js";
import { prepareFor3d } from "./image_prepare.js";

export function prepare3dReference(ctx, image) {
  const cutout = removeBgIfOpaque(ctx, image);
  return { cutout, onWhite: options => prepareFor3d(ctx, cutout, options).blob };
}
