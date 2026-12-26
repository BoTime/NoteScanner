/**
 * Cuts one note out of the photo, for transcription.
 *
 * A segment arrives as a mask PNG, and under the default `lowResMaskEncode`
 * that PNG is far smaller than the photo (256x162 for a 1024x649 image — see
 * `EncodedMask` in src/segmenter/core/types.ts). So the mask's bounding box is
 * found in MASK pixels and then scaled into image pixels; treating the two as
 * the same space would crop the top-left corner of the photo for every note.
 *
 * The crop is the padded bounding box, not the mask shape: the surrounding
 * pixels cost a few tokens and spare the model a hard black edge through any
 * stroke the mask clipped.
 */

export interface Rect {
  x: number;
  y: number;
  width: number;
  height: number;
}

/**
 * The bounding box of the covered pixels in an RGBA buffer, in that buffer's
 * own pixel space, or null when nothing is covered. "Covered" is the same test
 * `SegmentViewer` applies when it decodes a mask: `alpha > 0 && red > 0`.
 */
export function coverageBounds(
  rgba: ArrayLike<number>,
  width: number,
  height: number,
): Rect | null {
  let minX = width;
  let minY = height;
  let maxX = -1;
  let maxY = -1;
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const i = (y * width + x) * 4;
      if (rgba[i + 3] > 0 && rgba[i] > 0) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }
  if (maxX < 0) return null;
  return { x: minX, y: minY, width: maxX - minX + 1, height: maxY - minY + 1 };
}

/** Margin added on every side, as a fraction of the box's longer edge. */
export const CROP_PADDING = 0.04;

/**
 * Scales a box from mask space into image space, pads it, and clamps it to the
 * image. Edges are floored/ceiled OUTWARD so a low-res mask pixel never trims
 * the image pixels it stands for.
 */
export function cropRectInImage(
  bounds: Rect,
  mask: { width: number; height: number },
  image: { width: number; height: number },
  padding = CROP_PADDING,
): Rect {
  const sx = image.width / mask.width;
  const sy = image.height / mask.height;
  const left = bounds.x * sx;
  const top = bounds.y * sy;
  const right = (bounds.x + bounds.width) * sx;
  const bottom = (bounds.y + bounds.height) * sy;
  const pad = Math.max(right - left, bottom - top) * padding;
  const x0 = Math.max(0, Math.floor(left - pad));
  const y0 = Math.max(0, Math.floor(top - pad));
  const x1 = Math.min(image.width, Math.ceil(right + pad));
  const y1 = Math.min(image.height, Math.ceil(bottom + pad));
  return { x: x0, y: y0, width: x1 - x0, height: y1 - y0 };
}

/** The API downscales anything larger than this on its longer edge anyway, so
 *  sending more only makes the request body bigger. */
export const MAX_CROP_SIDE = 1568;

/** The size to draw a crop at: unchanged unless it exceeds `maxSide`. Never
 *  upscaled — inventing pixels helps nobody read handwriting. */
export function fitWithin(
  width: number,
  height: number,
  maxSide = MAX_CROP_SIDE,
): { width: number; height: number } {
  const scale = Math.min(1, maxSide / Math.max(width, height));
  return {
    width: Math.max(1, Math.round(width * scale)),
    height: Math.max(1, Math.round(height * scale)),
  };
}

async function decoded(url: string): Promise<HTMLImageElement> {
  const img = new Image();
  img.src = url;
  await img.decode();
  return img;
}

function context2d(canvas: HTMLCanvasElement, readback: boolean): CanvasRenderingContext2D {
  const ctx = canvas.getContext('2d', readback ? { willReadFrequently: true } : undefined);
  if (!ctx) throw new Error('This browser would not provide a 2D canvas.');
  return ctx;
}

export interface NoteCrop {
  /** Bare base64 JPEG — no `data:` prefix — which is what the API takes. */
  jpegBase64: string;
  /** The same image as a data URL, for showing the visitor what was sent. */
  dataUrl: string;
}

/**
 * Browser-only (it needs a canvas): the padded bounding box of one segment,
 * as a JPEG. Returns null for a mask that covers nothing.
 */
export async function cropNote(args: {
  imageUrl: string;
  imageWidth: number;
  imageHeight: number;
  maskUrl: string;
}): Promise<NoteCrop | null> {
  const maskImg = await decoded(args.maskUrl);
  const maskCanvas = document.createElement('canvas');
  // The mask's NATURAL size, so reading it back involves no resampling.
  maskCanvas.width = maskImg.naturalWidth;
  maskCanvas.height = maskImg.naturalHeight;
  const maskCtx = context2d(maskCanvas, true);
  maskCtx.drawImage(maskImg, 0, 0);
  const bounds = coverageBounds(
    maskCtx.getImageData(0, 0, maskCanvas.width, maskCanvas.height).data,
    maskCanvas.width,
    maskCanvas.height,
  );
  if (!bounds) return null;

  const rect = cropRectInImage(
    bounds,
    { width: maskCanvas.width, height: maskCanvas.height },
    { width: args.imageWidth, height: args.imageHeight },
  );
  const size = fitWithin(rect.width, rect.height);
  const out = document.createElement('canvas');
  out.width = size.width;
  out.height = size.height;
  const outCtx = context2d(out, false);
  // JPEG has no alpha: a transparent pixel would come out BLACK, which turns
  // dark writing on a transparent PNG into nothing at all. White first.
  outCtx.fillStyle = '#fff';
  outCtx.fillRect(0, 0, size.width, size.height);
  outCtx.drawImage(
    await decoded(args.imageUrl),
    rect.x,
    rect.y,
    rect.width,
    rect.height,
    0,
    0,
    size.width,
    size.height,
  );
  const dataUrl = out.toDataURL('image/jpeg', 0.9);
  return { jpegBase64: dataUrl.slice(dataUrl.indexOf(',') + 1), dataUrl };
}
