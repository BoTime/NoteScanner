import { describe, it, expect } from 'vitest';
import { coverageBounds, cropRectInImage, fitWithin } from './crop';

/** An RGBA buffer that is opaque white inside `covered` and opaque black
 *  elsewhere — the two colours a 1-bit mask PNG decodes to. */
function rgbaMask(width: number, height: number, covered: Array<[number, number]>): Uint8Array {
  const data = new Uint8Array(width * height * 4);
  for (let i = 3; i < data.length; i += 4) data[i] = 255;
  for (const [x, y] of covered) {
    const i = (y * width + x) * 4;
    data[i] = data[i + 1] = data[i + 2] = 255;
  }
  return data;
}

describe('coverageBounds', () => {
  it('boxes the covered pixels, inclusive of both extremes', () => {
    const data = rgbaMask(8, 6, [
      [2, 1],
      [5, 1],
      [3, 4],
    ]);
    expect(coverageBounds(data, 8, 6)).toEqual({ x: 2, y: 1, width: 4, height: 4 });
  });

  it('boxes a single pixel as 1x1', () => {
    expect(coverageBounds(rgbaMask(4, 4, [[3, 0]]), 4, 4)).toEqual({
      x: 3,
      y: 0,
      width: 1,
      height: 1,
    });
  });

  it('returns null when nothing is covered', () => {
    expect(coverageBounds(rgbaMask(4, 4, []), 4, 4)).toBeNull();
  });

  it('does not count a transparent pixel, whatever its colour', () => {
    const data = rgbaMask(2, 1, [[0, 0]]);
    data[3] = 0; // alpha of pixel 0
    expect(coverageBounds(data, 2, 1)).toBeNull();
  });
});

describe('cropRectInImage', () => {
  it('scales a low-res mask box up into image pixels', () => {
    // A 4x-smaller mask: mask (10,5) 20x10 is image (40,20) 80x40.
    expect(
      cropRectInImage(
        { x: 10, y: 5, width: 20, height: 10 },
        { width: 256, height: 128 },
        { width: 1024, height: 512 },
        0,
      ),
    ).toEqual({ x: 40, y: 20, width: 80, height: 40 });
  });

  it('pads every side by a fraction of the longer edge', () => {
    // Longer edge 100, padding 10% → 10px on every side.
    expect(
      cropRectInImage(
        { x: 100, y: 100, width: 100, height: 50 },
        { width: 400, height: 400 },
        { width: 400, height: 400 },
        0.1,
      ),
    ).toEqual({ x: 90, y: 90, width: 120, height: 70 });
  });

  it('clamps the padded box to the image', () => {
    expect(
      cropRectInImage(
        { x: 0, y: 0, width: 400, height: 300 },
        { width: 400, height: 300 },
        { width: 400, height: 300 },
        0.5,
      ),
    ).toEqual({ x: 0, y: 0, width: 400, height: 300 });
  });

  it('rounds outward when the scale is not a whole number', () => {
    // 1024/256 = 4 across, 649/162 ≈ 4.006 down: the real default geometry.
    const rect = cropRectInImage(
      { x: 1, y: 1, width: 2, height: 2 },
      { width: 256, height: 162 },
      { width: 1024, height: 649 },
      0,
    );
    expect(rect.y).toBeLessThanOrEqual(1 * (649 / 162));
    expect(rect.y + rect.height).toBeGreaterThanOrEqual(3 * (649 / 162));
  });
});

describe('fitWithin', () => {
  it('leaves a crop that already fits untouched', () => {
    expect(fitWithin(300, 200, 1568)).toEqual({ width: 300, height: 200 });
  });

  it('shrinks the longer edge to the cap and keeps the aspect ratio', () => {
    expect(fitWithin(3136, 1568, 1568)).toEqual({ width: 1568, height: 784 });
  });

  it('never upscales', () => {
    expect(fitWithin(10, 10, 1568)).toEqual({ width: 10, height: 10 });
  });
});
