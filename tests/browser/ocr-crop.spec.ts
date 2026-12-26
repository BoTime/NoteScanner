import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { expect, test } from '@playwright/test';
import { encodeMaskPng } from '../../src/segmenter/core/mask-encode';
import { startHarnessServer } from './dev-server';

/**
 * `cropNote` in a real engine. Its arithmetic is unit-tested in
 * `site/ocr/crop.test.ts`, but the half that matters most — decoding a real
 * 1-bit mask PNG, scaling its box into the photo, and cutting the right
 * pixels out — needs a canvas, which jsdom does not have. The one spec that
 * drives this through the real page needs a WebGPU adapter and so never runs
 * in CI; this one needs nothing but a browser.
 */

const cropModule = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  '..',
  '..',
  'site',
  'ocr',
  'crop.ts',
);

let server: { url: string; close: () => Promise<void> };

test.beforeAll(async () => {
  server = await startHarnessServer();
});

test.afterAll(async () => {
  await server?.close();
});

// A 400x300 "photo": blue everywhere, with one red 80x60 "note" at (200,100).
const IMAGE = { width: 400, height: 300 };
const NOTE = { x: 200, y: 100, width: 80, height: 60 };
// The mask is a quarter of the photo's size on each axis, as the segmenter's
// default low-res encode makes it — so the note is (50,25) 20x15 in mask space.
const MASK = { width: 100, height: 75 };

function maskCoverage(covered: boolean): Uint8Array {
  const coverage = new Uint8Array(MASK.width * MASK.height);
  if (!covered) return coverage;
  for (let y = 25; y < 40; y++) {
    for (let x = 50; x < 70; x++) coverage[y * MASK.width + x] = 1;
  }
  return coverage;
}

interface CropReport {
  width: number;
  height: number;
  centre: number[];
  corner: number[];
  base64Head: string;
  dataUrlHead: string;
}

async function cropInPage(
  page: import('@playwright/test').Page,
  maskUrl: string,
): Promise<CropReport | null> {
  await page.goto(server.url);
  return page.evaluate(
    async ({ moduleUrl, maskUrl, image, note }) => {
      const { cropNote } = (await import(/* @vite-ignore */ moduleUrl)) as typeof import('../../site/ocr/crop');

      const photo = document.createElement('canvas');
      photo.width = image.width;
      photo.height = image.height;
      const ctx = photo.getContext('2d')!;
      ctx.fillStyle = 'rgb(0, 0, 255)';
      ctx.fillRect(0, 0, image.width, image.height);
      ctx.fillStyle = 'rgb(255, 0, 0)';
      ctx.fillRect(note.x, note.y, note.width, note.height);

      const crop = await cropNote({
        imageUrl: photo.toDataURL('image/png'),
        imageWidth: image.width,
        imageHeight: image.height,
        maskUrl,
      });
      if (!crop) return null;

      const img = new Image();
      img.src = crop.dataUrl;
      await img.decode();
      const read = document.createElement('canvas');
      read.width = img.naturalWidth;
      read.height = img.naturalHeight;
      const readCtx = read.getContext('2d')!;
      readCtx.drawImage(img, 0, 0);
      const at = (x: number, y: number) => Array.from(readCtx.getImageData(x, y, 1, 1).data);
      return {
        width: img.naturalWidth,
        height: img.naturalHeight,
        centre: at(Math.floor(img.naturalWidth / 2), Math.floor(img.naturalHeight / 2)),
        corner: at(0, 0),
        base64Head: crop.jpegBase64.slice(0, 4),
        dataUrlHead: crop.dataUrl.slice(0, 23),
      };
    },
    { moduleUrl: `/@fs${cropModule}`, maskUrl, image: IMAGE, note: NOTE },
  );
}

test('cuts the note, not the photo, out of a low-res mask', async ({ page }) => {
  const maskUrl = await encodeMaskPng(maskCoverage(true), MASK.width, MASK.height);

  const crop = await cropInPage(page, maskUrl);

  if (!crop) throw new Error('cropNote returned null for a covered mask');
  // The note is 80x60 in the photo; padding is 4% of the longer edge (3.2px),
  // rounded outward: x 196..284, y 96..164.
  expect({ width: crop.width, height: crop.height }).toEqual({ width: 88, height: 68 });
  // JPEG is lossy, so colours are compared by dominance rather than exactly.
  const [r, g, b] = crop.centre;
  expect(r, `centre pixel ${crop.centre}`).toBeGreaterThan(200);
  expect(b, `centre pixel ${crop.centre}`).toBeLessThan(80);
  expect(g).toBeLessThan(80);
  // The corner is padding: photo background, not note.
  expect(crop.corner[2], `corner pixel ${crop.corner}`).toBeGreaterThan(170);
  expect(crop.corner[0], `corner pixel ${crop.corner}`).toBeLessThan(90);
});

test('hands the API a bare base64 JPEG', async ({ page }) => {
  const maskUrl = await encodeMaskPng(maskCoverage(true), MASK.width, MASK.height);

  const crop = await cropInPage(page, maskUrl);

  if (!crop) throw new Error('cropNote returned null for a covered mask');
  expect(crop.dataUrlHead).toBe('data:image/jpeg;base64,');
  // Every JPEG starts FF D8 FF, which is "/9j/" in base64. A `data:` prefix
  // left on, or a PNG the engine fell back to, would both fail this.
  expect(crop.base64Head).toBe('/9j/');
});

test('puts a transparent photo on white, not on JPEG black', async ({ page }) => {
  // Dark writing on a transparent PNG would vanish into the black that JPEG
  // substitutes for alpha. The whole mask is covered, the photo is empty.
  const coverage = new Uint8Array(MASK.width * MASK.height).fill(1);
  const maskUrl = await encodeMaskPng(coverage, MASK.width, MASK.height);
  await page.goto(server.url);

  const centre = await page.evaluate(
    async ({ moduleUrl, maskUrl, image }) => {
      const { cropNote } = (await import(/* @vite-ignore */ moduleUrl)) as typeof import('../../site/ocr/crop');
      const photo = document.createElement('canvas');
      photo.width = image.width;
      photo.height = image.height;
      photo.getContext('2d'); // never drawn on: fully transparent
      const crop = await cropNote({
        imageUrl: photo.toDataURL('image/png'),
        imageWidth: image.width,
        imageHeight: image.height,
        maskUrl,
      });
      if (!crop) return null;
      const img = new Image();
      img.src = crop.dataUrl;
      await img.decode();
      const read = document.createElement('canvas');
      read.width = img.naturalWidth;
      read.height = img.naturalHeight;
      const ctx = read.getContext('2d')!;
      ctx.drawImage(img, 0, 0);
      return Array.from(ctx.getImageData(read.width >> 1, read.height >> 1, 1, 1).data);
    },
    { moduleUrl: `/@fs${cropModule}`, maskUrl, image: IMAGE },
  );

  if (!centre) throw new Error('cropNote returned null for a covered mask');
  for (const channel of centre.slice(0, 3)) expect(channel, `pixel ${centre}`).toBeGreaterThan(240);
});

test('returns null for a mask that covers nothing', async ({ page }) => {
  const maskUrl = await encodeMaskPng(maskCoverage(false), MASK.width, MASK.height);
  expect(await cropInPage(page, maskUrl)).toBeNull();
});
