import { expect, test } from '@playwright/test';
import { SITE_URL } from './site-url';

// A cold run downloads tens of megabytes of ONNX weights and then does roughly
// 7 s of GPU work; the default 30 s timeout is nowhere near it.
test.setTimeout(10 * 60 * 1000);

test.describe('a real segmentation on a real adapter (AC6)', () => {
  test.skip(({ browserName }) => browserName !== 'chromium', 'needs a WebGPU adapter');

  test('runs end to end, names the download, selects a segment and transcribes it', async ({ page }) => {
    const progressLines: string[] = [];
    await page.goto(SITE_URL);

    const adapter = await page.evaluate(async () => {
      const gpu = (navigator as unknown as { gpu?: { requestAdapter(): Promise<unknown> } }).gpu;
      if (!gpu) return false;
      return Boolean(await gpu.requestAdapter());
    });
    if (!adapter) {
      // npm run test:site:gpu sets this. A silent skip there would let a run
      // with no adapter report the same green as a run that segmented an image.
      expect(
        process.env.REQUIRE_WEBGPU,
        'REQUIRE_WEBGPU is set but this browser yielded no WebGPU adapter — run it headed on a machine with a GPU',
      ).toBeFalsy();
      test.skip(true, 'no WebGPU adapter in this browser');
    }

    const progress = page.getByTestId('run-progress');
    // Sample every distinct progress line the run passes through, so the
    // assertions below are about what a visitor actually saw.
    const poll = setInterval(() => {
      void progress
        .textContent({ timeout: 500 })
        .then((text) => {
          if (text && progressLines.at(-1) !== text) progressLines.push(text);
        })
        .catch(() => {});
    }, 200);

    await page.getByTestId('run-segmentation').click();
    // Wait on the stats line, which renders real text — never on a box that is
    // 0px tall until a result arrives.
    await expect(page.getByTestId('run-stats')).toBeVisible({ timeout: 9 * 60 * 1000 });
    clearInterval(poll);

    // `?? ''` rather than a non-null assertion: textContent is `string | null`
    // and `tsc --noEmit -p tsconfig.tests.json` is strict.
    const stats = (await page.getByTestId('run-stats').textContent()) ?? '';
    expect(stats).toMatch(/^\d+ segments · \d+\.\d s$/);
    expect(Number(stats.split(' ')[0]), 'the run returned no segments').toBeGreaterThan(0);
    expect(await page.getByTestId('run-error').count()).toBe(0);

    // The download is named, and distinctly from the per-batch phases.
    const seen = progressLines.join(' | ');
    expect(
      progressLines.some((line) => /Downloading the model \(first run only\)/.test(line)),
      'progress lines seen: ' + seen,
    ).toBe(true);
    expect(
      progressLines.some((line) =>
        /^(encode|decode|filter|nms|resample|mask-encode) \d+\/\d+$/.test(line),
      ),
      'progress lines seen: ' + seen,
    ).toBe(true);

    // Click-to-select works on real output. Clicking and asserting nothing
    // would pass just as well with click-to-select dead, so this reads the
    // selection count the page exposes and requires it to actually rise.
    const shown = page.getByTestId('site-image');
    expect(await shown.getAttribute('data-selected')).toBe('0');

    const canvas = page.locator('canvas').first();
    const box = await canvas.boundingBox();
    // Thrown, not asserted: a null box must stop the test here, and `expect`
    // alone would leave `box` typed `null` for the clicks below.
    if (!box) throw new Error('the viewer canvas has no layout box');

    // Selecting is two steps, not one: a canvas click hit-tests the masks and
    // opens a role="menu" of what is under the cursor, and the "Select" item
    // in it is what actually changes the selection. A test that only clicked
    // the canvas would pass with selection entirely broken.
    const menu = page.getByRole('menu');
    // Several points, because any single one may land on background rather
    // than on a mask — that would be a flaky test, not a real failure.
    const spots = [0.5, 0.35, 0.65].flatMap((x) => [0.5, 0.35, 0.65].map((y) => ({ x, y })));
    let opened = false;
    for (const spot of spots) {
      await canvas.click({ position: { x: box.width * spot.x, y: box.height * spot.y } });
      if (await menu.isVisible().catch(() => false)) {
        opened = true;
        break;
      }
    }
    expect(opened, 'no click anywhere on the viewer hit a mask').toBe(true);

    await menu.getByRole('menuitem', { name: /- Select$/ }).first().click();

    expect(
      Number(await shown.getAttribute('data-selected')),
      'the Select menu item did not change the selection',
    ).toBeGreaterThan(0);

    // --- Transcription with a self-provided key (issue #27) ----------------
    // Runs on the segments the real model just produced, because nothing else
    // yields real mask PNGs at the real low-res geometry. Only the Anthropic
    // endpoint is faked: no real key exists here and none must be needed.
    const KEY = 'sk-ant-playwright-not-a-real-key';
    const apiCalls: Array<{ headers: Record<string, string>; body: any }> = [];
    const hostsAfterTranscribe = new Set<string>();
    let recordingHosts = false;
    page.on('request', (req) => {
      const url = new URL(req.url());
      if (recordingHosts && /^https?:$/.test(url.protocol) && !req.url().startsWith(SITE_URL)) {
        hostsAfterTranscribe.add(url.host);
      }
    });
    await page.route('https://api.anthropic.com/**', async (route) => {
      const req = route.request();
      const cors = {
        'access-control-allow-origin': '*',
        'access-control-allow-headers': '*',
        'access-control-allow-methods': 'POST, OPTIONS',
      };
      if (req.method() === 'OPTIONS') {
        await route.fulfill({ status: 204, headers: cors });
        return;
      }
      const body = req.postDataJSON();
      apiCalls.push({ headers: req.headers(), body });
      await route.fulfill({
        status: 200,
        headers: { ...cors, 'content-type': 'application/json' },
        body: JSON.stringify({
          id: 'msg_playwright',
          type: 'message',
          role: 'assistant',
          model: body.model,
          content: [{ type: 'text', text: 'Buy milk\nCall Sam' }],
          stop_reason: 'end_turn',
          stop_sequence: null,
          stop_details: null,
          usage: { input_tokens: 500, output_tokens: 120 },
        }),
      });
    });

    const selectedCount = Number(await shown.getAttribute('data-selected'));
    const runOcr = page.getByTestId('ocr-run');
    await expect(page.getByTestId('ocr-panel')).toBeVisible();
    // No key yet: the button names the selection but cannot be pressed.
    await expect(runOcr).toHaveText(
      `Transcribe ${selectedCount} selected ${selectedCount === 1 ? 'note' : 'notes'}`,
    );
    await expect(runOcr).toBeDisabled();

    await page.getByTestId('ocr-key').fill(KEY);
    recordingHosts = true;
    await runOcr.click();

    // Opus 5.6 is the default: (500 * $4 + 120 * $20) / 1e6 = $0.0044 a note.
    const noun = selectedCount === 1 ? 'note' : 'notes';
    await expect(page.getByTestId('ocr-cost')).toHaveText(
      `${selectedCount} ${noun} · ${500 * selectedCount} tokens in · ${120 * selectedCount} tokens out · about $${(0.0044 * selectedCount).toFixed(4)}`,
    );
    await expect(page.getByTestId('ocr-results').locator('li[data-status="done"]')).toHaveCount(
      selectedCount,
    );
    await expect(page.getByTestId('ocr-results')).toContainText('Buy milk');

    // The request is what the API actually requires from a browser, carries
    // the typed key, and carries a JPEG of a CROP rather than the whole photo.
    expect(apiCalls).toHaveLength(selectedCount);
    const call = apiCalls[0];
    // SDK 1.x sends an API key as a bearer token rather than as `x-api-key`.
    expect(call.headers['authorization']).toBe(`Bearer ${KEY}`);
    expect(call.headers['anthropic-dangerous-direct-browser-access']).toBe('true');
    expect(call.body.model).toBe('claude-opus-5-6');
    const sent = call.body.messages[0].content[0];
    expect(sent.type).toBe('image');
    expect(sent.source.media_type).toBe('image/jpeg');
    expect(sent.source.data.slice(0, 4)).toBe('/9j/');
    const thumb = await page
      .getByTestId('ocr-results')
      .locator('img')
      .first()
      .evaluate((img: HTMLImageElement) => ({ w: img.naturalWidth, h: img.naturalHeight }));
    const photo = {
      w: Number(await shown.getAttribute('data-width')),
      h: Number(await shown.getAttribute('data-height')),
    };
    expect(thumb.w).toBeGreaterThan(0);
    expect(
      thumb.w * thumb.h,
      `crop ${thumb.w}x${thumb.h} of a ${photo.w}x${photo.h} photo`,
    ).toBeLessThan(photo.w * photo.h);

    // The key went to Anthropic and nowhere else, and was kept nowhere.
    expect([...hostsAfterTranscribe]).toEqual(['api.anthropic.com']);
    const kept = await page.evaluate(() => ({
      local: JSON.stringify(Object.entries(localStorage)),
      session: JSON.stringify(Object.entries(sessionStorage)),
      cookie: document.cookie,
      url: location.href,
    }));
    for (const [where, value] of Object.entries(kept)) {
      expect(value, `the key was found in ${where}`).not.toContain(KEY);
    }
    expect(await page.content(), 'the key was found in the page markup').not.toContain(KEY);

    await page.screenshot({ path: 'test-results/ocr-panel.png', fullPage: true });

    // Printed, not just asserted: this is the AC6 evidence the run records.
    console.log('progress lines:', seen);
    console.log('stat line:', stats);
  });
});
