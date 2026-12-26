// @vitest-environment jsdom
//
// jsdom has no canvas, so `cropNote` is mocked, and `createOcrClient` is
// mocked so nothing reaches the network. The pricing module stays real: the
// cost line is the thing under test, not a stand-in for it.
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';

const cropNote = vi.fn();
const transcribe = vi.fn();
const createOcrClient = vi.fn();

vi.mock('./ocr/crop', () => ({ cropNote: (...args: unknown[]) => cropNote(...args) }));
vi.mock('./ocr/transcribe', async (importOriginal) => {
  const actual = await importOriginal<typeof import('./ocr/transcribe')>();
  return { ...actual, createOcrClient: (...args: unknown[]) => createOcrClient(...args) };
});

import { OcrPanel } from './OcrPanel';
import { OcrFailure } from './ocr/transcribe';

const IMAGE = { url: 'blob:photo', width: 1024, height: 649 };
const SEGMENTS = [
  { id: 'a', maskUrl: 'data:a' },
  { id: 'b', maskUrl: 'data:b' },
  { id: 'c', maskUrl: 'data:c' },
];

const text = (value: string, inputTokens = 500, outputTokens = 100) => ({
  kind: 'text' as const,
  text: value,
  usage: { inputTokens, outputTokens },
});

function renderPanel(props: Partial<Parameters<typeof OcrPanel>[0]> = {}) {
  return render(
    <OcrPanel
      image={IMAGE}
      segments={SEGMENTS}
      selected={new Set(['a', 'c'])}
      disabled={false}
      {...props}
    />,
  );
}

function typeKey(value = 'sk-ant-test') {
  fireEvent.change(screen.getByTestId('ocr-key'), { target: { value } });
}

beforeEach(() => {
  cropNote.mockReset();
  transcribe.mockReset();
  createOcrClient.mockReset();
  cropNote.mockImplementation(async ({ maskUrl }: { maskUrl: string }) => ({
    jpegBase64: `jpeg-of-${maskUrl}`,
    dataUrl: `data:image/jpeg;base64,${maskUrl}`,
  }));
  createOcrClient.mockResolvedValue({ transcribe });
});

afterEach(cleanup);

describe('OcrPanel visibility', () => {
  it('renders nothing until there are segments to transcribe', () => {
    renderPanel({ segments: [] });
    expect(screen.queryByTestId('ocr-panel')).toBeNull();
  });

  it('says where the crops and the key go', () => {
    renderPanel();
    const disclosure = screen.getByTestId('ocr-disclosure').textContent ?? '';
    expect(disclosure).toContain('Anthropic');
    expect(disclosure).toContain('never saved');
    expect(disclosure).toContain('api.anthropic.com');
  });
});

describe('OcrPanel: the key', () => {
  it('is a password field the browser is told not to remember', () => {
    renderPanel();
    const input = screen.getByTestId('ocr-key');
    expect(input.getAttribute('type')).toBe('password');
    expect(input.getAttribute('autocomplete')).toBe('off');
  });

  it('survives a change of image, so it is typed once per visit', () => {
    const view = renderPanel();
    typeKey('sk-ant-keep');
    // What TryItPage does on a new photo: segments empty out, then refill.
    view.rerender(
      <OcrPanel image={IMAGE} segments={[]} selected={new Set()} disabled={false} />,
    );
    view.rerender(
      <OcrPanel
        image={{ ...IMAGE, url: 'blob:other' }}
        segments={[{ id: 'a', maskUrl: 'data:a2' }]}
        selected={new Set(['a'])}
        disabled={false}
      />,
    );
    expect((screen.getByTestId('ocr-key') as HTMLInputElement).value).toBe('sk-ant-keep');
  });

  it('is passed to the client trimmed, and appears nowhere else in the page', async () => {
    transcribe.mockResolvedValue(text('hello'));
    const view = renderPanel();
    typeKey('  sk-ant-secret  ');

    fireEvent.click(screen.getByTestId('ocr-run'));
    await waitFor(() => expect(screen.getByTestId('ocr-cost')).toBeTruthy());

    expect(createOcrClient).toHaveBeenCalledWith('sk-ant-secret');
    // The field is uncontrolled, so its value is a property and not markup:
    // the serialised page must not contain the key at all. A controlled
    // input, a data- attribute or an echoed error message would each fail this.
    expect(view.container.innerHTML).not.toContain('sk-ant-secret');
  });
});

describe('OcrPanel: what can be run', () => {
  it('needs a key', () => {
    renderPanel();
    expect((screen.getByTestId('ocr-run') as HTMLButtonElement).disabled).toBe(true);
    typeKey();
    expect((screen.getByTestId('ocr-run') as HTMLButtonElement).disabled).toBe(false);
  });

  it('needs a selection, and says how to make one', () => {
    renderPanel({ selected: new Set() });
    typeKey();
    expect((screen.getByTestId('ocr-run') as HTMLButtonElement).disabled).toBe(true);
    expect(screen.getByTestId('ocr-hint').textContent).toContain('Select');
  });

  it('counts the selected notes on the button', () => {
    renderPanel();
    expect(screen.getByTestId('ocr-run').textContent).toBe('Transcribe 2 selected notes');
    cleanup();
    renderPanel({ selected: new Set(['b']) });
    expect(screen.getByTestId('ocr-run').textContent).toBe('Transcribe 1 selected note');
  });

  it('is held while a segmentation run is in flight', () => {
    renderPanel({ disabled: true });
    typeKey();
    expect((screen.getByTestId('ocr-run') as HTMLButtonElement).disabled).toBe(true);
  });
});

describe('OcrPanel: a transcription run', () => {
  it('sends only the selected notes, each cropped from its own mask', async () => {
    transcribe.mockImplementation(async ({ jpegBase64 }: { jpegBase64: string }) =>
      text(`read ${jpegBase64}`),
    );
    renderPanel();
    typeKey();

    fireEvent.click(screen.getByTestId('ocr-run'));

    await waitFor(() =>
      expect(screen.getByTestId('ocr-text-c').textContent).toBe('read jpeg-of-data:c'),
    );
    expect(screen.getByTestId('ocr-text-a').textContent).toBe('read jpeg-of-data:a');
    expect(screen.queryByTestId('ocr-row-b')).toBeNull();
    expect(cropNote.mock.calls.map(([args]) => args.maskUrl).sort()).toEqual(['data:a', 'data:c']);
    expect(cropNote.mock.calls[0][0]).toMatchObject({
      imageUrl: 'blob:photo',
      imageWidth: 1024,
      imageHeight: 649,
    });
    expect(transcribe).toHaveBeenCalledTimes(2);
  });

  it('labels rows the way the viewer menu does', async () => {
    transcribe.mockResolvedValue(text('x'));
    renderPanel();
    typeKey();
    fireEvent.click(screen.getByTestId('ocr-run'));
    await waitFor(() => expect(screen.getByTestId('ocr-cost')).toBeTruthy());
    expect(screen.getByTestId('ocr-row-a').textContent).toContain('Segment #1');
    expect(screen.getByTestId('ocr-row-c').textContent).toContain('Segment #3');
  });

  it('uses the default model unless another is chosen', async () => {
    transcribe.mockResolvedValue(text('x'));
    renderPanel({ selected: new Set(['a']) });
    typeKey();
    fireEvent.click(screen.getByTestId('ocr-run'));
    await waitFor(() => expect(transcribe).toHaveBeenCalledTimes(1));
    expect(transcribe.mock.calls[0][0].model).toBe('claude-opus-5-6');

    fireEvent.click(screen.getByTestId('ocr-model-claude-haiku-5-5'));
    expect(screen.getByTestId('ocr-model-claude-haiku-5-5').getAttribute('aria-pressed')).toBe(
      'true',
    );
    await waitFor(() =>
      expect((screen.getByTestId('ocr-run') as HTMLButtonElement).disabled).toBe(false),
    );
    fireEvent.click(screen.getByTestId('ocr-run'));
    await waitFor(() => expect(transcribe).toHaveBeenCalledTimes(2));
    expect(transcribe.mock.calls[1][0].model).toBe('claude-haiku-5-5');
  });
});

describe('OcrPanel: cost', () => {
  it('totals tokens and prices them at the chosen model', async () => {
    transcribe.mockResolvedValueOnce(text('one', 500, 100));
    transcribe.mockResolvedValueOnce(text('two', 700, 200));
    renderPanel();
    typeKey();

    fireEvent.click(screen.getByTestId('ocr-run'));

    // Opus 5.6: (1200 * $4 + 300 * $20) / 1e6 = $0.0108
    await waitFor(() =>
      expect(screen.getByTestId('ocr-cost').textContent).toBe(
        '2 notes · 1200 tokens in · 300 tokens out · about $0.0108',
      ),
    );
    expect(screen.getByTestId('ocr-session-cost').textContent).toContain('about $0.0108');
  });

  it('keeps a running total across runs, each priced at its own model', async () => {
    transcribe.mockResolvedValue(text('x', 1000, 1000));
    renderPanel({ selected: new Set(['a']) });
    typeKey();

    fireEvent.click(screen.getByTestId('ocr-run'));
    // Opus 5.6: $0.004 + $0.02 = $0.0240
    await waitFor(() =>
      expect(screen.getByTestId('ocr-session-cost').textContent).toContain('$0.0240'),
    );

    fireEvent.click(screen.getByTestId('ocr-model-claude-sonnet-5-6'));
    fireEvent.click(screen.getByTestId('ocr-run'));
    // Sonnet 5.6 adds $0.002 + $0.01 = $0.0120; the run line shows only this run.
    await waitFor(() =>
      expect(screen.getByTestId('ocr-session-cost').textContent).toContain('$0.0360'),
    );
    expect(screen.getByTestId('ocr-cost').textContent).toContain('about $0.0120');
  });

  it('counts a declined note, because it was billed', async () => {
    transcribe.mockResolvedValueOnce({
      kind: 'declined',
      message: 'Declined by policy.',
      usage: { inputTokens: 412, outputTokens: 0 },
    });
    renderPanel({ selected: new Set(['a']) });
    typeKey();

    fireEvent.click(screen.getByTestId('ocr-run'));

    await waitFor(() =>
      expect(screen.getByTestId('ocr-text-a').textContent).toBe('Declined by policy.'),
    );
    expect(screen.getByTestId('ocr-row-a').getAttribute('data-status')).toBe('problem');
    expect(screen.getByTestId('ocr-cost').textContent).toContain('412 tokens in');
  });
});

describe('OcrPanel: failures', () => {
  it('stops at a rejected key instead of repeating the error per note', async () => {
    transcribe.mockRejectedValue(new OcrFailure('Anthropic did not accept that API key.', true));
    renderPanel({ selected: new Set(['a', 'b', 'c']) });
    typeKey();

    fireEvent.click(screen.getByTestId('ocr-run'));

    const error = await screen.findByTestId('ocr-error');
    expect(error.textContent).toBe('Anthropic did not accept that API key.');
    await waitFor(() =>
      expect((screen.getByTestId('ocr-key') as HTMLInputElement).disabled).toBe(false),
    );
    for (const id of ['a', 'b', 'c']) {
      expect(screen.getByTestId(`ocr-row-${id}`).getAttribute('data-status')).toBe('problem');
    }
    expect(screen.queryByTestId('ocr-cost')).toBeNull();
  });

  it('never calls a note "not sent" when its crop had already left', async () => {
    // 'a' is rejected for its key; 'b' and 'c' are in flight beside it and 'd'
    // is still queued. Only 'd' was truly never sent.
    transcribe.mockImplementation(({ jpegBase64 }: { jpegBase64: string }) =>
      jpegBase64.endsWith(':a')
        ? new Promise((_, reject) =>
            setTimeout(() => reject(new OcrFailure('Anthropic did not accept that API key.', true)), 5),
          )
        : new Promise(() => {}),
    );
    renderPanel({
      segments: [...SEGMENTS, { id: 'd', maskUrl: 'data:d' }],
      selected: new Set(['a', 'b', 'c', 'd']),
    });
    typeKey();

    fireEvent.click(screen.getByTestId('ocr-run'));
    await screen.findByTestId('ocr-error');

    for (const id of ['a', 'b', 'c']) {
      expect(screen.getByTestId(`ocr-text-${id}`).textContent).toBe(
        'Sent, but no answer came back.',
      );
    }
    expect(screen.getByTestId('ocr-text-d').textContent).toBe('Not sent.');
    expect(screen.getByTestId('ocr-uncounted')).toBeTruthy();
  });

  it('keeps going past one note that fails for its own reasons', async () => {
    transcribe.mockImplementation(async ({ jpegBase64 }: { jpegBase64: string }) => {
      if (jpegBase64.endsWith(':a')) throw new OcrFailure('Rate limited by Anthropic.', false);
      return text('fine');
    });
    renderPanel();
    typeKey();

    fireEvent.click(screen.getByTestId('ocr-run'));

    await waitFor(() => expect(screen.getByTestId('ocr-text-c').textContent).toBe('fine'));
    expect(screen.getByTestId('ocr-text-a').textContent).toBe('Rate limited by Anthropic.');
    expect(screen.queryByTestId('ocr-error')).toBeNull();
  });

  it('does not send a segment whose mask covers nothing', async () => {
    cropNote.mockResolvedValueOnce(null);
    renderPanel({ selected: new Set(['a']) });
    typeKey();

    fireEvent.click(screen.getByTestId('ocr-run'));

    await waitFor(() =>
      expect(screen.getByTestId('ocr-text-a').textContent).toBe(
        'This segment covers nothing to read.',
      ),
    );
    expect(transcribe).not.toHaveBeenCalled();
  });
});

describe('OcrPanel: results belong to the segments they were read from', () => {
  it('drops the rows and cancels the run when the segments are replaced', async () => {
    let finish: (outcome: unknown) => void = () => {};
    let seenSignal: AbortSignal | undefined;
    transcribe.mockImplementationOnce(({ signal }: { signal: AbortSignal }) => {
      seenSignal = signal;
      return new Promise((resolve) => {
        finish = resolve;
      });
    });
    const view = renderPanel({ selected: new Set(['a']) });
    typeKey();
    fireEvent.click(screen.getByTestId('ocr-run'));
    await waitFor(() => expect(transcribe).toHaveBeenCalledTimes(1));

    // A new run reuses id 'a' for a different note.
    view.rerender(
      <OcrPanel
        image={IMAGE}
        segments={[{ id: 'a', maskUrl: 'data:new' }]}
        selected={new Set()}
        disabled={false}
      />,
    );

    expect(seenSignal?.aborted).toBe(true);
    expect(screen.queryByTestId('ocr-results')).toBeNull();

    // The old answer arrives late. It must not appear against the new note —
    // but it was billed, so it still counts toward the visit's total.
    finish(text('stale answer', 1000, 1000));
    await waitFor(() =>
      expect(screen.getByTestId('ocr-session-cost').textContent).toContain('$0.0240'),
    );
    expect(screen.queryByTestId('ocr-results')).toBeNull();
    expect(screen.queryByText('stale answer')).toBeNull();
    expect((screen.getByTestId('ocr-key') as HTMLInputElement).disabled).toBe(false);
  });

  it('stops on request and frees the panel', async () => {
    let seenSignal: AbortSignal | undefined;
    transcribe.mockImplementation(({ signal }: { signal: AbortSignal }) => {
      seenSignal = signal;
      return new Promise(() => {});
    });
    renderPanel({ selected: new Set(['a']) });
    typeKey();
    fireEvent.click(screen.getByTestId('ocr-run'));
    await waitFor(() => expect(transcribe).toHaveBeenCalledTimes(1));

    fireEvent.click(screen.getByTestId('ocr-stop'));

    expect(seenSignal?.aborted).toBe(true);
    expect(screen.getByTestId('ocr-text-a').textContent).toBe(
      'Stopped after it was sent — it may still be billed.',
    );
    expect((screen.getByTestId('ocr-run') as HTMLButtonElement).disabled).toBe(false);
    // A cancelled request returns no usage, so the page cannot count it — and
    // has to say so rather than show a total that looks complete.
    expect(screen.getByTestId('ocr-uncounted').textContent).toContain('may still be billed');
  });

  it('tells a stopped note that was sent from one that never left', async () => {
    transcribe.mockImplementation(() => new Promise(() => {}));
    // Four notes, three at a time: 'd' is still queued when Stop is pressed.
    renderPanel({
      segments: [...SEGMENTS, { id: 'd', maskUrl: 'data:d' }],
      selected: new Set(['a', 'b', 'c', 'd']),
    });
    typeKey();
    fireEvent.click(screen.getByTestId('ocr-run'));
    await waitFor(() => expect(transcribe).toHaveBeenCalledTimes(3));

    fireEvent.click(screen.getByTestId('ocr-stop'));

    expect(screen.getByTestId('ocr-text-a').textContent).toContain('after it was sent');
    expect(screen.getByTestId('ocr-text-d').textContent).toBe('Stopped before it was sent.');
  });

  it('treats the rejection of an aborted request as a stop, not as a failure', async () => {
    // What the real SDK does on abort: the pending call REJECTS, with no usage.
    transcribe.mockImplementation(
      ({ signal }: { signal: AbortSignal }) =>
        new Promise((_, reject) => {
          signal.addEventListener('abort', () => reject(new Error('Request was aborted.')));
        }),
    );
    renderPanel({ selected: new Set(['a']) });
    typeKey();
    fireEvent.click(screen.getByTestId('ocr-run'));
    await waitFor(() => expect(transcribe).toHaveBeenCalledTimes(1));

    fireEvent.click(screen.getByTestId('ocr-stop'));
    await waitFor(() =>
      expect((screen.getByTestId('ocr-run') as HTMLButtonElement).disabled).toBe(false),
    );

    expect(screen.queryByTestId('ocr-error')).toBeNull();
    expect(screen.getByTestId('ocr-text-a').textContent).not.toContain('aborted');
    expect(screen.queryByTestId('ocr-cost')).toBeNull();
    expect(screen.queryByTestId('ocr-session-cost')).toBeNull();
    expect(screen.getByTestId('ocr-uncounted')).toBeTruthy();
  });

  it('keeps a late answer from a stopped run out of the next run\'s cost line', async () => {
    let finishOld: (outcome: unknown) => void = () => {};
    transcribe.mockImplementationOnce(
      () =>
        new Promise((resolve) => {
          finishOld = resolve;
        }),
    );
    renderPanel({ selected: new Set(['a']) });
    typeKey();
    fireEvent.click(screen.getByTestId('ocr-run'));
    await waitFor(() => expect(transcribe).toHaveBeenCalledTimes(1));
    fireEvent.click(screen.getByTestId('ocr-stop'));

    let finishNew: (outcome: unknown) => void = () => {};
    transcribe.mockImplementationOnce(
      () =>
        new Promise((resolve) => {
          finishNew = resolve;
        }),
    );
    fireEvent.click(screen.getByTestId('ocr-run'));
    await waitFor(() => expect(transcribe).toHaveBeenCalledTimes(2));

    // The OLD run's answer lands while the new run is in flight.
    finishOld(text('old', 1000, 1000));
    await waitFor(() =>
      expect(screen.getByTestId('ocr-session-cost').textContent).toContain('$0.0240'),
    );
    expect(screen.queryByTestId('ocr-cost')).toBeNull();
    expect(screen.queryByText('old')).toBeNull();

    finishNew(text('new', 500, 100));
    // The run line is the new run's alone; the visit total has both.
    await waitFor(() =>
      expect(screen.getByTestId('ocr-cost').textContent).toBe(
        '1 note · 500 tokens in · 100 tokens out · about $0.0040',
      ),
    );
    expect(screen.getByTestId('ocr-text-a').textContent).toBe('new');
    expect(screen.getByTestId('ocr-session-cost').textContent).toContain('$0.0280');
  });
});
