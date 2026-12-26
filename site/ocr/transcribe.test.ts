import { describe, it, expect, vi, beforeEach } from 'vitest';

const create = vi.fn();
const constructed: unknown[] = [];

// The real error classes stay real — the point of half these tests is which
// typed error maps to which message — and only the network call is replaced.
vi.mock('@anthropic-ai/sdk', async (importOriginal) => {
  const actual = await importOriginal<typeof import('@anthropic-ai/sdk')>();
  class FakeAnthropic {
    static APIError = actual.default.APIError;
    static APIUserAbortError = actual.default.APIUserAbortError;
    static APIConnectionError = actual.default.APIConnectionError;
    static AuthenticationError = actual.default.AuthenticationError;
    static PermissionDeniedError = actual.default.PermissionDeniedError;
    static RateLimitError = actual.default.RateLimitError;
    messages = { create };
    constructor(options: unknown) {
      constructed.push(options);
    }
  }
  return { ...actual, default: FakeAnthropic };
});

import Anthropic from '@anthropic-ai/sdk';
import { OcrFailure, createOcrClient } from './transcribe';

function message(overrides: Record<string, unknown> = {}) {
  return {
    stop_reason: 'end_turn',
    stop_details: null,
    content: [{ type: 'text', text: 'Buy milk' }],
    usage: { input_tokens: 500, output_tokens: 120 },
    ...overrides,
  };
}

const ARGS = { model: 'claude-opus-5-6', jpegBase64: 'QUJD' } as const;

beforeEach(() => {
  create.mockReset();
  constructed.length = 0;
});

describe('createOcrClient', () => {
  it('builds a browser client with exactly the key it was given', async () => {
    await createOcrClient('sk-ant-test');
    expect(constructed).toEqual([{ apiKey: 'sk-ant-test', dangerouslyAllowBrowser: true }]);
  });
});

describe('transcribe: the request', () => {
  it('sends the crop as a base64 JPEG on the chosen model at low effort', async () => {
    create.mockResolvedValueOnce(message());
    const signal = new AbortController().signal;
    const client = await createOcrClient('sk-ant-test');

    await client.transcribe({ ...ARGS, model: 'claude-haiku-5-5', signal });

    const [body, options] = create.mock.calls[0];
    expect(body.model).toBe('claude-haiku-5-5');
    expect(body.output_config).toEqual({ effort: 'low' });
    expect(body.messages[0].content[0]).toEqual({
      type: 'image',
      source: { type: 'base64', media_type: 'image/jpeg', data: 'QUJD' },
    });
    expect(options.signal).toBe(signal);
  });
});

describe('transcribe: the response', () => {
  it('returns the text and the usage', async () => {
    create.mockResolvedValueOnce(message());
    const client = await createOcrClient('k');
    expect(await client.transcribe(ARGS)).toEqual({
      kind: 'text',
      text: 'Buy milk',
      usage: { inputTokens: 500, outputTokens: 120 },
    });
  });

  it('skips thinking blocks and joins text blocks', async () => {
    create.mockResolvedValueOnce(
      message({
        content: [
          { type: 'thinking', thinking: '' },
          { type: 'text', text: 'Line one\n' },
          { type: 'text', text: 'Line two  ' },
        ],
      }),
    );
    const client = await createOcrClient('k');
    const outcome = await client.transcribe(ARGS);
    expect(outcome).toMatchObject({ kind: 'text', text: 'Line one\nLine two' });
  });

  it('reports a refusal as declined, with its explanation and its usage', async () => {
    create.mockResolvedValueOnce(
      message({
        stop_reason: 'refusal',
        stop_details: { type: 'refusal', category: null, explanation: 'Declined by policy.' },
        content: [],
        usage: { input_tokens: 412, output_tokens: 0 },
      }),
    );
    const client = await createOcrClient('k');
    expect(await client.transcribe(ARGS)).toEqual({
      kind: 'declined',
      message: 'Declined by policy.',
      usage: { inputTokens: 412, outputTokens: 0 },
    });
  });

  it('falls back to its own wording when a refusal carries no explanation', async () => {
    create.mockResolvedValueOnce(message({ stop_reason: 'refusal', content: [] }));
    const client = await createOcrClient('k');
    expect(await client.transcribe(ARGS)).toMatchObject({
      kind: 'declined',
      message: 'The model declined this image.',
    });
  });

  it('does not pass a truncated answer off as the transcription', async () => {
    create.mockResolvedValueOnce(message({ stop_reason: 'max_tokens' }));
    const client = await createOcrClient('k');
    expect(await client.transcribe(ARGS)).toMatchObject({
      kind: 'declined',
      message: 'The answer was cut off before it finished.',
    });
  });

  it('reports an empty answer rather than an empty transcription', async () => {
    create.mockResolvedValueOnce(message({ content: [{ type: 'text', text: '   ' }] }));
    const client = await createOcrClient('k');
    expect(await client.transcribe(ARGS)).toMatchObject({ kind: 'declined' });
  });
});

describe('transcribe: failures', () => {
  const headers = new Headers();

  it('calls a rejected key fatal, and never echoes the key', async () => {
    create.mockRejectedValueOnce(
      new Anthropic.AuthenticationError(401, undefined, 'invalid x-api-key', headers),
    );
    const client = await createOcrClient('sk-ant-secret');

    const failure = await client.transcribe(ARGS).catch((thrown) => thrown);

    expect(failure).toBeInstanceOf(OcrFailure);
    expect(failure.fatal).toBe(true);
    expect(failure.message).toBe('Anthropic did not accept that API key.');
    expect(failure.message).not.toContain('sk-ant-secret');
  });

  it('calls a rate limit retryable', async () => {
    create.mockRejectedValueOnce(new Anthropic.RateLimitError(429, undefined, 'slow', headers));
    const client = await createOcrClient('k');
    const failure = await client.transcribe(ARGS).catch((thrown) => thrown);
    expect(failure).toBeInstanceOf(OcrFailure);
    expect(failure.fatal).toBe(false);
  });

  it('names the host when the request never arrived', async () => {
    create.mockRejectedValueOnce(new Anthropic.APIConnectionError({ message: 'offline' }));
    const client = await createOcrClient('k');
    const failure = await client.transcribe(ARGS).catch((thrown) => thrown);
    expect(failure.message).toBe('Could not reach api.anthropic.com.');
  });

  it('passes the API message through for any other API error', async () => {
    create.mockRejectedValueOnce(
      new Anthropic.APIError(400, undefined, 'retention requirement not met', headers),
    );
    const client = await createOcrClient('k');
    const failure = await client.transcribe(ARGS).catch((thrown) => thrown);
    expect(failure).toBeInstanceOf(OcrFailure);
    expect(failure.message).toContain('retention requirement not met');
  });

  it('lets an abort through as an abort, not as a failure', async () => {
    create.mockRejectedValueOnce(new Anthropic.APIUserAbortError());
    const client = await createOcrClient('k');
    const failure = await client.transcribe(ARGS).catch((thrown) => thrown);
    expect(failure).toBeInstanceOf(Anthropic.APIUserAbortError);
    expect(failure).not.toBeInstanceOf(OcrFailure);
  });
});
