import type { OcrModelId, TokenUsage } from './pricing';

/**
 * Sends one note crop to Anthropic and returns what is written on it.
 *
 * The page has no server, so the request goes straight from the visitor's
 * browser to api.anthropic.com with the key they typed. That is the one case
 * `dangerouslyAllowBrowser` exists for: the key belongs to the person sitting
 * at this browser, it is held in memory only, and the only place it is ever
 * sent is the API that issued it.
 */

const SYSTEM = [
  'You transcribe sticky notes. The image is one note cropped from a photo of a board or desk.',
  'Reply with the text written on the note and nothing else: no preamble, no quotation marks, no commentary.',
  'Keep the line breaks as written. Do not correct spelling or expand abbreviations.',
  'If the note carries no legible text, reply with exactly: [no text]',
].join('\n');

export type TranscriptionOutcome =
  /** The model answered. */
  | { kind: 'text'; text: string; usage: TokenUsage }
  /** The model declined, or stopped before finishing. `message` says which. */
  | { kind: 'declined'; message: string; usage: TokenUsage };

/** A request that failed outright, with a message fit to show a visitor. */
export class OcrFailure extends Error {
  /** True when retrying the same note cannot help until the key changes. */
  readonly fatal: boolean;

  constructor(message: string, fatal: boolean) {
    super(message);
    this.name = 'OcrFailure';
    this.fatal = fatal;
  }
}

export interface OcrClient {
  transcribe(args: {
    model: OcrModelId;
    jpegBase64: string;
    signal?: AbortSignal;
  }): Promise<TranscriptionOutcome>;
}

export async function createOcrClient(apiKey: string): Promise<OcrClient> {
  // Imported on first use: a visitor who never transcribes never downloads the
  // SDK, and the page's load stays exactly what it was.
  const { default: Anthropic } = await import('@anthropic-ai/sdk');
  const client = new Anthropic({ apiKey, dangerouslyAllowBrowser: true });

  return {
    async transcribe({ model, jpegBase64, signal }) {
      let response;
      try {
        response = await client.messages.create(
          {
            model,
            // Room for thinking plus the answer; only what is used is billed.
            max_tokens: 16000,
            // Reading a sticky note is not a hard problem, and these models
            // otherwise default to `medium` — which the visitor pays for.
            output_config: { effort: 'low' },
            system: SYSTEM,
            messages: [
              {
                role: 'user',
                content: [
                  {
                    type: 'image',
                    source: { type: 'base64', media_type: 'image/jpeg', data: jpegBase64 },
                  },
                  { type: 'text', text: 'Transcribe this note.' },
                ],
              },
            ],
          },
          { signal },
        );
      } catch (thrown) {
        // Most specific first. An aborted request is not a failure to report —
        // the caller cancelled it — so it passes through untouched.
        if (thrown instanceof Anthropic.APIUserAbortError) throw thrown;
        if (thrown instanceof Anthropic.AuthenticationError) {
          throw new OcrFailure('Anthropic did not accept that API key.', true);
        }
        if (thrown instanceof Anthropic.PermissionDeniedError) {
          throw new OcrFailure(`That API key may not use this model: ${thrown.message}`, true);
        }
        if (thrown instanceof Anthropic.RateLimitError) {
          throw new OcrFailure('Rate limited by Anthropic. Wait a moment and try again.', false);
        }
        if (thrown instanceof Anthropic.APIConnectionError) {
          throw new OcrFailure('Could not reach api.anthropic.com.', false);
        }
        if (thrown instanceof Anthropic.APIError) {
          throw new OcrFailure(`Anthropic returned an error: ${thrown.message}`, false);
        }
        throw thrown;
      }

      const usage: TokenUsage = {
        inputTokens: response.usage.input_tokens,
        outputTokens: response.usage.output_tokens,
      };
      // A refusal is an HTTP 200 with no usable answer; reading `content`
      // first would show an empty transcription as if the note were blank.
      if (response.stop_reason === 'refusal') {
        return {
          kind: 'declined',
          message: response.stop_details?.explanation ?? 'The model declined this image.',
          usage,
        };
      }
      const text = response.content
        .flatMap((block) => (block.type === 'text' ? [block.text] : []))
        .join('')
        .trim();
      if (response.stop_reason === 'max_tokens') {
        return { kind: 'declined', message: 'The answer was cut off before it finished.', usage };
      }
      if (!text) {
        return { kind: 'declined', message: 'The model returned no text.', usage };
      }
      return { kind: 'text', text, usage };
    },
  };
}
