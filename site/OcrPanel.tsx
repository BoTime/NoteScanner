import { useEffect, useRef, useState } from 'react';
import { formatSegmentLabelDefault, type ViewerSegment } from '../src';
import { cropNote } from './ocr/crop';
import {
  DEFAULT_OCR_MODEL,
  NO_USAGE,
  OCR_MODELS,
  PRICES_AS_OF,
  addUsage,
  costLine,
  estimateCostUsd,
  formatUsd,
  type OcrModelId,
  type TokenUsage,
} from './ocr/pricing';
import { OcrFailure, createOcrClient } from './ocr/transcribe';

/** Requests in flight at once. Enough that a board of notes does not crawl,
 *  few enough that a fresh key's rate limit is not the first thing it meets. */
const CONCURRENCY = 3;

interface Row {
  id: string;
  label: string;
  /** What was actually sent, so the visitor can see it. */
  thumbUrl?: string;
  status: 'waiting' | 'done' | 'problem';
  /** The transcription when `done`; the reason when `problem`. */
  text?: string;
}

interface OcrPanelProps {
  image: { url: string; width: number; height: number };
  segments: ViewerSegment[];
  selected: Set<string>;
  /** True while a segmentation run is in flight: the segments are about to be
   *  replaced, so nothing should be sent for the ones on screen. */
  disabled: boolean;
}

/**
 * Transcribes the selected notes with the visitor's own Anthropic API key.
 *
 * The key is React state and nothing else. It is never written to storage, a
 * cookie, the URL or the DOM outside its own password field, and the only
 * request that carries it goes to api.anthropic.com. `site/key-handling.test.ts`
 * holds the storage half of that promise in place.
 *
 * This component stays MOUNTED while there are no segments and simply renders
 * nothing: unmounting it would throw the key away every time the visitor
 * picked another photo.
 */
export function OcrPanel({ image, segments, selected, disabled }: OcrPanelProps) {
  const [apiKey, setApiKey] = useState('');
  const [model, setModel] = useState<OcrModelId>(DEFAULT_OCR_MODEL);
  const [rows, setRows] = useState<Row[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [run, setRun] = useState<{ notes: number; usage: TokenUsage; usd: number } | null>(null);
  const [sessionUsd, setSessionUsd] = useState(0);
  // Set once a request is cancelled after leaving. Anthropic may bill it, but
  // a cancelled request returns no usage, so no figure here can include it.
  const [uncounted, setUncounted] = useState(false);
  const abortRef = useRef<AbortController | null>(null);
  // Ids whose crop has actually left for Anthropic in the current run. A row
  // that never got an answer must not claim "not sent" if it is in here.
  const sentRef = useRef(new Set<string>());

  // A new `segments` array means a new image or a new segmentation run. The
  // rows on screen describe the OLD segments — ids are reused run to run — so
  // they go, and anything still in flight is cancelled rather than left to
  // land on notes it was not read from. What was already spent stays counted.
  useEffect(() => {
    if (abortRef.current && sentRef.current.size > 0) setUncounted(true);
    abortRef.current?.abort();
    abortRef.current = null;
    setRows([]);
    setRun(null);
    setError(null);
    setBusy(false);
  }, [segments]);

  useEffect(() => () => abortRef.current?.abort(), []);

  if (segments.length === 0) return null;

  // In the viewer's own order and with the viewer's own labels, so a row here
  // can be matched to the entry the visitor selected in the menu above.
  const targets = segments
    .map((segment, index) => ({ segment, label: formatSegmentLabelDefault(segment, index) }))
    .filter(({ segment }) => selected.has(segment.id));
  const key = apiKey.trim();

  async function transcribe() {
    if (busy || disabled || !key || targets.length === 0) return;
    const controller = new AbortController();
    abortRef.current = controller;
    const { signal } = controller;
    const runModel = model;
    const sent = new Set<string>();
    sentRef.current = sent;

    setBusy(true);
    setError(null);
    setRun({ notes: 0, usage: NO_USAGE, usd: 0 });
    setRows(targets.map(({ segment, label }) => ({ id: segment.id, label, status: 'waiting' })));

    const patch = (id: string, change: Partial<Row>) =>
      setRows((current) => current.map((row) => (row.id === id ? { ...row, ...change } : row)));
    const spend = (usage: TokenUsage) => {
      const usd = estimateCostUsd(runModel, usage);
      // The run line belongs to whichever run owns the panel NOW. An answer
      // arriving late from a stopped run must not be added to its successor's
      // line — but it was billed, so the visit total always takes it.
      if (abortRef.current === controller) {
        setRun((current) =>
          current
            ? {
                notes: current.notes + 1,
                usage: addUsage(current.usage, usage),
                usd: current.usd + usd,
              }
            : current,
        );
      }
      setSessionUsd((current) => current + usd);
    };

    try {
      const client = await createOcrClient(key);
      const queue = [...targets];
      const worker = async () => {
        for (let next = queue.shift(); next && !signal.aborted; next = queue.shift()) {
          const { id, maskUrl } = next.segment;
          try {
            const crop = await cropNote({
              imageUrl: image.url,
              imageWidth: image.width,
              imageHeight: image.height,
              maskUrl,
            });
            if (signal.aborted) return;
            if (!crop) {
              patch(id, { status: 'problem', text: 'This segment covers nothing to read.' });
              continue;
            }
            patch(id, { thumbUrl: crop.dataUrl });
            sent.add(id);
            const outcome = await client.transcribe({
              model: runModel,
              jpegBase64: crop.jpegBase64,
              signal,
            });
            // The request was billed whether or not anyone is still waiting
            // for it, so the spend is recorded before the staleness check.
            spend(outcome.usage);
            if (signal.aborted) return;
            patch(
              id,
              outcome.kind === 'text'
                ? { status: 'done', text: outcome.text }
                : { status: 'problem', text: outcome.message },
            );
          } catch (thrown) {
            if (signal.aborted) return;
            const message = thrown instanceof Error ? thrown.message : String(thrown);
            if (thrown instanceof OcrFailure && thrown.fatal) {
              // A rejected key fails every remaining note identically; sending
              // them would only repeat the same error N times.
              controller.abort();
              if (sent.size > 1) setUncounted(true);
              setError(message);
              setRows((current) =>
                current.map((row) =>
                  row.status === 'waiting'
                    ? {
                        ...row,
                        status: 'problem',
                        text: sent.has(row.id) ? 'Sent, but no answer came back.' : 'Not sent.',
                      }
                    : row,
                ),
              );
              return;
            }
            patch(id, { status: 'problem', text: message });
          }
        }
      };
      await Promise.all(Array.from({ length: Math.min(CONCURRENCY, queue.length) }, worker));
    } catch (thrown) {
      if (!signal.aborted) setError(thrown instanceof Error ? thrown.message : String(thrown));
    } finally {
      // Only the run that still owns the panel may release it: a run cancelled
      // by a newer image must not flip `busy` off underneath its successor.
      if (abortRef.current === controller) {
        abortRef.current = null;
        setBusy(false);
      }
    }
  }

  function stop() {
    if (abortRef.current && sentRef.current.size > 0) setUncounted(true);
    abortRef.current?.abort();
    abortRef.current = null;
    setBusy(false);
    setRows((current) =>
      current.map((row) =>
        row.status === 'waiting'
          ? {
              ...row,
              status: 'problem',
              text: sentRef.current.has(row.id)
                ? 'Stopped after it was sent — it may still be billed.'
                : 'Stopped before it was sent.',
            }
          : row,
      ),
    );
  }

  return (
    <section
      data-testid="ocr-panel"
      style={{ border: '1px solid #d1d5db', borderRadius: 6, padding: 12, marginTop: 16 }}
    >
      <h2 style={{ margin: '0 0 4px', fontSize: '1rem' }}>Transcribe the selected notes</h2>
      <p data-testid="ocr-disclosure" style={{ margin: '0 0 8px', color: '#374151' }}>
        Optional, and the one step that is not local: each selected note is cropped here and the
        crop is sent to <strong>Anthropic</strong> with <strong>your own API key</strong>, billed
        to you. The key is kept only in this tab&apos;s memory — it is never saved, and it is sent
        nowhere but api.anthropic.com. Reloading the page forgets it.
      </p>

      <p style={{ margin: '0 0 8px' }}>
        <label>
          Anthropic API key:{' '}
          <input
            data-testid="ocr-key"
            type="password"
            autoComplete="off"
            spellCheck={false}
            placeholder="sk-ant-…"
            // Deliberately UNCONTROLLED — no `value` prop. React mirrors a
            // controlled input's value into the `value` ATTRIBUTE, which
            // would put the key into the page's markup; this way it exists
            // only as the field's live value and as this component's state.
            // The field itself unmounts whenever there are no segments, so on
            // the way back in its value is restored as a PROPERTY, from state.
            ref={(field) => {
              if (field && field.value !== apiKey) field.value = apiKey;
            }}
            disabled={busy}
            onChange={(e) => setApiKey(e.target.value)}
            style={{ width: '22em', maxWidth: '100%' }}
          />
        </label>
      </p>

      <p style={{ margin: '0 0 8px' }}>
        Model:{' '}
        {OCR_MODELS.map((option) => (
          <button
            key={option.id}
            data-testid={`ocr-model-${option.id}`}
            type="button"
            aria-pressed={model === option.id}
            disabled={busy}
            onClick={() => setModel(option.id)}
            title={`$${option.inputUsdPerMTok} in / $${option.outputUsdPerMTok} out per million tokens`}
            style={{ marginRight: 8, fontWeight: model === option.id ? 700 : 400 }}
          >
            {option.label}
          </button>
        ))}
      </p>

      <p style={{ margin: 0 }}>
        <button
          data-testid="ocr-run"
          type="button"
          disabled={busy || disabled || !key || targets.length === 0}
          onClick={() => void transcribe()}
        >
          {busy
            ? 'Transcribing…'
            : `Transcribe ${targets.length} selected ${targets.length === 1 ? 'note' : 'notes'}`}
        </button>
        {busy && (
          <button data-testid="ocr-stop" type="button" onClick={stop} style={{ marginLeft: 8 }}>
            Stop
          </button>
        )}
        {!busy && targets.length === 0 && (
          <span data-testid="ocr-hint" style={{ marginLeft: 8, color: '#6b7280' }}>
            Click a note in the image above and choose Select.
          </span>
        )}
      </p>

      {error && (
        <p data-testid="ocr-error" role="alert">
          {error}
        </p>
      )}

      {rows.length > 0 && (
        <ul data-testid="ocr-results" style={{ listStyle: 'none', padding: 0, margin: '12px 0 0' }}>
          {rows.map((row) => (
            <li
              key={row.id}
              data-testid={`ocr-row-${row.id}`}
              data-status={row.status}
              style={{ display: 'flex', gap: 12, padding: '8px 0', borderTop: '1px solid #e5e7eb' }}
            >
              {row.thumbUrl && (
                <img
                  src={row.thumbUrl}
                  alt={`${row.label}, as sent`}
                  style={{ width: 96, height: 96, objectFit: 'contain', flex: 'none' }}
                />
              )}
              <div>
                <strong>{row.label}</strong>
                <div
                  data-testid={`ocr-text-${row.id}`}
                  style={{
                    whiteSpace: 'pre-wrap',
                    color: row.status === 'done' ? undefined : '#6b7280',
                  }}
                >
                  {row.status === 'waiting' ? 'Waiting…' : row.text}
                </div>
              </div>
            </li>
          ))}
        </ul>
      )}

      {run && run.notes > 0 && (
        <p data-testid="ocr-cost" style={{ margin: '12px 0 0' }}>
          {costLine(run.notes, run.usage, run.usd)}
        </p>
      )}
      {sessionUsd > 0 && (
        <p data-testid="ocr-session-cost" style={{ margin: '4px 0 0', color: '#6b7280' }}>
          This visit so far: about {formatUsd(sessionUsd)}. An estimate from list prices as of{' '}
          {PRICES_AS_OF} — your Anthropic Console has the real figure.
        </p>
      )}
      {uncounted && (
        <p data-testid="ocr-uncounted" style={{ margin: '4px 0 0', color: '#6b7280' }}>
          A request that was cancelled after it was sent may still be billed, and is not counted
          above.
        </p>
      )}
    </section>
  );
}
