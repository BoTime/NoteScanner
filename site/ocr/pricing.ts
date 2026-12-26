/**
 * The models a visitor can transcribe with, and what each one costs.
 *
 * Prices are Anthropic's first-party list prices in US dollars per million
 * tokens, as published at https://platform.claude.com/docs/en/about-claude/pricing
 * on PRICES_AS_OF. They are compiled into the page, so every figure derived
 * from them is an ESTIMATE and the page says so: the visitor's real bill is
 * whatever their Console reports.
 */
export const PRICES_AS_OF = '2026-12-10';

export interface OcrModel {
  id: string;
  label: string;
  inputUsdPerMTok: number;
  outputUsdPerMTok: number;
}

export const OCR_MODELS = [
  { id: 'claude-opus-5-6', label: 'Opus 5.6', inputUsdPerMTok: 4, outputUsdPerMTok: 20 },
  { id: 'claude-sonnet-5-6', label: 'Sonnet 5.6', inputUsdPerMTok: 2, outputUsdPerMTok: 10 },
  // Haiku 5.5's list price steps up past a 100K-token prompt. One note crop is
  // a few hundred tokens, so that tier is unreachable from this page.
  { id: 'claude-haiku-5-5', label: 'Haiku 5.5', inputUsdPerMTok: 0.1, outputUsdPerMTok: 0.5 },
] as const satisfies readonly OcrModel[];

export type OcrModelId = (typeof OCR_MODELS)[number]['id'];

export const DEFAULT_OCR_MODEL: OcrModelId = 'claude-opus-5-6';

/** What one request consumed. `outputTokens` already includes thinking tokens
 *  — the API bills them as output and reports them in the same field. */
export interface TokenUsage {
  inputTokens: number;
  outputTokens: number;
}

export const NO_USAGE: TokenUsage = { inputTokens: 0, outputTokens: 0 };

export function addUsage(a: TokenUsage, b: TokenUsage): TokenUsage {
  return {
    inputTokens: a.inputTokens + b.inputTokens,
    outputTokens: a.outputTokens + b.outputTokens,
  };
}

export function estimateCostUsd(modelId: OcrModelId, usage: TokenUsage): number {
  const model = OCR_MODELS.find((candidate) => candidate.id === modelId);
  // Unreachable through the type, but a cost silently reported as $0 for an
  // unpriced model is the one wrong answer this module must never give.
  if (!model) throw new Error(`No price is recorded for model ${modelId}`);
  return (
    (usage.inputTokens * model.inputUsdPerMTok + usage.outputTokens * model.outputUsdPerMTok) /
    1_000_000
  );
}

/**
 * Four decimals, because a single note on the cheapest model costs a few
 * hundredths of a cent and `$0.00` would read as "free". Anything that would
 * still round to zero is shown as a bound instead of as nothing.
 */
export function formatUsd(usd: number): string {
  if (usd === 0) return '$0';
  if (usd < 0.0001) return '<$0.0001';
  return `$${usd.toFixed(4)}`;
}

/** The cost line: what was spent, in tokens and in estimated dollars. */
export function costLine(noteCount: number, usage: TokenUsage, usd: number): string {
  const notes = `${noteCount} ${noteCount === 1 ? 'note' : 'notes'}`;
  return `${notes} · ${usage.inputTokens} tokens in · ${usage.outputTokens} tokens out · about ${formatUsd(usd)}`;
}
