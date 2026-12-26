import { describe, it, expect } from 'vitest';
import {
  DEFAULT_OCR_MODEL,
  NO_USAGE,
  OCR_MODELS,
  addUsage,
  costLine,
  estimateCostUsd,
  formatUsd,
} from './pricing';

describe('estimateCostUsd', () => {
  it('prices input and output at their own rates', () => {
    // Opus 5.6: $4 in, $20 out per million.
    expect(
      estimateCostUsd('claude-opus-5-6', { inputTokens: 1_000_000, outputTokens: 0 }),
    ).toBeCloseTo(4, 8);
    expect(
      estimateCostUsd('claude-opus-5-6', { inputTokens: 0, outputTokens: 1_000_000 }),
    ).toBeCloseTo(20, 8);
    expect(
      estimateCostUsd('claude-opus-5-6', { inputTokens: 500, outputTokens: 120 }),
    ).toBeCloseTo(0.0044, 8);
  });

  it('uses a different rate for each model', () => {
    const usage = { inputTokens: 1000, outputTokens: 1000 };
    expect(estimateCostUsd('claude-sonnet-5-6', usage)).toBeCloseTo(0.012, 8);
    expect(estimateCostUsd('claude-haiku-5-5', usage)).toBeCloseTo(0.0006, 8);
  });

  it('is zero for no usage', () => {
    expect(estimateCostUsd(DEFAULT_OCR_MODEL, NO_USAGE)).toBe(0);
  });

  it('refuses to price a model it has no rate for, rather than reporting $0', () => {
    expect(() =>
      estimateCostUsd('claude-nope' as never, { inputTokens: 1, outputTokens: 1 }),
    ).toThrow(/No price/);
  });
});

describe('the model list', () => {
  it('offers the default model', () => {
    expect(OCR_MODELS.map((model) => model.id)).toContain(DEFAULT_OCR_MODEL);
  });
});

describe('addUsage', () => {
  it('sums both fields', () => {
    expect(
      addUsage({ inputTokens: 3, outputTokens: 5 }, { inputTokens: 10, outputTokens: 20 }),
    ).toEqual({ inputTokens: 13, outputTokens: 25 });
  });
});

describe('formatUsd', () => {
  it('keeps four decimals so a cheap note does not read as free', () => {
    expect(formatUsd(0.0044)).toBe('$0.0044');
    expect(formatUsd(1.5)).toBe('$1.5000');
  });

  it('shows a bound for a cost that would round to zero', () => {
    expect(formatUsd(0.00003)).toBe('<$0.0001');
  });

  it('shows a real zero as zero', () => {
    expect(formatUsd(0)).toBe('$0');
  });
});

describe('costLine', () => {
  it('names notes, tokens each way and the estimate', () => {
    expect(costLine(3, { inputTokens: 1500, outputTokens: 360 }, 0.0132)).toBe(
      '3 notes · 1500 tokens in · 360 tokens out · about $0.0132',
    );
  });

  it('uses the singular for one note', () => {
    expect(costLine(1, { inputTokens: 500, outputTokens: 120 }, 0.0044)).toMatch(/^1 note · /);
  });
});
