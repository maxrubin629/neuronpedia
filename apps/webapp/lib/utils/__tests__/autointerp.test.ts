import { describe, expect, test } from 'vitest';
import { isLocalAutoInterpModel } from '@/lib/utils/autointerp';

describe('isLocalAutoInterpModel', () => {
  test('detects gpt-oss aliases', () => {
    expect(isLocalAutoInterpModel('gpt-oss-20b')).toBe(true);
    expect(isLocalAutoInterpModel('openai/gpt-oss-20b')).toBe(true);
  });

  test('returns false for cloud-only models', () => {
    expect(isLocalAutoInterpModel('gpt-4o-mini')).toBe(false);
    expect(isLocalAutoInterpModel('claude-4-5-sonnet')).toBe(false);
  });
});
