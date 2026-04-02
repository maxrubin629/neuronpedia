import { describe, expect, test } from 'vitest';
import {
  getDefaultGptOssSourceId,
  getGptOssLocalInferenceHostRecord,
  getGptOssLocalInferenceHostSourceRecord,
  getGptOssModelPatch,
  getGptOssReleasePatch,
  getGptOssSourcePatch,
  getGptOssSourceSetPatch,
  getSortedGptOssSourceIds,
  GPT_OSS_LOCAL_INFERENCE_ENGINE,
  GPT_OSS_LOCAL_INFERENCE_HOST_ID,
  GPT_OSS_MODEL_ID,
  GPT_OSS_SOURCE_SET_NAME,
  isGptOssModelId,
} from '../gpt-oss-bootstrap';

describe('isGptOssModelId', () => {
  test('matches the canonical model id', () => {
    expect(isGptOssModelId('gpt-oss-20b')).toBe(true);
  });

  test('rejects other model ids', () => {
    expect(isGptOssModelId('gemma-2-2b')).toBe(false);
  });
});

describe('getSortedGptOssSourceIds', () => {
  test('filters to known public gpt-oss sources and sorts by layer number', () => {
    expect(getSortedGptOssSourceIds(['15-resid-post-aa', 'junk', '3-resid-post-aa', '11-resid-post-aa'])).toEqual([
      '3-resid-post-aa',
      '11-resid-post-aa',
      '15-resid-post-aa',
    ]);
  });
});

describe('default source selection', () => {
  test('prefers the earliest imported source', () => {
    expect(getDefaultGptOssSourceId(['15-resid-post-aa', '7-resid-post-aa'])).toBe('7-resid-post-aa');
  });

  test('falls back to the first public source id when nothing is imported yet', () => {
    expect(getDefaultGptOssSourceId([])).toBe('3-resid-post-aa');
  });
});

describe('gpt-oss patch payloads', () => {
  test('builds the model patch for inference-enabled local imports', () => {
    expect(getGptOssModelPatch(['15-resid-post-aa', '7-resid-post-aa'])).toEqual({
      inferenceEnabled: true,
      defaultSourceSetName: GPT_OSS_SOURCE_SET_NAME,
      defaultSourceId: '7-resid-post-aa',
    });
  });

  test('builds the release patch with the same default source information', () => {
    expect(getGptOssReleasePatch(['15-resid-post-aa', '7-resid-post-aa'])).toEqual({
      defaultSourceSetName: GPT_OSS_SOURCE_SET_NAME,
      defaultSourceId: '7-resid-post-aa',
    });
  });

  test('keeps inference search and dashboards enabled on the source set and source', () => {
    expect(getGptOssSourceSetPatch()).toEqual({
      hasDashboards: true,
      allowInferenceSearch: true,
    });

    expect(getGptOssSourcePatch()).toEqual({
      inferenceEnabled: true,
      hasDashboards: true,
    });
  });
});

describe('localhost inference host records', () => {
  test('builds a stable host record for the local MLX runtime', () => {
    expect(getGptOssLocalInferenceHostRecord('http://127.0.0.1:5002')).toEqual({
      id: GPT_OSS_LOCAL_INFERENCE_HOST_ID,
      name: 'Local gpt-oss-20b MLX',
      hostUrl: 'http://127.0.0.1:5002',
      engine: GPT_OSS_LOCAL_INFERENCE_ENGINE,
      modelId: GPT_OSS_MODEL_ID,
    });
  });

  test('builds one source mapping row per imported source', () => {
    expect(getGptOssLocalInferenceHostSourceRecord('15-resid-post-aa')).toEqual({
      sourceId: '15-resid-post-aa',
      sourceModelId: GPT_OSS_MODEL_ID,
      inferenceHostId: GPT_OSS_LOCAL_INFERENCE_HOST_ID,
    });
  });
});
