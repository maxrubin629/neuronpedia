// Example: canonical Neuronpedia model id for the local MLX-backed import fixes.
export const GPT_OSS_MODEL_ID = 'gpt-oss-20b';

// Example: public source-set id shown on the gpt-oss model page.
export const GPT_OSS_SOURCE_SET_NAME = 'resid-post-aa';

// Example: sorted source ids that exist in the public neuronpedia-datasets bucket today.
export const GPT_OSS_PUBLIC_SOURCE_IDS = [
  '3-resid-post-aa',
  '7-resid-post-aa',
  '11-resid-post-aa',
  '15-resid-post-aa',
  '19-resid-post-aa',
  '23-resid-post-aa',
];

// Example: stable localhost inference-host id for local imports.
export const GPT_OSS_LOCAL_INFERENCE_HOST_ID = 'localhost-gpt-oss-20b';

// Example: Prisma enum value for the normal Neuronpedia inference path.
export const GPT_OSS_LOCAL_INFERENCE_ENGINE = 'TRANSFORMER_LENS';

// Example: "gpt-oss-20b".
export const isGptOssModelId = (modelId?: string | null) => {
  // Example: false when the caller has no model id yet.
  if (!modelId) {
    return false;
  }
  // Example: true for "gpt-oss-20b".
  return modelId.toLowerCase() === GPT_OSS_MODEL_ID;
};

// Example: ["15-resid-post-aa", "3-resid-post-aa"].
export const getSortedGptOssSourceIds = (sourceIds: string[]) =>
  // Example: ["3-resid-post-aa", "15-resid-post-aa"].
  sourceIds
    .filter((sourceId) => GPT_OSS_PUBLIC_SOURCE_IDS.includes(sourceId))
    .sort((leftSourceId, rightSourceId) => {
      // Example: 3 from "3-resid-post-aa".
      const leftLayer = parseInt(leftSourceId.split('-')[0], 10);
      // Example: 15 from "15-resid-post-aa".
      const rightLayer = parseInt(rightSourceId.split('-')[0], 10);
      // Example: negative value when the left source is earlier.
      return leftLayer - rightLayer;
    });

// Example: "3-resid-post-aa".
export const getDefaultGptOssSourceId = (sourceIds: string[]) => {
  // Example: ["3-resid-post-aa", "7-resid-post-aa"].
  const sortedSourceIds = getSortedGptOssSourceIds(sourceIds);
  // Example: first available source for the imported dataset.
  return sortedSourceIds[0] || GPT_OSS_PUBLIC_SOURCE_IDS[0];
};

// Example: Prisma update payload for the imported Model row.
export const getGptOssModelPatch = (sourceIds: string[]) => ({
  // Example: enable search-via-inference and steer model selection.
  inferenceEnabled: true,
  // Example: "resid-post-aa".
  defaultSourceSetName: GPT_OSS_SOURCE_SET_NAME,
  // Example: "3-resid-post-aa".
  defaultSourceId: getDefaultGptOssSourceId(sourceIds),
});

// Example: Prisma update payload for the imported SourceRelease row.
export const getGptOssReleasePatch = (sourceIds: string[]) => ({
  // Example: "resid-post-aa".
  defaultSourceSetName: GPT_OSS_SOURCE_SET_NAME,
  // Example: "3-resid-post-aa".
  defaultSourceId: getDefaultGptOssSourceId(sourceIds),
});

// Example: Prisma update payload for the imported SourceSet row.
export const getGptOssSourceSetPatch = () => ({
  // Example: keep the dashboard visible on the model page.
  hasDashboards: true,
  // Example: enable the "Search via Inference" pane.
  allowInferenceSearch: true,
});

// Example: Prisma update payload for one imported Source row.
export const getGptOssSourcePatch = () => ({
  // Example: enable inference search for this source.
  inferenceEnabled: true,
  // Example: keep the browse/dashboard panes visible.
  hasDashboards: true,
});

// Example: Prisma upsert payload for the localhost inference host.
export const getGptOssLocalInferenceHostRecord = (hostUrl: string) => ({
  // Example: "localhost-gpt-oss-20b".
  id: GPT_OSS_LOCAL_INFERENCE_HOST_ID,
  // Example: label shown in the DB row, not the UI.
  name: 'Local gpt-oss-20b MLX',
  // Example: "http://127.0.0.1:5002".
  hostUrl,
  // Example: "TRANSFORMER_LENS".
  engine: GPT_OSS_LOCAL_INFERENCE_ENGINE,
  // Example: "gpt-oss-20b".
  modelId: GPT_OSS_MODEL_ID,
});

// Example: Prisma upsert payload for one source-to-host mapping row.
export const getGptOssLocalInferenceHostSourceRecord = (sourceId: string) => ({
  // Example: "3-resid-post-aa".
  sourceId,
  // Example: "gpt-oss-20b".
  sourceModelId: GPT_OSS_MODEL_ID,
  // Example: "localhost-gpt-oss-20b".
  inferenceHostId: GPT_OSS_LOCAL_INFERENCE_HOST_ID,
});
