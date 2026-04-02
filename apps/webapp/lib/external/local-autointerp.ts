import { AUTOINTERP_API_BASE_URL, AUTOINTERP_SERVER_SECRET } from '../utils/autointerp';

export type LocalAutoInterpMessage = {
  role: string;
  content: string;
};

type LocalChatRequest = {
  model: string;
  system?: string;
  messages: LocalAutoInterpMessage[];
  maxTokens: number;
  temperature: number;
  responseFormat?: 'json_object';
};

const parseJsonObject = <T>(rawText: string): T => {
  // Example: '{"match":true,"reason":"exact lexical overlap"}'
  const trimmedText = rawText.trim();
  // Example: parsed object when the local model returns clean JSON.
  try {
    return JSON.parse(trimmedText) as T;
  } catch {
    // Example: 14 for 'Sure, {"match":true}'.
    const firstBraceIndex = trimmedText.indexOf('{');
    // Example: 35 for 'Sure, {"match":true}'.
    const lastBraceIndex = trimmedText.lastIndexOf('}');
    // Example: fail loudly when there is no JSON object to recover.
    if (firstBraceIndex === -1 || lastBraceIndex === -1 || lastBraceIndex < firstBraceIndex) {
      throw new Error('Local autointerp response did not contain a JSON object');
    }
    // Example: '{"match":true}' recovered from a chatty model response.
    const jsonSlice = trimmedText.slice(firstBraceIndex, lastBraceIndex + 1);
    // Example: parsed object recovered from the response body.
    return JSON.parse(jsonSlice) as T;
  }
};

export const callLocalAutointerpChat = async (request: LocalChatRequest) => {
  // Example: HTTP response from /v1/internal/chat-completion.
  const response = await fetch(`${AUTOINTERP_API_BASE_URL}/internal/chat-completion`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      'X-SECRET-KEY': AUTOINTERP_SERVER_SECRET,
    },
    body: JSON.stringify(request),
    cache: 'no-store',
  });
  // Example: stop early on non-2xx replies.
  if (!response.ok) {
    throw new Error(`Local autointerp chat failed with status ${response.status}`);
  }
  // Example: {"content":"present tense verbs ending in ing"}.
  const payload = (await response.json()) as { content?: string };
  // Example: reject malformed responses before downstream prompt logic sees them.
  if (!payload.content) {
    throw new Error('Local autointerp chat returned no content');
  }
  // Example: final generated text from the local model.
  return payload.content;
};

export const callLocalAutointerpJson = async <T>(request: LocalChatRequest) => {
  // Example: raw response string from the local chat endpoint.
  const content = await callLocalAutointerpChat(request);
  // Example: parsed JSON payload.
  return parseJsonObject<T>(content);
};

export const callLocalAutointerpEmbeddings = async (texts: string[], dimensions: number) => {
  // Example: [] when the caller asked for embeddings of an empty batch.
  if (texts.length === 0) {
    return [];
  }
  // Example: HTTP response from /v1/internal/embed-text.
  const response = await fetch(`${AUTOINTERP_API_BASE_URL}/internal/embed-text`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      'X-SECRET-KEY': AUTOINTERP_SERVER_SECRET,
    },
    body: JSON.stringify({ texts, dimensions }),
    cache: 'no-store',
  });
  // Example: stop early on non-2xx replies.
  if (!response.ok) {
    throw new Error(`Local autointerp embeddings failed with status ${response.status}`);
  }
  // Example: {"embeddings":[[0.01, -0.02, ...]]}.
  const payload = (await response.json()) as { embeddings?: number[][] };
  // Example: reject malformed responses before DB writes.
  if (!payload.embeddings) {
    throw new Error('Local autointerp embeddings returned no vectors');
  }
  // Example: list of 256-dimensional vectors.
  return payload.embeddings;
};
