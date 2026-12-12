import type {
  CancelRunResponseDto,
  ChatDonePayload,
  ChatErrorPayload,
  ChatStartPayload,
  ChatStatusPayload,
} from './contracts';
import { ApiError, fetchWithAuth, readErrorMessage, request } from './http';

export interface StreamHandlers {
  onStart?: (payload: ChatStartPayload) => void;
  onStatus?: (payload: ChatStatusPayload) => void;
  onMessage: (chunk: string) => void;
  onDone?: (payload: ChatDonePayload) => void;
  onAdditionalInfo?: (info: unknown) => void;
  onError?: (error: ChatErrorPayload) => void;
}

export interface StreamChatInput {
  question: string;
  channel_id?: string;
  model?: string;
  signal?: AbortSignal;
}

export async function cancelRun(runId: string): Promise<CancelRunResponseDto> {
  return request<CancelRunResponseDto>(`/runs/${encodeURIComponent(runId)}/cancel`, {
    method: 'POST',
  });
}

export async function streamChat(
  threadId: string,
  input: StreamChatInput,
  handlers: StreamHandlers,
): Promise<void> {
  const body: Record<string, string> = { question: input.question };
  if (input.channel_id) body.channel_id = input.channel_id;
  if (input.model) body.model = input.model;

  const response = await fetchWithAuth(
    `/sessions/${encodeURIComponent(threadId)}/messages`,
    {
      method: 'POST',
      body: JSON.stringify(body),
      signal: input.signal,
    },
  );
  if (!response.ok || !response.body) {
    const error = await response.json().catch(() => null);
    throw new ApiError(
      readErrorMessage(error) ?? '消息发送失败，请稍后重试',
      response.status,
    );
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const parts = buffer.split(/\r?\n\r?\n/);
    buffer = parts.pop() ?? '';
    for (const eventText of parts) handleSseEvent(eventText, handlers);
  }
  buffer += decoder.decode();
  if (buffer.trim()) {
    handleSseEvent(buffer, handlers);
  }
}

function handleSseEvent(eventText: string, handlers: StreamHandlers): void {
  let event = 'message';
  const dataLines: string[] = [];
  for (const line of eventText.split(/\r?\n/)) {
    if (line.startsWith(':')) continue;
    if (line.startsWith('event:')) {
      event = line.slice(6).trim();
    } else if (line.startsWith('data:')) {
      dataLines.push(line.slice(5).replace(/^ /, ''));
    }
  }
  const data = dataLines.join('\n');
  if (!data) return;

  switch (event) {
    case 'start': {
      const payload = parseJson(data);
      if (isRecord(payload)) handlers.onStart?.(payload as ChatStartPayload);
      return;
    }
    case 'status': {
      const payload = parseJson(data);
      if (isRecord(payload)) handlers.onStatus?.(payload as ChatStatusPayload);
      return;
    }
    case 'delta': {
      handlers.onMessage(deltaText(data));
      return;
    }
    case 'done': {
      const payload = parseJson(data);
      if (isRecord(payload)) handlers.onDone?.(payload as ChatDonePayload);
      return;
    }
    case 'error': {
      const payload = parseJson(data);
      if (isRecord(payload)) {
        handlers.onError?.({
          code: typeof payload.code === 'string' ? payload.code : undefined,
          message: typeof payload.message === 'string' ? payload.message : data,
          request_id: typeof payload.request_id === 'string' ? payload.request_id : undefined,
          run_id:
            typeof payload.run_id === 'string' || payload.run_id === null
              ? payload.run_id
              : undefined,
          retryable: typeof payload.retryable === 'boolean' ? payload.retryable : undefined,
        });
      } else {
        handlers.onError?.({ message: data });
      }
      return;
    }
    case 'additional_info': {
      handlers.onAdditionalInfo?.(parseJson(data) ?? data);
      return;
    }
    case 'message': {
      // 兼容旧版 Mock；真实后端不会发这个事件。
      handlers.onMessage(messageText(data));
    }
  }
}

function deltaText(data: string): string {
  const payload = parseJson(data);
  if (isRecord(payload) && typeof payload.text === 'string') return payload.text;
  return typeof payload === 'string' ? payload : data;
}

function messageText(data: string): string {
  const payload = parseJson(data);
  if (typeof payload === 'string') return payload;
  return isRecord(payload) ? JSON.stringify(payload) : data;
}

function parseJson(data: string): unknown {
  try {
    return JSON.parse(data) as unknown;
  } catch {
    return null;
  }
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return Boolean(value) && typeof value === 'object' && !Array.isArray(value);
}
