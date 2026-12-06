import type { AdditionalInfo, ClauseSource } from '../types';

export function normalizeAdditionalInfo(raw: unknown): AdditionalInfo[] {
  if (!raw) return [];

  if (Array.isArray(raw)) {
    const blocks = raw.filter(isClauseBlock);
    if (blocks.length) return blocks;
    const sources = normalizeSources(raw);
    return sources.length ? [{ type: 'clause_sources', sources }] : [];
  }

  if (typeof raw !== 'object') return [];

  const record = raw as Record<string, unknown>;
  const wrapped = record.clause_sources ?? record.sources;
  if (wrapped) {
    const sources = normalizeSources(wrapped);
    return sources.length ? [{ type: 'clause_sources', sources }] : [];
  }

  const sources = normalizeSources([record]);
  return sources.length ? [{ type: 'clause_sources', sources }] : [];
}

function isClauseBlock(value: unknown): value is AdditionalInfo {
  if (!value || typeof value !== 'object') return false;
  const record = value as Record<string, unknown>;
  return record.type === 'clause_sources' && Array.isArray(record.sources);
}

function normalizeSources(raw: unknown): ClauseSource[] {
  if (!raw) return [];
  const entries: Array<[string | undefined, unknown]> = Array.isArray(raw)
    ? raw.map((item) => [undefined, item])
    : Object.entries(raw as Record<string, unknown>);

  return entries
    .filter((entry): entry is [string | undefined, Record<string, unknown>] =>
      Boolean(entry[1]) && typeof entry[1] === 'object' && !Array.isArray(entry[1]),
    )
    .map(([sourceId, item]) => ({
      ...item,
      source_id: String(item.source_id ?? sourceId ?? ''),
    }))
    .filter((item) => item.source_id);
}

export function attachInfoToLastAssistantMessage<T extends { role: string; additionalInfo?: AdditionalInfo[] }>(
  messages: T[],
  info: AdditionalInfo[],
): T[] {
  if (info.length === 0) return messages;
  for (let index = messages.length - 1; index >= 0; index -= 1) {
    if (messages[index].role === 'assistant') {
      const next = [...messages];
      next[index] = {
        ...messages[index],
        additionalInfo: [...(messages[index].additionalInfo ?? []), ...info],
      };
      return next;
    }
  }
  return messages;
}
