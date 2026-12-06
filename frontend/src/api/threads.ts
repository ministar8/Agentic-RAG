import type { ChatHistory, ChatMessage, ChatThread } from '../types';
import { clauseSourcesAdditionalInfo, type EvidenceDto } from './contracts';
import { request } from './http';

interface SessionMetaDto {
  session_id: string;
  title: string;
  last_question?: string;
  turn_count?: number;
  created_at: string | null;
  updated_at: string | null;
}

interface SessionListDto {
  sessions: SessionMetaDto[];
}

interface SessionResponseDto {
  session: SessionMetaDto;
}

interface HistoryTurnDto {
  turn?: number;
  question?: string;
  answer?: string;
  sources?: string[];
  /** 由后端读路径从 checkpoint 的 rag_search artifact 投影，供刷新后展示条款原文抽屉。 */
  evidence?: EvidenceDto[];
}

interface SessionMessagesDto {
  messages: HistoryTurnDto[];
  has_more?: boolean;
  next_cursor?: number | null;
  turn_count?: number;
}

const HISTORY_LIMIT = 100;

function toChatThread(meta: SessionMetaDto): ChatThread {
  return {
    id: meta.session_id,
    title: meta.title || '新会话',
    created_at: meta.created_at ?? '',
    updated_at: meta.updated_at ?? meta.created_at ?? '',
  };
}

export async function listChatThreads(): Promise<ChatThread[]> {
  const payload = await request<SessionListDto>('/sessions?limit=200');
  return (payload.sessions ?? []).map(toChatThread);
}

export async function createChatThread(title = '账户制度咨询'): Promise<ChatThread> {
  // 默认标题交给后端生成，首轮提问后服务端会用问题自动命名。
  const body = title && title !== '账户制度咨询' ? { title } : {};
  const payload = await request<SessionResponseDto>('/sessions', {
    method: 'POST',
    body: JSON.stringify(body),
  });
  return toChatThread(payload.session);
}

export async function getChatHistory(threadId: string): Promise<ChatHistory> {
  const payload = await request<SessionMessagesDto>(
    `/sessions/${encodeURIComponent(threadId)}/messages?limit=${HISTORY_LIMIT}`,
  );
  const messages: ChatMessage[] = [];
  for (const turn of payload.messages ?? []) {
    const question = turn.question?.trim();
    const answer = turn.answer ?? '';
    if (question) messages.push({ role: 'user', content: question });
    if (answer) {
      const additionalInfo = clauseSourcesAdditionalInfo(turn.evidence);
      messages.push(
        additionalInfo.length
          ? { role: 'assistant', content: answer, additionalInfo }
          : { role: 'assistant', content: answer },
      );
    }
  }
  return { thread_id: threadId, messages };
}

export async function renameChatThread(threadId: string, title: string): Promise<ChatThread> {
  const payload = await request<SessionResponseDto>(
    `/sessions/${encodeURIComponent(threadId)}`,
    {
      method: 'PATCH',
      body: JSON.stringify({ title }),
    },
  );
  return toChatThread(payload.session);
}

export async function deleteChatThread(threadId: string): Promise<void> {
  await request<void>(`/sessions/${encodeURIComponent(threadId)}`, {
    method: 'DELETE',
  });
}
