import {
  ArrowRightOutlined,
  CheckCircleOutlined,
} from '@ant-design/icons';
import { Spin } from 'antd';

import { MarkdownMessage } from '../../shared/MarkdownMessage';
import type { ChatMessage, ClauseSource } from '../../types';

interface MessageListProps {
  messages: ChatMessage[];
  loading: boolean;
  activeSourceId?: string | null;
  onSourceClick: (
    source: ClauseSource,
    answerContent: string,
    citationNumber?: number,
  ) => void;
  onPromptClick?: (question: string) => void;
}

const QUICK_PROMPTS = [
  { tag: '基本户开户', question: '开立基本存款账户需要哪些材料？' },
  { tag: '一般户规则', question: '一般存款账户可以办理现金支取吗？' },
  { tag: '账户变更', question: '企业迁址后银行账户需要变更吗？' },
  { tag: '专户管理', question: '专用存款账户的资金可以随便支取吗？' },
];

export function MessageList({
  messages,
  loading,
  activeSourceId = null,
  onSourceClick,
  onPromptClick,
}: MessageListProps) {
  if (loading) {
    return (
      <div className="chat-loading">
        <Spin />
      </div>
    );
  }

  if (messages.length === 0) {
    return (
      <div className="chat-empty">
        <div className="chat-empty__badge" aria-hidden="true">
          <svg width="26" height="26" viewBox="0 0 24 24" fill="none">
            <rect
              x="4"
              y="4"
              width="16"
              height="16"
              rx="3"
              stroke="currentColor"
              strokeWidth="2"
            />
            <path
              d="M8 10H16M8 14H13"
              stroke="currentColor"
              strokeWidth="2"
              strokeLinecap="round"
            />
          </svg>
        </div>
        <h1>你好，我是对公账户制度助手</h1>
        <p>覆盖企业银行结算账户开立、变更、撤销及专户管理，每条回答均附制度条款原文溯源。</p>
        {onPromptClick ? (
          <div className="chat-prompts">
            {QUICK_PROMPTS.map((item) => (
              <button
                key={item.question}
                type="button"
                className="chat-prompt-card"
                onClick={() => onPromptClick(item.question)}
              >
                <span className="chat-prompt-card__tag">{item.tag}</span>
                <span className="chat-prompt-card__text">{item.question}</span>
                <ArrowRightOutlined className="chat-prompt-card__arrow" />
              </button>
            ))}
          </div>
        ) : null}
      </div>
    );
  }

  return (
    <div className="chat-messages">
      {messages.map((message, index) => (
        <div
          className={`chat-message chat-message--${message.role}`}
          key={`${message.role}-${index}`}
        >
          <div className="chat-bubble">
            {message.content ? (
              <MessageContent
                message={message}
                activeSourceId={activeSourceId}
                onSourceClick={onSourceClick}
              />
            ) : (
              <TypingIndicator label={message.streamStatus} />
            )}
          </div>
        </div>
      ))}
    </div>
  );
}

function MessageContent({
  message,
  activeSourceId,
  onSourceClick,
}: {
  message: ChatMessage;
  activeSourceId: string | null;
  onSourceClick: (
    source: ClauseSource,
    answerContent: string,
    citationNumber?: number,
  ) => void;
}) {
  const sources = extractClauseSources(message.additionalInfo);
  const sourceRefs = buildSourceRefs(message.content, sources);
  const sourceById = new Map(
    sourceRefs.map((item) => [item.source.source_id, item]),
  );

  const uniqueDocCount = new Set(
    sources.map((item) => item.doc_id || item.document_name || item.source_id),
  ).size;

  return (
    <>
      {message.role === 'assistant' && message.streamStatus ? (
        <div className="stream-status-bar" role="status">
          <span className="stream-status-bar__dot" aria-hidden="true" />
          <span>{message.streamStatus}</span>
        </div>
      ) : null}

      {message.role === 'assistant' &&
      !message.streamStatus &&
      sourceRefs.length > 0 ? (
        <div className="verified-status-pill" role="status">
          <CheckCircleOutlined className="verified-status-pill__icon" />
          <span>
            {`已检索 ${uniqueDocCount || sourceRefs.length} 份制度文档 · 引文核验通过`}
          </span>
        </div>
      ) : null}

      <MarkdownMessage
        content={message.content}
        sourceRefs={sourceRefs.map((item) => ({
          sourceId: item.source.source_id,
          number: item.number,
        }))}
        onSourceClick={(sourceId) => {
          const hit = sourceById.get(sourceId);
          if (hit) onSourceClick(hit.source, message.content, hit.number);
        }}
      />

      {sourceRefs.length ? (
        <div className="source-list">
          <span className="source-list__label">制度依据</span>
          {sourceRefs.map((item) => {
            const isSelected = activeSourceId === item.source.source_id;
            const badgeCode = item.source.doc_id
              ? `[${item.number}] ${item.source.doc_id}`
              : `[${item.number}]`;
            return (
              <button
                key={item.source.source_id}
                type="button"
                className={`source-pill ${isSelected ? 'is-selected' : ''}`}
                onClick={() =>
                  onSourceClick(item.source, message.content, item.number)
                }
              >
                <span className="source-pill__code">{badgeCode}</span>
                <span className="source-pill__name">
                  {sourceReferenceLabel(item.source)}
                </span>
              </button>
            );
          })}
        </div>
      ) : null}
    </>
  );
}

function extractClauseSources(info: ChatMessage['additionalInfo']): ClauseSource[] {
  return (info ?? [])
    .filter((item) => item.type === 'clause_sources')
    .flatMap((item) => item.sources);
}

function buildSourceRefs(content: string, sources: ClauseSource[]) {
  return sources
    .map((source) => {
      const index = findSourceIndex(content, source.source_id);
      return index >= 0 ? { source, index } : null;
    })
    .filter((item): item is { source: ClauseSource; index: number } => item !== null)
    .sort((left, right) => left.index - right.index)
    .map((item, index) => ({ ...item, number: index + 1 }));
}

function findSourceIndex(content: string, sourceId: string): number {
  const pattern = new RegExp(`\\[${escapeRegExp(sourceId)}\\]`);
  const match = content.match(pattern);
  return match?.index ?? -1;
}

function sourceReferenceLabel(source: ClauseSource): string {
  const rawName = source.document_name || source.clause_name || source.source_id;
  const wrapped =
    rawName.startsWith('《') && rawName.endsWith('》') ? rawName : `《${rawName}》`;
  const detail = source.clause_no || source.section_path;
  const clause = detail ? ` · ${detail}` : '';
  return `${wrapped}${clause}`;
}

function TypingIndicator({ label }: { label?: string }) {
  return (
    <span className="typing-indicator" role="status" aria-label={label || '正在生成回答'}>
      <span className="typing-indicator__dots" aria-hidden="true">
        <span />
        <span />
        <span />
      </span>
      {label ? <span className="typing-indicator__label">{label}</span> : null}
    </span>
  );
}

function escapeRegExp(value: string): string {
  return value.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}
