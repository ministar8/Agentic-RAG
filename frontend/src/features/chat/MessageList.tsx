import {
  ArrowRightOutlined,
  BankOutlined,
  FilePdfOutlined,
  UserOutlined,
} from '@ant-design/icons';
import { Spin } from 'antd';

import { MarkdownMessage } from '../../shared/MarkdownMessage';
import type { ChatMessage, ClauseSource } from '../../types';

interface MessageListProps {
  messages: ChatMessage[];
  loading: boolean;
  onSourceClick: (source: ClauseSource, answerContent: string) => void;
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
  onSourceClick,
  onPromptClick,
}: MessageListProps) {
  if (loading) {
    return <div className="chat-loading"><Spin /></div>;
  }

  if (messages.length === 0) {
    return (
      <div className="chat-empty">
        <div className="chat-empty__badge" aria-hidden="true">
          <BankOutlined />
        </div>
        <h1>你好，我是对公账户制度助手</h1>
        <p>覆盖企业银行结算账户开立、变更、撤销及专户管理，每条回答均附制度条款出处。</p>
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
          <span className={`chat-avatar chat-avatar--${message.role}`} aria-hidden="true">
            {message.role === 'assistant' ? <BankOutlined /> : <UserOutlined />}
          </span>
          <div className="chat-bubble">
            {message.content ? (
              <>
                {message.streamStatus ? (
                  <div className="stream-status-bar" role="status">
                    <span className="stream-status-bar__dot" aria-hidden="true" />
                    <span>{message.streamStatus}</span>
                  </div>
                ) : null}
                <MessageContent
                  message={message}
                  onSourceClick={(source, answerContent) => onSourceClick(source, answerContent)}
                />
              </>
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
  onSourceClick,
}: {
  message: ChatMessage;
  onSourceClick: (source: ClauseSource, answerContent: string) => void;
}) {
  const sources = extractClauseSources(message.additionalInfo);
  const sourceRefs = buildSourceRefs(message.content, sources);
  const sourceById = new Map(sources.map((source) => [source.source_id, source]));

  return (
    <>
      <MarkdownMessage
        content={message.content}
        sourceRefs={sourceRefs.map((item) => ({
          sourceId: item.source.source_id,
          number: item.number,
        }))}
        onSourceClick={(sourceId) => {
          const source = sourceById.get(sourceId);
          if (source) onSourceClick(source, message.content);
        }}
      />
      {sourceRefs.length ? (
        <div className="source-list">
          <strong>制度依据</strong>
          {sourceRefs.map((item) => (
            <button
              key={item.source.source_id}
              type="button"
              onClick={() => onSourceClick(item.source, message.content)}
            >
              <span>[{item.number}]</span>
              <FilePdfOutlined />
              <span>{sourceReferenceLabel(item.source)}</span>
            </button>
          ))}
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
  const name = source.clause_name || source.document_name || source.source_id;
  const clause = source.clause_no ? ` 条款号：${source.clause_no}` : '';
  return `${name}${clause}`;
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
