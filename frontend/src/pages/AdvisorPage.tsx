import {
  ArrowDownOutlined,
  ArrowLeftOutlined,
  BankOutlined,
  DatabaseOutlined,
} from '@ant-design/icons';
import { Alert, Button, Input, Modal } from 'antd';
import { useCallback, useEffect, useRef, useState } from 'react';

import {
  cancelRun,
  clauseSourcesFromEvidence,
  createChatThread,
  deleteChatThread,
  getChatHistory,
  listChatThreads,
  renameChatThread,
  streamChat,
  type ChatDonePayload,
} from '../api';
import { Composer } from '../features/chat/Composer';
import { MessageList } from '../features/chat/MessageList';
import { SourceDrawer, type SelectedSource } from '../features/chat/SourceDrawer';
import { ThreadSidebar } from '../features/chat/ThreadSidebar';
import { KnowledgeDrawer } from '../features/knowledge/KnowledgeDrawer';
import {
  attachInfoToLastAssistantMessage,
  normalizeAdditionalInfo,
} from '../shared/additionalInfo';
import type { ChatMessage, ChatThread } from '../types';

interface AdvisorPageProps {
  canManageKnowledge?: boolean;
  onBack: () => void;
}

export function AdvisorPage({ canManageKnowledge = false, onBack }: AdvisorPageProps) {
  const [threads, setThreads] = useState<ChatThread[]>([]);
  const [activeThreadId, setActiveThreadId] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState(() => {
    const question = new URLSearchParams(window.location.search).get('q');
    return question ?? '';
  });
  const [loadingThreads, setLoadingThreads] = useState(true);
  const [loadingMessages, setLoadingMessages] = useState(false);
  const [sending, setSending] = useState(false);
  const [stopping, setStopping] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [renamingThread, setRenamingThread] = useState<ChatThread | null>(null);
  const [renameTitle, setRenameTitle] = useState('');
  const [selectedSource, setSelectedSource] = useState<SelectedSource | null>(null);
  const [knowledgeOpen, setKnowledgeOpen] = useState(false);
  const [showJumpToBottom, setShowJumpToBottom] = useState(false);
  const chatScrollRef = useRef<HTMLDivElement | null>(null);
  const stickToBottomRef = useRef(true);
  const activeRunIdRef = useRef<string | null>(null);
  const abortControllerRef = useRef<AbortController | null>(null);

  const loadMessages = useCallback(async (threadId: string) => {
    setLoadingMessages(true);
    setError(null);
    setMessages([]);
    try {
      const history = await getChatHistory(threadId);
      setMessages(normalizeHistoryMessages(history.messages));
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : '会话历史加载失败');
    } finally {
      setLoadingMessages(false);
    }
  }, []);

  const openThread = useCallback(async (threadId: string) => {
    if (sending || loadingMessages) return;
    stickToBottomRef.current = true;
    setShowJumpToBottom(false);
    setActiveThreadId(threadId);
    await loadMessages(threadId);
  }, [loadMessages, loadingMessages, sending]);

  const createThread = useCallback(async () => {
    const thread = await createChatThread();
    setThreads((current) => [thread, ...current]);
    setActiveThreadId(thread.id);
    setMessages([]);
    return thread;
  }, []);

  async function startNewThread() {
    if (sending || loadingMessages) return;
    if (activeThreadId && messages.length === 0) return;
    setError(null);
    try {
      const thread = await createThread();
      stickToBottomRef.current = true;
      setShowJumpToBottom(false);
      setActiveThreadId(thread.id);
      setMessages([]);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : '新建会话失败');
    }
  }

  async function renameThread() {
    if (!renamingThread || sending) return;
    const title = renameTitle.trim();
    if (!title) return;
    setError(null);
    try {
      const updated = await renameChatThread(renamingThread.id, title);
      setThreads((current) =>
        current.map((thread) => (thread.id === updated.id ? updated : thread)),
      );
      setRenamingThread(null);
      setRenameTitle('');
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : '重命名会话失败');
    }
  }

  async function deleteThread(thread: ChatThread) {
    if (sending) return;
    setError(null);
    try {
      await deleteChatThread(thread.id);
      const nextThreads = threads.filter((item) => item.id !== thread.id);
      setThreads(nextThreads);
      if (activeThreadId === thread.id) {
        const nextActive = nextThreads[0];
        setActiveThreadId(nextActive?.id ?? null);
        setMessages([]);
        if (nextActive) await loadMessages(nextActive.id);
      }
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : '删除会话失败');
    }
  }

  useEffect(() => {
    let ignore = false;
    async function loadThreads() {
      setLoadingThreads(true);
      setError(null);
      try {
        const loaded = await listChatThreads();
        if (ignore) return;
        if (loaded.length === 0) {
          const thread = await createChatThread();
          if (ignore) return;
          setThreads([thread]);
          setActiveThreadId(thread.id);
          setMessages([]);
          return;
        }
        setThreads(loaded);
        setActiveThreadId(loaded[0].id);
        await loadMessages(loaded[0].id);
      } catch (reason) {
        if (!ignore) {
          setError(reason instanceof Error ? reason.message : '会话加载失败');
        }
      } finally {
        if (!ignore) setLoadingThreads(false);
      }
    }
    void loadThreads();
    return () => {
      ignore = true;
    };
  }, [loadMessages]);

  useEffect(() => {
    if (!stickToBottomRef.current) return;
    const element = chatScrollRef.current;
    if (element) element.scrollTop = element.scrollHeight;
  }, [messages, sending]);

  useEffect(() => {
    if (window.location.search) {
      window.history.replaceState({}, '', window.location.pathname);
    }
  }, []);

  function handleChatScroll() {
    const element = chatScrollRef.current;
    if (!element) return;
    const distance = element.scrollHeight - element.scrollTop - element.clientHeight;
    const stick = distance < 96;
    stickToBottomRef.current = stick;
    setShowJumpToBottom(!stick && element.scrollHeight > element.clientHeight);
  }

  function jumpToBottom() {
    stickToBottomRef.current = true;
    setShowJumpToBottom(false);
    const element = chatScrollRef.current;
    if (element) element.scrollTo({ top: element.scrollHeight, behavior: 'smooth' });
  }

  async function sendMessage(contentOverride?: string) {
    const content = (contentOverride ?? input).trim();
    if (!content || sending || loadingMessages) return;
    const isFirstMessage = messages.length === 0;
    const controller = new AbortController();
    abortControllerRef.current = controller;
    activeRunIdRef.current = null;
    setInput('');
    stickToBottomRef.current = true;
    setShowJumpToBottom(false);
    setStopping(false);
    setSending(true);
    setError(null);
    try {
      const threadId = activeThreadId ?? (await createThread()).id;
      setMessages((current) => [
        ...current,
        { role: 'user', content },
        { role: 'assistant', content: '' },
      ]);
      await streamChat(
        threadId,
        {
          question: content,
          signal: controller.signal,
        },
        {
          onStart: (payload) => {
            if (payload.run_id) activeRunIdRef.current = payload.run_id;
            updateAssistantStatus('正在分析问题意图…');
          },
          onStatus: (payload) => {
            if (payload.label) updateAssistantStatus(payload.label);
          },
          onMessage: appendAssistantChunk,
          onDone: finishAssistantMessage,
          onAdditionalInfo: appendAdditionalInfo,
          onError: (payload) => {
            if (payload.code === 'CANCELLED') {
              markAssistantStopped();
              return;
            }
            setError(payload.message);
            removeEmptyAssistantMessage();
          },
        },
      );
      setThreads((current) =>
        current.map((thread) =>
          thread.id === threadId && isGenericThreadTitle(thread.title)
            ? { ...thread, title: content.slice(0, 20) }
            : thread,
        ),
      );
      if (isFirstMessage) {
        try {
          setThreads(await listChatThreads());
        } catch {
          // 标题刷新失败不影响本轮回答，保留本地标题即可。
        }
      }
    } catch (reason) {
      if (reason instanceof DOMException && reason.name === 'AbortError') {
        markAssistantStopped();
      } else {
        setError(reason instanceof Error ? reason.message : '消息发送失败');
        setMessages((current) => current.filter((item) => item.content !== ''));
      }
    } finally {
      activeRunIdRef.current = null;
      abortControllerRef.current = null;
      setStopping(false);
      setSending(false);
    }
  }

  async function stopGeneration() {
    if (!sending || stopping) return;
    setStopping(true);
    const runId = activeRunIdRef.current;
    if (!runId) {
      abortControllerRef.current?.abort();
      return;
    }
    try {
      const result = await cancelRun(runId);
      if (!result.cancelled) {
        abortControllerRef.current?.abort();
      }
    } catch {
      abortControllerRef.current?.abort();
    }
  }

  function updateAssistantStatus(label: string) {
    setMessages((current) => {
      const next = [...current];
      const last = next[next.length - 1];
      if (last?.role === 'assistant') {
        next[next.length - 1] = { ...last, streamStatus: label };
      }
      return next;
    });
  }

  function appendAssistantChunk(chunk: string) {
    setMessages((current) => {
      const next = [...current];
      const last = next[next.length - 1];
      if (last?.role === 'assistant') {
        next[next.length - 1] = { ...last, content: last.content + chunk };
      }
      return next;
    });
  }

  function finishAssistantMessage(done: ChatDonePayload) {
    const answer = typeof done.answer === 'string' ? done.answer : '';
    const sources = clauseSourcesFromEvidence(done.evidence);
    setMessages((current) => {
      const next = [...current];
      const last = next[next.length - 1];
      if (last?.role !== 'assistant') return current;
      next[next.length - 1] = {
        ...last,
        content: answer || last.content,
        streamStatus: undefined,
        additionalInfo: sources.length
          ? [{ type: 'clause_sources', sources }]
          : last.additionalInfo,
      };
      return next;
    });
  }

  function appendAdditionalInfo(raw: unknown) {
    const info = normalizeAdditionalInfo(raw);
    setMessages((current) => attachInfoToLastAssistantMessage(current, info));
  }

  function removeEmptyAssistantMessage() {
    setMessages((current) => {
      const last = current[current.length - 1];
      if (last?.role === 'assistant' && last.content === '') {
        return current.slice(0, -1);
      }
      return current;
    });
  }

  function markAssistantStopped() {
    setMessages((current) => {
      const next = [...current];
      const last = next[next.length - 1];
      if (last?.role !== 'assistant') return current;
      next[next.length - 1] = {
        ...last,
        streamStatus: undefined,
        content: last.content.trim()
          ? `${last.content}\n\n（已停止生成）`
          : '（已停止生成）',
      };
      return next;
    });
  }

  return (
    <div className="advisor-page">
      <header className="advisor-header">
        <div className="brand">
          <span className="brand__mark"><BankOutlined /></span>
          <span><strong>账户通</strong><small>制度问答</small></span>
        </div>
        <div className="advisor-header__actions">
          <Button
            type="text"
            icon={<DatabaseOutlined />}
            disabled={sending}
            onClick={() => setKnowledgeOpen(true)}
          >
            {canManageKnowledge ? '知识库管理' : '知识库目录'}
          </Button>
          <Button
            type="text"
            className="advisor-back-btn"
            icon={<ArrowLeftOutlined />}
            disabled={sending}
            onClick={onBack}
          >
            返回首页
          </Button>
        </div>
      </header>

      <main className="advisor-workspace">
        <ThreadSidebar
          threads={threads}
          activeThreadId={activeThreadId}
          loading={loadingThreads}
          busy={sending}
          onSelect={(threadId) => void openThread(threadId)}
          onCreate={() => void startNewThread()}
          onRename={(thread) => {
            if (sending) return;
            setRenamingThread(thread);
            setRenameTitle(thread.title);
          }}
          onDelete={(thread) => void deleteThread(thread)}
        />

        <section className="chat-panel" aria-busy={sending}>
          {error ? (
            <Alert
              className="chat-alert"
              type="error"
              showIcon
              closable
              message={error}
              onClose={() => setError(null)}
            />
          ) : null}
          <div className="chat-scroll" ref={chatScrollRef} onScroll={handleChatScroll}>
            <MessageList
              messages={messages}
              loading={loadingMessages}
              onSourceClick={(source, answerContent) => setSelectedSource({ source, answerContent })}
              onPromptClick={(question) => void sendMessage(question)}
            />
          </div>
          {showJumpToBottom ? (
            <Button
              className="chat-jump"
              shape="circle"
              icon={<ArrowDownOutlined />}
              title="回到底部"
              aria-label="回到底部"
              onClick={jumpToBottom}
            />
          ) : null}
          <Composer
            value={input}
            sending={sending}
            stopping={stopping}
            disabled={loadingMessages}
            onChange={setInput}
            onSend={() => void sendMessage()}
            onStop={() => void stopGeneration()}
          />
        </section>
      </main>

      <Modal
        open={renamingThread !== null}
        title="重命名会话"
        okText="保存"
        cancelText="取消"
        okButtonProps={{ disabled: !renameTitle.trim() || sending }}
        onOk={() => void renameThread()}
        onCancel={() => {
          setRenamingThread(null);
          setRenameTitle('');
        }}
      >
        <Input
          value={renameTitle}
          maxLength={80}
          autoFocus
          placeholder="请输入会话名称"
          onChange={(event) => setRenameTitle(event.target.value)}
          onPressEnter={() => void renameThread()}
        />
      </Modal>

      <KnowledgeDrawer
        open={knowledgeOpen}
        canManage={canManageKnowledge}
        onClose={() => setKnowledgeOpen(false)}
      />

      <SourceDrawer
        selected={selectedSource}
        onClose={() => setSelectedSource(null)}
      />
    </div>
  );
}

function isGenericThreadTitle(title: string): boolean {
  return title === '账户制度咨询' || title === '新会话';
}

function normalizeHistoryMessages(messages: ChatMessage[]): ChatMessage[] {
  return messages.map((message) => ({
    ...message,
    additionalInfo: message.additionalInfo ?? normalizeAdditionalInfo(message.additional_info),
  }));
}
