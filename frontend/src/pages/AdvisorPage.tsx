import {
  ArrowDownOutlined,
  LogoutOutlined,
  MenuUnfoldOutlined,
  SafetyCertificateOutlined,
} from '@ant-design/icons';
import { Alert, Button, Dropdown, Input, Modal } from 'antd';
import { Suspense, lazy, useCallback, useEffect, useRef, useState } from 'react';

import {
  cancelRun,
  clauseSourcesFromEvidence,
  createChatThread,
  deleteChatThread,
  getChatHistory,
  listChatThreads,
  listModels,
  renameChatThread,
  streamChat,
  type ChatDonePayload,
  type ModelsResponseDto,
  type UserPublicDto,
} from '../api';
import { listKnowledgeDocuments, type KnowledgeListDto } from '../api/knowledge';
import { Composer, type SelectedModel } from '../features/chat/Composer';
import { MessageList } from '../features/chat/MessageList';
import { SourceDrawer, type SelectedSource } from '../features/chat/SourceDrawer';
import { ThreadSidebar } from '../features/chat/ThreadSidebar';
import type { ChatMessage, ChatThread } from '../types';

const KnowledgeDrawer = lazy(() =>
  import('../features/knowledge/KnowledgeDrawer').then((mod) => ({
    default: mod.KnowledgeDrawer,
  })),
);

const TOOL_STATUS_STAGES = new Set([
  'retrieving',
  'catalog',
  'reading',
  'comparing',
  'retrieved',
]);

interface AdvisorPageProps {
  user?: UserPublicDto | null;
  authEnabled?: boolean;
  canManageKnowledge?: boolean;
  onLogout?: () => void;
  onBack: () => void;
}

export function AdvisorPage({
  user = null,
  authEnabled = false,
  canManageKnowledge = false,
  onLogout,
  onBack,
}: AdvisorPageProps) {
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
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [knowledgeSummary, setKnowledgeSummary] = useState<Pick<
    KnowledgeListDto,
    'total_docs' | 'active_docs' | 'obsolete_docs'
  > | null>(null);
  const [modelCatalog, setModelCatalog] = useState<ModelsResponseDto | null>(null);
  const [selectedModel, setSelectedModel] = useState<SelectedModel | null>(null);
  const [showJumpToBottom, setShowJumpToBottom] = useState(false);
  const chatScrollRef = useRef<HTMLDivElement | null>(null);
  const stickToBottomRef = useRef(true);
  const activeRunIdRef = useRef<string | null>(null);
  const abortControllerRef = useRef<AbortController | null>(null);

  const roleLabel = user?.role === 'admin' ? '管理员' : '普通用户';

  const refreshKnowledgeSummary = useCallback(async () => {
    try {
      const data = await listKnowledgeDocuments();
      setKnowledgeSummary({
        total_docs: data.total_docs,
        active_docs: data.active_docs,
        obsolete_docs: data.obsolete_docs,
      });
    } catch {
      // 摘要查询失败不影响主聊天流程，侧栏会降级显示静态文案。
    }
  }, []);

  const loadMessages = useCallback(async (threadId: string) => {
    setLoadingMessages(true);
    setError(null);
    setMessages([]);
    setSelectedSource(null);
    try {
      const history = await getChatHistory(threadId);
      setMessages(history.messages);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : '会话历史加载失败');
    } finally {
      setLoadingMessages(false);
    }
  }, []);

  const openThread = useCallback(
    async (threadId: string) => {
      if (sending || loadingMessages) return;
      stickToBottomRef.current = true;
      setShowJumpToBottom(false);
      setActiveThreadId(threadId);
      await loadMessages(threadId);
    },
    [loadMessages, loadingMessages, sending],
  );

  const createThread = useCallback(async () => {
    const thread = await createChatThread();
    setThreads((current) => [thread, ...current]);
    setActiveThreadId(thread.id);
    setMessages([]);
    setSelectedSource(null);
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
      setSelectedSource(null);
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
        setSelectedSource(null);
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
    void refreshKnowledgeSummary();
    void listModels()
      .then((catalog) => {
        if (ignore) return;
        setModelCatalog(catalog);
        setSelectedModel(pickInitialModel(catalog));
      })
      .catch(() => {
        // 模型目录加载失败时回落服务端默认模型。
      });
    return () => {
      ignore = true;
    };
  }, [loadMessages, refreshKnowledgeSummary]);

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

  useEffect(() => {
    return () => {
      abortControllerRef.current?.abort();
    };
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
          channel_id: selectedModel?.channel_id,
          model: selectedModel?.model,
          signal: controller.signal,
        },
        {
          onStart: (payload) => {
            if (payload.run_id) activeRunIdRef.current = payload.run_id;
            updateAssistantStatus('正在思考并查阅制度…');
          },
          onStatus: (payload) => {
            const resetContent = Boolean(
              payload.stage && TOOL_STATUS_STAGES.has(payload.stage),
            );
            if (payload.label || resetContent) {
              updateAssistantStatus(payload.label ?? '', resetContent);
            }
          },
          onMessage: appendAssistantChunk,
          onDone: finishAssistantMessage,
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
        removeEmptyAssistantMessage();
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

  function updateAssistantStatus(label: string, resetContent = false) {
    setMessages((current) => {
      const next = [...current];
      const last = next[next.length - 1];
      if (last?.role === 'assistant') {
        next[next.length - 1] = {
          ...last,
          content: resetContent ? '' : last.content,
          streamStatus: label || last.streamStatus,
        };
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

  const previewLabel = selectedSource
    ? selectedSource.source.doc_id ||
      selectedSource.source.clause_no ||
      selectedSource.source.source_id
    : null;

  return (
    <div className="advisor-shell">
      <ThreadSidebar
        threads={threads}
        activeThreadId={activeThreadId}
        loading={loadingThreads}
        busy={sending}
        collapsed={sidebarCollapsed}
        user={user}
        authEnabled={authEnabled}
        canManageKnowledge={canManageKnowledge}
        knowledgeSummary={knowledgeSummary}
        onCollapse={() => setSidebarCollapsed(true)}
        onOpenKnowledge={() => setKnowledgeOpen(true)}
        onLogout={onLogout}
        onBack={onBack}
        onSelect={(threadId) => void openThread(threadId)}
        onCreate={() => void startNewThread()}
        onRename={(thread) => {
          if (sending) return;
          setRenamingThread(thread);
          setRenameTitle(thread.title);
        }}
        onDelete={(thread) => void deleteThread(thread)}
      />

      <div className="advisor-stage">
        <header className="advisor-topbar">
          <div className="advisor-topbar__left">
            {sidebarCollapsed ? (
              <button
                type="button"
                className="sidebar-icon-btn"
                aria-label="展开侧边栏"
                title="展开侧边栏"
                onClick={() => setSidebarCollapsed(false)}
              >
                <MenuUnfoldOutlined />
              </button>
            ) : null}
            <nav className="advisor-nav" aria-label="主导航">
              <button
                type="button"
                className="advisor-nav__item"
                disabled={sending}
                onClick={onBack}
              >
                账户产品
              </button>
              <button
                type="button"
                className="advisor-nav__item is-active"
                aria-current="page"
              >
                制度问答
              </button>
              <button
                type="button"
                className="advisor-nav__item"
                disabled={sending}
                onClick={() => setKnowledgeOpen(true)}
              >
                {canManageKnowledge ? '知识库管理' : '知识库目录'}
              </button>
            </nav>
          </div>

          <div className="advisor-topbar__right">
            {previewLabel ? (
              <span className="preview-status-pill">
                {`正在预览引用：${previewLabel} 条款原文`}
              </span>
            ) : null}

            {authEnabled && user && onLogout ? (
              <Dropdown
                trigger={['click']}
                placement="bottomRight"
                disabled={sending}
                menu={{
                  items: [
                    {
                      key: 'account',
                      label: `当前账号：${user.username}（${roleLabel}）`,
                      disabled: true,
                    },
                    { type: 'divider' },
                    {
                      key: 'logout',
                      icon: <LogoutOutlined />,
                      label: '退出登录',
                      danger: true,
                      onClick: onLogout,
                    },
                  ],
                }}
              >
                <button
                  type="button"
                  className="advisor-user-pill"
                  disabled={sending}
                  aria-label={`账号菜单：${user.username}`}
                >
                  <SafetyCertificateOutlined className="advisor-user-pill__icon" />
                  <span>{`${user.username} · ${roleLabel}`}</span>
                </button>
              </Dropdown>
            ) : null}
          </div>
        </header>

        <main className="advisor-main">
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
            <div
              className="chat-scroll"
              ref={chatScrollRef}
              onScroll={handleChatScroll}
            >
              <MessageList
                messages={messages}
                loading={loadingMessages}
                activeSourceId={selectedSource?.source.source_id ?? null}
                onSourceClick={(source, answerContent, citationNumber) =>
                  setSelectedSource({ source, answerContent, citationNumber })
                }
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
              modelCatalog={modelCatalog}
              selectedModel={selectedModel}
              canManageKnowledge={canManageKnowledge}
              onModelChange={(next) => {
                setSelectedModel(next);
                saveSelectedModel(next);
              }}
              onNewThread={() => void startNewThread()}
              onOpenKnowledge={() => setKnowledgeOpen(true)}
              onChange={setInput}
              onSend={() => void sendMessage()}
              onStop={() => void stopGeneration()}
            />
          </section>

          <SourceDrawer
            selected={selectedSource}
            onClose={() => setSelectedSource(null)}
            onOpenKnowledge={() => setKnowledgeOpen(true)}
          />
        </main>
      </div>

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

      {knowledgeOpen ? (
        <Suspense fallback={null}>
          <KnowledgeDrawer
            open={knowledgeOpen}
            canManage={canManageKnowledge}
            onClose={() => setKnowledgeOpen(false)}
            onChanged={() => void refreshKnowledgeSummary()}
          />
        </Suspense>
      ) : null}
    </div>
  );
}

function isGenericThreadTitle(title: string): boolean {
  return title === '账户制度咨询' || title === '新会话';
}

const MODEL_STORAGE_KEY = 'agentic-rag-selected-model';

function pickInitialModel(catalog: ModelsResponseDto): SelectedModel | null {
  try {
    const raw = window.localStorage.getItem(MODEL_STORAGE_KEY);
    if (raw === 'default') return null;
    if (raw) {
      const parsed = JSON.parse(raw) as Partial<SelectedModel>;
      const match = catalog.channels.find(
        (ch) =>
          ch.channel_id === parsed.channel_id &&
          typeof parsed.model === 'string' &&
          ch.models.includes(parsed.model),
      );
      if (match && parsed.model) {
        return { channel_id: match.channel_id, model: parsed.model };
      }
    }
  } catch {
    // 忽略本地存储异常，自动回落默认选择。
  }

  const firstChannel = catalog.channels.find((ch) => ch.models.length > 0);
  if (firstChannel) {
    return { channel_id: firstChannel.channel_id, model: firstChannel.models[0] };
  }
  return null;
}

function saveSelectedModel(next: SelectedModel | null): void {
  try {
    if (!next) {
      window.localStorage.setItem(MODEL_STORAGE_KEY, 'default');
    } else {
      window.localStorage.setItem(MODEL_STORAGE_KEY, JSON.stringify(next));
    }
  } catch {
    // 忽略隐私模式下 localStorage 写入失败。
  }
}
