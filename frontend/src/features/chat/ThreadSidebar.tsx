import {
  DeleteOutlined,
  EditOutlined,
  MessageOutlined,
  PlusOutlined,
} from '@ant-design/icons';
import { Button, Popconfirm, Spin } from 'antd';

import type { ChatThread } from '../../types';

interface ThreadSidebarProps {
  threads: ChatThread[];
  activeThreadId: string | null;
  loading: boolean;
  busy: boolean;
  onSelect: (threadId: string) => void;
  onCreate: () => void;
  onRename: (thread: ChatThread) => void;
  onDelete: (thread: ChatThread) => void;
}

export function ThreadSidebar({
  threads,
  activeThreadId,
  loading,
  busy,
  onSelect,
  onCreate,
  onRename,
  onDelete,
}: ThreadSidebarProps) {
  return (
    <aside className="thread-panel" aria-busy={busy}>
      <Button
        block
        type="primary"
        size="large"
        className="thread-new-btn"
        icon={<PlusOutlined />}
        disabled={busy}
        onClick={onCreate}
      >
        新建咨询
      </Button>

      <div className="thread-panel__label">
        <span>历史咨询</span>
        {threads.length > 0 ? <small>{threads.length}</small> : null}
      </div>

      {loading ? (
        <div className="thread-loading"><Spin /></div>
      ) : threads.length ? (
        <div className="thread-list">
          {threads.map((thread) => (
            <div
              className={`thread-item ${thread.id === activeThreadId ? 'is-active' : ''}`}
              key={thread.id}
            >
              <button
                type="button"
                className="thread-main"
                disabled={busy}
                aria-current={thread.id === activeThreadId ? 'true' : undefined}
                onClick={() => onSelect(thread.id)}
              >
                <MessageOutlined />
                <span className="thread-text">
                  <strong>{thread.title}</strong>
                  <small>{formatThreadTime(thread.updated_at)}</small>
                </span>
              </button>
              <div className="thread-actions">
                <Button
                  type="text"
                  size="small"
                  icon={<EditOutlined />}
                  aria-label="重命名会话"
                  disabled={busy}
                  onClick={(event) => {
                    event.stopPropagation();
                    onRename(thread);
                  }}
                />
                <Popconfirm
                  title="删除会话"
                  description="删除后无法恢复。"
                  okText="删除"
                  cancelText="取消"
                  onConfirm={() => onDelete(thread)}
                >
                  <Button
                    type="text"
                    size="small"
                    danger
                    icon={<DeleteOutlined />}
                    aria-label="删除会话"
                    disabled={busy}
                    onClick={(event) => event.stopPropagation()}
                  />
                </Popconfirm>
              </div>
            </div>
          ))}
        </div>
      ) : (
        <div className="thread-empty">还没有会话，点击上方“新建咨询”开始提问。</div>
      )}
    </aside>
  );
}

function formatThreadTime(value: string): string {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return '';
  return date.toLocaleString('zh-CN', {
    month: '2-digit',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
  });
}
