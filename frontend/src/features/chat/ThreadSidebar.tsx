import {
  DeleteOutlined,
  EditOutlined,
  FormOutlined,
  LogoutOutlined,
  MenuFoldOutlined,
  SettingOutlined,
} from '@ant-design/icons';
import { Button, Dropdown, Popconfirm, Spin } from 'antd';

import type { UserPublicDto } from '../../api';
import type { KnowledgeListDto } from '../../api/knowledge';
import type { ChatThread } from '../../types';

interface ThreadSidebarProps {
  threads: ChatThread[];
  activeThreadId: string | null;
  loading: boolean;
  busy: boolean;
  collapsed?: boolean;
  user?: UserPublicDto | null;
  authEnabled?: boolean;
  canManageKnowledge?: boolean;
  knowledgeSummary?: Pick<
    KnowledgeListDto,
    'total_docs' | 'active_docs' | 'obsolete_docs'
  > | null;
  onCollapse?: () => void;
  onOpenKnowledge?: () => void;
  onLogout?: () => void;
  onBack?: () => void;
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
  collapsed = false,
  user = null,
  authEnabled = false,
  canManageKnowledge = false,
  knowledgeSummary = null,
  onCollapse,
  onOpenKnowledge,
  onLogout,
  onBack,
  onSelect,
  onCreate,
  onRename,
  onDelete,
}: ThreadSidebarProps) {
  const roleLabel = user?.role === 'admin' ? '管理员' : '普通用户';
  const knowledgeDetail = knowledgeSummary
    ? `${knowledgeSummary.total_docs} 份制度 · 现行有效 ${knowledgeSummary.active_docs} · 已废止 ${knowledgeSummary.obsolete_docs}`
    : canManageKnowledge
      ? '现行有效 / 已废止 · 支持在线上传热更新'
      : '企业银行结算账户制度库 · 原文溯源';

  return (
    <aside
      className={`thread-panel ${collapsed ? 'is-collapsed' : ''}`}
      aria-busy={busy}
      aria-hidden={collapsed}
    >
      <div className="thread-panel__top">
        <div className="thread-brand-row">
          <button
            type="button"
            className="thread-brand"
            disabled={busy}
            onClick={onBack}
            aria-label="返回账户通首页"
          >
            <span className="brand__mark brand__mark--sm" aria-hidden="true">
              <svg width="15" height="15" viewBox="0 0 24 24" fill="none">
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
            </span>
            <span className="thread-brand__text">
              <strong>账户通</strong>
              <small>对公账户制度助手</small>
            </span>
          </button>
          {onCollapse ? (
            <button
              type="button"
              className="sidebar-icon-btn"
              aria-label="折叠侧边栏"
              title="折叠侧边栏"
              onClick={onCollapse}
            >
              <MenuFoldOutlined />
            </button>
          ) : null}
        </div>

        <button
          type="button"
          className="thread-new-btn"
          disabled={busy}
          onClick={onCreate}
        >
          <FormOutlined className="thread-new-btn__icon" />
          <span>新建咨询</span>
        </button>

        <div className="thread-panel__label">
          <span>近期对话</span>
          {threads.length > 0 ? <small>{threads.length}</small> : null}
        </div>
      </div>

      <div className="thread-panel__body">
        {loading ? (
          <div className="thread-loading">
            <Spin size="small" />
          </div>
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
      </div>

      <div className="thread-panel__footer">
        <button
          type="button"
          className="knowledge-status-card"
          disabled={busy}
          onClick={onOpenKnowledge}
        >
          <span className="knowledge-status-card__head">
            <span className="knowledge-status-card__dot" aria-hidden="true" />
            <strong>知识库已就绪</strong>
          </span>
          <span className="knowledge-status-card__meta">{knowledgeDetail}</span>
        </button>

        {authEnabled && user && onLogout ? (
          <Dropdown
            trigger={['click']}
            placement="topRight"
            disabled={busy}
            menu={{
              items: [
                {
                  key: 'account',
                  label: `${user.username}（${roleLabel}）`,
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
              className="sidebar-account-row"
              disabled={busy}
              aria-label={`账号设置：${user.username}`}
            >
              <span>{`${user.username} · ${roleLabel}`}</span>
              <SettingOutlined className="sidebar-account-row__icon" />
            </button>
          </Dropdown>
        ) : null}
      </div>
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
