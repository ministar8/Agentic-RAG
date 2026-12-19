import {
  ArrowUpOutlined,
  DatabaseOutlined,
  FormOutlined,
  PauseOutlined,
  PlusOutlined,
} from '@ant-design/icons';
import { Button, Dropdown, Input, Select } from 'antd';
import type { DefaultOptionType } from 'antd/es/select';
import { useMemo } from 'react';

import type { ModelsResponseDto } from '../../api';

export interface SelectedModel {
  channel_id: string;
  model: string;
}

interface ComposerProps {
  value: string;
  sending: boolean;
  stopping?: boolean;
  disabled?: boolean;
  modelCatalog?: ModelsResponseDto | null;
  selectedModel?: SelectedModel | null;
  canManageKnowledge?: boolean;
  onModelChange?: (next: SelectedModel | null) => void;
  onNewThread?: () => void;
  onOpenKnowledge?: () => void;
  onChange: (value: string) => void;
  onSend: () => void;
  onStop?: () => void;
}

const MAX_LENGTH = 2000;
const DEFAULT_MODEL_VALUE = '__default__';

export function Composer({
  value,
  sending,
  stopping = false,
  disabled = false,
  modelCatalog = null,
  selectedModel = null,
  canManageKnowledge = false,
  onModelChange,
  onNewThread,
  onOpenKnowledge,
  onChange,
  onSend,
  onStop,
}: ComposerProps) {
  const canSend = value.trim().length > 0 && !sending && !disabled;

  const modelOptions = useMemo<DefaultOptionType[]>(() => {
    if (!modelCatalog) return [];
    const groups: DefaultOptionType[] = modelCatalog.channels
      .filter((channel) => channel.models.length > 0)
      .map((channel) => ({
        label: channel.label,
        options: channel.models.map((modelName) => ({
          label: modelName,
          value: encodeModelValue(channel.channel_id, modelName),
        })),
      }));

    if (modelCatalog.default.is_stub) {
      groups.push({
        label: '本地调试',
        options: [
          {
            label: '离线模拟 (Stub)',
            value: DEFAULT_MODEL_VALUE,
          },
        ],
      });
    } else if (modelCatalog.default.model) {
      groups.unshift({
        label: '服务端默认',
        options: [
          {
            label: modelCatalog.default.model,
            value: DEFAULT_MODEL_VALUE,
          },
        ],
      });
    }
    return groups;
  }, [modelCatalog]);

  const currentSelectValue = selectedModel
    ? encodeModelValue(selectedModel.channel_id, selectedModel.model)
    : DEFAULT_MODEL_VALUE;

  const plusMenuItems = [
    ...(onNewThread
      ? [
          {
            key: 'new-thread',
            icon: <FormOutlined />,
            label: '新建咨询',
            onClick: onNewThread,
          },
        ]
      : []),
    ...(onOpenKnowledge
      ? [
          {
            key: 'knowledge',
            icon: <DatabaseOutlined />,
            label: canManageKnowledge ? '知识库管理 / 上传制度' : '查看制度知识库目录',
            onClick: onOpenKnowledge,
          },
        ]
      : []),
  ];

  return (
    <div className="chat-composer">
      <div className="chat-composer__inner">
        <div className="chat-composer__box">
          <Input.TextArea
            value={value}
            variant="borderless"
            autoSize={{ minRows: 1, maxRows: 5 }}
            maxLength={MAX_LENGTH}
            aria-label="输入你的制度问题"
            placeholder={
              sending
                ? '正在生成回答，可点击右侧停止按钮中止…'
                : '输入对公账户制度问题，例如：开立基本存款账户需要哪些材料？'
            }
            onChange={(event) => onChange(event.target.value)}
            onPressEnter={(event) => {
              if (event.nativeEvent.isComposing) return;
              if (!event.shiftKey) {
                event.preventDefault();
                if (canSend) onSend();
              }
            }}
          />
          <div className="chat-composer__bar">
            <div className="chat-composer__left">
              <Dropdown
                trigger={['click']}
                placement="topLeft"
                disabled={sending || plusMenuItems.length === 0}
                menu={{ items: plusMenuItems }}
              >
                <button
                  type="button"
                  className="chat-composer__plus-btn"
                  disabled={sending}
                  aria-label="更多操作"
                  title="新建咨询或打开知识库"
                >
                  <PlusOutlined />
                </button>
              </Dropdown>

              {modelOptions.length > 0 && onModelChange ? (
                <Select
                  size="small"
                  variant="borderless"
                  className="chat-composer__model-select"
                  popupMatchSelectWidth={false}
                  disabled={sending}
                  aria-label="选择模型"
                  value={currentSelectValue}
                  options={modelOptions}
                  onChange={(rawValue: string) => {
                    if (rawValue === DEFAULT_MODEL_VALUE) {
                      onModelChange(null);
                      return;
                    }
                    const parsed = decodeModelValue(rawValue);
                    if (parsed) onModelChange(parsed);
                  }}
                />
              ) : null}
            </div>

            <div className="chat-composer__actions">
              {value.length >= 1600 ? (
                <span className="chat-composer__counter tabular-nums">
                  {`${value.length}/${MAX_LENGTH}`}
                </span>
              ) : null}
              {sending && onStop ? (
                <Button
                  className="chat-composer__stop-btn"
                  icon={<PauseOutlined />}
                  loading={stopping}
                  aria-label="停止生成"
                  onClick={onStop}
                >
                  {stopping ? '停止中' : '停止'}
                </Button>
              ) : null}
              <Button
                type="primary"
                className="chat-composer__send-btn"
                icon={<ArrowUpOutlined />}
                loading={sending}
                disabled={!canSend}
                aria-label="发送消息"
                onClick={() => {
                  if (canSend) onSend();
                }}
              >
                发送
              </Button>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

function encodeModelValue(channelId: string, model: string): string {
  return `${channelId}::${model}`;
}

function decodeModelValue(raw: string): SelectedModel | null {
  const sep = raw.indexOf('::');
  if (sep <= 0) return null;
  const channel_id = raw.slice(0, sep);
  const model = raw.slice(sep + 2);
  if (!channel_id || !model) return null;
  return { channel_id, model };
}
