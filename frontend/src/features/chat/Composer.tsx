import { ArrowUpOutlined, PauseOutlined } from '@ant-design/icons';
import { Button, Input } from 'antd';

interface ComposerProps {
  value: string;
  sending: boolean;
  stopping?: boolean;
  disabled?: boolean;
  onChange: (value: string) => void;
  onSend: () => void;
  onStop?: () => void;
}

const MAX_LENGTH = 500;

export function Composer({
  value,
  sending,
  stopping = false,
  disabled = false,
  onChange,
  onSend,
  onStop,
}: ComposerProps) {
  const canSend = value.trim().length > 0 && !sending && !disabled;

  return (
    <div className="chat-composer">
      <div className="chat-composer__inner">
        <div className="chat-composer__box">
          <Input.TextArea
            value={value}
            variant="borderless"
            autoSize={{ minRows: 2, maxRows: 5 }}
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
            {sending && onStop ? (
              <Button
                danger
                shape="circle"
                className="chat-composer__circle-btn"
                icon={<PauseOutlined />}
                loading={stopping}
                aria-label="停止生成"
                title={stopping ? '停止中' : '停止生成'}
                onClick={onStop}
              />
            ) : (
              <Button
                type="primary"
                shape="circle"
                className="chat-composer__circle-btn"
                icon={<ArrowUpOutlined />}
                loading={sending}
                disabled={!canSend}
                aria-label="发送消息"
                title="发送"
                onClick={() => {
                  if (canSend) onSend();
                }}
              />
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
