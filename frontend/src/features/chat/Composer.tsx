import { SendOutlined, StopOutlined } from '@ant-design/icons';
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
            autoSize={{ minRows: 1, maxRows: 4 }}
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
          {sending && onStop ? (
            <Button
              danger
              className="chat-composer__btn"
              icon={<StopOutlined />}
              loading={stopping}
              onClick={onStop}
            >
              {stopping ? '停止中' : '停止'}
            </Button>
          ) : (
            <Button
              type="primary"
              className="chat-composer__btn"
              icon={<SendOutlined />}
              loading={sending}
              disabled={!canSend}
              onClick={() => {
                if (canSend) onSend();
              }}
            >
              发送
            </Button>
          )}
        </div>
      </div>
    </div>
  );
}
