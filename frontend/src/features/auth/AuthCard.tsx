import { ArrowLeftOutlined, LockOutlined, UserOutlined } from '@ant-design/icons';
import { Alert, Button, Form, Input, Segmented } from 'antd';
import { useState } from 'react';

import { loginAccount, registerAccount, type UserPublicDto } from '../../api';

type AuthMode = 'login' | 'register';

interface AuthCardProps {
  onSuccess: (user: UserPublicDto) => void;
  onBack?: () => void;
  embedded?: boolean;
  notice?: string | null;
}

interface AuthFormValues {
  username: string;
  password: string;
  confirmPassword?: string;
}

export function AuthCard({ onSuccess, onBack, embedded = false, notice }: AuthCardProps) {
  const [mode, setMode] = useState<AuthMode>('login');
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [form] = Form.useForm<AuthFormValues>();

  async function handleSubmit(values: AuthFormValues) {
    setError(null);
    setSubmitting(true);
    try {
      const result =
        mode === 'register'
          ? await registerAccount(values.username.trim(), values.password)
          : await loginAccount(values.username.trim(), values.password);
      form.resetFields();
      onSuccess(result.user);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : '认证失败，请稍后重试');
    } finally {
      setSubmitting(false);
    }
  }

  const cardBody = (
    <div className={embedded ? 'auth-card auth-card--embedded' : 'auth-card'}>
      <div className="auth-card__brand">
        <span className="brand__mark" aria-hidden="true">
          <svg width="17" height="17" viewBox="0 0 24 24" fill="none">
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
        <div>
          <h2>账户通 · 制度问答</h2>
          <p>{mode === 'login' ? '登录后可保存与同步您的历史会话' : '创建账号以启用专属会话空间'}</p>
        </div>
      </div>

      <Segmented
        block
        className="auth-card__switch"
        value={mode}
        options={[
          { label: '登录', value: 'login' },
          { label: '注册', value: 'register' },
        ]}
        onChange={(next) => {
          setMode(next as AuthMode);
          setError(null);
          form.resetFields(['confirmPassword']);
        }}
      />

      {notice && !error ? (
        <Alert className="auth-card__alert" type="info" showIcon message={notice} />
      ) : null}

      {error ? (
        <Alert className="auth-card__alert" type="error" showIcon message={error} />
      ) : null}

      <Form
        form={form}
        layout="vertical"
        requiredMark={false}
        onFinish={(values) => void handleSubmit(values)}
      >
        <Form.Item
          label="用户名"
          name="username"
          rules={[
            { required: true, message: '请输入用户名' },
            {
              pattern: /^[A-Za-z0-9_.-]{3,32}$/,
              message: '需为 3–32 位字母、数字或 . _ -',
            },
          ]}
        >
          <Input
            prefix={<UserOutlined />}
            placeholder="例如 zhangsan"
            autoComplete="username"
            size="large"
            maxLength={32}
          />
        </Form.Item>

        <Form.Item
          label="密码"
          name="password"
          rules={[
            { required: true, message: '请输入密码' },
            { min: 8, message: '密码长度不能少于 8 位' },
            { max: 128, message: '密码长度不能超过 128 位' },
          ]}
        >
          <Input.Password
            prefix={<LockOutlined />}
            placeholder="至少 8 位密码"
            autoComplete={mode === 'login' ? 'current-password' : 'new-password'}
            size="large"
            maxLength={128}
          />
        </Form.Item>

        {mode === 'register' ? (
          <Form.Item
            label="确认密码"
            name="confirmPassword"
            dependencies={['password']}
            rules={[
              { required: true, message: '请再次输入密码' },
              ({ getFieldValue }) => ({
                validator(_, value) {
                  if (!value || getFieldValue('password') === value) {
                    return Promise.resolve();
                  }
                  return Promise.reject(new Error('两次输入的密码不一致'));
                },
              }),
            ]}
          >
            <Input.Password
              prefix={<LockOutlined />}
              placeholder="请再次输入密码"
              autoComplete="new-password"
              size="large"
              maxLength={128}
            />
          </Form.Item>
        ) : null}

        <Button
          type="primary"
          htmlType="submit"
          size="large"
          block
          loading={submitting}
          className="auth-card__submit"
        >
          {mode === 'login' ? '登录' : '注册并进入'}
        </Button>
      </Form>

      {onBack ? (
        <Button
          type="text"
          icon={<ArrowLeftOutlined />}
          block
          className="auth-card__back"
          onClick={onBack}
        >
          返回首页浏览账户产品
        </Button>
      ) : null}
    </div>
  );

  if (embedded) return cardBody;
  return <div className="auth-page">{cardBody}</div>;
}
