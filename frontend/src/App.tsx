import { Modal, Spin } from 'antd';
import { useCallback, useEffect, useState } from 'react';

import {
  bootstrapAuth,
  logoutAccount,
  onAuthExpired,
  type UserPublicDto,
} from './api';
import { AuthCard } from './features/auth/AuthCard';
import { AdvisorPage } from './pages/AdvisorPage';
import { HomePage } from './pages/HomePage';

function currentPath(): string {
  const path = window.location.pathname.replace(/\/+$/, '');
  return path || '/';
}

function navigate(path: string) {
  window.history.pushState({}, '', path);
  window.dispatchEvent(new PopStateEvent('popstate'));
  window.scrollTo({ top: 0, behavior: 'smooth' });
}

function advisorPath(question?: string): string {
  return question ? `/advisor?q=${encodeURIComponent(question)}` : '/advisor';
}

export default function App() {
  const [path, setPath] = useState(currentPath);
  const [authReady, setAuthReady] = useState(false);
  const [authEnabled, setAuthEnabled] = useState(true);
  const [user, setUser] = useState<UserPublicDto | null>(null);
  const [authModalOpen, setAuthModalOpen] = useState(false);
  const [pendingConsult, setPendingConsult] = useState<{ question?: string } | null>(null);

  useEffect(() => {
    const updatePath = () => setPath(currentPath());
    window.addEventListener('popstate', updatePath);
    return () => window.removeEventListener('popstate', updatePath);
  }, []);

  useEffect(() => {
    let active = true;
    void bootstrapAuth()
      .then((state) => {
        if (!active) return;
        setAuthEnabled(state.authEnabled);
        setUser(state.user);
      })
      .finally(() => {
        if (active) setAuthReady(true);
      });
    const unsubscribe = onAuthExpired(() => {
      setUser(null);
    });
    return () => {
      active = false;
      unsubscribe();
    };
  }, []);

  useEffect(() => {
    document.title =
      path === '/advisor'
        ? '账户通 · 制度问答'
        : '账户通 · 对公账户制度助手';
  }, [path]);

  const handleLogout = useCallback(async () => {
    await logoutAccount();
    setUser(null);
    setPendingConsult(null);
  }, []);

  const handleConsult = useCallback(
    (question?: string) => {
      if (authReady && authEnabled && !user) {
        setPendingConsult({ question });
        setAuthModalOpen(true);
        return;
      }
      navigate(advisorPath(question));
    },
    [authEnabled, authReady, user],
  );

  if (path === '/advisor') {
    if (!authReady) {
      return (
        <div className="auth-page">
          <Spin size="large" />
        </div>
      );
    }
    if (authEnabled && !user) {
      return (
        <AuthCard
          notice="请先登录后使用制度问答"
          onSuccess={(authedUser) => setUser(authedUser)}
          onBack={() => navigate('/')}
        />
      );
    }
    return (
      <AdvisorPage
        key={user?.user_id ?? 'anon'}
        user={user}
        authEnabled={authEnabled}
        canManageKnowledge={!authEnabled || user?.role === 'admin'}
        onLogout={() => void handleLogout()}
        onBack={() => navigate('/')}
      />
    );
  }

  return (
    <>
      <HomePage
        user={user}
        authEnabled={authEnabled}
        onOpenAuth={() => {
          setPendingConsult(null);
          setAuthModalOpen(true);
        }}
        onLogout={() => void handleLogout()}
        onConsult={handleConsult}
      />
      <Modal
        open={authModalOpen}
        footer={null}
        destroyOnHidden
        width={420}
        onCancel={() => {
          setAuthModalOpen(false);
          setPendingConsult(null);
        }}
      >
        <AuthCard
          embedded
          notice={pendingConsult ? '请先登录后使用制度问答' : null}
          onSuccess={(authedUser) => {
            const target = pendingConsult;
            setUser(authedUser);
            setAuthModalOpen(false);
            setPendingConsult(null);
            if (target) {
              navigate(advisorPath(target.question));
            }
          }}
        />
      </Modal>
    </>
  );
}
