import React from 'react';
import ReactDOM from 'react-dom/client';
import { ConfigProvider } from 'antd';
import zhCN from 'antd/locale/zh_CN';
import 'antd/dist/reset.css';
import App from './App';
import './styles.css';

ReactDOM.createRoot(document.getElementById('root')!).render(
  <React.StrictMode>
    <ConfigProvider
      locale={zhCN}
      button={{ autoInsertSpace: false }}
      theme={{
        token: {
          colorPrimary: '#1d4ed8',
          colorInfo: '#1d4ed8',
          colorLink: '#1d4ed8',
          colorTextBase: '#0f172a',
          colorTextSecondary: '#475569',
          colorBorder: '#cbd5e1',
          colorBorderSecondary: '#e2e8f0',
          colorBgLayout: '#f8fafc',
          borderRadius: 10,
          fontFamily:
            '"PingFang SC", "Noto Sans SC", "Hiragino Sans GB", "Microsoft YaHei", Inter, -apple-system, BlinkMacSystemFont, sans-serif',
        },
        components: {
          Button: {
            controlHeight: 38,
            fontWeight: 500,
          },
          Input: {
            activeShadow: '0 0 0 3px rgba(29, 78, 216, 0.12)',
          },
          Modal: {
            borderRadiusLG: 14,
          },
          Drawer: {
            paddingLG: 20,
          },
        },
      }}
    >
      <App />
    </ConfigProvider>
  </React.StrictMode>,
);
