import {
  CheckCircleOutlined,
  CustomerServiceOutlined,
  LoginOutlined,
  LogoutOutlined,
  SafetyCertificateOutlined,
} from '@ant-design/icons';
import { Button, Dropdown, Empty, Modal, Segmented, Tag } from 'antd';
import { useMemo, useState } from 'react';

import type { UserPublicDto } from '../api';
import { PRODUCTS } from '../data/products';
import { ProductCard } from '../features/products/ProductCard';
import {
  CATEGORY_OPTIONS,
  formatCategoryLabel,
} from '../features/products/categoryLabels';
import type { AccountCategory, AccountProduct } from '../types';

type CategoryFilter = AccountCategory | 'all';

interface HomePageProps {
  user: UserPublicDto | null;
  authEnabled: boolean;
  onOpenAuth: () => void;
  onLogout: () => void;
  onConsult: (question?: string) => void;
}

const CONSULT_QUESTIONS: Record<string, string> = {
  基本存款账户: '开立基本存款账户需要哪些材料？',
  一般存款账户: '开立一般存款账户需要哪些条件？',
  专用存款账户: '专用存款账户的资金可以随便支取吗？',
  临时存款账户: '临时存款账户的有效期和办理材料是什么？',
  账户变更: '企业迁址后银行账户需要变更吗？',
  账户撤销: '账户撤销需要哪些材料？',
};

export function HomePage({
  user,
  authEnabled,
  onOpenAuth,
  onLogout,
  onConsult,
}: HomePageProps) {
  const [category, setCategory] = useState<CategoryFilter>('all');
  const [selectedProduct, setSelectedProduct] = useState<AccountProduct | null>(null);

  const products = useMemo(
    () =>
      category === 'all'
        ? PRODUCTS
        : PRODUCTS.filter((product) => product.category === category),
    [category],
  );

  return (
    <div className="page-shell">
      <header className="site-header">
        <div className="site-header__inner">
          <a
            className="brand"
            href="/"
            aria-label="账户通首页"
            onClick={(event) => {
              event.preventDefault();
              window.scrollTo({ top: 0, behavior: 'smooth' });
            }}
          >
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
            <span><strong>账户通</strong><small>对公账户制度助手</small></span>
          </a>
          <nav className="site-nav" aria-label="主导航">
            <a className="is-active" href="#products">账户产品</a>
            <a
              href="/advisor"
              onClick={(event) => {
                event.preventDefault();
                onConsult();
              }}
            >
              制度问答
            </a>
          </nav>
          {authEnabled ? (
            <div className="site-auth">
              {user ? (
                <Dropdown
                  trigger={['click']}
                  placement="bottomRight"
                  menu={{
                    items: [
                      {
                        key: 'account',
                        label: `当前账号：${user.username}（${user.role === 'admin' ? '管理员' : '普通用户'}）`,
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
                    aria-label={`账号菜单：${user.username}`}
                  >
                    <SafetyCertificateOutlined className="advisor-user-pill__icon" />
                    <span>{`${user.username} · ${user.role === 'admin' ? '管理员' : '普通用户'}`}</span>
                  </button>
                </Dropdown>
              ) : (
                <Button size="middle" icon={<LoginOutlined />} onClick={onOpenAuth}>
                  登录 / 注册
                </Button>
              )}
            </div>
          ) : null}
        </div>
      </header>

      <main>
        <section className="intro-band">
          <div className="intro-band__copy">
            <h1>对公账户，先查制度再办理</h1>
            <p className="intro-sub">聚焦企业银行结算账户开立、变更与撤销，所有回答均附制度条款依据。</p>
            <div className="intro-chips">
              <span><CheckCircleOutlined /> 4 类结算账户</span>
              <span><CheckCircleOutlined /> 6 项高频服务</span>
              <span><CheckCircleOutlined /> 条款原文可溯源</span>
            </div>
          </div>
          <Button
            type="primary"
            icon={<CustomerServiceOutlined />}
            onClick={() => onConsult()}
          >
            问制度助手
          </Button>
        </section>

        <section className="products-section" id="products">
          <div className="products-heading">
            <h2>对公账户产品</h2>
            <span>{`共 ${products.length} 项，按账户类型筛选`}</span>
          </div>

          <div className="category-filter" aria-label="按账户类型筛选">
            <Segmented
              value={category}
              options={CATEGORY_OPTIONS}
              onChange={(value) => setCategory(value as CategoryFilter)}
            />
          </div>

          {products.length ? (
            <div className="product-grid">
              {products.map((product) => (
                <ProductCard key={product.id} product={product} onView={setSelectedProduct} />
              ))}
            </div>
          ) : (
            <Empty description="该类型暂时没有可展示的账户产品" />
          )}
        </section>

        <section className="service-strip" id="service">
          <div>
            <strong>制度原文</strong>
            <span>答案附条款来源，可展开查看</span>
          </div>
          <div>
            <strong>办理要点</strong>
            <span>材料、渠道、有效期集中说明</span>
          </div>
          <div>
            <strong>多轮追问</strong>
            <span>围绕开户、变更、销户继续提问</span>
          </div>
        </section>
      </main>

      <footer className="site-footer">
        页面信息为静态演示数据，具体账户办理要求以银行现行制度和开户网点审核为准。
      </footer>

      <Modal
        open={selectedProduct !== null}
        title={selectedProduct?.name}
        width={680}
        onCancel={() => setSelectedProduct(null)}
        footer={[
          <Button key="close" onClick={() => setSelectedProduct(null)}>关闭</Button>,
          <Button
            key="consult"
            type="primary"
            onClick={() => {
              const product = selectedProduct;
              setSelectedProduct(null);
              onConsult(
                product
                  ? CONSULT_QUESTIONS[product.name] ?? `${product.name}办理需要哪些材料？`
                  : undefined,
              );
            }}
          >
            咨询制度助手
          </Button>,
        ]}
      >
        {selectedProduct ? (
          <div className="product-detail">
            <div className="product-detail__tags">
              <Tag>{formatCategoryLabel(selectedProduct.category)}</Tag>
              <Tag>对公账户</Tag>
            </div>
            <p>{selectedProduct.description}</p>
            <dl>
              <div><dt>适用对象</dt><dd>{selectedProduct.applicable_to}</dd></div>
              <div><dt>办理渠道</dt><dd>{selectedProduct.channels.join('、')}</dd></div>
              <div><dt>费用说明</dt><dd>{selectedProduct.fee_note}</dd></div>
            </dl>
            <h4>主要材料</h4>
            <ul>{selectedProduct.materials.map((item) => <li key={item}>{item}</li>)}</ul>
            <h4>制度依据</h4>
            <ul>{selectedProduct.regulation.map((item) => <li key={item}>{item}</li>)}</ul>
            <h4>产品特点</h4>
            <ul>{selectedProduct.highlights.map((item) => <li key={item}>{item}</li>)}</ul>
          </div>
        ) : null}
      </Modal>
    </div>
  );
}
