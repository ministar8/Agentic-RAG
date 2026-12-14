import {
  BankOutlined,
  CheckCircleOutlined,
  CustomerServiceOutlined,
  DownOutlined,
  LoginOutlined,
  LogoutOutlined,
  UserOutlined,
} from '@ant-design/icons';
import { Alert, Button, Dropdown, Empty, Modal, Segmented, Skeleton, Tag } from 'antd';
import { useEffect, useState } from 'react';

import { listProducts, type UserPublicDto } from '../api';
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
  const [products, setProducts] = useState<AccountProduct[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [selectedProduct, setSelectedProduct] = useState<AccountProduct | null>(null);
  const [reloadKey, setReloadKey] = useState(0);

  useEffect(() => {
    const controller = new AbortController();
    setLoading(true);
    setError(null);
    listProducts(category, controller.signal)
      .then(setProducts)
      .catch((reason) => {
        if (reason instanceof DOMException && reason.name === 'AbortError') return;
        setError(reason instanceof Error ? reason.message : '账户产品加载失败');
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false);
      });
    return () => controller.abort();
  }, [category, reloadKey]);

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
            <span className="brand__mark"><BankOutlined /></span>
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
                    className="user-menu-btn"
                    aria-label={`账号菜单：${user.username}`}
                  >
                    <span className="user-menu-btn__avatar"><UserOutlined /></span>
                    <span className="user-menu-btn__name">{user.username}</span>
                    <DownOutlined className="user-menu-btn__caret" />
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
            <span>{loading ? '正在加载' : `共 ${products.length} 项，按账户类型筛选`}</span>
          </div>

          <div className="category-filter" aria-label="按账户类型筛选">
            <Segmented
              value={category}
              options={CATEGORY_OPTIONS}
              onChange={(value) => setCategory(value as CategoryFilter)}
            />
          </div>

          {error ? (
            <Alert
              className="products-alert"
              type="error"
              showIcon
              message="账户产品加载失败"
              description={error}
              action={<Button onClick={() => setReloadKey((value) => value + 1)}>重新加载</Button>}
            />
          ) : null}

          {loading ? (
            <div className="product-grid" aria-label="账户产品加载中">
              {Array.from({ length: 6 }, (_, index) => (
                <div className="product-skeleton" key={index}><Skeleton active /></div>
              ))}
            </div>
          ) : products.length ? (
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
