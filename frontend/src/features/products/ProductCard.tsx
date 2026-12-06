import {
  ArrowRightOutlined,
  BankOutlined,
  ClockCircleOutlined,
  FileSyncOutlined,
  SafetyCertificateOutlined,
  SwapOutlined,
  TeamOutlined,
} from '@ant-design/icons';
import { Button } from 'antd';
import type { ReactNode } from 'react';

import type { AccountCategory, AccountProduct } from '../../types';
import { formatCategoryLabel } from './categoryLabels';

interface ProductCardProps {
  product: AccountProduct;
  onView: (product: AccountProduct) => void;
}

const CATEGORY_ICON: Record<AccountCategory, ReactNode> = {
  basic: <BankOutlined />,
  general: <SwapOutlined />,
  special: <SafetyCertificateOutlined />,
  temporary: <ClockCircleOutlined />,
  service: <FileSyncOutlined />,
};

export function ProductCard({ product, onView }: ProductCardProps) {
  return (
    <article
      className={`product-card product-card--${product.category}`}
      onClick={() => onView(product)}
    >
      <div className="product-card__main">
        <div className="product-card__head">
          <span className="product-card__icon" aria-hidden="true">
            {CATEGORY_ICON[product.category]}
          </span>
          <div className="product-card__title-wrap">
            <h3>{product.name}</h3>
            <span className="product-card__badge">
              {formatCategoryLabel(product.category)}
            </span>
          </div>
        </div>

        <p className="product-card__description">{product.description}</p>

        {product.highlights.length > 0 ? (
          <div className="product-card__highlights">
            {product.highlights.slice(0, 3).map((item) => (
              <span key={item}>{item}</span>
            ))}
          </div>
        ) : null}

        <p className="product-card__audience">
          <TeamOutlined />
          <span>{product.applicable_to}</span>
        </p>
      </div>
      <div className="product-card__footer">
        <strong>{product.regulation[0] ?? '以银行现行制度为准'}</strong>
        <Button
          type="link"
          onClick={(event) => {
            event.stopPropagation();
            onView(product);
          }}
        >
          查看详情 <ArrowRightOutlined />
        </Button>
      </div>
    </article>
  );
}
