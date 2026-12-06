import { PRODUCTS } from '../data/products';
import type { AccountCategory, AccountProduct } from '../types';

export async function listProducts(
  category: AccountCategory | 'all',
  signal?: AbortSignal,
): Promise<AccountProduct[]> {
  if (signal?.aborted) {
    throw new DOMException('请求已取消', 'AbortError');
  }
  const products =
    category === 'all'
      ? PRODUCTS
      : PRODUCTS.filter((product) => product.category === category);
  return products.map((product) => ({ ...product }));
}
