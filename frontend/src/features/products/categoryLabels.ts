import type { AccountCategory } from '../../types';

export const CATEGORY_LABELS: Record<AccountCategory, string> = {
  basic: '基本户',
  general: '一般户',
  special: '专户',
  temporary: '临时户',
  service: '账户服务',
};

export const CATEGORY_OPTIONS: Array<{ label: string; value: AccountCategory | 'all' }> = [
  { label: '全部', value: 'all' },
  ...(Object.entries(CATEGORY_LABELS) as [AccountCategory, string][]).map(
    ([value, label]) => ({ label, value }),
  ),
];

export function formatCategoryLabel(value: unknown): string {
  if (value === null || value === undefined) return '对公账户';
  const key = String(value);
  return CATEGORY_LABELS[key as AccountCategory] ?? key;
}
