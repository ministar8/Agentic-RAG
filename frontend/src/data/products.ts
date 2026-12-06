import type { AccountCategory, AccountProduct } from '../types';

const CATEGORY_COLORS: Record<AccountCategory, [string, string]> = {
  basic: ['#0f4c81', '#5b8db8'],
  general: ['#1d6f8f', '#7fc4d8'],
  special: ['#7a5c1e', '#d4b36a'],
  temporary: ['#5b4b8a', '#a99bcf'],
  service: ['#3f6b57', '#8fbfa8'],
};

function svgImage(label: string, category: AccountCategory): string {
  const [from, to] = CATEGORY_COLORS[category];
  const svg = [
    '<svg xmlns="http://www.w3.org/2000/svg" width="232" height="232" viewBox="0 0 232 232">',
    '<defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1">',
    `<stop offset="0" stop-color="${from}"/><stop offset="1" stop-color="${to}"/>`,
    '</linearGradient></defs>',
    '<rect width="232" height="232" fill="url(#g)"/>',
    '<circle cx="196" cy="34" r="74" fill="rgba(255,255,255,.14)"/>',
    '<circle cx="24" cy="214" r="92" fill="rgba(255,255,255,.10)"/>',
    '<text x="116" y="126" font-family="Microsoft YaHei, PingFang SC, sans-serif" font-size="24" font-weight="700" fill="#fff" text-anchor="middle">对公账户</text>',
    `<text x="116" y="160" font-family="Microsoft YaHei, PingFang SC, sans-serif" font-size="30" font-weight="700" fill="#fff" text-anchor="middle">${label}</text>`,
    '</svg>',
  ].join('');
  return `data:image/svg+xml;charset=utf-8,${encodeURIComponent(svg)}`;
}

/**
 * 对公账户产品目录。
 *
 * 后端没有产品目录接口，这份数据只用于首页展示，在 mock 与真实后端模式下共用。
 */
export const PRODUCTS: AccountProduct[] = [
  {
    id: 1,
    name: '基本存款账户',
    category: 'basic',
    description: '企业办理日常转账结算和现金收付的主账户，是开立其他银行结算账户的基础。',
    applicable_to: '依法设立的企业法人、非法人企业、个体工商户等',
    highlights: ['日常结算主账户', '可办理现金收付', '企业通常只能开立一个'],
    materials: [
      '营业执照正本或副本',
      '法定代表人身份证件',
      '授权委托书及经办人身份证件（委托办理时）',
      '企业公章、财务专用章、法定代表人名章',
      '银行要求的其他开户证明文件',
    ],
    channels: ['银行对公网点', '预约开户', '部分银行支持线上预填单'],
    regulation: ['《人民币银行结算账户管理办法》', '《企业银行结算账户管理办法》'],
    fee_note: '开户工本费、账户管理费等以各银行公示为准，演示数据不构成收费承诺。',
    image_url: svgImage('基本户', 'basic'),
    status: 'active',
  },
  {
    id: 2,
    name: '一般存款账户',
    category: 'general',
    description: '企业因借款转存、借款归还或其他结算需要开立的账户，可办理现金缴存，现金支取受限。',
    applicable_to: '已开立基本存款账户、有借款转存或其他结算需求的企业',
    highlights: ['可开立多个', '用于借款转存与结算', '现金支取受限'],
    materials: [
      '基本存款账户信息或开户证明',
      '借款合同或其他结算需要证明',
      '营业执照',
      '法定代表人及经办人身份证件',
      '预留印鉴',
    ],
    channels: ['银行对公网点', '预约开户'],
    regulation: ['《人民币银行结算账户管理办法》', '《企业银行结算账户管理办法》'],
    fee_note: '账户管理费、转账手续费等以各银行公示为准。',
    image_url: svgImage('一般户', 'general'),
    status: 'active',
  },
  {
    id: 3,
    name: '专用存款账户',
    category: 'special',
    description: '对特定用途资金进行专项管理和使用而开立的账户，资金需专款专用。',
    applicable_to: '有基本建设、更新改造、财政预算等专项管理需求的企业',
    highlights: ['专款专用', '需主管部门批文或证明', '资金支取按用途管理'],
    materials: [
      '基本存款账户信息',
      '主管部门批文或证明文件',
      '营业执照',
      '法定代表人及经办人身份证件',
      '预留印鉴',
    ],
    channels: ['银行对公网点'],
    regulation: ['《人民币银行结算账户管理办法》', '《企业银行结算账户管理办法》'],
    fee_note: '账户管理费等以各银行公示为准，专项资金的监管要求以主管部门规定为准。',
    image_url: svgImage('专户', 'special'),
    status: 'active',
  },
  {
    id: 4,
    name: '临时存款账户',
    category: 'temporary',
    description: '临时机构或临时经营活动需要开立的账户，有效期和展期按制度及核准信息执行。',
    applicable_to: '临时机构、异地临时经营、注册验资等场景',
    highlights: ['临时使用', '有效期受限', '到期需撤销或按制度续期'],
    materials: [
      '临时机构设立文件或临时经营证明',
      '负责人及经办人身份证件',
      '营业执照或注册验资证明',
      '预留印鉴',
    ],
    channels: ['银行对公网点'],
    regulation: ['《人民币银行结算账户管理办法》', '《企业银行结算账户管理办法》'],
    fee_note: '账户管理费等以各银行公示为准，有效期以核准或备案信息为准。',
    image_url: svgImage('临时户', 'temporary'),
    status: 'active',
  },
  {
    id: 5,
    name: '账户变更',
    category: 'service',
    description: '企业名称、法定代表人、地址或开户证明文件发生变化时，办理账户信息变更。',
    applicable_to: '已开立对公账户且登记信息发生变化的企业',
    highlights: ['变更事项需与证明文件一致', '应及时办理', '可能涉及预留印鉴变更'],
    materials: [
      '账户变更申请书',
      '名称、法定代表人、地址等变更证明',
      '营业执照',
      '法定代表人及经办人身份证件',
      '原预留印鉴',
    ],
    channels: ['开户网点'],
    regulation: ['《人民币银行结算账户管理办法》', '银行对公账户业务操作规程'],
    fee_note: '变更手续费以各银行公示为准；涉及印鉴变更的按银行要求办理。',
    image_url: svgImage('账户变更', 'service'),
    status: 'active',
  },
  {
    id: 6,
    name: '账户撤销',
    category: 'service',
    description: '企业注销、迁址或账户用途终止时，办理账户撤销和资金清理。',
    applicable_to: '需要撤销对公账户的企业',
    highlights: ['先清理余额和未结事项', '交回开户证明文件', '销户后不得继续使用'],
    materials: [
      '销户申请书',
      '营业执照或注销证明',
      '法定代表人及经办人身份证件',
      '预留印鉴',
      '未使用票据、开户许可证等银行要求交回的材料',
    ],
    channels: ['开户网点'],
    regulation: ['《人民币银行结算账户管理办法》', '银行对公账户业务操作规程'],
    fee_note: '销户本身通常不收费，未结清费用按银行规定处理。',
    image_url: svgImage('账户撤销', 'service'),
    status: 'active',
  },
];
