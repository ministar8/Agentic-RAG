import { CloseOutlined } from '@ant-design/icons';
import { Drawer } from 'antd';
import { useEffect, useState } from 'react';

import { MarkdownMessage } from '../../shared/MarkdownMessage';
import type { ClauseSource } from '../../types';

export interface SelectedSource {
  source: ClauseSource;
  answerContent: string;
  citationNumber?: number;
}

interface SourceDrawerProps {
  selected: SelectedSource | null;
  onClose: () => void;
  onOpenKnowledge?: () => void;
}

export function SourceDrawer({
  selected,
  onClose,
  onOpenKnowledge,
}: SourceDrawerProps) {
  const [isCompactViewport, setIsCompactViewport] = useState(() =>
    typeof window !== 'undefined'
      ? window.matchMedia('(max-width: 1120px)').matches
      : false,
  );

  useEffect(() => {
    if (typeof window === 'undefined') return;
    const mq = window.matchMedia('(max-width: 1120px)');
    const onChange = (event: MediaQueryListEvent) => {
      setIsCompactViewport(event.matches);
    };
    setIsCompactViewport(mq.matches);
    mq.addEventListener('change', onChange);
    return () => mq.removeEventListener('change', onChange);
  }, []);

  if (!selected) {
    return null;
  }

  if (isCompactViewport) {
    return (
      <Drawer
        open
        title={null}
        closable={false}
        width="min(440px, 100vw)"
        styles={{ body: { padding: 0 } }}
        onClose={onClose}
      >
        <SourcePanelBody
          selected={selected}
          onClose={onClose}
          onOpenKnowledge={onOpenKnowledge}
        />
      </Drawer>
    );
  }

  return (
    <aside className="source-floating-drawer" aria-label="条款原文溯源">
      <SourcePanelBody
        selected={selected}
        onClose={onClose}
        onOpenKnowledge={onOpenKnowledge}
      />
    </aside>
  );
}

function SourcePanelBody({
  selected,
  onClose,
  onOpenKnowledge,
}: {
  selected: SelectedSource;
  onClose: () => void;
  onOpenKnowledge?: () => void;
}) {
  const { source, answerContent, citationNumber } = selected;
  const highlightedBlocks = buildHighlightedBlocks(answerContent, source);
  const badgePrefix = [
    citationNumber ? `[${citationNumber}]` : null,
    source.doc_id || null,
  ]
    .filter(Boolean)
    .join(' ');
  const sectionParts = sectionPathParts(source.section_path);
  const isObsolete = source.status === '已废止';

  return (
    <div className="source-panel">
      <div className="source-panel__header">
        <div className="source-panel__title-group">
          {badgePrefix ? (
            <span className="source-panel__code">{badgePrefix}</span>
          ) : null}
          <span className="source-panel__heading">条款原文溯源</span>
        </div>
        <button
          type="button"
          className="source-panel__close"
          aria-label="关闭溯源抽屉"
          onClick={onClose}
        >
          <CloseOutlined />
        </button>
      </div>

      <div className="source-panel__body">
        <div className="source-panel__meta">
          {(source.status || source.version || source.clause_no) ? (
            <div className="source-panel__badges">
              {source.status ? (
                <span
                  className={`source-status-tag ${isObsolete ? 'is-obsolete' : 'is-active'}`}
                >
                  {source.status}
                </span>
              ) : null}
              {source.version ? (
                <span className="source-mono-tag">{source.version}</span>
              ) : null}
              {source.clause_no ? (
                <span className="source-mono-tag">{source.clause_no}</span>
              ) : null}
            </div>
          ) : null}

          <h3 className="source-panel__doc-title">{documentName(source)}</h3>

          {(sectionParts.length > 0 || source.page_start) ? (
            <div className="source-panel__location">
              {sectionParts.length > 0 ? (
                <span>{`章节：${sectionParts.join(' / ')}`}</span>
              ) : null}
              {source.page_start ? (
                <span className="tabular-nums">{`第 ${source.page_start} 页`}</span>
              ) : null}
            </div>
          ) : null}
        </div>

        {source.content ? (
          <div className="source-panel__excerpt">
            <span className="source-panel__excerpt-label">原文精确定位</span>
            <div className="clause-source-content">
              <MarkdownMessage
                content={source.content}
                shouldHighlightBlock={(text) =>
                  highlightedBlocks.has(normalizeText(text))
                }
              />
            </div>
          </div>
        ) : null}

        <div className="source-panel__footer">
          <span>来源核验 · 原文一致</span>
          {onOpenKnowledge ? (
            <button
              type="button"
              className="source-panel__link"
              onClick={onOpenKnowledge}
            >
              查看制度目录 →
            </button>
          ) : null}
        </div>
      </div>
    </div>
  );
}

function documentName(source: ClauseSource): string {
  const raw = source.document_name || source.clause_name || source.source_id;
  return raw.startsWith('《') && raw.endsWith('》') ? raw : `《${raw}》`;
}

function sectionPathParts(value: unknown): string[] {
  if (Array.isArray(value)) {
    return value.map((item) => textOf(item).trim()).filter(Boolean);
  }
  return textOf(value)
    .split(/\s*[>/／|]\s*|\s{2,}/)
    .map((item) => item.trim())
    .filter(Boolean);
}

function buildHighlightedBlocks(
  answerContent: string,
  source: ClauseSource,
): Set<string> {
  const referenceSentence = findReferenceSentence(answerContent, source.source_id);
  const content = source.content ?? '';
  if (!referenceSentence || !content) return new Set();

  const paragraphs = content
    .split(/\n{2,}/)
    .map((item) => item.trim())
    .filter((item) => item && !item.startsWith('#'));
  const scored = paragraphs
    .map((paragraph) => ({
      paragraph,
      score: textSimilarity(referenceSentence, paragraph),
    }))
    .filter((item) => item.score >= 0.08)
    .sort((left, right) => right.score - left.score)
    .slice(0, 2);
  return new Set(scored.map((item) => normalizeText(item.paragraph)));
}

function findReferenceSentence(content: string, sourceId: string): string | null {
  const normalized = content.replace(/\n+/g, ' ');
  const pattern = new RegExp(
    `[^。！？.!?]*\\[?${escapeRegExp(sourceId)}\\]?[^。！？.!?]*[。！？.!?]?`,
  );
  const match = normalized.match(pattern);
  return (
    match?.[0]
      ?.replace(new RegExp(`\\[?${escapeRegExp(sourceId)}\\]?`, 'g'), '')
      .trim() || null
  );
}

function textSimilarity(left: string, right: string): number {
  const leftTokens = significantTokens(left);
  const rightTokens = significantTokens(right);
  if (leftTokens.size === 0 || rightTokens.size === 0) return 0;
  let overlap = 0;
  for (const token of leftTokens) {
    if (rightTokens.has(token)) overlap += 1;
  }
  return overlap / Math.sqrt(leftTokens.size * rightTokens.size);
}

function significantTokens(text: string): Set<string> {
  const normalized = normalizeText(text);
  const tokens = new Set<string>();
  for (const match of normalized.matchAll(/[\u4e00-\u9fa5]{2,}|[a-zA-Z0-9]{2,}/g)) {
    const token = match[0].toLowerCase();
    if (!STOP_WORDS.has(token)) tokens.add(token);
  }
  return tokens;
}

function normalizeText(text: string): string {
  return text.replace(/\s+/g, ' ').trim();
}

function textOf(value: unknown): string {
  if (value === null || value === undefined) return '';
  return String(value);
}

function escapeRegExp(value: string): string {
  return value.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

const STOP_WORDS = new Set([
  '账户',
  '银行',
  '可以',
  '如果',
  '以及',
  '或者',
  '这个',
  '相关',
  '制度',
  '办理',
]);
