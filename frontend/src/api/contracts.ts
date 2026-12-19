import type { AdditionalInfo, ClauseSource } from '../types';

/** 后端 `done` 帧里的证据条目；只声明前端用到的字段。 */
export interface EvidenceDto {
  content?: string;
  chunk_id?: string;
  doc_id?: string;
  doc_title?: string;
  version?: string;
  status?: string;
  section?: string;
  page_start?: number | null;
  score?: number | null;
  rank?: number;
  hit_by?: string[];
}

export interface ChatStartPayload {
  protocol_version?: number;
  request_id?: string;
  session_id?: string;
  run_id?: string;
  user_message_id?: string;
  assistant_message_id?: string;
  model?: string;
}

export interface ChatStatusPayload {
  stage?: string;
  label?: string;
  n_docs?: number;
  n_evidence?: number;
}

export type UserRole = 'user' | 'admin';

export interface UserPublicDto {
  user_id: string;
  username: string;
  role?: UserRole;
  created_at: string;
}

export interface AuthTokenResponseDto {
  access_token: string;
  token_type: 'Bearer';
  expires_in: number;
  user: UserPublicDto;
}

export interface AuthMeResponseDto {
  user: UserPublicDto | null;
  auth_enabled: boolean;
}

export interface CancelRunResponseDto {
  run_id: string;
  cancelled: boolean;
}

export interface ModelChannelDto {
  channel_id: string;
  label: string;
  models: string[];
}

export interface ModelDefaultsDto {
  is_stub: boolean;
  model: string | null;
}

export interface ModelsResponseDto {
  channels: ModelChannelDto[];
  default: ModelDefaultsDto;
}

export interface ChatErrorPayload {
  code?: string;
  message: string;
  request_id?: string;
  run_id?: string | null;
  retryable?: boolean;
}

/** 后端 `done` 帧的载荷；保留索引签名，避免前端跟随全部评测字段。 */
export interface ChatDonePayload {
  answer?: string;
  status?: string;
  sources?: string[];
  evidence?: EvidenceDto[];
  [key: string]: unknown;
}

/**
 * 把后端证据数组映射成引用抽屉使用的条款结构。
 *
 * 后端答案里的引用编号是 `[1]`、`[2]`，对应 `evidence` 的下标；这里让
 * `source_id` 与编号一致，MessageList 才能把正文引用和来源列表对上。
 */
export function clauseSourcesFromEvidence(evidence: EvidenceDto[] | undefined): ClauseSource[] {
  return (evidence ?? [])
    .filter((item): item is EvidenceDto => Boolean(item) && typeof item === 'object')
    .map((item, index) => {
      const title = item.doc_title?.trim() || item.doc_id?.trim() || `证据 ${index + 1}`;
      return {
        source_id: String(index + 1),
        clause_name: title,
        document_name: title,
        section_path: item.section?.trim() || null,
        clause_no: null,
        content: item.content ?? null,
        score: item.score ?? null,
        doc_id: item.doc_id,
        version: item.version,
        status: item.status,
        page_start: item.page_start,
      };
    });
}

export function clauseSourcesAdditionalInfo(
  evidence: EvidenceDto[] | undefined,
): AdditionalInfo[] {
  const sources = clauseSourcesFromEvidence(evidence);
  return sources.length ? [{ type: 'clause_sources', sources }] : [];
}
