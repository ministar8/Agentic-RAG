import { request } from './http';

export interface KnowledgeDocumentDto {
  doc_id: string;
  doc_title: string;
  status: string;
  version: string;
  family: string;
  n_chunks: number;
  total_chars: number;
}

export interface KnowledgeListDto {
  total_docs: number;
  active_docs: number;
  obsolete_docs: number;
  total_chunks: number;
  documents: KnowledgeDocumentDto[];
}

export interface KnowledgeMutationDto {
  doc_id: string;
  action: string;
  status: string;
  n_chunks: number;
  total_chunks: number;
  reload_ms: number;
}

export interface UploadKnowledgeInput {
  doc_id: string;
  doc_title: string;
  content: string;
  status?: string;
  version?: string;
  family?: string;
  effective_date?: string;
}

export async function listKnowledgeDocuments(params?: {
  status?: string;
  keyword?: string;
}): Promise<KnowledgeListDto> {
  const qs = new URLSearchParams();
  if (params?.status) qs.set('status', params.status);
  if (params?.keyword) qs.set('keyword', params.keyword);
  const query = qs.toString() ? `?${qs.toString()}` : '';
  return request<KnowledgeListDto>(`/knowledge/documents${query}`);
}

export async function uploadKnowledgeDocument(
  input: UploadKnowledgeInput,
): Promise<KnowledgeMutationDto> {
  return request<KnowledgeMutationDto>('/knowledge/documents', {
    method: 'POST',
    body: JSON.stringify(input),
  });
}

export async function updateKnowledgeStatus(
  docId: string,
  status: '现行有效' | '已废止',
): Promise<KnowledgeMutationDto> {
  return request<KnowledgeMutationDto>(
    `/knowledge/documents/${encodeURIComponent(docId)}/status`,
    {
      method: 'PATCH',
      body: JSON.stringify({ status }),
    },
  );
}

export async function deleteKnowledgeDocument(docId: string): Promise<KnowledgeMutationDto> {
  return request<KnowledgeMutationDto>(
    `/knowledge/documents/${encodeURIComponent(docId)}`,
    {
      method: 'DELETE',
    },
  );
}
