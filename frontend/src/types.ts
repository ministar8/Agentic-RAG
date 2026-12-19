export type AccountCategory =
  | 'basic'
  | 'general'
  | 'special'
  | 'temporary'
  | 'service';

export interface AccountProduct {
  id: number;
  name: string;
  category: AccountCategory;
  description: string;
  applicable_to: string;
  highlights: string[];
  materials: string[];
  channels: string[];
  regulation: string[];
  fee_note: string;
  image_url: string | null;
  status: string;
}

export interface ChatThread {
  id: string;
  title: string;
  created_at: string;
  updated_at: string;
}

export interface ClauseSource {
  source_id: string;
  clause_name?: string | null;
  document_name?: string | null;
  section_path?: string | string[] | null;
  clause_no?: string | null;
  content?: string | null;
  score?: number | null;
  doc_id?: string | null;
  version?: string | null;
  status?: string | null;
  page_start?: number | null;
  [key: string]: unknown;
}

export type AdditionalInfo = {
  type: 'clause_sources';
  sources: ClauseSource[];
};

export interface ChatMessage {
  role: 'user' | 'assistant';
  content: string;
  streamStatus?: string;
  additionalInfo?: AdditionalInfo[];
}

export interface ChatHistory {
  thread_id: string;
  messages: ChatMessage[];
}
