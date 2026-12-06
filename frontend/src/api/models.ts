import type { ModelsResponseDto } from './contracts';
import { request } from './http';

export async function listModels(): Promise<ModelsResponseDto> {
  return request<ModelsResponseDto>('/models');
}
