import {
  DeleteOutlined,
  PlusOutlined,
  ReloadOutlined,
  SwapOutlined,
  UploadOutlined,
} from '@ant-design/icons';
import {
  Button,
  Drawer,
  Form,
  Input,
  Modal,
  Popconfirm,
  Select,
  Space,
  Statistic,
  Table,
  Tag,
  message,
} from 'antd';
import type { ChangeEvent } from 'react';
import { useCallback, useEffect, useState } from 'react';

import {
  deleteKnowledgeDocument,
  listKnowledgeDocuments,
  updateKnowledgeStatus,
  uploadKnowledgeDocument,
  type KnowledgeDocumentDto,
  type KnowledgeListDto,
} from '../../api/knowledge';

interface KnowledgeDrawerProps {
  open: boolean;
  canManage?: boolean;
  onClose: () => void;
  onChanged?: () => void;
}

interface UploadFormValues {
  doc_id: string;
  doc_title: string;
  version: string;
  status: '现行有效' | '已废止';
  family?: string;
  content: string;
}

export function KnowledgeDrawer({
  open,
  canManage = false,
  onClose,
  onChanged,
}: KnowledgeDrawerProps) {
  const [data, setData] = useState<KnowledgeListDto | null>(null);
  const [loading, setLoading] = useState(false);
  const [statusFilter, setStatusFilter] = useState<string>('');
  const [keywordInput, setKeywordInput] = useState('');
  const [appliedKeyword, setAppliedKeyword] = useState('');
  const [mutatingId, setMutatingId] = useState<string | null>(null);
  const [uploadOpen, setUploadOpen] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [form] = Form.useForm<UploadFormValues>();

  const load = useCallback(async () => {
    setLoading(true);
    try {
      const result = await listKnowledgeDocuments({
        status: statusFilter || undefined,
        keyword: appliedKeyword || undefined,
      });
      setData(result);
    } catch (reason) {
      message.error(reason instanceof Error ? reason.message : '加载知识库列表失败');
    } finally {
      setLoading(false);
    }
  }, [statusFilter, appliedKeyword]);

  useEffect(() => {
    if (open) {
      void load();
    }
  }, [open, load]);

  async function handleToggleStatus(doc: KnowledgeDocumentDto) {
    const nextStatus = doc.status === '现行有效' ? '已废止' : '现行有效';
    setMutatingId(doc.doc_id);
    try {
      const res = await updateKnowledgeStatus(doc.doc_id, nextStatus);
      message.success(
        `${doc.doc_id} 已切换为「${nextStatus}」（索引已刷新 ${res.reload_ms}ms）`,
      );
      await load();
      onChanged?.();
    } catch (reason) {
      message.error(reason instanceof Error ? reason.message : '切换状态失败');
    } finally {
      setMutatingId(null);
    }
  }

  async function handleDelete(doc: KnowledgeDocumentDto) {
    setMutatingId(doc.doc_id);
    try {
      const res = await deleteKnowledgeDocument(doc.doc_id);
      message.success(
        `已删除 ${doc.doc_id}（移除 ${res.n_chunks} 块，热更新 ${res.reload_ms}ms）`,
      );
      await load();
      onChanged?.();
    } catch (reason) {
      message.error(reason instanceof Error ? reason.message : '删除文档失败');
    } finally {
      setMutatingId(null);
    }
  }

  function handleFilePick(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      const text = typeof reader.result === 'string' ? reader.result : '';
      const stem = file.name.replace(/\.[^.]+$/, '');
      if (!form.getFieldValue('doc_title')) {
        form.setFieldValue('doc_title', stem);
      }
      form.setFieldValue('content', text);
    };
    reader.readAsText(file, 'utf-8');
    event.target.value = '';
  }

  async function handleUploadSubmit(values: UploadFormValues) {
    setUploading(true);
    try {
      const res = await uploadKnowledgeDocument({
        doc_id: values.doc_id.trim(),
        doc_title: values.doc_title.trim(),
        version: values.version.trim() || 'V1.0',
        status: values.status,
        family: values.family?.trim() || '',
        content: values.content,
      });
      message.success(
        `${res.doc_id} 入库成功（${res.n_chunks} 块，热更新 ${res.reload_ms}ms，全库共 ${res.total_chunks} 块）`,
      );
      setUploadOpen(false);
      form.resetFields();
      await load();
      onChanged?.();
    } catch (reason) {
      message.error(reason instanceof Error ? reason.message : '上传入库失败');
    } finally {
      setUploading(false);
    }
  }

  return (
    <>
      <Drawer
        open={open}
        onClose={onClose}
        title={
          <Space size={8}>
            <span>{canManage ? '知识库在线管理' : '制度知识库目录'}</span>
            <Tag color={canManage ? 'blue' : 'default'}>
              {canManage ? '管理员' : '只读浏览'}
            </Tag>
          </Space>
        }
        width={840}
        extra={
          <Space>
            <Button icon={<ReloadOutlined />} onClick={() => void load()} loading={loading}>
              刷新
            </Button>
            {canManage ? (
              <Button
                type="primary"
                icon={<PlusOutlined />}
                onClick={() => {
                  form.setFieldsValue({ status: '现行有效', version: 'V1.0' });
                  setUploadOpen(true);
                }}
              >
                上传新制度
              </Button>
            ) : null}
          </Space>
        }
      >
        <div className="knowledge-stats">
          <Statistic title="制度总数" value={data?.total_docs ?? 0} />
          <Statistic title="现行有效" value={data?.active_docs ?? 0} />
          <Statistic title="已废止" value={data?.obsolete_docs ?? 0} />
          <Statistic title="切块总数" value={data?.total_chunks ?? 0} />
        </div>

        <Space style={{ marginBottom: 14, width: '100%', justifyContent: 'space-between' }}>
          <Space>
            <Input.Search
              allowClear
              placeholder="按编号 / 标题 / 业务族搜索"
              maxLength={100}
              style={{ width: 280 }}
              value={keywordInput}
              onChange={(e) => {
                const next = e.target.value;
                setKeywordInput(next);
                if (!next.trim()) setAppliedKeyword('');
              }}
              onSearch={(val) => setAppliedKeyword(val.trim())}
            />
            <Select
              style={{ width: 130 }}
              value={statusFilter}
              onChange={(val) => setStatusFilter(val)}
              options={[
                { value: '', label: '全部状态' },
                { value: '现行有效', label: '现行有效' },
                { value: '已废止', label: '已废止' },
              ]}
            />
          </Space>
        </Space>

        <Table<KnowledgeDocumentDto>
          rowKey="doc_id"
          size="small"
          loading={loading}
          dataSource={data?.documents ?? []}
          pagination={{ pageSize: 12, showSizeChanger: false }}
          columns={[
            { title: '编号', dataIndex: 'doc_id', width: 90 },
            { title: '制度名称', dataIndex: 'doc_title', ellipsis: true },
            { title: '版本', dataIndex: 'version', width: 70 },
            { title: '块数', dataIndex: 'n_chunks', width: 64 },
            {
              title: '状态',
              dataIndex: 'status',
              width: 96,
              render: (status: string) => (
                <Tag color={status === '现行有效' ? 'green' : 'default'}>{status || '未知'}</Tag>
              ),
            },
            ...(canManage
              ? [
                  {
                    title: '操作',
                    key: 'actions',
                    width: 170,
                    render: (_value: unknown, record: KnowledgeDocumentDto) => (
                      <Space size={4}>
                        <Button
                          size="small"
                          type="link"
                          icon={<SwapOutlined />}
                          loading={mutatingId === record.doc_id}
                          onClick={() => void handleToggleStatus(record)}
                        >
                          {record.status === '现行有效' ? '废止' : '启用'}
                        </Button>
                        <Popconfirm
                          title={`确认删除 ${record.doc_id}？`}
                          description="删除后将立刻从向量库与内存索引移除。"
                          okText="删除"
                          cancelText="取消"
                          onConfirm={() => void handleDelete(record)}
                        >
                          <Button
                            size="small"
                            type="link"
                            danger
                            icon={<DeleteOutlined />}
                            loading={mutatingId === record.doc_id}
                          >
                            删除
                          </Button>
                        </Popconfirm>
                      </Space>
                    ),
                  },
                ]
              : []),
          ]}
        />
      </Drawer>

      <Modal
        open={uploadOpen}
        title="在线上传制度文档（自动切分 + 向量化 + 热更新）"
        okText="提交并热更新"
        cancelText="取消"
        confirmLoading={uploading}
        width={640}
        onCancel={() => setUploadOpen(false)}
        onOk={() => form.submit()}
      >
        <Form<UploadFormValues>
          form={form}
          layout="vertical"
          onFinish={(values) => void handleUploadSubmit(values)}
        >
          <Space style={{ display: 'flex' }} align="start">
            <Form.Item
              name="doc_id"
              label="制度编号"
              rules={[
                { required: true, message: '请输入制度编号（如 A101）' },
                {
                  pattern: /^[A-Za-z0-9_-]{1,32}$/,
                  message: '仅允许 1–32 位字母、数字、_ 或 -',
                },
              ]}
              style={{ width: 160 }}
            >
              <Input placeholder="如 A101" maxLength={32} />
            </Form.Item>
            <Form.Item
              name="version"
              label="版本号"
              initialValue="V1.0"
              style={{ width: 110 }}
            >
              <Input placeholder="V1.0" maxLength={32} />
            </Form.Item>
            <Form.Item
              name="status"
              label="生效状态"
              initialValue="现行有效"
              style={{ width: 130 }}
            >
              <Select
                options={[
                  { value: '现行有效', label: '现行有效' },
                  { value: '已废止', label: '已废止' },
                ]}
              />
            </Form.Item>
            <Form.Item name="family" label="版本族（可选）" style={{ width: 160 }}>
              <Input placeholder="同名制度归族" maxLength={64} />
            </Form.Item>
          </Space>

          <Form.Item
            name="doc_title"
            label="制度名称"
            rules={[{ required: true, message: '请输入制度名称' }]}
          >
            <Input placeholder="如：绿色金融专用存款账户操作细则" maxLength={120} />
          </Form.Item>

          <Form.Item
            name="content"
            label={
              <Space>
                <span>制度正文（Markdown / 纯文本）</span>
                <label
                  style={{
                    cursor: 'pointer',
                    color: '#1677ff',
                    fontSize: 12,
                    fontWeight: 400,
                  }}
                >
                  <UploadOutlined /> 导入本地 .md / .txt
                  <input
                    type="file"
                    accept=".md,.txt,text/markdown,text/plain"
                    style={{ display: 'none' }}
                    onChange={handleFilePick}
                  />
                </label>
              </Space>
            }
            rules={[{ required: true, message: '请输入或导入制度正文' }]}
          >
            <Input.TextArea
              rows={9}
              placeholder="支持 Markdown 二级/三级标题（## 一、适用范围），系统将自动按章节切分并热更新索引。"
            />
          </Form.Item>
        </Form>
      </Modal>
    </>
  );
}
