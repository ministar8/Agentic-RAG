/*
 * 本地 Mock API。
 *
 * 页面默认自动探测后端：GET /api/models 返回合法 JSON 时走真实接口，
 * 否则在浏览器内接管 /api/*，用本地演示数据回答。会话与消息存 localStorage。
 *
 * 手动切换：
 *   ?api=mock  强制本地演示数据
 *   ?api=real  强制真实后端
 *
 * Mock 契约与 FastAPI 保持一致：/api/sessions、会话 CRUD、历史分页结构，
 * 以及 SSE 的 start / delta / done / error 帧。
 */
(() => {
  'use strict';

  const API_PREFIX = '/api';
  const STORAGE_KEY = 'agentic-rag-bank-demo-v2';
  const AUTH_STORAGE_KEY = 'agentic-rag-bank-demo-auth-v1';
  const DEFAULT_THREAD_TITLE = '新会话';
  const GENERIC_TITLES = new Set([DEFAULT_THREAD_TITLE, '账户制度咨询']);
  const realFetch = window.fetch.bind(window);

  const SOURCES = {
    basic: [
      {
        source_id: 'S1',
        clause_name: '《人民币银行结算账户管理办法》',
        document_name: '人民币银行结算账户管理办法',
        section_path: ['第二章 开户', '第十一条'],
        clause_no: '第十一条',
        content:
          '存款人开立基本存款账户、临时存款账户和预算单位开立专用存款账户实行核准制度。基本存款账户是存款人办理日常转账结算和现金收付的主账户。',
        score: 0.94,
      },
      {
        source_id: 'S2',
        clause_name: '《企业银行结算账户管理办法》',
        document_name: '企业银行结算账户管理办法',
        section_path: ['第三章 开户', '开户审核'],
        clause_no: '第三章',
        content:
          '银行应审核企业开户证明文件的真实性、完整性和合规性，并核实企业开户意愿。企业应配合银行开展客户尽职调查。',
        score: 0.88,
      },
    ],
    general: [
      {
        source_id: 'S1',
        clause_name: '《人民币银行结算账户管理办法》',
        document_name: '人民币银行结算账户管理办法',
        section_path: ['第三章 账户使用', '一般存款账户'],
        clause_no: '第三章',
        content:
          '一般存款账户用于办理存款人借款转存、借款归还和其他结算的资金收付。一般存款账户可以办理现金缴存，但不得办理现金支取。',
        score: 0.93,
      },
      {
        source_id: 'S2',
        clause_name: '《企业银行结算账户管理办法》',
        document_name: '企业银行结算账户管理办法',
        section_path: ['第三章 开户', '开户条件'],
        clause_no: '第三章',
        content:
          '企业开立一般存款账户，应提供基本存款账户信息以及借款合同或其他结算需要的证明文件。',
        score: 0.86,
      },
    ],
    special: [
      {
        source_id: 'S1',
        clause_name: '《人民币银行结算账户管理办法》',
        document_name: '人民币银行结算账户管理办法',
        section_path: ['第三章 账户使用', '专用存款账户'],
        clause_no: '第三章',
        content:
          '专用存款账户用于办理存款人特定用途资金的专项管理和使用。存款人申请开立专用存款账户，应出具主管部门批文或证明文件。',
        score: 0.92,
      },
      {
        source_id: 'S2',
        clause_name: '银行对公账户业务操作规程',
        document_name: '对公账户业务操作规程',
        section_path: ['账户开立', '专项资金管理'],
        clause_no: '第三章',
        content:
          '专用存款账户资金应按照约定的用途使用，银行应审核资金支取是否符合专项管理要求。',
        score: 0.84,
      },
    ],
    temporary: [
      {
        source_id: 'S1',
        clause_name: '《人民币银行结算账户管理办法》',
        document_name: '人民币银行结算账户管理办法',
        section_path: ['第二章 开户', '临时存款账户'],
        clause_no: '第二章',
        content:
          '临时存款账户用于办理临时机构以及存款人临时经营活动发生的资金收付。临时存款账户的有效期最长不得超过规定期限。',
        score: 0.91,
      },
      {
        source_id: 'S2',
        clause_name: '银行对公账户业务操作规程',
        document_name: '对公账户业务操作规程',
        section_path: ['账户开立', '临时账户'],
        clause_no: '第二章',
        content:
          '开立临时存款账户应提供临时机构设立文件、临时经营证明或注册验资证明等材料，并按核准或备案信息使用。',
        score: 0.85,
      },
    ],
    change: [
      {
        source_id: 'S1',
        clause_name: '《人民币银行结算账户管理办法》',
        document_name: '人民币银行结算账户管理办法',
        section_path: ['第四章 账户变更、撤销', '变更'],
        clause_no: '第四章',
        content:
          '存款人更改名称、法定代表人或主要负责人、住址以及其他开户资料发生变更时，应于规定期限内向开户银行提出变更申请。',
        score: 0.93,
      },
      {
        source_id: 'S2',
        clause_name: '银行对公账户业务操作规程',
        document_name: '对公账户业务操作规程',
        section_path: ['账户变更', '材料审核'],
        clause_no: '第四章',
        content:
          '办理账户变更应审核变更证明文件与账户登记信息的一致性；涉及预留印鉴的，应同步办理印鉴变更。',
        score: 0.86,
      },
    ],
    cancel: [
      {
        source_id: 'S1',
        clause_name: '《人民币银行结算账户管理办法》',
        document_name: '人民币银行结算账户管理办法',
        section_path: ['第四章 账户变更、撤销', '撤销'],
        clause_no: '第四章',
        content:
          '存款人撤销银行结算账户，必须与开户银行核对银行结算账户存款余额，交回各种重要空白票据及结算凭证和开户许可证。',
        score: 0.94,
      },
      {
        source_id: 'S2',
        clause_name: '银行对公账户业务操作规程',
        document_name: '对公账户业务操作规程',
        section_path: ['账户撤销', '销户处理'],
        clause_no: '第四章',
        content:
          '办理销户前应确认账户余额、未结清款项和未使用票据已处理完毕，销户后账户不得继续使用。',
        score: 0.87,
      },
    ],
    default: [
      {
        source_id: 'S1',
        clause_name: '《人民币银行结算账户管理办法》',
        document_name: '人民币银行结算账户管理办法',
        section_path: ['第一章 总则'],
        clause_no: '第一章',
        content:
          '银行结算账户是银行为存款人开立的办理资金收付结算的人民币活期存款账户，按用途分为基本存款账户、一般存款账户、专用存款账户和临时存款账户。',
        score: 0.82,
      },
    ],
  };

  const ANSWERS = {
    basic: {
      answer:
        '开立基本存款账户通常需要以下材料：\n\n1. 营业执照正本或副本；\n2. 法定代表人身份证件；\n3. 授权委托书及经办人身份证件（委托办理时）；\n4. 企业公章、财务专用章、法定代表人名章；\n5. 银行要求的其他开户证明文件。\n\n基本存款账户用于日常转账结算和现金收付，企业通常只能开立一个。[1] 具体材料会因企业类型和银行网点略有差异，建议办理前向开户网点确认。[2]',
      sources: SOURCES.basic,
    },
    general: {
      answer:
        '基本户和一般户的主要区别：\n\n- **基本户**：办理日常转账结算和现金收付，企业通常只能开一个；\n- **一般户**：用于借款转存、借款归还和其他结算，可以开多个，可以办理现金缴存，但不得办理现金支取。[1]\n\n一般户需要在基本户开立后才能开立，开户时通常还要提供借款合同或其他结算需要证明。[2]',
      sources: SOURCES.general,
    },
    special: {
      answer:
        '专用存款账户用于特定用途资金的专项管理，例如基本建设资金、更新改造资金、财政预算外资金等。\n\n开立时通常需要提供主管部门批文或证明文件，资金要按照约定用途使用，不能随意支取。[1] 具体账户类型和材料以银行审核为准。[2]',
      sources: SOURCES.special,
    },
    temporary: {
      answer:
        '临时存款账户用于临时机构或临时经营活动。常见场景包括临时机构、异地临时经营、注册验资等。\n\n临时账户有有效期限制，到期前应办理撤销或按制度续期；开户时通常需要提供临时机构设立文件或临时经营证明。[1] 具体有效期和材料以核准/备案信息及银行要求为准。[2]',
      sources: SOURCES.temporary,
    },
    change: {
      answer:
        '企业名称、法定代表人、地址或开户证明文件发生变化时，应及时到开户银行办理账户信息变更。\n\n通常需要：变更申请书、变更证明文件、营业执照、法定代表人及经办人身份证件、原预留印鉴等。[1] 如果涉及预留印鉴，还需同步办理印鉴变更。[2]',
      sources: SOURCES.change,
    },
    cancel: {
      answer:
        '办理账户撤销前，应先清理账户余额、未结清款项和未使用票据。\n\n通常需要：销户申请书、营业执照或注销证明、法定代表人及经办人身份证件、预留印鉴、开户许可证等。[1] 销户后账户不得继续使用，具体材料以开户网点要求为准。[2]',
      sources: SOURCES.cancel,
    },
    default: {
      answer:
        '我可以帮你查询对公账户开户、变更、销户和账户类型相关的制度问题。\n\n你可以试着问：\n\n- 开立基本存款账户需要哪些材料？\n- 基本户和一般户有什么区别？\n- 专用存款账户的资金可以随便支取吗？\n- 企业迁址后银行账户需要变更吗？[1]',
      sources: SOURCES.default,
    },
  };

  function buildAnswer(message) {
    if (/临时户|临时存款|临时账户/.test(message)) return ANSWERS.temporary;
    if (/专户|专用存款|专用账户/.test(message)) return ANSWERS.special;
    if (/一般户|一般存款|一般账户/.test(message)) return ANSWERS.general;
    if (/变更|迁址|改名|法定代表人|地址/.test(message)) return ANSWERS.change;
    if (/销户|撤销|注销账户/.test(message)) return ANSWERS.cancel;
    if (/基本户|基本存款|开户材料|开户/.test(message)) return ANSWERS.basic;
    return ANSWERS.default;
  }

  function defaultState() {
    return { threads: [], messages: {} };
  }

  function now() {
    return new Date().toISOString();
  }

  function uid() {
    if (typeof crypto.randomUUID === 'function') return crypto.randomUUID();
    return `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
  }

  function loadState() {
    try {
      const raw = window.localStorage.getItem(STORAGE_KEY);
      if (raw) {
        const parsed = JSON.parse(raw);
        if (
          parsed &&
          Array.isArray(parsed.threads) &&
          parsed.messages &&
          typeof parsed.messages === 'object'
        ) {
          return parsed;
        }
      }
    } catch {
      /* 忽略损坏的本地状态，重新初始化 */
    }
    const fresh = defaultState();
    saveState(fresh);
    return fresh;
  }

  function saveState(value) {
    try {
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify(value));
    } catch {
      /* 隐私模式下 localStorage 可能不可用，忽略即可 */
    }
  }

  let state = loadState();
  const activeRuns = new Map();

  function json(data, status = 200) {
    return new Response(JSON.stringify(data), {
      status,
      headers: { 'Content-Type': 'application/json; charset=utf-8' },
    });
  }

  function noContent() {
    return new Response(null, { status: 204 });
  }

  function errorResponse(message, status, code = 'MOCK_ERROR') {
    return json(
      { code, message, data: null, request_id: `mock-${Date.now().toString(36)}` },
      status,
    );
  }

  function chunkText(text, size) {
    const chars = Array.from(text);
    const chunks = [];
    for (let index = 0; index < chars.length; index += size) {
      chunks.push(chars.slice(index, index + size).join(''));
    }
    return chunks;
  }

  const sleep = (ms) => new Promise((resolve) => window.setTimeout(resolve, ms));

  function sse(events, runId) {
    const encoder = new TextEncoder();
    let cancelled = false;
    const stream = new ReadableStream({
      async start(controller) {
        if (runId) {
          activeRuns.set(runId, () => {
            cancelled = true;
          });
        }
        try {
          for (const event of events) {
            if (event.delay) await sleep(event.delay);
            if (cancelled) {
              controller.enqueue(
                encoder.encode(
                  `event: error\ndata: ${JSON.stringify({
                    code: 'CANCELLED',
                    message: '已停止生成',
                    request_id: `mock-${runId}`,
                    run_id: runId || null,
                    retryable: false,
                  })}\n\n`,
                ),
              );
              return;
            }
            controller.enqueue(
              encoder.encode(`event: ${event.event}\ndata: ${event.data}\n\n`),
            );
          }
        } finally {
          if (runId) activeRuns.delete(runId);
          controller.close();
        }
      },
      cancel() {
        cancelled = true;
        if (runId) activeRuns.delete(runId);
      },
    });
    return new Response(stream, {
      status: 200,
      headers: {
        'Content-Type': 'text/event-stream; charset=utf-8',
        'Cache-Control': 'no-cache',
        'X-Accel-Buffering': 'no',
      },
    });
  }

  function messagesOf(threadId) {
    if (!state.messages[threadId]) state.messages[threadId] = [];
    return state.messages[threadId];
  }

  function countTurns(threadId) {
    return messagesOf(threadId).filter((message) => message.role === 'assistant').length;
  }

  function sessionMeta(thread) {
    return {
      session_id: thread.id,
      title: thread.title,
      turn_count: countTurns(thread.id),
      created_at: thread.created_at,
      updated_at: thread.updated_at,
    };
  }

  function sessionRow(thread) {
    const lastUser = [...messagesOf(thread.id)]
      .reverse()
      .find((message) => message.role === 'user');
    return {
      session_id: thread.id,
      title: thread.title,
      last_question: lastUser?.content || '',
      created_at: thread.created_at,
      updated_at: thread.updated_at,
    };
  }

  function extractSources(message) {
    const blocks = message.additional_info || message.additionalInfo || [];
    for (const block of blocks) {
      if (block && block.type === 'clause_sources' && Array.isArray(block.sources)) {
        return block.sources;
      }
    }
    return [];
  }

  function evidenceFromSources(sources) {
    return (sources || []).map((source, index) => ({
      content: source.content || '',
      chunk_id: `mock-${index + 1}`,
      doc_id: source.source_id,
      doc_title: source.document_name || source.clause_name || source.source_id,
      version: '',
      status: '现行有效',
      section: Array.isArray(source.section_path)
        ? source.section_path.join(' / ')
        : source.section_path || '',
      page_start: null,
      score: typeof source.score === 'number' ? source.score : null,
      rank: index + 1,
      hit_by: [],
    }));
  }

  function turnsOf(threadId) {
    const turns = [];
    let pendingQuestion = null;
    for (const message of messagesOf(threadId)) {
      if (message.role === 'user') {
        pendingQuestion = message.content;
        continue;
      }
      if (message.role === 'assistant' && pendingQuestion !== null) {
        const sources = extractSources(message);
        turns.push({
          turn: turns.length + 1,
          question: pendingQuestion,
          answer: message.content,
          sources: sources.map((source) => source.source_id),
          // Mock 扩展：真实后端历史只回 sources（doc_id），这里多带证据便于演示引用抽屉。
          evidence: evidenceFromSources(sources),
        });
        pendingQuestion = null;
      }
    }
    return turns;
  }

  function findThread(threadId) {
    return state.threads.find((thread) => thread.id === threadId);
  }

  function handleChat(threadId, body) {
    const thread = findThread(threadId);
    if (!thread) return errorResponse('会话不存在', 404, 'SESSION_NOT_FOUND');
    const question = String(body.question || body.message || '').trim();
    if (!question) return errorResponse('消息不能为空', 400, 'INVALID_REQUEST');

    const result = buildAnswer(question);
    const messages = messagesOf(threadId);
    messages.push({ role: 'user', content: question });

    const assistant = { role: 'assistant', content: result.answer };
    if (result.sources.length) {
      assistant.additional_info = [{ type: 'clause_sources', sources: result.sources }];
    }
    messages.push(assistant);

    if (GENERIC_TITLES.has(thread.title)) {
      thread.title = question.slice(0, 20);
    }
    thread.updated_at = now();
    saveState(state);

    const runId = `run-${uid()}`;
    const events = [
      {
        event: 'start',
        data: JSON.stringify({
          protocol_version: 2,
          request_id: `mock-${runId}`,
          session_id: threadId,
          run_id: runId,
          user_message_id: uid(),
          assistant_message_id: uid(),
          model: 'mock',
        }),
        delay: 120,
      },
    ];
    chunkText(result.answer, 3).forEach((chunk, index) => {
      events.push({
        event: 'delta',
        data: JSON.stringify({ text: chunk }),
        delay: index === 0 ? 360 : 16,
      });
    });
    const evidence = evidenceFromSources(result.sources);
    events.push({
      event: 'done',
      data: JSON.stringify({
        answer: result.answer,
        status: 'ok',
        sources: result.sources.map((source) => source.source_id),
        evidence,
        query: {},
        trace: [],
        errors: [],
        meta: { model: 'mock' },
        verdict: { mode: 'agent', judge: 'rule', route: 'retrieve', reason: 'mock' },
        session_id: threadId,
        run_id: runId,
      }),
      delay: 60,
    });
    return sse(events, runId);
  }

  function readBody(init) {
    if (!init || !init.body) return {};
    try {
      return JSON.parse(init.body);
    } catch {
      return {};
    }
  }

  function toUrl(input) {
    const rawUrl =
      typeof input === 'string'
        ? input
        : input instanceof URL
          ? input.href
          : input.url;
    return new URL(rawUrl, window.location.origin);
  }

  function loadMockUser() {
    try {
      const raw = window.localStorage.getItem(AUTH_STORAGE_KEY);
      if (!raw) return null;
      const parsed = JSON.parse(raw);
      return parsed && typeof parsed.username === 'string' ? parsed : null;
    } catch {
      return null;
    }
  }

  function saveMockUser(user) {
    try {
      if (user) {
        window.localStorage.setItem(AUTH_STORAGE_KEY, JSON.stringify(user));
      } else {
        window.localStorage.removeItem(AUTH_STORAGE_KEY);
      }
    } catch {
      /* 忽略本地存储配额或隐私模式异常 */
    }
  }

  function route(path, url, method, init) {
    if (path === '/auth/register' && method === 'POST') {
      const body = readBody(init);
      const username = String(body.username || '').trim();
      const password = String(body.password || '');
      if (!/^[A-Za-z0-9_.-]{3,32}$/.test(username)) {
        return errorResponse('用户名需为 3–32 位字母、数字或 . _ -', 400, 'INVALID_REQUEST');
      }
      if (password.length < 8) {
        return errorResponse('密码长度不能少于 8 位', 400, 'INVALID_REQUEST');
      }
      const user = { user_id: `mock-${username.toLowerCase()}`, username, created_at: now() };
      saveMockUser(user);
      return json(
        { access_token: 'mock-jwt-access-token', token_type: 'Bearer', expires_in: 1800, user },
        201,
      );
    }

    if (path === '/auth/login' && method === 'POST') {
      const body = readBody(init);
      const username = String(body.username || '').trim();
      const password = String(body.password || '');
      if (!username || password.length < 8) {
        return errorResponse('用户名或密码错误', 401, 'UNAUTHORIZED');
      }
      const user = { user_id: `mock-${username.toLowerCase()}`, username, created_at: now() };
      saveMockUser(user);
      return json({
        access_token: 'mock-jwt-access-token',
        token_type: 'Bearer',
        expires_in: 1800,
        user,
      });
    }

    if (path === '/auth/refresh' && method === 'POST') {
      const user = loadMockUser();
      if (!user) return errorResponse('登录已过期，请重新登录', 401, 'UNAUTHORIZED');
      return json({
        access_token: 'mock-jwt-access-token',
        token_type: 'Bearer',
        expires_in: 1800,
        user,
      });
    }

    if (path === '/auth/logout' && method === 'POST') {
      saveMockUser(null);
      return noContent();
    }

    if (path === '/auth/me' && method === 'GET') {
      const user = loadMockUser();
      if (!user) return errorResponse('请先登录', 401, 'UNAUTHORIZED');
      return json({ user, auth_enabled: true });
    }

    if (path === '/models' && method === 'GET') {
      return json({
        channels: [],
        default: { is_stub: true, model: 'mock' },
      });
    }

    const cancelMatch = path.match(/^\/runs\/([^/]+)\/cancel$/);
    if (cancelMatch && method === 'POST') {
      const runId = decodeURIComponent(cancelMatch[1]);
      const stop = activeRuns.get(runId);
      if (stop) {
        stop();
        return json({ run_id: runId, cancelled: true });
      }
      return json({ run_id: runId, cancelled: false });
    }

    if (path === '/sessions' && method === 'GET') {
      const sessions = [...state.threads]
        .sort((left, right) => new Date(right.updated_at) - new Date(left.updated_at))
        .map(sessionRow);
      return json({ sessions });
    }

    if (path === '/sessions' && method === 'POST') {
      const body = readBody(init);
      if (body.session_id) {
        const existing = findThread(String(body.session_id));
        if (existing) return json({ session: sessionMeta(existing) });
      }
      const stamp = now();
      const thread = {
        id: String(body.session_id || uid()),
        title: String(body.title || DEFAULT_THREAD_TITLE),
        created_at: stamp,
        updated_at: stamp,
      };
      state.threads.push(thread);
      state.messages[thread.id] = [];
      saveState(state);
      return json({ session: sessionMeta(thread) }, 201);
    }

    const messagesMatch = path.match(/^\/sessions\/([^/]+)\/messages$/);
    if (messagesMatch) {
      const threadId = decodeURIComponent(messagesMatch[1]);
      const thread = findThread(threadId);
      if (!thread) return errorResponse('会话不存在', 404, 'SESSION_NOT_FOUND');
      if (method === 'GET') {
        const messages = turnsOf(threadId);
        return json({
          messages,
          has_more: false,
          next_cursor: null,
          turn_count: messages.length,
        });
      }
      if (method === 'POST') {
        return handleChat(threadId, readBody(init));
      }
    }

    const sessionMatch = path.match(/^\/sessions\/([^/]+)$/);
    if (sessionMatch) {
      const threadId = decodeURIComponent(sessionMatch[1]);
      const thread = findThread(threadId);
      if (!thread) return errorResponse('会话不存在', 404, 'SESSION_NOT_FOUND');
      if (method === 'GET') return json(sessionMeta(thread));
      if (method === 'PATCH') {
        const body = readBody(init);
        const title = String(body.title || '').trim();
        if (!title) return errorResponse('会话名称不能为空', 400, 'INVALID_REQUEST');
        thread.title = title;
        thread.updated_at = now();
        saveState(state);
        return json({ session: sessionMeta(thread) });
      }
      if (method === 'DELETE') {
        state.threads = state.threads.filter((item) => item.id !== threadId);
        delete state.messages[threadId];
        saveState(state);
        return noContent();
      }
    }

    return errorResponse('接口不存在', 404, 'NOT_FOUND');
  }

  function mockFetch(input, init) {
    const url = toUrl(input);
    if (!url.pathname.startsWith(`${API_PREFIX}/`)) {
      return realFetch(input, init);
    }
    const path = url.pathname.slice(API_PREFIX.length);
    const method = (
      init?.method ||
      (typeof input !== 'string' && !(input instanceof URL) ? input.method : 'GET') ||
      'GET'
    ).toUpperCase();

    try {
      return Promise.resolve(route(path, url, method, init));
    } catch (error) {
      return Promise.resolve(errorResponse(String(error), 500));
    }
  }

  function installMock() {
    window.fetch = mockFetch;
    console.info('[账户通] 使用本地演示数据');
  }

  function resolveMode() {
    const configured = window.__API_MODE__;
    if (configured === 'mock' || configured === 'real') return configured;
    try {
      const value = new URLSearchParams(window.location.search).get('api');
      if (value === 'mock' || value === 'real') return value;
    } catch {
      /* 忽略 URL 解析失败 */
    }
    // 已知的静态预览端口没有 /api 代理，直接走 mock，避免探测请求留下 404。
    if (new Set(['3000', '4173', '8770']).has(window.location.port)) return 'mock';
    return 'auto';
  }

  async function probeBackend() {
    const controller = new AbortController();
    const timer = window.setTimeout(() => controller.abort(), 1500);
    try {
      const response = await realFetch(`${API_PREFIX}/models`, {
        method: 'GET',
        headers: { Accept: 'application/json' },
        cache: 'no-store',
        signal: controller.signal,
      });
      if (!response.ok) return false;
      const contentType = response.headers.get('content-type') || '';
      if (!contentType.includes('application/json')) return false;
      const payload = await response.json();
      return Boolean(payload && Array.isArray(payload.channels));
    } catch {
      return false;
    } finally {
      window.clearTimeout(timer);
    }
  }

  function installAuto() {
    let active = null;
    const queue = [];

    function pendingFetch(input, init) {
      if (active) return active(input, init);
      const url = toUrl(input);
      if (!url.pathname.startsWith(`${API_PREFIX}/`)) {
        return realFetch(input, init);
      }
      return new Promise((resolve, reject) => {
        queue.push({ input, init, resolve, reject });
      });
    }

    function settle(useReal) {
      if (active) return;
      active = useReal ? realFetch : mockFetch;
      window.fetch = active;
      for (const item of queue.splice(0)) {
        try {
          item.resolve(active(item.input, item.init));
        } catch (error) {
          item.reject(error);
        }
      }
      console.info(
        useReal ? '[账户通] 已连接后端 API' : '[账户通] 后端未就绪，使用本地演示数据',
      );
    }

    window.fetch = pendingFetch;
    probeBackend().then(settle, () => settle(false));
  }

  const mode = resolveMode();
  if (mode === 'real') {
    console.info('[账户通] 使用后端 API');
    return;
  }
  if (mode === 'mock') {
    installMock();
    return;
  }
  installAuto();
})();
