"use client";

import { useState, useCallback, useRef } from "react";
import { v4 as uuidv4 } from "uuid";
import { ChatMessage, ToolCallInfo, SSEEvent, InterruptData, TodoItem } from "@/lib/types";
import { streamChat, resumeChat } from "@/lib/api";
import { useSSE } from "./useSSE";

const USER_ID = "user-001";
const USERNAME = "采购管理员";

export type HarnessPhase = "idle" | "thinking" | "planning" | "executing" | "reviewing" | "done";

const VALID_PHASES = new Set<HarnessPhase>(["thinking", "planning", "executing", "reviewing", "done"]);

const TOOL_LABELS: Record<string, string> = {
  supplier_page: "查询供应商列表",
  supplier_query: "搜索供应商",
  supplier_get: "读取供应商详情",
  supplier_create: "创建供应商",
  supplier_update_status: "更新供应商状态",
  part_page: "查询零部件列表",
  part_query: "查询零部件详情",
  part_search: "搜索零部件",
  part_by_supplier: "按供应商查询零件",
  part_create: "创建零部件",
  order_page: "查询采购订单",
  order_get: "读取订单详情",
  order_statistics: "采购订单统计",
  order_search_details: "检索订单明细",
  order_create: "创建采购订单",
  order_update: "更新采购订单",
  order_update_status: "更新订单状态",
  inventory_warning: "检查库存预警",
  inventory_page: "查询库存列表",
  inventory_check: "库存盘点统计",
  inventory_get: "读取库存详情",
  inventory_inbound: "执行入库",
  inventory_outbound: "执行出库",
  generate_chart: "生成可视化图表",
  generate_table_report: "生成表格报告",
  read_memory: "读取用户记忆",
  read_skill: "加载业务技能",
  read_skill_resource: "读取技能参考资料",
  task: "委派专业子助手分析",
  search_knowledge: "检索企业知识库",
  rag_search: "检索企业知识库",
  write_todos: "规划任务清单",
};

function friendlyToolLabel(name: string): string {
  return TOOL_LABELS[name] || name;
}

function normalizePhase(raw: string): HarnessPhase | null {
  if (raw === "result") return "done";
  if (VALID_PHASES.has(raw as HarnessPhase)) return raw as HarnessPhase;
  return null;
}

export function useChat() {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [streaming, setStreaming] = useState(false);
  const [thinking, setThinking] = useState(false);
  const [interrupted, setInterrupted] = useState(false);
  const [interruptData, setInterruptData] = useState<InterruptData | null>(null);
  const [threadId, setThreadId] = useState<string>(uuidv4());
  const [error, setError] = useState<string | null>(null);
  const [todoItems, setTodoItems] = useState<TodoItem[]>([]);
  const [todoVisible, setTodoVisible] = useState(false);
  const [phase, setPhase] = useState<HarnessPhase>("idle");
  const [phaseLabel, setPhaseLabel] = useState("");
  const [visitedPhases, setVisitedPhases] = useState<HarnessPhase[]>([]);
  const [activeToolName, setActiveToolName] = useState("");
  const [pendingQueue, setPendingQueue] = useState<string[]>([]);

  const markPhaseVisited = useCallback((p: HarnessPhase) => {
    if (p === "idle") return;
    setVisitedPhases((prev) => (prev.includes(p) ? prev : [...prev, p]));
  }, []);

  const assistantMsgRef = useRef<string>("");
  const toolCallsRef = useRef<ToolCallInfo[]>([]);
  const currentToolIdRef = useRef<string>("");
  const pendingQueueRef = useRef<string[]>([]);
  const doSendRef = useRef<(content: string) => void>(() => {});

  const resetAssistantState = useCallback(() => {
    assistantMsgRef.current = "";
    toolCallsRef.current = [];
    currentToolIdRef.current = "";
  }, []);

  const updateAssistantMessage = useCallback(() => {
    setMessages((prev) => {
      const lastMsg = prev[prev.length - 1];
      const updated: ChatMessage = {
        id: lastMsg?.role === "assistant" ? lastMsg.id : uuidv4(),
        role: "assistant",
        content: assistantMsgRef.current,
        toolCalls: [...toolCallsRef.current],
        timestamp: Date.now(),
      };
      if (lastMsg?.role === "assistant") {
        return [...prev.slice(0, -1), updated];
      }
      return [...prev, updated];
    });
  }, []);

  const handleEvent = useCallback(
    (event: SSEEvent) => {
      switch (event.type) {
        case "token":
          assistantMsgRef.current += event.content;
          updateAssistantMessage();
          break;

        case "tool_start": {
          const label = friendlyToolLabel(event.name);
          const tc: ToolCallInfo = {
            id: event.id,
            name: event.name,
            args: "",
            status: "running",
          };
          toolCallsRef.current = [...toolCallsRef.current, tc];
          currentToolIdRef.current = event.id;
          setActiveToolName(label);
          setPhase("executing");
          setPhaseLabel(`⚙️ 正在执行：${label}`);
          markPhaseVisited("executing");
          updateAssistantMessage();
          break;
        }

        case "tool_args": {
          toolCallsRef.current = toolCallsRef.current.map((tc) =>
            tc.id === currentToolIdRef.current
              ? { ...tc, args: tc.args + event.args }
              : tc
          );
          updateAssistantMessage();
          break;
        }

        case "tool_result": {
          toolCallsRef.current = toolCallsRef.current.map((tc) =>
            tc.name === event.name && tc.status === "running"
              ? { ...tc, result: event.content, status: "done" as const }
              : tc
          );
          updateAssistantMessage();
          break;
        }

        case "tool_end": {
          toolCallsRef.current = toolCallsRef.current.map((tc) =>
            tc.id === event.id ? { ...tc, status: "done" as const } : tc
          );
          setActiveToolName("");
          updateAssistantMessage();
          break;
        }

        case "interrupt": {
          const raw = event as SSEEvent & { data?: InterruptData };
          setInterrupted(true);
          setInterruptData(raw.data ?? (raw as unknown as InterruptData));
          break;
        }

        case "thinking":
          if (event.status === "start") {
            setThinking(true);
            setPhase("thinking");
            setPhaseLabel("💭 深度思考中");
            markPhaseVisited("thinking");
          } else {
            // 延迟结束 thinking，保证动画至少显示 800ms
            setTimeout(() => setThinking(false), 800);
          }
          break;

        case "phase": {
          const normalized = normalizePhase(event.phase);
          if (normalized) {
            setPhase(normalized);
            setPhaseLabel(event.label);
            markPhaseVisited(normalized);
          }
          break;
        }

        case "error": {
          setError(event.message || "请求处理失败，请重试");
          setThinking(false);
          setActiveToolName("");
          break;
        }

        case "todo_update": {
          // 新格式：后端直接发送 todos 数组
          if (event.todos && Array.isArray(event.todos)) {
            const items: TodoItem[] = event.todos.map((t) => ({
              id: t.id || `todo-${Math.random().toString(36).slice(2)}`,
              content: t.content || "",
              status: (t.status as TodoItem["status"]) || "pending",
            }));
            setTodoItems(items);
            setTodoVisible(true);
          } else if (event.status_change === "executing") {
            // 执行阶段：将所有 pending 改为 in_progress
            setTodoItems((prev) =>
              prev.map((item) =>
                item.status === "pending" ? { ...item, status: "in_progress" as const } : item
              )
            );
          } else if (event.args) {
            // 兼容旧格式
            try {
              const args = JSON.parse(event.args);
              if (args.todos && Array.isArray(args.todos)) {
                const items: TodoItem[] = args.todos.map((t: Record<string, unknown>, i: number) => ({
                  id: (t.id as string) || `todo-${i}`,
                  content: (t.content as string) || "",
                  status: (t.status as TodoItem["status"]) || "pending",
                }));
                setTodoItems(items);
                setTodoVisible(true);
              }
            } catch {
              // 解析失败静默处理
            }
          }
          break;
        }

        case "done": {
          setStreaming(false);
          setThinking(false);
          setActiveToolName("");
          setPhase("done");
          setPhaseLabel("✅ 已完成");
          markPhaseVisited("done");
          setTodoItems((prev) =>
            prev.map((item) =>
              item.status !== "cancelled" ? { ...item, status: "complete" as const } : item
            )
          );
          if (event.interrupted) {
            setInterrupted(true);
          }
          // 检查排队队列，有消息自动发出
          const q = pendingQueueRef.current;
          if (q.length > 0) {
            const next = q.shift()!;
            setPendingQueue([...q]);
            // 延迟一帧发送，确保 streaming 状态已更新
            setTimeout(() => doSendRef.current(next), 50);
          }
          break;
        }
      }
    },
    [updateAssistantMessage, markPhaseVisited]
  );

  const { start, abort } = useSSE({
    onEvent: handleEvent,
    onError: (err) => {
      setError(err.message);
      setStreaming(false);
      setThinking(false);
      setPhase("idle");
      setPhaseLabel("");
      setActiveToolName("");
    },
    onComplete: () => {
      setStreaming(false);
      setThinking(false);
      setActiveToolName("");
    },
  });

  // 实际的发送逻辑（非排队）
  const doSend = useCallback(
    (content: string) => {
      setError(null);
      setInterrupted(false);
      setInterruptData(null);
      setThinking(true);
      setTodoItems([]);
      setTodoVisible(false);
      setPhase("thinking");
      setPhaseLabel("💭 正在连接 AI 并分析需求...");
      setVisitedPhases(["thinking"]);
      setActiveToolName("");
      resetAssistantState();

      const userMsg: ChatMessage = {
        id: uuidv4(),
        role: "user",
        content: content.trim(),
        timestamp: Date.now(),
      };
      setMessages((prev) => [...prev, userMsg]);
      setStreaming(true);

      start((onChunk, signal) =>
        streamChat(
          {
            message: content.trim(),
            thread_id: threadId,
            user_id: USER_ID,
            username: USERNAME,
          },
          onChunk,
          signal
        )
      );
    },
    [threadId, start, resetAssistantState]
  );
  doSendRef.current = doSend;

  const sendMessage = useCallback(
    (content: string) => {
      if (!content.trim()) return;

      if (streaming) {
        // 正在回答：加入排队队列，回答完后自动发送
        const q = [...pendingQueueRef.current, content.trim()];
        pendingQueueRef.current = q;
        setPendingQueue(q);
        return;
      }

      doSend(content.trim());
    },
    [streaming, doSend]
  );

  const resumeWith = useCallback(
    (resumeData: Record<string, unknown>) => {
      setError(null);
      setInterrupted(false);
      setInterruptData(null);
      setThinking(true);
      setPhase("thinking");
      setPhaseLabel("💭 正在提交审批并继续执行...");
      setVisitedPhases(["thinking"]);
      setActiveToolName("");
      setStreaming(true);
      resetAssistantState();

      start((onChunk, signal) =>
        resumeChat(
          { thread_id: threadId, resume_data: resumeData },
          onChunk,
          signal
        )
      );
    },
    [threadId, start, resetAssistantState]
  );

  const newChat = useCallback(() => {
    abort();
    setMessages([]);
    setStreaming(false);
    setThinking(false);
    setInterrupted(false);
    setInterruptData(null);
    setError(null);
    setTodoItems([]);
    setTodoVisible(false);
    setPhase("idle");
    setPhaseLabel("");
    setVisitedPhases([]);
    setActiveToolName("");
    setThreadId(uuidv4());
    setPendingQueue([]);
    pendingQueueRef.current = [];
    resetAssistantState();
  }, [abort, resetAssistantState]);

  const loadThread = useCallback(
    (id: string, msgs: ChatMessage[]) => {
      abort();
      setThreadId(id);
      setMessages(msgs);
      setStreaming(false);
      setThinking(false);
      setInterrupted(false);
      setInterruptData(null);
      setError(null);
      setTodoItems([]);
      setTodoVisible(false);
      setPhase("idle");
      setPhaseLabel("");
      setVisitedPhases([]);
      setActiveToolName("");
      setPendingQueue([]);
      pendingQueueRef.current = [];
      resetAssistantState();
    },
    [abort, resetAssistantState]
  );

  return {
    messages,
    streaming,
    thinking,
    interrupted,
    interruptData,
    threadId,
    error,
    todoItems,
    todoVisible,
    pendingQueue,
    phase,
    phaseLabel,
    visitedPhases,
    activeToolName,
    sendMessage,
    resumeWith,
    newChat,
    loadThread,
    abort,
  };
}
