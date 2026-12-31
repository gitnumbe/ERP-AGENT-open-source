"use client";

import { useState } from "react";
import { AlertCircle } from "lucide-react";
import { ChatMessage, InterruptData, TodoItem } from "@/lib/types";
import MessageList from "./MessageList";
import WelcomeScreen from "./WelcomeScreen";
import InputBar from "./InputBar";
import TodoListPanel from "./TodoListPanel";
import HarnessPhaseBar from "./HarnessPhaseBar";
import ToolCallToggle from "@/components/common/ToolCallToggle";
import InterruptBanner from "@/components/interrupt/InterruptBanner";

interface Props {
  messages: ChatMessage[];
  streaming: boolean;
  thinking: boolean;
  interrupted: boolean;
  interruptData: InterruptData | null;
  todoItems: TodoItem[];
  todoVisible: boolean;
  pendingQueue: string[];
  phase: string;
  phaseLabel: string;
  visitedPhases: string[];
  activeToolName: string;
  error: string | null;
  onSend: (msg: string) => void;
  onSupplement: (text: string) => void;
  onResume: (resume: Record<string, unknown>) => void;
}

export default function ChatArea({
  messages,
  streaming,
  interrupted,
  interruptData,
  todoItems,
  todoVisible,
  pendingQueue,
  phase,
  phaseLabel,
  visitedPhases,
  activeToolName,
  error,
  onSend,
  onSupplement,
  onResume,
}: Props) {
  const [showToolCalls, setShowToolCalls] = useState(true);
  const hasMessages = messages.length > 0;

  return (
    <main className="flex-1 flex flex-col h-screen bg-gray-50/50 min-w-0">
      {/* 顶部工具栏 */}
      {hasMessages && (
        <div className="flex items-center justify-between px-6 py-2 border-b border-gray-100 bg-white/80 backdrop-blur-sm">
          <span className="text-xs text-gray-400">DeepAgent 智能助手</span>
          <div className="flex items-center gap-2">
            <ToolCallToggle show={showToolCalls} onToggle={setShowToolCalls} />
          </div>
        </div>
      )}

      {/* TODO 任务列表 - 仅在当前有消息时显示 */}
      {hasMessages && <TodoListPanel items={todoItems} visible={todoVisible} />}

      {/* Harness 阶段指示器：仅当前会话实际触发时展示 */}
      <HarnessPhaseBar
        phase={phase}
        phaseLabel={phaseLabel}
        visitedPhases={visitedPhases}
        visible={hasMessages && (streaming || phase === "done")}
      />

      {/* 消息区域 / 欢迎页 */}
      {hasMessages ? (
        <MessageList
          messages={messages}
          streaming={streaming}
          showToolCalls={showToolCalls}
          phaseLabel={phaseLabel}
          activeToolName={activeToolName}
        />
      ) : (
        <WelcomeScreen onPromptClick={onSend} />
      )}

      {/* 错误提示条 */}
      {error && (
        <div className="px-6 pb-2">
          <div className="max-w-3xl mx-auto flex items-center gap-2 px-3 py-2 text-xs text-red-700 bg-red-50 border border-red-200 rounded-lg">
            <AlertCircle size={14} className="shrink-0" />
            <span>{error}</span>
          </div>
        </div>
      )}

      {/* 中断交互区 */}
      {interrupted && interruptData && (
        <InterruptBanner
          data={interruptData}
          onSupplement={onSupplement}
          onResume={onResume}
        />
      )}

      {/* 输入区 */}
      <InputBar onSend={onSend} disabled={streaming} queued={pendingQueue.length} />
    </main>
  );
}
