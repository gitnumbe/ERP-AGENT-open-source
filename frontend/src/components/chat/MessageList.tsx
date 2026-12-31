"use client";

import { useEffect, useRef, useCallback, useState } from "react";
import { Bot } from "lucide-react";
import { ChatMessage } from "@/lib/types";
import MessageBubble from "./MessageBubble";

interface Props {
  messages: ChatMessage[];
  streaming: boolean;
  showToolCalls: boolean;
  phaseLabel?: string;
  activeToolName?: string;
}

export default function MessageList({
  messages,
  streaming,
  showToolCalls,
  phaseLabel = "",
  activeToolName = "",
}: Props) {
  const containerRef = useRef<HTMLDivElement>(null);
  const bottomRef = useRef<HTMLDivElement>(null);
  const userScrolledUp = useRef(false);
  const [elapsedSec, setElapsedSec] = useState(0);

  // 实时计时器：只要正在流式处理，就持续刷新已耗时秒数，避免用户误以为卡死
  useEffect(() => {
    if (!streaming) {
      setElapsedSec(0);
      return;
    }
    const startedAt = Date.now();
    const timer = setInterval(() => {
      setElapsedSec(Math.max(1, Math.floor((Date.now() - startedAt) / 1000)));
    }, 1000);
    return () => clearInterval(timer);
  }, [streaming]);

  // 检测用户是否手动滚动了（不在底部）
  const handleScroll = useCallback(() => {
    const el = containerRef.current;
    if (!el) return;
    const threshold = 80;
    const isNearBottom = el.scrollHeight - el.scrollTop - el.clientHeight < threshold;
    userScrolledUp.current = !isNearBottom;
  }, []);

  // 自动滚到底部（仅在用户没有手动上翻时）
  useEffect(() => {
    if (!userScrolledUp.current) {
      bottomRef.current?.scrollIntoView({ behavior: streaming ? "smooth" : "auto" });
    }
  }, [messages, streaming, activeToolName, phaseLabel]);

  const lastMsg = messages[messages.length - 1];
  const waitingForFirstAssistantChunk = streaming && (!lastMsg || lastMsg.role === "user");
  const statusText = activeToolName
    ? `⚙️ 正在执行：${activeToolName}`
    : phaseLabel || "💭 正在连接 AI 并分析需求...";

  return (
    <div
      ref={containerRef}
      onScroll={handleScroll}
      className="flex-1 overflow-y-auto px-6 py-4 space-y-4"
    >
      {messages.map((msg, idx) => (
        <MessageBubble
          key={msg.id}
          message={msg}
          isStreaming={streaming && idx === messages.length - 1 && msg.role === "assistant"}
          showToolCalls={showToolCalls}
        />
      ))}

      {/* 首字到达前：立即展示 AI 工作状态气泡，避免干等空白 */}
      {waitingForFirstAssistantChunk && (
        <div className="flex gap-3 justify-start animate-fade-in">
          <div className="w-8 h-8 rounded-full bg-blue-100 flex items-center justify-center shrink-0 mt-1">
            <Bot size={16} className="text-blue-600 animate-pulse" />
          </div>
          <div className="max-w-[75%] rounded-2xl rounded-bl-md px-4 py-3 bg-white border border-blue-100 shadow-sm">
            <div className="flex items-center gap-2 text-sm text-gray-700">
              <div className="w-3.5 h-3.5 rounded-full border-2 border-blue-200 border-t-blue-600 animate-spin shrink-0" />
              <span>{statusText}</span>
              {elapsedSec > 0 && (
                <span className="text-xs text-gray-400 tabular-nums">已耗时 {elapsedSec}s</span>
              )}
            </div>
            <div className="flex items-center gap-1 mt-2">
              <span className="w-1.5 h-1.5 bg-blue-400 rounded-full animate-bounce [animation-delay:0ms]" />
              <span className="w-1.5 h-1.5 bg-blue-400 rounded-full animate-bounce [animation-delay:150ms]" />
              <span className="w-1.5 h-1.5 bg-blue-400 rounded-full animate-bounce [animation-delay:300ms]" />
            </div>
          </div>
        </div>
      )}

      {/* 多步工具调用/生成间隙：保留紧凑状态行 */}
      {streaming && !waitingForFirstAssistantChunk && (
        <div className="flex items-center gap-2 pl-11 text-xs text-gray-500">
          <div className="w-3 h-3 rounded-full border-2 border-blue-200 border-t-blue-600 animate-spin shrink-0" />
          <span>{statusText}</span>
          {elapsedSec > 0 && (
            <span className="text-gray-400 tabular-nums">· 已耗时 {elapsedSec}s</span>
          )}
        </div>
      )}

      <div ref={bottomRef} />
    </div>
  );
}
