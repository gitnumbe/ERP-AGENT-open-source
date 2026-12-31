"use client";

import { Brain, ListChecks, Cog, SearchCheck, CheckCircle2 } from "lucide-react";

interface Props {
  phase: string;
  phaseLabel: string;
  visitedPhases: string[];
  visible: boolean;
}

const PHASES = [
  { key: "thinking", label: "思考", icon: Brain },
  { key: "planning", label: "规划", icon: ListChecks },
  { key: "executing", label: "执行", icon: Cog },
  { key: "reviewing", label: "审查", icon: SearchCheck },
  { key: "done", label: "完成", icon: CheckCircle2 },
];

/**
 * Harness 工作流阶段指示器
 * 仅点亮当前会话真实经过的步骤；未触发的步骤保持灰色（不误亮绿色）。
 */
export default function HarnessPhaseBar({ phase, phaseLabel, visitedPhases, visible }: Props) {
  if (!visible || phase === "idle") return null;

  const isFinished = phase === "done";

  return (
    <div className="px-6 py-2 bg-white/90 backdrop-blur-sm border-b border-gray-100 animate-fade-in">
      <div className="flex items-center gap-1 max-w-lg mx-auto">
        {PHASES.map((p, idx) => {
          const Icon = p.icon;
          const visited = visitedPhases.includes(p.key);
          const isCurrent = p.key === phase && !isFinished;
          const isDoneStep = visited && (!isCurrent || isFinished);
          const isSkipped = !visited && isFinished;

          const nextPhase = PHASES[idx + 1];
          const connectorActive =
            nextPhase &&
            visited &&
            (visitedPhases.includes(nextPhase.key) || nextPhase.key === phase);

          return (
            <div key={p.key} className="flex items-center">
              {/* 阶段节点 */}
              <div
                className="flex flex-col items-center gap-0.5"
                title={isSkipped ? `${p.label}（本轮未触发）` : p.label}
              >
                <div
                  className={`w-7 h-7 rounded-full flex items-center justify-center transition-all duration-300 ${
                    isCurrent
                      ? "bg-blue-500 text-white shadow-md shadow-blue-200 scale-110"
                      : isDoneStep
                        ? "bg-green-100 text-green-600"
                        : "bg-gray-100 text-gray-300 opacity-50"
                  }`}
                >
                  <Icon size={14} className={isCurrent ? "animate-pulse" : ""} />
                </div>
                <span
                  className={`text-[10px] ${
                    isCurrent
                      ? "text-blue-600 font-medium"
                      : isDoneStep
                        ? "text-green-600"
                        : "text-gray-300"
                  }`}
                >
                  {p.label}
                </span>
              </div>

              {/* 连接线：仅当两端步骤都实际走过时才变绿 */}
              {idx < PHASES.length - 1 && (
                <div
                  className={`w-8 h-0.5 mx-0.5 mb-3 rounded transition-colors duration-300 ${
                    connectorActive ? "bg-green-400" : "bg-gray-200"
                  }`}
                />
              )}
            </div>
          );
        })}
      </div>

      {/* 当前阶段标签 */}
      {phaseLabel && (
        <div className="text-center mt-1">
          <span className={`text-xs text-gray-500 ${isFinished ? "" : "animate-pulse"}`}>
            {phaseLabel}
          </span>
        </div>
      )}
    </div>
  );
}
