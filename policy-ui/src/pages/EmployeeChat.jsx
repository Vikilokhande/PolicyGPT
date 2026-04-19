import { memo, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { ArrowDown, Bot, Building2, Layers, User } from "lucide-react";
import ChatInput from "../chat/ChatInput";
import ChatMessage from "../chat/ChatMessage";

const SERVICE_MODES = [
  { key: "personal", label: "Personal", icon: User, tip: "Your private uploaded documents" },
  { key: "company", label: "Company", icon: Building2, tip: "Shared company knowledge base" },
  { key: "hybrid", label: "Hybrid", icon: Layers, tip: "Personal + company documents" },
];

const starterPrompts = [
  "Summarize our leave policy.",
  "What travel reimbursement rules apply?",
  "What does my uploaded document say about approvals?",
];
const BOTTOM_THRESHOLD_PX = 50;
const SCROLL_DEBOUNCE_MS = 80;

function EmployeeChat({
  session,
  messages,
  busy,
  workflowState,
  onSend,
  searchValue,
  onOpenUpload,
  canUpload = false,
  quickActions = [],
  onInputFocus,
  onInputBlur,
  serviceMode = "company",
  onChangeServiceMode,
  role = "employee",
}) {
  const chatScrollerRef = useRef(null);
  const messagesEndRef = useRef(null);
  const scrollFrameRef = useRef(0);
  const scrollDebounceRef = useRef(0);
  const followGenerationRef = useRef(true);
  const scrollLockedRef = useRef(false);
  const hasMountedRef = useRef(false);
  const previousSessionIdRef = useRef("");
  const previousMessageCountRef = useRef(0);
  const previousLastMessageIdRef = useRef("");
  const previousLastMessageStatusRef = useRef("");
  const previousLastMessageContentRef = useRef("");
  const [typingDots, setTypingDots] = useState(1);
  const [showJumpToLatest, setShowJumpToLatest] = useState(false);
  const visibleMessages = useMemo(
    () => (Array.isArray(messages) ? messages : Array.isArray(session?.messages) ? session.messages : []),
    [messages, session?.messages]
  );
  const workflowTone = useMemo(() => {
    if (workflowState?.status === "ERROR") {
      return "rgba(248, 113, 113, 0.18)";
    }

    if (workflowState?.status === "COMPLETE") {
      return "rgba(56, 189, 248, 0.16)";
    }

    return "rgba(79, 140, 255, 0.14)";
  }, [workflowState?.status]);
  const busyLabel = useMemo(() => {
    if (!busy) {
      return "";
    }

    if (!workflowState?.phaseLabel || workflowState.phaseLabel === "DockTalk is thinking") {
      return `DockTalk is thinking${".".repeat(typingDots)}`;
    }

    return workflowState.phaseLabel;
  }, [busy, typingDots, workflowState?.phaseLabel]);
  const lastMessage = useMemo(
    () => visibleMessages[visibleMessages.length - 1] || null,
    [visibleMessages]
  );

  const getDistanceFromBottom = useCallback((container = chatScrollerRef.current) => {
    if (!container) {
      return 0;
    }

    return container.scrollHeight - container.scrollTop - container.clientHeight;
  }, []);

  const isNearBottom = useCallback((container = chatScrollerRef.current) => {
    return getDistanceFromBottom(container) <= BOTTOM_THRESHOLD_PX;
  }, [getDistanceFromBottom]);

  const syncScrollLock = useCallback((container = chatScrollerRef.current) => {
    const nearBottom = isNearBottom(container);
    followGenerationRef.current = nearBottom;
    scrollLockedRef.current = !nearBottom;
    setShowJumpToLatest(!nearBottom);
    return nearBottom;
  }, [isNearBottom]);

  const scheduleScrollToBottom = useCallback((behavior = "auto") => {
    window.cancelAnimationFrame(scrollFrameRef.current);
    scrollFrameRef.current = window.requestAnimationFrame(() => {
      const container = chatScrollerRef.current;

      if (!container) {
        return;
      }

      container.scrollTo({
        top: container.scrollHeight,
        behavior,
      });

      window.requestAnimationFrame(() => {
        followGenerationRef.current = true;
        scrollLockedRef.current = false;
        setShowJumpToLatest(false);
      });
    });
  }, []);

  useEffect(() => {
    if (!busy) {
      setTypingDots(1);
      return undefined;
    }

    const timer = window.setInterval(() => {
      setTypingDots((current) => (current >= 3 ? 1 : current + 1));
    }, 420);

    return () => window.clearInterval(timer);
  }, [busy]);

  useEffect(() => {
    const container = chatScrollerRef.current;

    if (!container) {
      return undefined;
    }

    const handleScroll = () => {
      window.clearTimeout(scrollDebounceRef.current);
      scrollDebounceRef.current = window.setTimeout(() => {
        syncScrollLock(container);
      }, SCROLL_DEBOUNCE_MS);
    };

    container.addEventListener("scroll", handleScroll, { passive: true });
    syncScrollLock(container);

    return () => {
      container.removeEventListener("scroll", handleScroll);
      window.clearTimeout(scrollDebounceRef.current);
    };
  }, [session?.id, syncScrollLock]);

  useEffect(() => {
    const container = chatScrollerRef.current;
    const currentSessionId = session?.id || "";

    if (!container) {
      return;
    }

    const sessionChanged =
      hasMountedRef.current && previousSessionIdRef.current !== currentSessionId;
    const previousMessageCount = previousMessageCountRef.current;
    const previousLastMessageId = previousLastMessageIdRef.current;
    const previousLastMessageStatus = previousLastMessageStatusRef.current;
    const previousLastMessageContent = previousLastMessageContentRef.current;
    const messageAdded = visibleMessages.length > previousMessageCount && Boolean(lastMessage);
    const generationAdvanced =
      lastMessage?.role === "assistant" &&
      lastMessage?.id === previousLastMessageId &&
      lastMessage?.status === "streaming" &&
      lastMessage?.content !== previousLastMessageContent;
    const assistantResponseCompleted =
      lastMessage?.role === "assistant" &&
      lastMessage?.id === previousLastMessageId &&
      previousLastMessageStatus &&
      previousLastMessageStatus !== "complete" &&
      lastMessage?.status === "complete";

    if (!hasMountedRef.current) {
      hasMountedRef.current = true;
      scheduleScrollToBottom("auto");
    } else if (sessionChanged) {
      scheduleScrollToBottom("auto");
    } else {
      const shouldFollowGeneration = followGenerationRef.current && !scrollLockedRef.current;

      if (messageAdded && lastMessage?.role === "user") {
        scheduleScrollToBottom("smooth");
      } else if (messageAdded && shouldFollowGeneration) {
        scheduleScrollToBottom("auto");
      } else if (generationAdvanced && shouldFollowGeneration) {
        scheduleScrollToBottom("auto");
      } else if (assistantResponseCompleted && shouldFollowGeneration) {
        scheduleScrollToBottom("smooth");
      }
    }

    previousSessionIdRef.current = currentSessionId;
    previousMessageCountRef.current = visibleMessages.length;
    previousLastMessageIdRef.current = lastMessage?.id || "";
    previousLastMessageStatusRef.current = lastMessage?.status || "";
    previousLastMessageContentRef.current = lastMessage?.content || "";
  }, [lastMessage, scheduleScrollToBottom, session?.id, visibleMessages.length]);

  useEffect(() => () => {
    window.cancelAnimationFrame(scrollFrameRef.current);
    window.clearTimeout(scrollDebounceRef.current);
  }, []);

  const previousUserMessages = useMemo(() => {
    const cache = new Map();
    let latestUserMessage = null;

    visibleMessages.forEach((message, index) => {
      cache.set(index, latestUserMessage);

      if (message.role === "user") {
        latestUserMessage = message;
      }
    });

    return cache;
  }, [visibleMessages]);

  return (
    <div
      className="chatPage"
      style={{
        display: "flex",
        flexDirection: "column",
        flex: 1,
        minHeight: 0,
        height: "100%",
        position: "relative",
        zIndex: 2,
      }}
    >
      <div
        className="chatPanel"
        style={{
          display: "flex",
          flexDirection: "column",
          flex: 1,
          border: "none",
          background: "transparent",
          boxShadow: "none",
          padding: 0,
          gap: 0,
          height: "100%",
          minHeight: 0,
          position: "relative",
          zIndex: 2,
        }}
      >
        <div
          className="chatToolbar"
          style={{
            width: "100%",
            maxWidth: 920,
            margin: "0 auto",
            padding: "0 0 6px",
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            gap: 10,
            flexShrink: 0,
            minHeight: 0,
          }}
        >
          <div
            style={{
              minWidth: 0,
              display: "inline-flex",
              alignItems: "center",
              gap: 8,
            }}
          >
            <div className="emptyHeroBadge" style={{ margin: 0 }}>
              DockTalk Assistant
            </div>
            <span style={{ color: "var(--text-muted)", fontSize: 12, whiteSpace: "nowrap" }}>
              Chat workspace
            </span>
          </div>

          {/* Service Mode Switcher */}
          <div
            style={{
              display: "inline-flex",
              alignItems: "center",
              gap: 4,
              padding: "3px 4px",
              borderRadius: 999,
              background: "rgba(255,255,255,0.04)",
              border: "1px solid rgba(148,163,184,0.13)",
              flexShrink: 0,
            }}
          >
            {SERVICE_MODES.map(({ key, label, icon: Icon, tip }) => (
              <button
                key={key}
                id={`service-mode-${key}`}
                type="button"
                title={tip}
                onClick={() => onChangeServiceMode?.(key)}
                style={{
                  display: "inline-flex",
                  alignItems: "center",
                  gap: 4,
                  padding: "4px 10px",
                  borderRadius: 999,
                  border: "none",
                  cursor: "pointer",
                  fontSize: 11,
                  fontWeight: 600,
                  letterSpacing: "0.03em",
                  transition: "background 0.18s, color 0.18s, box-shadow 0.18s",
                  background:
                    serviceMode === key
                      ? "linear-gradient(135deg, #4f8cff 0%, #38bdf8 100%)"
                      : "transparent",
                  color: serviceMode === key ? "#fff" : "var(--text-secondary)",
                  boxShadow:
                    serviceMode === key
                      ? "0 2px 10px rgba(79,140,255,0.32)"
                      : "none",
                }}
              >
                <Icon size={12} />
                {label}
              </button>
            ))}
          </div>

          {workflowState ? (
            <div
              style={{
                flexShrink: 0,
                minWidth: 0,
                maxWidth: "48%",
                display: "inline-flex",
                alignItems: "center",
                gap: 8,
                padding: "6px 10px",
                borderRadius: 999,
                border: "1px solid rgba(148, 163, 184, 0.16)",
                background: workflowTone,
                whiteSpace: "nowrap",
                overflow: "hidden",
              }}
            >
              <strong
                style={{
                  fontSize: 10,
                  letterSpacing: "0.08em",
                  flexShrink: 0,
                }}
              >
                {workflowState.status}
              </strong>
              <span
                style={{
                  color: "var(--text-secondary)",
                  fontSize: 12,
                  overflow: "hidden",
                  textOverflow: "ellipsis",
                }}
              >
                {workflowState.phaseLabel}
              </span>
            </div>
          ) : null}
        </div>

        <div
          ref={chatScrollerRef}
          className="chatScroller"
          style={{
            flex: 1,
            overflowY: "auto",
            minHeight: 0,
            padding: 0,
            position: "relative",
            zIndex: 1,
            pointerEvents: "auto",
          }}
        >
          <div
            style={{
              width: "100%",
              maxWidth: 920,
              margin: "0 auto",
              padding: "6px 0 20px",
            }}
          >
            {visibleMessages.length === 0 ? (
              <div className="emptyHero" style={{ maxWidth: 760, margin: "0 auto", minHeight: 360 }}>
                {searchValue ? (
                  <>
                    <h1>No matching chat results.</h1>
                    <p>Try a different search term or clear the search bar to see the full conversation.</p>
                  </>
                ) : (
                  <>
                    <h1>How can I help today?</h1>
                    <p>
                      Ask a question and DockTalk will use available documents and policies in the
                      background while keeping the conversation clean.
                    </p>
                    <div className="promptGrid">
                      {starterPrompts.map((prompt) => (
                        <button key={prompt} type="button" className="promptCard" onClick={() => onSend(prompt)}>
                          <Bot size={16} />
                          <span>{prompt}</span>
                        </button>
                      ))}
                    </div>
                    {quickActions.length ? (
                      <div className="promptGrid">
                        {quickActions.map((action) => (
                          <button
                            key={action.label}
                            type="button"
                            className="promptCard"
                            onClick={() => onSend(action.prompt)}
                          >
                            <Bot size={16} />
                            <span>{action.label}</span>
                          </button>
                        ))}
                      </div>
                    ) : null}
                  </>
                )}
              </div>
            ) : (
              visibleMessages.map((message, index) => (
                <ChatMessage
                  key={message.id}
                  message={message}
                  onRegenerate={
                    !busy && message.role === "assistant" && previousUserMessages.get(index)
                      ? () => onSend(previousUserMessages.get(index).content)
                      : null
                  }
                />
              ))
            )}

            {busy ? (
              <div
                aria-live="polite"
                style={{
                  maxWidth: 750,
                  margin: "0 auto",
                  padding: "8px 12px",
                  display: "grid",
                  gap: 10,
                }}
              >
                <div className="typingIndicator" style={{ width: "fit-content" }}>
                  <span className="typingDot" />
                  <span className="typingDot" />
                  <span className="typingDot" />
                </div>
                <div className="typingHint">{busyLabel}</div>
              </div>
            ) : null}

            <div ref={messagesEndRef} />
          </div>
        </div>

        <div
          className="chatDock"
          style={{
            paddingTop: 8,
            paddingBottom: 10,
            background: "linear-gradient(180deg, rgba(6, 13, 25, 0), rgba(6, 13, 25, 0.88) 34%)",
            flexShrink: 0,
            position: "relative",
            zIndex: 3,
            pointerEvents: "auto",
          }}
        >
          {showJumpToLatest ? (
            <button
              type="button"
              onClick={() => scheduleScrollToBottom("smooth")}
              style={{
                position: "absolute",
                right: 20,
                top: -48,
                display: "inline-flex",
                alignItems: "center",
                gap: 8,
                padding: "9px 13px",
                borderRadius: 999,
                border: "1px solid rgba(148, 163, 184, 0.2)",
                background: "rgba(15, 23, 42, 0.94)",
                color: "var(--text-primary)",
                boxShadow: "0 12px 32px rgba(6, 13, 25, 0.28)",
                cursor: "pointer",
                zIndex: 2,
                pointerEvents: "auto",
              }}
            >
              <ArrowDown size={16} />
              <span>Jump to latest</span>
            </button>
          ) : null}

          <div
            style={{
              width: "100%",
              maxWidth: 920,
              margin: "0 auto",
              position: "relative",
              zIndex: 4,
              pointerEvents: "auto",
            }}
          >
            <ChatInput
              onSend={onSend}
              disableSend={busy}
              onOpenUpload={onOpenUpload}
              canUpload={canUpload}
              onInputFocus={onInputFocus}
              onInputBlur={onInputBlur}
              compact
            />
          </div>
        </div>
      </div>
    </div>
  );
}

export default memo(EmployeeChat);
