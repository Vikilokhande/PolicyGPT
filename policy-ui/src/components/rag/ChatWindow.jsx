import { useEffect, useRef } from "react";
import MessageBubble from "./MessageBubble";
import InputBox from "./InputBox";

export default function ChatWindow({
  messages,
  busy,
  onSend,
  onSelectDocument,
  onOpenUpload,
  canUpload,
}) {
  const scrollRef = useRef(null);

  useEffect(() => {
    if (scrollRef.current) {
      scrollRef.current.scrollTo({
        top: scrollRef.current.scrollHeight,
        behavior: "smooth",
      });
    }
  }, [messages, busy]);

  return (
    <div style={{ display: "flex", flexDirection: "column", flex: 1, height: "100%", minHeight: 0 }}>
      {/* Scrollable message area — Claude-style centered */}
      <div
        ref={scrollRef}
        style={{
          flex: 1,
          overflowY: "auto",
          minHeight: 0,
        }}
      >
        <div style={{ maxWidth: 768, margin: "0 auto", padding: "24px 24px 20px", width: "100%" }}>
          {(!messages || messages.length === 0) ? (
            <div
              style={{
                display: "flex",
                flexDirection: "column",
                alignItems: "center",
                justifyContent: "center",
                textAlign: "center",
                paddingTop: "15vh",
                gap: 12,
              }}
            >
              <div
                style={{
                  width: 48,
                  height: 48,
                  borderRadius: 12,
                  background: "rgba(255,255,255,0.06)",
                  display: "grid",
                  placeItems: "center",
                }}
              >
                <span style={{ fontSize: 22, fontWeight: 600, color: "#ececf1" }}>D</span>
              </div>
              <h2 style={{ margin: 0, fontSize: 22, fontWeight: 600, color: "#ececf1", letterSpacing: "-0.02em" }}>
                How can I help you today?
              </h2>
              <p style={{ margin: 0, color: "#8e8ea0", maxWidth: 480, lineHeight: 1.5, fontSize: 15 }}>
                Ask about HR policies, company documents, or upload files for intelligent answers.
              </p>
            </div>
          ) : (
            messages.map((msg, idx) => (
              <MessageBubble
                key={msg.id || idx}
                message={msg}
                onSelectDocument={onSelectDocument}
              />
            ))
          )}

          {/* Typing indicator — only show when busy but NOT already streaming text */}
          {busy && !(messages?.length > 0 && messages[messages.length - 1]?.status === "streaming" && messages[messages.length - 1]?.content) && (
            <div style={{ display: "flex", gap: 12, padding: "16px 0", maxWidth: 768 }}>
              <div
                style={{
                  width: 28,
                  height: 28,
                  borderRadius: 8,
                  background: "rgba(255,255,255,0.06)",
                  display: "grid",
                  placeItems: "center",
                  flexShrink: 0,
                }}
              >
                <span style={{ color: "#ececf1", fontWeight: 600, fontSize: 12 }}>D</span>
              </div>
              <div
                style={{
                  display: "flex",
                  alignItems: "center",
                  gap: 5,
                  padding: "12px 16px",
                  borderRadius: 16,
                  background: "rgba(255,255,255,0.03)",
                }}
              >
                <span style={{ width: 6, height: 6, borderRadius: "50%", background: "#8e8ea0", animation: "typingBounce 1.2s ease-in-out infinite", animationDelay: "0ms" }} />
                <span style={{ width: 6, height: 6, borderRadius: "50%", background: "#8e8ea0", animation: "typingBounce 1.2s ease-in-out infinite", animationDelay: "150ms" }} />
                <span style={{ width: 6, height: 6, borderRadius: "50%", background: "#8e8ea0", animation: "typingBounce 1.2s ease-in-out infinite", animationDelay: "300ms" }} />
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Input bar — Claude-style bottom dock */}
      <div
        style={{
          flexShrink: 0,
          background: "linear-gradient(to top, #0f1117 70%, transparent)",
          paddingTop: 40,
        }}
      >
        <InputBox
          onSend={onSend}
          busy={busy}
          onOpenUpload={onOpenUpload}
          canUpload={canUpload}
        />
      </div>
    </div>
  );
}
