import { Send, Paperclip } from "lucide-react";
import { useState } from "react";

export default function InputBox({ onSend, busy, onOpenUpload, canUpload }) {
  const [innerValue, setInnerValue] = useState("");

  const handleSend = () => {
    if (innerValue.trim() && !busy) {
      onSend(innerValue);
      setInnerValue("");
    }
  };

  const handleKeyDown = (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleSend();
    }
  };

  const canSend = innerValue.trim() && !busy;

  return (
    <div style={{ maxWidth: 768, margin: "0 auto", padding: "0 24px 20px" }}>
      <div
        style={{
          display: "flex",
          alignItems: "flex-end",
          gap: 0,
          background: "#2f2f2f",
          borderRadius: 24,
          padding: "8px 12px 8px 16px",
          border: "1px solid rgba(255,255,255,0.06)",
        }}
      >
        {/* Attach */}
        {canUpload && (
          <button
            onClick={() => onOpenUpload?.()}
            style={{
              width: 36,
              height: 36,
              border: "none",
              background: "transparent",
              color: "#8e8ea0",
              display: "grid",
              placeItems: "center",
              cursor: "pointer",
              flexShrink: 0,
              borderRadius: 8,
              transition: "color 0.12s",
            }}
            title="Attach document"
            onMouseEnter={(e) => (e.currentTarget.style.color = "#ececf1")}
            onMouseLeave={(e) => (e.currentTarget.style.color = "#8e8ea0")}
          >
            <Paperclip size={18} />
          </button>
        )}

        {/* Input */}
        <textarea
          style={{
            flex: 1,
            background: "transparent",
            border: "none",
            color: "#ececf1",
            fontSize: 15,
            lineHeight: 1.5,
            padding: "8px 8px",
            resize: "none",
            minHeight: 24,
            maxHeight: 150,
            outline: "none",
            fontFamily: "inherit",
          }}
          placeholder="Message DockTalk..."
          value={innerValue}
          onChange={(e) => setInnerValue(e.target.value)}
          onKeyDown={handleKeyDown}
          disabled={busy}
          rows={1}
        />

        {/* Send */}
        <button
          onClick={handleSend}
          disabled={!canSend}
          style={{
            width: 36,
            height: 36,
            borderRadius: 10,
            border: "none",
            display: "grid",
            placeItems: "center",
            cursor: canSend ? "pointer" : "default",
            flexShrink: 0,
            transition: "all 0.12s",
            background: canSend ? "#ececf1" : "transparent",
            color: canSend ? "#0f1117" : "#4a4a5a",
          }}
        >
          <Send size={16} />
        </button>
      </div>

      <p style={{
        textAlign: "center",
        fontSize: 12,
        color: "#6b6b7b",
        margin: "8px 0 0",
      }}>
        DockTalk can make mistakes. Verify important information.
      </p>
    </div>
  );
}
