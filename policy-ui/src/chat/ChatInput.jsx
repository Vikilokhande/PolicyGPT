import { memo, useCallback, useEffect, useRef, useState } from "react";
import { ArrowUp, Paperclip, X } from "lucide-react";

function ChatInput({
  onSend,
  disableSend,
  onOpenUpload,
  canUpload = true,
  onInputFocus,
  onInputBlur,
  compact = false,
}) {
  const [value, setValue] = useState("");
  const [submitLocked, setSubmitLocked] = useState(false);
  const inputRef = useRef(null);
  const uploadInputRef = useRef(null);
  const MAX_CHARS = 2000;
  const textareaBaseHeight = compact ? 52 : 64;
  const textareaMaxHeight = compact ? 120 : 140;
  const composerGap = compact ? 8 : 10;
  const composerPadding = compact ? "12px 14px 10px" : "16px 18px 14px";
  const composerRadius = compact ? 26 : 30;
  const iconButtonSize = compact ? 44 : 48;
  const iconButtonRadius = compact ? 14 : 16;
  const sendButtonSize = compact ? 48 : 52;
  const sendButtonRadius = compact ? 16 : 18;
  const textareaFontSize = compact ? 15 : 16;
  const charCount = value.length;
  const showCount = charCount > MAX_CHARS * 0.75;
  const isOverLimit = charCount > MAX_CHARS;

  useEffect(() => {
    inputRef.current?.focus();
  }, []);

  useEffect(() => {
    const element = inputRef.current;

    if (!element) {
      return;
    }

    element.style.height = `${textareaBaseHeight}px`;
    element.style.height = `${Math.min(element.scrollHeight, textareaMaxHeight)}px`;
  }, [compact, textareaBaseHeight, textareaMaxHeight, value]);

  const handleSubmit = useCallback(
    async (event) => {
      event?.preventDefault();
      const nextValue = value.trim();

      if (!nextValue || disableSend || submitLocked || isOverLimit) {
        return;
      }

      setValue("");
      inputRef.current?.focus();
      setSubmitLocked(true);

      try {
        Promise.resolve(onSend?.(nextValue)).catch((error) => {
          console.error("Chat send failed", error);
        });
      } catch (error) {
        console.error("Chat send failed", error);
      } finally {
        window.setTimeout(() => {
          setSubmitLocked(false);
          inputRef.current?.focus();
        }, 0);
      }
    },
    [disableSend, isOverLimit, onSend, submitLocked, value]
  );

  function handleUploadClick() {
    uploadInputRef.current?.click();
  }

  async function handleUploadSelection(event) {
    const nextFile = event.target.files?.[0] || null;

    if (!nextFile) {
      return;
    }

    try {
      await onOpenUpload?.(nextFile);
    } catch (error) {
      console.error("Chat upload trigger failed", error);
    } finally {
      event.target.value = "";
    }
  }

  return (
    <form
      className="chatComposer"
      onSubmit={(event) => void handleSubmit(event)}
      onClick={() => inputRef.current?.focus()}
      style={{
        position: "relative",
        zIndex: 5,
        pointerEvents: "auto",
        display: "flex",
        flexDirection: "column",
        gap: composerGap,
        width: "100%",
        borderRadius: composerRadius,
        border: `1px solid ${isOverLimit ? "rgba(239,68,68,0.36)" : "rgba(148, 163, 184, 0.18)"}`,
        background: "linear-gradient(180deg, rgba(7, 12, 23, 0.98), rgba(7, 12, 23, 0.94))",
        boxShadow: "0 20px 48px rgba(3, 7, 18, 0.34)",
        padding: composerPadding,
        transition: "border-color 0.18s ease, box-shadow 0.18s ease",
      }}
    >
      <div
        style={{
          display: "flex",
          alignItems: "end",
          gap: 14,
          width: "100%",
        }}
      >
        {canUpload ? (
          <>
            <button
              type="button"
              className="iconButton composerIcon"
              title="Attach document (PDF)"
              disabled={submitLocked}
              onClick={handleUploadClick}
              style={{
                width: iconButtonSize,
                height: iconButtonSize,
                flexShrink: 0,
                borderRadius: iconButtonRadius,
                background: "rgba(20, 29, 45, 0.96)",
                borderColor: "rgba(148, 163, 184, 0.18)",
                alignSelf: "center",
              }}
            >
              <Paperclip size={compact ? 16 : 17} />
            </button>
            <input
              ref={uploadInputRef}
              type="file"
              accept="application/pdf,.pdf"
              onChange={handleUploadSelection}
              style={{ display: "none" }}
              tabIndex={-1}
            />
          </>
        ) : (
          <div style={{ width: iconButtonSize }} />
        )}

        <div
          style={{
            flex: 1,
            minWidth: 0,
            display: "flex",
            flexDirection: "column",
            gap: 10,
          }}
        >
          <textarea
            ref={inputRef}
            value={value}
            rows={1}
            placeholder="Message DockTalk..."
            onChange={(event) => setValue(event.target.value)}
            onFocus={() => onInputFocus?.()}
            onBlur={() => onInputBlur?.()}
            onKeyDown={(event) => {
              if (event.key === "Enter" && !event.shiftKey) {
                event.preventDefault();
                void handleSubmit(event);
              }
            }}
            style={{
              border: "none",
              background: "transparent",
              boxShadow: "none",
              padding: compact ? "2px 2px 0" : "6px 2px 0",
              pointerEvents: "auto",
              position: "relative",
              zIndex: 1,
              resize: "none",
              minHeight: textareaBaseHeight,
              maxHeight: textareaMaxHeight,
              lineHeight: compact ? 1.5 : 1.6,
              fontSize: textareaFontSize,
            }}
            aria-label="Chat message input"
          />

          <div
            style={{
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
              gap: 12,
              minHeight: compact ? 18 : 20,
            }}
          >
            <span
              style={{
                fontSize: compact ? 11 : 12,
                color: "var(--text-tertiary)",
              }}
            >
              Enter to send - Shift + Enter for newline
            </span>
            <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
              {value ? (
                <button
                  type="button"
                  onClick={() => setValue("")}
                  style={{
                    display: "inline-flex",
                    alignItems: "center",
                    gap: 4,
                    padding: "3px 9px",
                    borderRadius: 999,
                    border: "1px solid rgba(148, 163, 184, 0.14)",
                    background: "rgba(148, 163, 184, 0.08)",
                    color: "var(--text-muted)",
                    fontSize: compact ? 10 : 11,
                    cursor: "pointer",
                  }}
                  title="Clear input"
                >
                  <X size={compact ? 10 : 11} /> Clear
                </button>
              ) : null}
              {showCount ? (
                <span
                  style={{
                    fontSize: compact ? 10 : 11,
                    color: isOverLimit ? "var(--color-error)" : "var(--text-muted)",
                    fontVariantNumeric: "tabular-nums",
                  }}
                >
                  {charCount}/{MAX_CHARS}
                </span>
              ) : null}
            </div>
          </div>
        </div>

        <button
          type="submit"
          className="sendButton"
          disabled={disableSend || submitLocked || !value.trim() || isOverLimit}
          title="Send message (Enter)"
          style={{
            flexShrink: 0,
            width: sendButtonSize,
            height: sendButtonSize,
            borderRadius: sendButtonRadius,
            alignSelf: "center",
            boxShadow: "0 14px 28px rgba(56, 189, 248, 0.22)",
          }}
        >
          <ArrowUp size={compact ? 17 : 18} />
        </button>
      </div>
    </form>
  );
}

export default memo(ChatInput);
