import { memo, useEffect, useRef, useState } from "react";
import { ArrowUp, Paperclip } from "lucide-react";

function ChatInput({
  onSend,
  disableSend,
  onOpenUpload,
  canUpload = true,
  onInputFocus,
  onInputBlur,
}) {
  const [value, setValue] = useState("");
  const [submitLocked, setSubmitLocked] = useState(false);
  const inputRef = useRef(null);
  const uploadInputRef = useRef(null);

  useEffect(() => {
    inputRef.current?.focus();
  }, []);

  useEffect(() => {
    const element = inputRef.current;

    if (!element) {
      return;
    }

    element.style.height = "48px";
    element.style.height = `${Math.min(element.scrollHeight, 140)}px`;
  }, [value]);

  const handleSubmit = async (event) => {
    event?.preventDefault();
    const nextValue = value.trim();

    if (!nextValue || disableSend || submitLocked) {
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
  };

  function handleUploadClick() {
    uploadInputRef.current?.click();
  }

  async function handleUploadSelection(event) {
    const nextFile = event.target.files?.[0] || null;

    if (!nextFile) {
      return;
    }

    try {
      console.log("Selected chat upload:", nextFile.name);
      await onOpenUpload?.(nextFile);
    } catch (error) {
      console.error("Chat upload trigger failed", error);
    } finally {
      event.target.value = "";
    }
  }

  return (
    <div
      className="chatComposer"
      onClick={() => inputRef.current?.focus()}
      style={{
        position: "relative",
        zIndex: 5,
        pointerEvents: "auto",
        display: "grid",
        alignItems: "end",
        width: "100%",
        gridTemplateColumns: "auto minmax(0, 1fr) auto",
        borderRadius: 26,
        padding: "12px 14px",
        background: "rgba(15, 23, 42, 0.9)",
        border: "1px solid rgba(148, 163, 184, 0.16)",
        boxShadow: "0 16px 40px rgba(5, 11, 21, 0.22)",
      }}
    >
      {canUpload ? (
        <>
          <button
            type="button"
            className="iconButton composerIcon"
            title="Upload document"
            disabled={submitLocked}
            onClick={handleUploadClick}
          >
            <Paperclip size={16} />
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
        <div style={{ width: 36 }} />
      )}

      <textarea
        ref={inputRef}
        value={value}
        rows={1}
        placeholder="Message DockTalk"
        onChange={(event) => setValue(event.target.value)}
        onFocus={() => onInputFocus?.()}
        onBlur={() => onInputBlur?.()}
        onKeyDown={(event) => {
          if (event.key === "Enter" && !event.shiftKey) {
            event.preventDefault();
            void handleSubmit(event);
          }
        }}
        disabled={false}
        style={{
          border: "none",
          background: "transparent",
          boxShadow: "none",
          padding: "12px 10px",
          pointerEvents: "auto",
          position: "relative",
          zIndex: 1,
        }}
      />

      <button
        type="button"
        className="sendButton"
        onClick={(event) => void handleSubmit(event)}
        disabled={disableSend || submitLocked || !value.trim()}
      >
        <ArrowUp size={16} />
      </button>
    </div>
  );
}

export default memo(ChatInput);
