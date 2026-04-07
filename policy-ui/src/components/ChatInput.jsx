import { useState } from "react";

export default function ChatInput({
  value,
  onChange,
  onSend,
  disabled,
}) {
  const [isFocused, setIsFocused] = useState(false);

  const handleSubmit = (event) => {
    event?.preventDefault();
    const text = value.trim();

    if (!text || disabled) {
      return;
    }

    onSend(text);
  };

  return (
    <div className={`chatComposer ${isFocused ? "chatComposerFocused" : ""}`}>
      <textarea
        value={value}
        placeholder="Ask about company policies, uploaded documents, or a specific clause..."
        rows={1}
        onFocus={() => setIsFocused(true)}
        onBlur={() => setIsFocused(false)}
        onChange={(event) => onChange(event.target.value)}
        onKeyDown={(event) => {
          if (event.key === "Enter" && !event.shiftKey) {
            event.preventDefault();
            handleSubmit(event);
          }
        }}
        disabled={disabled}
      />
      <button
        type="button"
        className="chatSendButton"
        onClick={handleSubmit}
        disabled={disabled || !value.trim()}
      >
        {disabled ? "Sending..." : "Send"}
      </button>
    </div>
  );
}
