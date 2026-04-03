import { useEffect, useRef, useState } from "react";
import { ArrowUp, Paperclip } from "lucide-react";

const scopeOptions = [
  { value: "all", label: "All" },
  { value: "company", label: "Policies" },
  { value: "my-document", label: "My Documents" },
];

export default function ChatInput({
  onSend,
  disabled,
  searchScope,
  onChangeScope,
  onOpenUpload,
  canUpload = true,
}) {
  const [value, setValue] = useState("");
  const inputRef = useRef(null);

  useEffect(() => {
    inputRef.current?.focus();
  }, []);

  useEffect(() => {
    const element = inputRef.current;

    if (!element) {
      return;
    }

    element.style.height = "48px";
    element.style.height = `${Math.min(element.scrollHeight, 112)}px`;
  }, [value]);

  const handleSubmit = () => {
    const nextValue = value.trim();

    if (!nextValue || disabled) {
      return;
    }

    onSend(nextValue);
    setValue("");
  };

  return (
    <div className="chatComposer">
      {canUpload ? (
        <button
          type="button"
          className="iconButton composerIcon"
          title="Upload document"
          disabled={disabled}
          onClick={() => onOpenUpload?.()}
        >
          <Paperclip size={16} />
        </button>
      ) : null}

      <div className="composerFilters" role="tablist" aria-label="Search scope">
        {scopeOptions.map((option) => (
          <button
            key={option.value}
            type="button"
            className={`composerFilter ${searchScope === option.value ? "composerFilterActive" : ""}`}
            onClick={() => onChangeScope?.(option.value)}
            disabled={disabled}
            title={`Search ${option.label.toLowerCase()}`}
          >
            {option.label}
          </button>
        ))}
      </div>

      <textarea
        ref={inputRef}
        value={value}
        rows={1}
        placeholder="Ask about company policies or your uploaded document"
        onChange={(event) => setValue(event.target.value)}
        onKeyDown={(event) => {
          if (event.key === "Enter" && !event.shiftKey) {
            event.preventDefault();
            handleSubmit();
          }
        }}
        disabled={disabled}
      />

      <button type="button" className="sendButton" onClick={handleSubmit} disabled={disabled || !value.trim()}>
        <ArrowUp size={16} />
      </button>
    </div>
  );
}
