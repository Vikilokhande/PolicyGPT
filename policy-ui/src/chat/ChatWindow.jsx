import { Bot, PanelRightOpen, Sparkles } from "lucide-react";
import { useEffect, useMemo, useRef } from "react";
import Topbar from "../layout/Topbar";
import ChatInput from "./ChatInput";
import ChatMessage from "./ChatMessage";

const STARTER_PROMPTS = [
  "Summarize our leave policy for employees.",
  "Which policy document covers travel reimbursement?",
  "Show the most relevant document for remote work rules.",
];

function EmptyState({ onUsePrompt }) {
  return (
    <div className="assistantHero">
      <div className="assistantHeroBadge">
        <Sparkles size={16} />
        <span>DockTalk Assistant</span>
      </div>
      <h2>Enterprise Document Intelligence Platform</h2>
      <p>
        Ask questions across company policies, Supabase-backed uploads, and
        indexed enterprise documents without changing your existing workflow.
      </p>
      <div className="assistantPromptGrid">
        {STARTER_PROMPTS.map((prompt) => (
          <button
            key={prompt}
            type="button"
            className="assistantPromptCard"
            onClick={() => onUsePrompt(prompt)}
          >
            <Bot size={16} />
            <span>{prompt}</span>
          </button>
        ))}
      </div>
    </div>
  );
}

function TypingIndicator() {
  return (
    <div className="typingShell">
      <div className="typingPulse">
        <span />
        <span />
        <span />
      </div>
      <small>DockTalk is reading your documents...</small>
    </div>
  );
}

export default function ChatWindow({
  session,
  draft,
  onDraftChange,
  onSend,
  onUsePrompt,
  onOpenDocuments,
  systemStatus,
  isBusy,
  searchValue,
  onSearchChange,
  user,
}) {
  const bottomRef = useRef(null);
  const messages = useMemo(() => session?.messages || [], [session?.messages]);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [isBusy, messages]);

  return (
    <section className="assistantSurface">
      <Topbar
        title={session?.title || "DockTalk Assistant"}
        subtitle="Enterprise Document Intelligence Platform"
        systemStatus={systemStatus}
        searchValue={searchValue}
        onSearchChange={onSearchChange}
        user={user}
        actions={
          <button type="button" className="secondaryNavButton" onClick={onOpenDocuments}>
            <PanelRightOpen size={16} />
            Sources
          </button>
        }
      />

      <div className="assistantConversation">
        {messages.length === 0 ? (
          <EmptyState onUsePrompt={onUsePrompt} />
        ) : (
          messages.map((message) => <ChatMessage key={message.id} message={message} />)
        )}
        {isBusy ? <TypingIndicator /> : null}
        <div ref={bottomRef} />
      </div>

      <div className="assistantComposerDock">
        <ChatInput
          value={draft}
          onChange={onDraftChange}
          onSend={onSend}
          disabled={isBusy}
        />
      </div>
    </section>
  );
}
