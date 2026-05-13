export default function TopBar({ serviceMode, onChangeServiceMode }) {
  const modes = [
    { key: "personal", label: "Personal" },
    { key: "company", label: "Company" },
    { key: "hybrid", label: "Hybrid" },
  ];

  return (
    <div
      style={{
        display: "flex",
        alignItems: "center",
        justifyContent: "center",
        padding: "8px 20px",
        borderBottom: "1px solid rgba(255,255,255,0.06)",
        flexShrink: 0,
        background: "transparent",
        gap: 16,
      }}
    >
      {/* Mode switcher — centered, slim */}
      <div
        style={{
          display: "inline-flex",
          background: "rgba(255,255,255,0.04)",
          padding: 3,
          borderRadius: 999,
          border: "1px solid rgba(255,255,255,0.06)",
        }}
      >
        {modes.map(({ key, label }) => {
          const isActive = serviceMode === key;
          return (
            <button
              key={key}
              onClick={() => onChangeServiceMode?.(key)}
              style={{
                padding: "6px 18px",
                borderRadius: 999,
                border: "none",
                fontSize: 13,
                fontWeight: 500,
                cursor: "pointer",
                transition: "all 0.15s ease",
                background: isActive ? "rgba(255,255,255,0.1)" : "transparent",
                color: isActive ? "#ececf1" : "#8e8ea0",
              }}
            >
              {label}
            </button>
          );
        })}
      </div>
    </div>
  );
}
