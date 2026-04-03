export default function ToastViewport({ toasts }) {
  return (
    <div className="toastViewport">
      {toasts.map((toast) => (
        <div
          key={toast.id}
          className={`toastCard ${toast.tone === "error" ? "toastCardError" : "toastCardSuccess"}`}
        >
          {toast.message}
        </div>
      ))}
    </div>
  );
}
