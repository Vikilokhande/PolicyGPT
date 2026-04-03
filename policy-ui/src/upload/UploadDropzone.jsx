import { UploadCloud } from "lucide-react";

export default function UploadDropzone({ file, onFileSelect, compact = false }) {
  return (
    <label className={`uploadDropzone ${compact ? "uploadDropzoneCompact" : ""}`}>
      <UploadCloud size={16} />
      <strong>{file ? file.name : "Drag a PDF here"}</strong>
      <span>{file ? "Ready to upload" : "or click to browse"}</span>
      <input
        type="file"
        accept="application/pdf"
        onChange={(event) => onFileSelect(event.target.files?.[0] || null)}
      />
    </label>
  );
}
