import { useState } from "react";
import { Document, Page, pdfjs } from "react-pdf";
import { API_BASE_URL } from "../services/api";

pdfjs.GlobalWorkerOptions.workerSrc = "/pdf.worker.min.js";

function buildPdfUrl(path) {
  if (!path) {
    return "";
  }

  if (path.startsWith("http://") || path.startsWith("https://")) {
    return path;
  }

  return `${API_BASE_URL}${path}`;
}

export default function PdfPreview({ highlightedPdfPath, pageNumber, highlightBoxes }) {
  const [failed, setFailed] = useState(false);
  const pdfUrl = buildPdfUrl(highlightedPdfPath);

  if (!pdfUrl) {
    return null;
  }

  if (failed) {
    return (
      <div className="previewFallback">
        <strong>Document preview unavailable</strong>
        <span>Answers still work. Open the highlighted PDF directly if you need the source page.</span>
        <a className="previewLink" href={pdfUrl} target="_blank" rel="noreferrer">
          Open highlighted PDF
        </a>
      </div>
    );
  }

  return (
    <div className="pdfPreview">
      <Document file={pdfUrl} loading="Loading preview..." onLoadError={() => setFailed(true)}>
        <div className="pdfPageWrap">
          <Page pageNumber={pageNumber || 1} width={300} renderTextLayer={false} renderAnnotationLayer={false} />
          {highlightBoxes?.map((box, index) => (
            <div
              key={`${pdfUrl}-${index}`}
              className="pdfHighlightBox"
              style={{
                left: `${box.left * 100}%`,
                top: `${box.top * 100}%`,
                width: `${box.width * 100}%`,
                height: `${box.height * 100}%`,
              }}
            />
          ))}
        </div>
      </Document>
      <a className="previewLink" href={pdfUrl} target="_blank" rel="noreferrer">
        Open highlighted PDF
      </a>
    </div>
  );
}
