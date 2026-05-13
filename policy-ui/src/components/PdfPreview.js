import { useMemo, useState } from "react";
import { Document, Page, pdfjs } from "react-pdf";
import "react-pdf/dist/esm/Page/AnnotationLayer.css";
import "react-pdf/dist/esm/Page/TextLayer.css";
import { buildPdfRequest, buildPdfUrl, openPdfInNewTab } from "../services/pdfAccess";

// Use CDN worker URL — import.meta.url is not supported in CRA's Webpack config.
pdfjs.GlobalWorkerOptions.workerSrc = `https://cdnjs.cloudflare.com/ajax/libs/pdf.js/${pdfjs.version}/pdf.worker.min.mjs`;

export default function PdfPreview({ highlightedPdfPath, pageNumber, highlightBoxes }) {
  const [failed, setFailed] = useState(false);
  const pdfUrl = useMemo(() => buildPdfUrl(highlightedPdfPath), [highlightedPdfPath]);
  const pdfFile = useMemo(() => buildPdfRequest(highlightedPdfPath), [highlightedPdfPath]);

  const handleOpenPreview = async (event) => {
    event.preventDefault();

    if (!highlightedPdfPath) {
      return;
    }

    try {
      await openPdfInNewTab(highlightedPdfPath);
    } catch (error) {
      console.error("[PdfPreview] Failed to open PDF:", highlightedPdfPath, error);
    }
  };

  if (!pdfUrl) {
    return null;
  }

  if (failed) {
    return (
      <div className="previewFallback">
        <strong>Document preview unavailable</strong>
        <span>Answers still work. Open the highlighted PDF directly if you need the source page.</span>
        <a className="previewLink" href={pdfUrl} target="_blank" rel="noreferrer" onClick={handleOpenPreview}>
          Open highlighted PDF
        </a>
      </div>
    );
  }

  return (
    <div className="pdfPreview">
      <Document file={pdfFile || pdfUrl} loading="Loading preview..." onLoadError={() => setFailed(true)}>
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
      <a className="previewLink" href={pdfUrl} target="_blank" rel="noreferrer" onClick={handleOpenPreview}>
        Open highlighted PDF
      </a>
    </div>
  );
}
