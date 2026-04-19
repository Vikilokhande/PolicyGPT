import { memo } from "react";

/**
 * Reusable skeleton shimmer placeholder.
 * @param {{ width?: string, height?: string, borderRadius?: string, className?: string }} props
 */
function SkeletonLoader({ width = "100%", height = "14px", borderRadius, className = "" }) {
  return (
    <div
      className={`skeletonPulse ${className}`.trim()}
      style={{ width, height, borderRadius }}
      aria-hidden="true"
    />
  );
}

export default memo(SkeletonLoader);
