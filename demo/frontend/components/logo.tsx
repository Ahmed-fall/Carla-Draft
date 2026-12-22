/** One region, split once, with one patch split again: the whole idea in seven squares. */
export function Mark({ className }: { className?: string }) {
  return (
    <svg viewBox="0 0 24 24" className={className} aria-hidden="true">
      <g fill="currentColor">
        <rect x="1" y="1" width="10.4" height="10.4" rx="1.6" />
        <rect x="1" y="12.6" width="10.4" height="10.4" rx="1.6" />
        <rect x="12.6" y="1" width="10.4" height="10.4" rx="1.6" />
      </g>
      <g fill="var(--c-accent)">
        <rect x="12.6" y="12.6" width="4.6" height="4.6" rx="1" />
        <rect x="18.4" y="12.6" width="4.6" height="4.6" rx="1" />
        <rect x="12.6" y="18.4" width="4.6" height="4.6" rx="1" />
        <rect x="18.4" y="18.4" width="4.6" height="4.6" rx="1" />
      </g>
    </svg>
  );
}
