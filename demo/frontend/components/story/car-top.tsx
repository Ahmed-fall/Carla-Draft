/** The ego car from above, nose to the right. */
export function CarTop({ className, color, ghost }: { className?: string; color: string; ghost?: boolean }) {
  return (
    <svg viewBox="0 0 86 38" preserveAspectRatio="none" className={className} aria-hidden="true">
      {ghost ? (
        <rect x="1.5" y="1.5" width="83" height="35" rx="8" fill="none" stroke={color} strokeWidth="2" strokeDasharray="6 4" vectorEffect="non-scaling-stroke" />
      ) : (
        <>
          <rect width="86" height="38" rx="9" fill={color} />
          <path d="M52 5h9c4 4 5 9 5 14s-1 10-5 14h-9z" fill="#17202a" opacity=".85" />
          <path d="M12 6h7v26h-7c-2-4-3-8-3-13s1-9 3-13z" fill="#17202a" opacity=".7" />
          <rect x="80" y="4" width="4" height="7" rx="2" fill="#fff6d8" />
          <rect x="80" y="27" width="4" height="7" rx="2" fill="#fff6d8" />
        </>
      )}
    </svg>
  );
}
