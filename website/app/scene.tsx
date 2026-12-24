// The ICLR 2027 poster scene, redrawn as a responsive hero illustration.
// Each card is [x, y, rotation, fill].
const BLUE = "#AFC3D6";
const PAPER = "#F1EBDF";
const CORAL = "#E4573D";
const INK = "#1D3B5E";

const CARDS: [number, number, number, string][] = [
  [240, 346, -8, BLUE], [314, 364, 6, PAPER], [392, 340, -3, CORAL],
  [466, 372, 10, PAPER], [546, 350, -6, BLUE], [624, 368, 4, PAPER],
  [900, 350, -4, PAPER], [976, 366, 9, PAPER], [1056, 346, -7, CORAL],
  [1136, 368, 5, BLUE], [1214, 350, -9, PAPER], [1296, 366, 6, BLUE],
  [1390, 352, -5, PAPER], [1474, 368, 8, CORAL],
  [360, 408, -12, BLUE], [520, 410, 8, PAPER], [940, 410, 11, BLUE],
  [1090, 406, -9, PAPER], [1240, 412, 7, BLUE], [1430, 412, -10, BLUE],
];
const CAUGHT: [number, number, number, string][] = [
  [690, 350, -7, PAPER], [750, 334, -10, CORAL], [830, 362, 7, BLUE],
];
const SIGNS: [number, number, number, string][] = [
  [1140, 254, 104, "Clicks"], [1310, 198, 204, "Completion rate"], [1490, 139, 150, "Watch time"],
];
const SURFACE =
  "M0 406 Q50 390 100 402 T200 396 Q250 408 300 394 T400 404 Q450 390 500 400 T600 394 Q650 408 700 396 T800 402 Q850 388 900 400 T1000 396 Q1050 408 1100 394 T1200 402 Q1250 390 1300 400 T1400 396 Q1450 408 1500 394 T1600 400";

function Card({ at: [x, y, turn, fill] }: { at: [number, number, number, string] }) {
  return (
    <g transform={`translate(${x} ${y}) rotate(${turn})`}>
      <rect x="4" y="4" width="54" height="94" rx="7" fill={fill} />
      <rect width="54" height="94" rx="7" fill="none" stroke={INK} strokeWidth="3" />
      <path d="M21 34l16 9-16 9z" fill={INK} />
    </g>
  );
}

export function Scene() {
  return (
    <svg
      className="scene"
      viewBox="0 90 1600 440"
      role="img"
      aria-label="A person on a raft looks at a phone while a phone-shaped net, held by a pole labelled clicks, completion rate and watch time, scoops short videos from the surface of a deep sea."
    >
      <defs>
        <pattern id="mesh" width="15" height="15" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
          <path d="M0 0V15M0 0H15" stroke={INK} strokeWidth="1.2" />
        </pattern>
      </defs>
      <path d={`${SURFACE}V530H0Z`} fill="#3C6488" />
      <path d="M0 516Q160 506 320 514T640 512T960 518T1280 510T1600 514V530H0Z" fill="#2B4E72" />
      <path d={SURFACE} fill="none" stroke={INK} strokeWidth="3.5" />
      <g className="drift">{CARDS.map((card) => <Card key={card.join()} at={card} />)}</g>

      <g className="haul">
        <path d="M858 346L1640 90" stroke={INK} strokeWidth="11" strokeLinecap="round" />
        {CAUGHT.map((card) => <Card key={card.join()} at={card} />)}
        <g transform="translate(770 395) rotate(-12)">
          <rect x="-95" y="-105" width="190" height="210" rx="30" fill="url(#mesh)" opacity=".4" />
          <rect x="-95" y="-105" width="190" height="210" rx="30" fill="none" stroke={INK} strokeWidth="7" />
          <rect x="-24" y="-94" width="48" height="9" rx="4.5" fill={INK} />
        </g>
        {SIGNS.map(([x, y, width, label]) => (
          <g key={label} transform={`translate(${x} ${y})`}>
            <path d="M0 0V10" stroke={INK} strokeWidth="2.5" />
            <rect x={-width / 2} y="10" width={width} height="44" rx="5" fill={PAPER} stroke={INK} strokeWidth="3" />
            <text y="40" textAnchor="middle" fontSize="24" fontWeight="700" fill={INK}>{label}</text>
          </g>
        ))}
      </g>

      <g className="raft" stroke={INK} strokeWidth="4.5" strokeLinecap="round" strokeLinejoin="round" fill="none">
        <rect x="96" y="386" width="100" height="14" rx="4" fill={PAPER} />
        <path d="M164 317L158 322Q150 340 146 358M146 358L134 386M146 358L160 386M156 330L174 350L186 343" />
        <circle cx="172" cy="306" r="14" fill={PAPER} />
        <rect x="180" y="325" width="16" height="26" rx="3" fill={CORAL} strokeWidth="2.5" transform="rotate(-28 188 338)" />
      </g>
    </svg>
  );
}
