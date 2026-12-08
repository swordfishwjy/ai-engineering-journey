import { NODES, WHERE, type NodeName, type NodeStatus } from "@/lib/trace";

// Fixed layout mirroring week4/src/reviewer/graph.py (same nodes, same edges, same conditions).
const W = 180;
const H = 44;
const X = 290; // center column
const POS: Record<NodeName, [number, number]> = {
	ingest: [X, 30],
	parse_ast: [X, 100],
	static_check: [X - 115, 170],
	security_scan: [X + 115, 170],
	triage: [X, 240],
	logic_review: [X, 315],
	aggregate: [X, 390],
	propose_fix: [X, 460],
	human_approval: [X, 530],
	apply_and_test: [X, 600],
	report: [X, 670],
};

const SUB: Record<NodeName, string> = {
	ingest: "git diff base",
	parse_ast: "changed lines → functions",
	static_check: "ruff, changed lines",
	security_scan: "bandit, changed lines",
	triage: "join: both checks done",
	logic_review: "1 LLM call per function",
	aggregate: "dedupe · rank · drop off-target",
	propose_fix: "LLM → str_replace edits",
	human_approval: "interrupt(): you decide",
	apply_and_test: "pytest in Docker",
	report: "markdown review",
};

const LANE = {
	host: { stroke: "#64748b", fill: "#f8fafc", label: "host · deterministic" },
	llm: { stroke: "#7c3aed", fill: "#f5f3ff", label: "Claude API" },
	human: { stroke: "#d97706", fill: "#fffbeb", label: "human" },
	sandbox: { stroke: "#0891b2", fill: "#ecfeff", label: "Docker sandbox" },
};

const top = (n: NodeName) => [POS[n][0], POS[n][1] - H / 2] as const;
const bottom = (n: NodeName) => [POS[n][0], POS[n][1] + H / 2] as const;
const right = (n: NodeName) => [POS[n][0] + W / 2, POS[n][1]] as const;
const left = (n: NodeName) => [POS[n][0] - W / 2, POS[n][1]] as const;
const line = (a: readonly number[], b: readonly number[]) =>
	`M${a[0]},${a[1]} L${b[0]},${b[1]}`;

interface Edge {
	from: NodeName;
	to: NodeName;
	d: string;
	label?: string;
	lx?: number;
	ly?: number;
	anchor?: "start" | "end";
}

const EDGES: Edge[] = [
	{
		from: "ingest",
		to: "parse_ast",
		d: line(bottom("ingest"), top("parse_ast")),
	},
	{
		from: "parse_ast",
		to: "static_check",
		d: line(bottom("parse_ast"), top("static_check")),
	},
	{
		from: "parse_ast",
		to: "security_scan",
		d: line(bottom("parse_ast"), top("security_scan")),
	},
	{
		from: "static_check",
		to: "triage",
		d: line(bottom("static_check"), top("triage")),
	},
	{
		from: "security_scan",
		to: "triage",
		d: line(bottom("security_scan"), top("triage")),
	},
	{
		from: "triage",
		to: "logic_review",
		d: line(bottom("triage"), [X, POS.logic_review[1] - H / 2 - 6]),
		label: "Send × functions",
		lx: X + 8,
		ly: 283,
	},
	{
		from: "logic_review",
		to: "aggregate",
		d: line(bottom("logic_review"), top("aggregate")),
	},
	{
		from: "aggregate",
		to: "propose_fix",
		d: line(bottom("aggregate"), top("propose_fix")),
		label: "any blocking?",
		lx: X + 8,
		ly: 428,
	},
	{
		from: "propose_fix",
		to: "human_approval",
		d: line(bottom("propose_fix"), top("human_approval")),
	},
	{
		from: "human_approval",
		to: "apply_and_test",
		d: line(bottom("human_approval"), top("apply_and_test")),
		label: "approve",
		lx: X + 8,
		ly: 568,
	},
	{
		from: "apply_and_test",
		to: "report",
		d: line(bottom("apply_and_test"), top("report")),
		label: "pass",
		lx: X + 8,
		ly: 638,
	},
	{
		from: "aggregate",
		to: "report",
		d: `M${right("aggregate")[0]},${POS.aggregate[1]} H${X + 265} V${POS.report[1]} H${right("report")[0]}`,
		label: "no blocking",
		lx: X + 271,
		ly: 534,
	},
	{
		from: "human_approval",
		to: "propose_fix",
		d: `M${right("human_approval")[0]},${POS.human_approval[1]} H${X + 140} V${POS.propose_fix[1]} H${right("propose_fix")[0]}`,
		label: "reject + feedback",
		lx: X + 146,
		ly: 499,
	},
	{
		from: "apply_and_test",
		to: "propose_fix",
		d: `M${left("apply_and_test")[0]},${POS.apply_and_test[1]} H${X - 140} V${POS.propose_fix[1]} H${left("propose_fix")[0]}`,
		label: "fail, tries < 2",
		lx: X - 146,
		ly: 534,
		anchor: "end",
	},
];

const RING: Record<NodeStatus, string> = {
	idle: "",
	running: "#2563eb",
	waiting: "#d97706",
	done: "#16a34a",
	skipped: "",
};

export function WorkflowGraph({
	status,
	reviews,
	edges,
}: {
	status: Record<NodeName, NodeStatus>;
	reviews: { started: number; done: number };
	edges: Set<string>; // traversed "from->to", from fold()
}) {
	const active = (e: Edge) => edges.has(`${e.from}->${e.to}`);
	return (
		<svg
			viewBox="0 0 640 740"
			className="w-full"
			role="img"
			aria-label="Code Review Agent workflow graph"
		>
			<defs>
				<marker
					id="arrow"
					viewBox="0 0 10 10"
					refX="9"
					refY="5"
					markerWidth="6"
					markerHeight="6"
					orient="auto"
				>
					<path d="M0,0 L10,5 L0,10 z" fill="#94a3b8" />
				</marker>
				<marker
					id="arrow-on"
					viewBox="0 0 10 10"
					refX="9"
					refY="5"
					markerWidth="6"
					markerHeight="6"
					orient="auto"
				>
					<path d="M0,0 L10,5 L0,10 z" fill="#16a34a" />
				</marker>
			</defs>

			{EDGES.map((e) => {
				const on = active(e);
				return (
					<g key={`${e.from}-${e.to}`}>
						<path
							d={e.d}
							fill="none"
							stroke={on ? "#16a34a" : "#cbd5e1"}
							strokeWidth={on ? 2 : 1.5}
							strokeDasharray={e.label && !on ? "4 3" : undefined}
							markerEnd={`url(#${on ? "arrow-on" : "arrow"})`}
						/>
						{e.label && (
							<text
								x={e.lx}
								y={e.ly}
								fontSize="11"
								textAnchor={e.anchor}
								fill={on ? "#15803d" : "#64748b"}
							>
								{e.label}
							</text>
						)}
					</g>
				);
			})}

			{NODES.map((n) => {
				const [cx, cy] = POS[n];
				const lane = LANE[WHERE[n]];
				const st = status[n];
				const fan = n === "logic_review" && reviews.started > 1;
				return (
					<g key={n} opacity={st === "skipped" ? 0.35 : 1}>
						{fan &&
							[8, 4].map((o) => (
								<rect
									key={o}
									x={cx - W / 2 + o}
									y={cy - H / 2 - o}
									width={W}
									height={H}
									rx={8}
									fill={lane.fill}
									stroke={lane.stroke}
									strokeOpacity={0.5}
								/>
							))}
						<rect
							x={cx - W / 2}
							y={cy - H / 2}
							width={W}
							height={H}
							rx={8}
							fill={lane.fill}
							stroke={RING[st] || lane.stroke}
							strokeWidth={RING[st] ? 3 : 1.5}
							className={
								st === "running" || st === "waiting"
									? "animate-pulse"
									: undefined
							}
						/>
						<text
							x={cx}
							y={cy - 3}
							textAnchor="middle"
							fontSize="14.5"
							fontWeight={600}
							fill="#0f172a"
							fontFamily="var(--font-geist-mono)"
						>
							{n}
						</text>
						<text
							x={cx}
							y={cy + 13}
							textAnchor="middle"
							fontSize="11"
							fill="#475569"
						>
							{st === "skipped" ? "not reached" : SUB[n]}
						</text>
						{n === "logic_review" && reviews.started > 0 && (
							<g>
								<circle cx={cx + W / 2} cy={cy - H / 2} r={11} fill="#7c3aed" />
								<text
									x={cx + W / 2}
									y={cy - H / 2 + 4}
									textAnchor="middle"
									fontSize="11"
									fill="white"
									fontWeight={700}
								>
									×{reviews.started}
								</text>
							</g>
						)}
						{st === "done" && (
							<text
								x={cx - W / 2 + 8}
								y={cy - H / 2 + 13}
								fontSize="11"
								fill="#16a34a"
								fontWeight={700}
							>
								✓
							</text>
						)}
					</g>
				);
			})}

			{Object.values(LANE).map((l, i) => (
				<g key={l.label} transform={`translate(${40 + i * 150}, 722)`}>
					<rect width={12} height={12} rx={3} fill={l.fill} stroke={l.stroke} />
					<text x={18} y={10} fontSize="11" fill="#334155">
						{l.label}
					</text>
				</g>
			))}
		</svg>
	);
}
