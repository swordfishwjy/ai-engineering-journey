// Recorded traces (data/traces/*.json, written by week4's `reviewer.record_demo`) → a compact replay model.
// slim() runs at build time in a Server Component; fold() runs in the browser at every replay step.

export const NODES = [
	"ingest",
	"parse_ast",
	"static_check",
	"security_scan",
	"triage",
	"logic_review",
	"aggregate",
	"propose_fix",
	"human_approval",
	"apply_and_test",
	"report",
] as const;
export type NodeName = (typeof NODES)[number];

// Where each node runs: the whole security story of the agent in one map.
export const WHERE: Record<NodeName, "host" | "llm" | "human" | "sandbox"> = {
	ingest: "host",
	parse_ast: "host",
	static_check: "host",
	security_scan: "host",
	triage: "host",
	logic_review: "llm",
	aggregate: "host",
	propose_fix: "llm",
	human_approval: "human",
	apply_and_test: "sandbox",
	report: "host",
};

// $ per million tokens, claude-haiku-5-5 list price (Claude pricing docs, Nov 2026; same table as week1).
export const PRICE = { input: 0.1, output: 0.5 };

export type Severity = "blocking" | "warning" | "info";
export interface Finding {
	file: string;
	line: number;
	severity: Severity;
	tool: string;
	message: string;
}
export interface Fn {
	file: string;
	name: string;
	start: number;
	end: number;
	changed: number[];
}
export interface LlmCall {
	kind: "review" | "fix";
	function: string | null;
	input_tokens: number;
	output_tokens: number;
	generated_on: string;
}
export interface Grade {
	hiddenTests: string[];
	hiddenGreen: boolean;
	fullSuiteGreen: boolean;
	output: string;
}
export interface Row {
	case: string;
	pr: number;
	flagged: boolean;
	blocking: number;
	dropped: number;
	proposals: number;
	"agent tests": string;
	"hidden T": string;
	"full suite": string;
	outcome: string;
	usage: { input_tokens: number; output_tokens: number };
	calls: number;
}

export type ReplayEvent =
	| { kind: "start" | "end"; t: number; node: NodeName; label?: string }
	| { kind: "log"; t: number; node: NodeName; msg: string }
	| {
			kind: "interrupt";
			t: number;
			diagnosis: string;
			patch: string;
			attempt: number;
	  }
	| { kind: "approve"; t: number }
	| { kind: "done"; t: number; outcome: string }
	| { kind: "grade"; t: number; grade: Grade };

export interface CaseView {
	id: string;
	pr: number;
	prUrl: string;
	repo: string;
	model: string;
	generatedOn: string;
	recordedOn: string;
	prDiff: string;
	hiddenTests: string[];
	functions: Fn[];
	toolFindings: Finding[]; // ruff + bandit, changed lines only
	findings: Finding[]; // after aggregate: deduped, ranked, in-function only
	dropped: number;
	calls: LlmCall[];
	testResult: string | null;
	testSeconds: number | null; // real: the sandbox really ran
	toolSeconds: { static_check: number; security_scan: number };
	outcome: string;
	row: Row;
	events: ReplayEvent[];
}

// ---------- raw trace (only the fields slim() reads) ----------
type Raw = Record<string, unknown>;
interface RawEvent {
	event: string;
	t: number;
	data: Raw & Raw[];
}
export interface RawTrace {
	case: string;
	pr: number;
	pr_url: string;
	repo: string;
	model: string;
	recorded_on: string;
	pr_diff: string;
	hidden_tests: string[];
	llm_calls: LlmCall[];
	row: Omit<Row, "pr" | "usage" | "calls">;
	usage: Row["usage"];
	events: RawEvent[];
}

const isNode = (n: unknown): n is NodeName => NODES.includes(n as NodeName);

export function slim(raw: RawTrace): CaseView {
	const events: ReplayEvent[] = [];
	const results: Partial<Record<NodeName, Raw>> = {};
	const starts: Partial<Record<NodeName, number>> = {};
	const labels = new Map<string, string>(); // task id → function name: task_end carries no input
	const seconds: Partial<Record<NodeName, number>> = {};
	let outcome = "";

	for (const { event, t, data } of raw.events) {
		if ((event === "task_start" || event === "task_end") && isNode(data.name)) {
			const node = data.name;
			const fn = (data.input as Raw | undefined)?.fn as Fn | undefined;
			if (node === "logic_review" && fn) labels.set(String(data.id), fn.name);
			const label = labels.get(String(data.id));
			if (event === "task_start") {
				starts[node] = t;
				events.push({ kind: "start", t, node, label });
			} else {
				if (data.result && Object.keys(data.result).length)
					results[node] = data.result as Raw;
				seconds[node] = t - (starts[node] ?? t);
				events.push({ kind: "end", t, node, label });
			}
		} else if (event === "custom" && isNode(data.node)) {
			events.push({ kind: "log", t, node: data.node, msg: String(data.msg) });
		} else if (event === "interrupt") {
			const v = data[0].value as Raw;
			events.push({
				kind: "interrupt",
				t,
				diagnosis: String(v.diagnosis),
				patch: String(v.patch),
				attempt: Number(v.attempt),
			});
		} else if (event === "approve") {
			events.push({ kind: "approve", t });
		} else if (event === "end") {
			outcome = String(data.outcome ?? "");
			events.push({ kind: "done", t, outcome });
		} else if (event === "grade") {
			const grade: Grade = {
				hiddenTests: data.hidden_tests as unknown as string[],
				hiddenGreen: Boolean(data.hidden_green),
				fullSuiteGreen: Boolean(data.full_suite_green),
				output: String(data.output),
			};
			events.push({ kind: "grade", t, grade });
		}
	}

	const fns = (
		(results.parse_ast?.functions as (Fn & { source?: string })[]) ?? []
	).map(({ file, name, start, end, changed }) => ({
		file,
		name,
		start,
		end,
		changed,
	}));
	const tools = [results.static_check, results.security_scan].flatMap(
		(r) => (r?.findings as Finding[]) ?? [],
	);
	const test = results.apply_and_test;
	const round = (s?: number) => Math.round((s ?? 0) * 100) / 100;

	return {
		id: raw.case,
		pr: raw.pr,
		prUrl: raw.pr_url,
		repo: raw.repo,
		model: raw.model,
		generatedOn: raw.llm_calls[0]?.generated_on ?? raw.recorded_on,
		recordedOn: raw.recorded_on,
		prDiff: raw.pr_diff,
		hiddenTests: raw.hidden_tests,
		functions: fns,
		toolFindings: tools,
		findings: (results.aggregate?.ranked as Finding[]) ?? [],
		dropped: Number(results.aggregate?.dropped ?? 0),
		calls: raw.llm_calls,
		testResult: test ? String(test.test_result) : null,
		testSeconds: test ? round(seconds.apply_and_test) : null,
		toolSeconds: {
			static_check: round(seconds.static_check),
			security_scan: round(seconds.security_scan),
		},
		outcome,
		row: {
			...raw.row,
			pr: raw.pr,
			usage: raw.usage,
			calls: raw.llm_calls.length,
		},
		events,
	};
}

// ---------- replay state at a cursor ----------
export type NodeStatus = "idle" | "running" | "done" | "waiting" | "skipped";

export interface ViewState {
	status: Record<NodeName, NodeStatus>;
	reviews: { started: number; done: number };
	ended: Set<NodeName>;
	proposal: { diagnosis: string; patch: string; attempt: number } | null;
	waiting: boolean; // paused at human_approval: the replay needs your click
	approved: boolean;
	outcome: string | null;
	grade: Grade | null;
	logs: { node: NodeName; msg: string }[];
	edges: Set<string>; // "from->to" actually taken, not just "both ends ran"
}

export function fold(events: ReplayEvent[], cursor: number): ViewState {
	const status = Object.fromEntries(NODES.map((n) => [n, "idle"])) as Record<
		NodeName,
		NodeStatus
	>;
	const s: ViewState = {
		status,
		reviews: { started: 0, done: 0 },
		ended: new Set(),
		proposal: null,
		waiting: false,
		approved: false,
		outcome: null,
		grade: null,
		logs: [],
		edges: new Set(),
	};
	// A node started right after a batch of ends was triggered by that batch (parallel starts share one).
	let recentEnds: NodeName[] = [];
	let startedSinceEnd = false;
	for (const e of events.slice(0, cursor)) {
		switch (e.kind) {
			case "start":
				for (const from of recentEnds)
					if (from !== e.node) s.edges.add(`${from}->${e.node}`);
				startedSinceEnd = true;
				if (e.node === "logic_review") s.reviews.started++;
				status[e.node] = "running";
				break;
			case "end":
				if (startedSinceEnd) recentEnds = [];
				startedSinceEnd = false;
				recentEnds.push(e.node);
				if (e.node === "logic_review") {
					s.reviews.done++;
					status.logic_review =
						s.reviews.done === s.reviews.started ? "done" : "running";
				} else if (!(e.node === "human_approval" && s.waiting)) {
					// the interrupted first pass of human_approval "ends" too: it is still waiting
					status[e.node] = "done";
				}
				if (status[e.node] === "done") s.ended.add(e.node);
				break;
			case "log":
				s.logs.push({ node: e.node, msg: e.msg });
				break;
			case "interrupt":
				s.proposal = {
					diagnosis: e.diagnosis,
					patch: e.patch,
					attempt: e.attempt,
				};
				s.waiting = true;
				status.human_approval = "waiting";
				break;
			case "approve":
				s.waiting = false;
				s.approved = true;
				break;
			case "done":
				s.outcome = e.outcome;
				for (const n of NODES) if (status[n] === "idle") status[n] = "skipped";
				break;
			case "grade":
				s.grade = e.grade;
				break;
		}
	}
	return s;
}

export const cost = (u: { input_tokens: number; output_tokens: number }) =>
	(u.input_tokens * PRICE.input + u.output_tokens * PRICE.output) / 1e6;
