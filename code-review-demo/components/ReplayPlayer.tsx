"use client";

import { useEffect, useMemo, useState, type ReactNode } from "react";

import { DiffView } from "@/components/DiffView";
import { FindingsPanel } from "@/components/FindingsPanel";
import { WorkflowGraph } from "@/components/WorkflowGraph";
import { cost, fold, type CaseView, type ReplayEvent } from "@/lib/trace";

// Replay pacing (ms). LLM answers come from the recording, so their timing is illustrative;
// sandbox and tool durations are shown as measured.
function delay(events: ReplayEvent[], i: number): number {
	const e = events[i];
	const gap = i > 0 ? (e.t - events[i - 1].t) * 1000 : 0;
	switch (e.kind) {
		case "end":
			if (e.node === "logic_review" || e.node === "propose_fix") return 1400;
			if (e.node === "apply_and_test")
				return Math.min(Math.max(gap, 800), 3000);
			return 350;
		case "grade":
			return 1500;
		default:
			return 350;
	}
}

function Card({
	title,
	step,
	children,
}: {
	title: string;
	step: string;
	children: ReactNode;
}) {
	return (
		<section className="rounded-lg border border-slate-200 bg-white p-4 shadow-sm">
			<h4 className="mb-2 flex items-baseline gap-2 text-sm font-semibold text-slate-900">
				<code className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-xs text-slate-600">
					{step}
				</code>
				{title}
			</h4>
			{children}
		</section>
	);
}

const fmtTokens = (n: number) => n.toLocaleString("en-US");

export function ReplayPlayer({ cases }: { cases: CaseView[] }) {
	const [idx, setIdx] = useState(0);
	const [cursor, setCursor] = useState(0);
	const [playing, setPlaying] = useState(false);
	const [speed, setSpeed] = useState(1);

	const c = cases[idx];
	const { events } = c;
	const view = useMemo(() => fold(events, cursor), [events, cursor]);
	const finished = cursor >= events.length;
	const blocked = view.waiting && events[cursor]?.kind === "approve"; // only a click moves past approval

	useEffect(() => {
		if (!playing || blocked || finished) return;
		const id = setTimeout(
			() => setCursor((x) => x + 1),
			delay(events, cursor) / speed,
		);
		return () => clearTimeout(id);
	}, [playing, blocked, finished, cursor, events, speed]);

	const pick = (i: number) => {
		setIdx(i);
		setCursor(0);
		setPlaying(false);
	};
	const restart = () => {
		setCursor(0);
		setPlaying(true);
	};

	const fnCalls = (name: string) =>
		c.calls.find((k) => k.kind === "review" && k.function === name);
	const fixCalls = c.calls.filter((k) => k.kind === "fix");
	const started = new Set(
		events
			.slice(0, cursor)
			.flatMap((e) => (e.kind === "start" && e.label ? [e.label] : [])),
	);
	const reviewed = new Set(
		events
			.slice(0, cursor)
			.flatMap((e) =>
				e.kind === "end" && e.node === "logic_review" && e.label
					? [e.label]
					: [],
			),
	);
	const usage = c.row.usage;

	return (
		<div>
			{/* case picker + controls */}
			<div className="mb-4 flex flex-wrap items-center gap-2">
				{cases.map((k, i) => (
					<button
						key={k.id}
						onClick={() => pick(i)}
						className={`rounded-md border px-3 py-1.5 text-sm font-medium transition ${
							i === idx
								? "border-slate-900 bg-slate-900 text-white"
								: "border-slate-300 bg-white text-slate-700 hover:border-slate-500"
						}`}
					>
						PR #{k.pr}
					</button>
				))}
				<span className="mx-2 h-6 w-px bg-slate-300" />
				{finished ? (
					<button
						onClick={restart}
						className="rounded-md bg-blue-600 px-4 py-1.5 text-sm font-semibold text-white hover:bg-blue-700"
					>
						↻ Replay
					</button>
				) : (
					<button
						onClick={() => setPlaying((p) => !p)}
						disabled={blocked}
						className="rounded-md bg-blue-600 px-4 py-1.5 text-sm font-semibold text-white hover:bg-blue-700 disabled:opacity-40"
					>
						{playing ? "❚❚ Pause" : cursor === 0 ? "▶ Run review" : "▶ Resume"}
					</button>
				)}
				<button
					onClick={() => setCursor((x) => x + 1)}
					disabled={finished || blocked}
					className="rounded-md border border-slate-300 bg-white px-3 py-1.5 text-sm text-slate-700 disabled:opacity-40"
				>
					Step
				</button>
				<button
					onClick={() => setSpeed((s) => (s === 1 ? 3 : 1))}
					className="rounded-md border border-slate-300 bg-white px-3 py-1.5 text-sm text-slate-700"
					aria-label="toggle replay speed"
				>
					{speed}× speed
				</button>
				<span className="ml-auto text-xs text-slate-500">
					event {Math.min(cursor, events.length)}/{events.length}
				</span>
			</div>

			<div className="grid gap-6 lg:grid-cols-[minmax(0,5fr)_minmax(0,6fr)]">
				{/* left: the graph */}
				<div className="lg:sticky lg:top-4 lg:self-start">
					<div className="rounded-lg border border-slate-200 bg-white p-3 shadow-sm">
						<WorkflowGraph
							status={view.status}
							reviews={view.reviews}
							edges={view.edges}
						/>
					</div>
					{/* column-reverse around ONE child: normal reading order, scroll pinned to the newest line */}
					<div className="mt-3 flex max-h-40 flex-col-reverse overflow-auto rounded-lg bg-slate-900 p-3 font-mono text-[11px] leading-5 text-slate-300">
						<ol>
							{events.slice(0, cursor).flatMap((e, i) =>
								e.kind === "start" ? (
									<li key={i}>
										<span className="text-slate-500">▸</span> {e.node}
										{e.label ? ` (${e.label})` : ""}
									</li>
								) : e.kind === "log" ? (
									<li key={i} className="text-sky-300">
										&nbsp;&nbsp;{e.msg}
									</li>
								) : e.kind === "interrupt" ? (
									<li key={i} className="text-amber-300">
										&nbsp;&nbsp;interrupt(): waiting for a human…
									</li>
								) : e.kind === "approve" ? (
									<li key={i} className="text-amber-300">
										&nbsp;&nbsp;Command(resume={"{approve: true}"})
									</li>
								) : e.kind === "done" ? (
									<li key={i} className="text-green-300">
										■ {e.outcome}
									</li>
								) : (
									[]
								),
							)}
							{cursor === 0 && (
								<li className="text-slate-500">press ▶ Run review</li>
							)}
						</ol>
					</div>
				</div>

				{/* right: what each step produced */}
				<div className="space-y-4">
					<Card
						step="input"
						title={`PR under review: re-introduces the bug fixed by #${c.pr}`}
					>
						<p className="mb-2 text-xs text-slate-600">
							The agent gets only this diff: no title, no description, no hint.
							The test that{" "}
							<a
								href={c.prUrl}
								className="underline"
								target="_blank"
								rel="noreferrer"
							>
								the real fix
							</a>{" "}
							added is hidden from it.
						</p>
						<details open={cursor === 0}>
							<summary className="cursor-pointer text-xs text-slate-500">
								show diff
							</summary>
							<div className="mt-2">
								<DiffView diff={c.prDiff} maxHeight="16rem" />
							</div>
						</details>
					</Card>

					{view.ended.has("parse_ast") && (
						<Card
							step="parse_ast"
							title="Changed lines mapped to functions (Python ast)"
						>
							<ul className="space-y-1 font-mono text-xs text-slate-700">
								{c.functions.map((f) => (
									<li key={f.name}>
										{f.name}{" "}
										<span className="text-slate-500">
											{f.file}:{f.start}–{f.end} · changed{" "}
											{f.changed.join(", ")}
										</span>
									</li>
								))}
							</ul>
						</Card>
					)}

					{view.ended.has("triage") && (
						<Card
							step="static_check ∥ security_scan"
							title="Deterministic tools first, changed lines only"
						>
							<p className="text-sm text-slate-700">
								ruff: {c.toolSeconds.static_check}s · bandit:{" "}
								{c.toolSeconds.security_scan}s (measured) →{" "}
								<b>{c.toolFindings.length}</b> finding(s) on the changed lines.
								Results are passed to each LLM review as context.
							</p>
						</Card>
					)}

					{view.reviews.started > 0 && (
						<Card
							step="logic_review × N"
							title="Claude reviews each changed function, in parallel"
						>
							<ul className="space-y-1 text-sm">
								{c.functions
									.filter((f) => started.has(f.name))
									.map((f) => {
										const k = fnCalls(f.name);
										return (
											<li
												key={f.name}
												className="flex flex-wrap items-baseline gap-2"
											>
												<code className="font-mono text-xs">{f.name}</code>
												{reviewed.has(f.name) ? (
													<span className="text-xs text-slate-500">
														✓ structured output ·{" "}
														{k &&
															`${fmtTokens(k.input_tokens)} in / ${fmtTokens(k.output_tokens)} out tokens`}
													</span>
												) : (
													<span className="animate-pulse text-xs text-violet-600">
														calling claude-haiku-5-5…
													</span>
												)}
											</li>
										);
									})}
							</ul>
						</Card>
					)}

					{view.ended.has("aggregate") && (
						<Card
							step="aggregate"
							title="Findings: deduped, ranked, every one cites a line"
						>
							<FindingsPanel findings={c.findings} dropped={c.dropped} />
							{!c.findings.some((f) => f.severity === "blocking") && (
								<p className="mt-3 rounded-md bg-amber-50 p-3 text-xs leading-5 text-amber-900">
									Honest miss: the PR deletes a <code>max_count &lt;= 0</code>{" "}
									check, and the message above describes exactly that bug with a
									reproducing call, but rates it <b>warning</b>. Only{" "}
									<b>blocking</b> findings trigger a fix, so the graph went
									straight to <code>report</code>. A severity-calibration
									problem, not a detection problem.
								</p>
							)}
						</Card>
					)}

					{view.proposal && (
						<Card
							step="propose_fix → human_approval"
							title={`Proposed fix v${view.proposal.attempt}: waiting for you`}
						>
							<p className="mb-2 text-sm leading-6 text-slate-800">
								<span className="font-semibold">Diagnosis: </span>
								{view.proposal.diagnosis}
							</p>
							<DiffView diff={view.proposal.patch} maxHeight="14rem" />
							{fixCalls.length > 0 && (
								<p className="mt-2 text-xs text-slate-500">
									Edits are str_replace pairs, dry-run checked against the files
									before you see them ·{" "}
									{fixCalls
										.map(
											(k) =>
												`${fmtTokens(k.input_tokens)} in / ${fmtTokens(k.output_tokens)} out tokens`,
										)
										.join(", ")}
								</p>
							)}
							<div className="mt-3 flex flex-wrap items-center gap-2">
								{view.approved ? (
									<span className="text-sm font-semibold text-green-700">
										✓ Approved: graph resumed from its checkpoint
									</span>
								) : (
									<>
										<button
											onClick={() => {
												setCursor((x) => x + 1);
												setPlaying(true);
											}}
											disabled={!blocked}
											className="rounded-md bg-green-600 px-4 py-1.5 text-sm font-semibold text-white hover:bg-green-700 disabled:opacity-40"
										>
											Approve
										</button>
										<button
											disabled
											title="Not recorded. In the live app, feedback loops back to propose_fix."
											className="cursor-not-allowed rounded-md border border-slate-300 px-4 py-1.5 text-sm text-slate-400"
										>
											Reject with feedback
										</button>
										<span className="text-xs text-slate-500">
											Reject isn&apos;t recorded here; in the live app it sends
											your feedback back to propose_fix.
										</span>
									</>
								)}
							</div>
						</Card>
					)}

					{view.ended.has("apply_and_test") && (
						<Card
							step="apply_and_test"
							title="Patch applied to a fresh copy, repo tests run in Docker"
						>
							<p className="text-sm text-slate-700">
								pytest:{" "}
								<b
									className={
										c.testResult === "pass" ? "text-green-700" : "text-red-700"
									}
								>
									{c.testResult}
								</b>{" "}
								in {c.testSeconds}s (measured). Container:{" "}
								<code className="text-xs">--network none</code>, read-only root
								and repo mount, all capabilities dropped, non-root, 512 MB / 256
								processes.
							</p>
						</Card>
					)}

					{view.outcome !== null && (
						<Card step="report" title={view.outcome}>
							<p className="text-sm text-slate-700">
								{c.calls.length} Claude call(s) ·{" "}
								{fmtTokens(usage.input_tokens)} in /{" "}
								{fmtTokens(usage.output_tokens)} out tokens · ≈ $
								{cost(usage).toFixed(4)} at Haiku 5.5 list price.
							</p>
							{!view.grade && c.row["hidden T"] === "✘" && (
								<p className="mt-2 text-xs text-slate-500">
									No patch, so the grader had nothing to test.
								</p>
							)}
						</Card>
					)}

					{view.grade && (
						<Card
							step="grader (eval only)"
							title="Did the fix actually fix the bug?"
						>
							<p className="text-sm leading-6 text-slate-700">
								The grader adds the regression test from the real fix PR, which
								the agent never saw:{" "}
								{view.grade.hiddenTests.map((t) => (
									<code
										key={t}
										className="mx-0.5 rounded bg-slate-100 px-1 font-mono text-xs"
									>
										{t}
									</code>
								))}
								.
							</p>
							<p className="mt-2 text-lg font-semibold">
								{view.grade.hiddenGreen ? (
									<span className="text-green-700">✔ hidden test passes</span>
								) : (
									<span className="text-red-700">✘ hidden test fails</span>
								)}
								<span className="ml-3 text-sm font-normal text-slate-600">
									full suite {view.grade.fullSuiteGreen ? "green" : "red"}
								</span>
							</p>
							<p className="mt-2 rounded bg-slate-900 px-3 py-2 font-mono text-xs text-green-300">
								$ pytest → {view.grade.output.trim().split("\n").at(-1)}
							</p>
						</Card>
					)}
				</div>
			</div>
		</div>
	);
}
