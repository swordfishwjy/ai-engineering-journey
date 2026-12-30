import type { ReactNode } from "react";

import { EvalTable } from "@/components/EvalTable";
import { Journey } from "@/components/Journey";
import { Outline } from "@/components/Outline";
import { ReplayPlayer } from "@/components/ReplayPlayer";
import pr1270 from "@/data/traces/pr1270.json";
import pr1309 from "@/data/traces/pr1309.json";
import pr1311 from "@/data/traces/pr1311.json";
import pr1345 from "@/data/traces/pr1345.json";
import summary from "@/data/traces/summary.json";
import { slim, type RawTrace, type Row } from "@/lib/trace";

// Runs at build time: the browser gets the slimmed replay model, not the raw 40-70 KB traces.
const cases = [pr1311, pr1309, pr1345, pr1270].map((t) =>
	slim(t as unknown as RawTrace),
);
const rows = summary.rows as Row[];
const REPO_URL = "https://github.com/swordfishwjy/ai-engineering-journey";

function Section({
	id,
	title,
	kicker,
	children,
}: {
	id: string;
	title: string;
	kicker?: string;
	children: ReactNode;
}) {
	return (
		<section id={id} className="mx-auto w-full max-w-6xl px-5 py-12">
			{kicker && (
				<p className="mb-1 text-xs font-semibold tracking-wide text-blue-700 uppercase">
					{kicker}
				</p>
			)}
			<h2 className="mb-6 text-2xl font-bold tracking-tight text-slate-900">
				{title}
			</h2>
			{children}
		</section>
	);
}

const STEPS = [
	{
		n: "1",
		title: "Deterministic first",
		body: "git diff → Python ast maps every changed line to its enclosing function → ruff and bandit run on the changed lines only. Cheap, exact, and no model involved.",
		color: "border-slate-400",
	},
	{
		n: "2",
		title: "LLM judgment, per function",
		body: "One Claude call per changed function, all in parallel (LangGraph Send). Structured output: each finding cites a line; a blocking one must also name an input that breaks it. Findings outside the function are dropped.",
		color: "border-violet-500",
	},
	{
		n: "3",
		title: "Human approval",
		body: "For blocking findings Claude proposes str_replace edits, dry-run checked against the files. The graph pauses with interrupt(); state is checkpointed in Postgres, so a pending approval survives a server restart.",
		color: "border-amber-500",
	},
	{
		n: "4",
		title: "Verify in a sandbox",
		body: "The approved patch goes on a fresh copy, and the repo's tests run in Docker with no network. If they fail, the output goes back to Claude for a revised fix, which you approve again (at most 2 test runs).",
		color: "border-cyan-600",
	},
];

export default function Home() {
	const generated = cases[0].generatedOn;
	const recorded = cases[0].recordedOn;
	return (
		<main className="flex flex-1 bg-slate-50 text-slate-900">
			<Outline />
			<div className="min-w-0 flex-1">
				{/* hero */}
				<header id="overview" className="border-b border-slate-200 bg-white">
					<div className="mx-auto max-w-6xl px-5 pt-14 pb-10">
						<p className="mb-2 font-mono text-sm text-slate-500">
							LangGraph · Claude API · Docker · FastAPI · Postgres
						</p>
						<h1 className="flex items-center gap-3 text-4xl font-bold tracking-tight text-slate-900 sm:text-5xl">
							{/* eslint-disable-next-line @next/next/no-img-element -- static SVG, nothing to optimize */}
							<img src="/icon.svg" alt="" className="size-10 sm:size-12" />
							Code Review Agent
						</h1>
						<p className="mt-4 max-w-3xl text-lg leading-8 text-slate-700">
							Reviews a pull request, proposes a fix for the bugs it finds,
							waits for a human to approve, then proves the fix by running the
							repository&apos;s tests in a locked-down Docker sandbox.
						</p>
						<div className="mt-6 max-w-3xl rounded-lg border border-amber-300 bg-amber-50 p-4 text-sm leading-6 text-amber-950">
							<p className="font-semibold">Demo mode: no live API calls.</p>
							<p>
								This page replays recorded runs. Every finding, diagnosis and
								patch you see is a <b>real response</b> from{" "}
								<code>{cases[0].model}</code>, generated on {generated} during
								the evaluation, replayed from a cache so this demo costs nothing
								to run. The static checks, sandbox test runs and grader results
								are real outputs too, recorded on {recorded}. Only the replay
								pacing of model calls is simulated.
							</p>
						</div>
						<div className="mt-6 flex flex-wrap gap-3 text-sm">
							<a
								href="#demo"
								className="rounded-md bg-slate-900 px-4 py-2 font-semibold text-white hover:bg-slate-700"
							>
								▶ Try the replay
							</a>
							<a
								href={REPO_URL}
								target="_blank"
								rel="noreferrer"
								className="rounded-md border border-slate-300 bg-white px-4 py-2 font-semibold text-slate-800 hover:border-slate-500"
							>
								Source on GitHub
							</a>
						</div>
					</div>
				</header>

				<Section id="how" kicker="Concept" title="How it works, in four steps">
					<div className="grid gap-4 md:grid-cols-2 lg:grid-cols-4">
						{STEPS.map((s) => (
							<article
								key={s.n}
								className={`rounded-lg border-t-4 ${s.color} bg-white p-5 shadow-sm`}
							>
								<p className="text-3xl font-bold text-slate-300">{s.n}</p>
								<h3 className="mt-1 mb-2 font-semibold text-slate-900">
									{s.title}
								</h3>
								<p className="text-sm leading-6 text-slate-700">{s.body}</p>
							</article>
						))}
					</div>
					<p className="mt-6 max-w-4xl text-sm leading-6 text-slate-600">
						<b>Why a workflow graph, not a free-roaming agent:</b> the review
						path is known in advance, so code chooses the path and the model is
						used only where judgment is needed (is this a bug? what is the
						fix?). In the eval that was 1–3 Claude calls per PR: one per changed
						function, plus one per fix proposal. It also makes every step
						inspectable and gives a natural place for a human checkpoint.
					</p>
				</Section>

				<Section
					id="demo"
					kicker="Interactive replay"
					title="Watch it review a real pull request"
				>
					<p className="mb-5 max-w-4xl text-sm leading-6 text-slate-700">
						Each case is a merged bug-fix PR from{" "}
						<a
							href={`https://github.com/${cases[0].repo}`}
							className="underline"
							target="_blank"
							rel="noreferrer"
						>
							{cases[0].repo}
						</a>
						, run in reverse: the agent reviews a change that{" "}
						<i>re-introduces</i> the bug, without being told. Press{" "}
						<b>Run review</b>; the graph lights up as each node runs, and the
						replay stops at the approval step for you.
					</p>
					<ReplayPlayer cases={cases} />
				</Section>

				<Section
					id="eval"
					kicker="Evaluation"
					title="Does it actually fix bugs? Reverse-the-fix on real PRs"
				>
					<ol className="mb-6 grid max-w-5xl gap-3 text-sm leading-6 text-slate-700 md:grid-cols-3">
						<li className="rounded-lg bg-white p-4 shadow-sm">
							<b>1. Take a merged fix.</b> Its first parent still has the bug;
							its regression test <i>T</i> doesn&apos;t exist there yet.
						</li>
						<li className="rounded-lg bg-white p-4 shadow-sm">
							<b>2. Review the reverse diff.</b> The agent reviews and fixes the
							bug checkout. It never sees <i>T</i> or the PR title.
						</li>
						<li className="rounded-lg bg-white p-4 shadow-sm">
							<b>3. Grade with the hidden test.</b> Agent&apos;s edits + the fix
							PR&apos;s test files → sandbox → is <i>T</i> green?
						</li>
					</ol>
					<EvalTable rows={rows} repo={cases[0].repo} />
					<p className="mt-4 max-w-4xl text-sm leading-6 text-slate-600">
						4 cases is a smoke test, not a benchmark. The miss (#1270) is
						instructive twice over. The PR deletes a validation check; the model
						described exactly that bug with a reproducing call, but rated it{" "}
						<i>warning</i>, so the graph never proposed a fix. And it cited line
						4964, where the bug bites, while a pure deletion leaves no added
						line to anchor on, so the grader&apos;s &quot;within 3 lines of a
						changed line&quot; rule scored it as not flagged. Next steps:
						calibrate severity (&quot;if you can name a breaking input,
						it&apos;s blocking&quot;), anchor deletions in the grader, and
						re-measure on more cases.
					</p>
				</Section>

				<Section
					id="architecture"
					kicker="Design"
					title="What runs where, and why"
				>
					<div className="grid gap-4 md:grid-cols-3">
						<article className="rounded-lg border-t-4 border-slate-400 bg-white p-5 shadow-sm">
							<h3 className="mb-2 font-semibold">Host (trusted code only)</h3>
							<p className="text-sm leading-6 text-slate-700">
								git, ast, ruff, bandit, the LangGraph runtime, FastAPI + SSE UI.
								It parses the PR&apos;s code but never executes it.
							</p>
						</article>
						<article className="rounded-lg border-t-4 border-violet-500 bg-white p-5 shadow-sm">
							<h3 className="mb-2 font-semibold">
								Claude API (data in, data out)
							</h3>
							<p className="text-sm leading-6 text-slate-700">
								The model has no tools. It returns structured JSON that our code
								validates: line numbers are checked against the function, edits
								are dry-run before anyone sees them.
							</p>
						</article>
						<article className="rounded-lg border-t-4 border-cyan-600 bg-white p-5 shadow-sm">
							<h3 className="mb-2 font-semibold">
								Docker sandbox (untrusted code)
							</h3>
							<p className="text-sm leading-6 text-slate-700">
								The only place the repo&apos;s code runs: no network, read-only
								filesystem, capabilities dropped, non-root, memory and process
								caps, killed on timeout.
							</p>
						</article>
					</div>
					<ul className="mt-6 max-w-4xl list-disc space-y-1 pl-5 text-sm leading-6 text-slate-700">
						<li>
							<b>Prompt injection:</b> code, comments and diffs are wrapped as
							data; the worst a malicious PR can do is produce a bad finding or
							a bad patch, and a bad patch still needs human approval and
							passing tests.
						</li>
						<li>
							<b>Durability:</b> LangGraph checkpoints in Postgres; a run
							waiting for approval resumes after a restart.
						</li>
						<li>
							<b>Limits:</b> Python only; context is one function at a time (no
							cross-file reasoning); severity calibration is the known weak
							spot.
						</li>
					</ul>
				</Section>

				<Section
					id="journey"
					kicker="How it was built"
					title="Four weeks, each one a layer of this agent"
				>
					<Journey />
				</Section>

				<footer className="border-t border-slate-200 bg-white">
					<div className="mx-auto max-w-6xl px-5 py-6 text-xs leading-5 text-slate-500">
						PRs and code shown are from{" "}
						<a
							href={`https://github.com/${cases[0].repo}`}
							className="underline"
							target="_blank"
							rel="noreferrer"
						>
							more-itertools
						</a>{" "}
						(MIT license). Model outputs: {cases[0].model}, replayed. Token
						costs at Haiku 5.5 list price ($0.10 / $0.50 per million input /
						output tokens, Nov 2026).
					</div>
				</footer>
			</div>
		</main>
	);
}
