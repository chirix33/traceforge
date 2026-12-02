"""Stage 1 evaluation: read each bundle "as unknown" with the ingestion agent, score the reading
against the bundle's hand-written adapter, and print the paper's table (design §3).

    python scripts/eval_stage1.py run --out DIR --llm openai --tier shapes --condition blind [--bundles ...] [--repeats N]
                                      [--variant original|r1|r2|r3]
    python scripts/eval_stage1.py run --out DIR --llm qwen --tier local --condition context
    python scripts/eval_stage1.py ceiling --out DIR   # the hand-written plans: what the language itself can do
    python scripts/eval_stage1.py table --out DIR [--detail]

``--out`` is required: every evaluation goes into its own folder, and a folder holding receipts made by
other TraceForge code is refused (one frozen version for every reported number). Runs are stored once
in <out>/<condition>/<bundle>/<llm>-<tier>-<variant>-r<k>.json (the proposal receipt) with a
.score.json beside it, and are skipped when present, so a run command can be repeated to resume. Blind
runs see no dataset name or description; context runs get the data owners' own text
(runs/stage1-experiments/contexts/), still without the name.

LLMs (``LLMS``): openai (gpt-5.6-sol, effort low), qwen and qwenthink (qwen3.6-27b on the local vLLM
server, thinking off / on: the same-model control), gemma (gemma4:31b-cloud on Ollama Cloud, thinking
on). Each has its default number of repeats and its own consent string. OpenAI spend is summed from
the receipts in <out> and a run is refused when its worst case would exceed the budget left
(``--budget-usd``, default the approved $100). Ollama Cloud has no per-token price; its plan's limits apply.

Prompt variants (``--variant``) are the rewordings in ``stage1_prompt_variants.py``; they run only
once that file's STATUS is "approved" (``--allow-draft-variants`` for a smoke test).

A file <run>.repaired.json beside a run is the plan after a Gate 1 repair (design Q7: the
assistant acts as the person, the user spot-checks); the table counts its edited elements and
scores the repaired reading.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from traceforge import __version__, code_sha256, code_stamp  # noqa: E402
from traceforge.adapters import get_adapter  # noqa: E402
from traceforge.capability.report import CHECKER_VERSION, NotReadyForGate2  # noqa: E402
from traceforge.config import load_env  # noqa: E402
from traceforge.describe import LLMError  # noqa: E402
from traceforge.ingest import MappingEdits, bundled_plan, load_bundle  # noqa: E402
from traceforge.ingest.agent import INSTRUCTIONS, ReadingOptions, ReadingProposal, cost_bound, propose  # noqa: E402
from traceforge.ingest.plan import PLAN_VERSION, ReadingPlan, edited_elements  # noqa: E402
from traceforge.ingest.plan_reader import READER_VERSION, execute  # noqa: E402
from traceforge.ingest.plan_score import compare  # noqa: E402

BUNDLES = ["chronocti-eval", "simphysqa-examples", "simphysqa-spq02-pairs", "simphysqa-robotic_arm-test_id",
           "simglucose-t1d", "h2-sim-events"]
CONTEXTS = {
    "chronocti-eval": "chronocti-readme.md",
    "simphysqa-examples": "simphysqa-abstract.txt",
    "simphysqa-spq02-pairs": "simphysqa-abstract.txt",
    "simphysqa-robotic_arm-test_id": "simphysqa-abstract.txt",
    "simglucose-t1d": "simglucose-context.txt",  # from datasets/simglucose-gen/stage1-context.txt
    "h2-sim-events": "h2sim-context.txt",  # from h2sim/stage1-context.txt
}
OPENAI_CONSENT = "aashraf (in chat 2026-11-22: evaluation may use OpenAI up to a further $100, total $116.39 including the $16.39 already spent)"
OLLAMA_CONSENT = "aashraf (in chat 2026-11-22: evaluation may send bundle data to Ollama Cloud in the same views as OpenAI: shapes and samples)"
# name -> (ReadingOptions fields, default repeats, consent string or None for a model on this computer).
# Names have no hyphen: run files are named <llm>-<tier>-<variant>-r<k>.
LLMS: dict[str, tuple[dict, int, str | None]] = {
    "openai": (dict(provider="openai", model="gpt-5.6-sol", effort="low"), 3, OPENAI_CONSENT),
    # the same-model control: identical settings but the thinking switch. The reply limit counts the
    # reasoning too, so both get 12,000 tokens (the 6,000 default could cut a thinking reply off)
    "qwen": (dict(provider="local", model="qwen3.6-27b", base_url="http://localhost:8000", thinking=False, timeout_s=1800, max_tokens=12000), 1, None),
    "qwenthink": (dict(provider="local", model="qwen3.6-27b", base_url="http://localhost:8000", thinking=True, timeout_s=1800, max_tokens=12000), 1, None),
    "gemma": (dict(provider="ollama", model="gemma4:31b-cloud", thinking=True, timeout_s=900), 1, OLLAMA_CONSENT),
}
CONTEXT_DIR = ROOT / "runs" / "stage1-experiments" / "contexts"
PLANS = ROOT / "tests" / "fixtures" / "plans"
BUNDLE_DIR = ROOT / "bundles"
OLD_OUT = ROOT / "runs" / "stage1-eval"  # the 2026-11-21 evaluation, made by earlier code: never written to


def versions() -> dict:
    """What made and scored a run: stamped in every score file."""
    return {"traceforge": __version__, "code_sha256": code_sha256(), "plan_language": PLAN_VERSION, "reader": READER_VERSION,
            "checker": CHECKER_VERSION}


def _bundle(name: str, bundles: Path = BUNDLE_DIR):
    b = load_bundle(bundles / name)
    if b.manifest.adapter and b.manifest.adapter.startswith("plan:"):  # a bundle read by its own plan (test fixtures)
        gold = execute(b, bundled_plan(b))
    else:
        gold = get_adapter(b.manifest.adapter).map(b, MappingEdits())
    b.manifest.adapter = None  # read as unknown
    b.manifest.description = None  # our own one-line descriptions leak the adapters (D14 safeguard 3)
    b.plan_text = None
    return b, gold


def receipts(out: Path):
    for f in sorted(out.glob("*/*/*.json")):
        if f.name.endswith((".score.json", ".repaired.json")):
            continue
        yield f, ReadingProposal.model_validate_json(f.read_text(encoding="utf-8"))


def spent(out: Path) -> float:
    """OpenAI spend of every receipt in this evaluation's folder."""
    return sum(p.usage.usd or 0.0 for _, p in receipts(out) if p.options.provider == "openai")


def check_out(out: Path) -> None:
    """Refuse the old evaluation's folder, and any folder holding receipts made by other code."""
    if out.resolve() == OLD_OUT.resolve():
        raise SystemExit(f"refused: {OLD_OUT} holds the 2026-11-21 evaluation made by earlier code; give a fresh --out")
    other = sorted({p.code_sha256 or "before 1.0.0" for _, p in receipts(out)} - {code_sha256()})
    if other:
        raise SystemExit(f"refused: {out} holds receipts made by other TraceForge code ({', '.join(o[:12] for o in other)}); "
                         f"this is {code_stamp()}. Use a fresh --out")


def score(b, gold, plan: ReadingPlan) -> dict:
    """The comparison, or ``{"unscorable": why}`` when the plan's reading has structural errors
    (no capability report can be built, so it earns no verdicts: 0/5)."""
    t = time.perf_counter()
    try:
        s = compare(gold, execute(b, plan))
    except NotReadyForGate2 as exc:
        return {"unscorable": str(exc), "versions": versions()}
    except (ValueError, TypeError, KeyError) as exc:  # a best draft the reader cannot execute
        return {"unscorable": f"the plan cannot be read: {type(exc).__name__}: {exc}", "versions": versions()}
    s["read_s"] = round(time.perf_counter() - t, 2)
    s["versions"] = versions()
    return s


def variant_text(name: str, allow_draft: bool) -> str | None:
    import stage1_prompt_variants as V

    if name not in V.VARIANTS:
        raise SystemExit(f"refused: no prompt variant {name!r}; there are {sorted(V.VARIANTS)}")
    if name != "original" and V.STATUS != "approved" and not allow_draft:
        raise SystemExit(f"refused: the prompt rewordings are a draft ({V.STATUS}); approve them in stage1_prompt_variants.py first")
    return V.VARIANTS[name]


def cmd_run(a) -> int:
    load_env(ROOT / ".env")
    out = Path(a.out)
    check_out(out)
    fields, default_repeats, consent = LLMS[a.llm]
    instructions = variant_text(a.variant, a.allow_draft_variants)
    repeats = a.repeats or default_repeats
    tier = a.tier
    for name in a.bundles:
        b, gold = _bundle(name, Path(a.bundles_dir))
        context = (CONTEXT_DIR / CONTEXTS[name]).read_text(encoding="utf-8").strip() if a.condition == "context" else None
        for k in range(1, repeats + 1):
            path = out / a.condition / name / f"{a.llm}-{tier}-{a.variant}-r{k}.json"
            if path.exists():
                continue
            options = ReadingOptions(**fields, tier=tier, cost_cap_usd=a.cost_cap)
            if fields["provider"] == "openai":
                bound = cost_bound(options, len(instructions or INSTRUCTIONS) + 15000) or 0.0
                left = a.budget_usd - spent(out)
                if bound > left:
                    print(f"stop: the worst case of the next run (${bound:.2f}) exceeds the budget left (${left:.2f})")
                    return 1
            print(f"{a.condition} {name} {a.llm} {tier} {a.variant} r{k} ...", flush=True)
            try:
                p = propose(b, options, consent_by=consent, context=context, use_context=a.condition == "context", show_name=False,
                            instructions=instructions, prompt_variant=a.variant)
            except LLMError as exc:
                print(f"  provider failed: {exc}; nothing kept, rerun to retry")
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(p.model_dump_json(indent=1), encoding="utf-8")
            s = score(b, gold, p.plan) if p.plan is not None else {"no_plan": p.finding, "versions": versions()}
            path.with_suffix(".score.json").write_text(json.dumps(s, indent=1, default=str), encoding="utf-8")
            usd = f"${p.usage.usd:.2f}" if p.usage.usd is not None else "$0"
            if "unscorable" in s:
                verdicts = f"0/5 verdicts, unscorable ({s['unscorable']})"
            elif "no_plan" in s:
                verdicts = "no plan"
            else:
                verdicts = f"{s['verdicts_match']}/5 verdicts, {s['episodes']['pred']}/{s['episodes']['gold']} episodes"
            print(f"  {p.status}{' (repaired)' if p.repaired else ''}{' best draft' if p.plan_source == 'best-draft' else ''}: "
                  f"{verdicts}; {usd}, {p.wall_s:.0f} s, {p.data_chars} chars, {p.usage.reasoning_chars} reasoning chars", flush=True)
    if fields["provider"] == "openai":
        print(f"OpenAI spent so far in this evaluation: ${spent(out):.2f} of ${a.budget_usd:.2f}")
    return 0


def cmd_rescore(a) -> int:
    out = Path(a.out)
    check_out(out)
    for f, p in receipts(out):
        if f.with_suffix(".score.json").exists():
            continue
        b, gold = _bundle(f.parent.name, Path(a.bundles_dir))
        s = score(b, gold, p.plan) if p.plan is not None else {"no_plan": p.finding, "versions": versions()}
        f.with_suffix(".score.json").write_text(json.dumps(s, indent=1, default=str), encoding="utf-8")
        print(f"{f.relative_to(out)}: {s.get('unscorable') or s.get('no_plan') or str(s['verdicts_match']) + '/5 verdicts'}")
    return 0


def cmd_ceiling(a) -> int:
    out = Path(a.out)
    check_out(out)
    result = {}
    for name in a.bundles:
        b, gold = _bundle(name, Path(a.bundles_dir))
        plan = ReadingPlan.model_validate_json((PLANS / f"{name}.json").read_text(encoding="utf-8"))
        result[name] = score(b, gold, plan)
        s = result[name]
        print(f"{name}: {s['verdicts_match']}/5 verdicts, {s['episodes']['pred']}/{s['episodes']['gold']} episodes, {s['read_s']} s")
    out.mkdir(parents=True, exist_ok=True)
    (out / "ceiling.json").write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
    return 0


# ----------------------------------------------------------------------------- the table

def parse_name(stem: str) -> tuple[str, str, str, str]:
    """(llm, tier, variant, repeat) from a run file's name; names from before variants had no variant."""
    parts = stem.split("-")
    if len(parts) == 3:
        llm, tier, rep = parts
        return llm, tier, "original", rep
    if len(parts) != 4:
        raise ValueError(f"run file {stem!r} is not named <llm>-<tier>-<variant>-r<k>")
    return tuple(parts)  # type: ignore[return-value]


def _runs(out: Path):
    for f, p in receipts(out):
        sf = f.with_suffix(".score.json")
        s = json.loads(sf.read_text(encoding="utf-8")) if sf.exists() else None
        if s and ("unscorable" in s or "no_plan" in s):  # counted as 0/5: no capability report could be built
            s = None
        rep = f.with_suffix(".repaired.json")
        repaired = ReadingPlan.model_validate_json(rep.read_text(encoding="utf-8")) if rep.exists() else None
        condition, bundle = f.parent.parent.name, f.parent.name
        llm, tier, variant, _ = parse_name(f.stem)
        yield dict(file=f, condition=condition, bundle=bundle, llm=llm, tier=tier, variant=variant, p=p, s=s, repaired=repaired)


def _f1(facts: dict) -> float | None:
    vals = []
    for d in facts.values():
        if not (d["gold"] or d["pred"]):
            continue
        p, r = d["precision"], d["recall"]
        vals.append(0.0 if p + r == 0 else 2 * p * r / (p + r))
    return statistics.mean(vals) if vals else None


def _med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def cmd_table(a) -> int:
    out = Path(a.out)
    rows = list(_runs(out))
    stamps = sorted({r["p"].code_sha256 or "before 1.0.0" for r in rows})
    if len(stamps) > 1:
        print(f"WARNING: these runs were made by {len(stamps)} different code versions: {', '.join(x[:12] for x in stamps)}")
    groups = defaultdict(list)
    for r in rows:
        groups[(r["llm"], r["tier"], r["condition"], r["variant"])].append(r)
    hdr = ["LLM", "Tier", "Condition", "Prompt", "Runs", "Pass (1st / repair / failed)", "Statuses =", "Eligible =", "Fact F1 (renamed)",
           "Silent errors", "Grouped as adapter", "Gate 1 edits (median)", "Chars (median)", "Reasoning chars (median)", "$ (median)",
           "Wall s (median)"]
    print("| " + " | ".join(hdr) + " |")
    print("|" + "---|" * len(hdr))
    for (llm, tier, cond, variant), rs in sorted(groups.items(), key=lambda x: (x[0][2] != "blind", x[0])):
        first = sum(r["p"].status == "finished" and not r["p"].repaired for r in rs)
        rep = sum(r["p"].status == "finished" and r["p"].repaired for r in rs)
        failed = len(rs) - first - rep
        scored = [r for r in rs if r["s"]]
        statuses = sum(sum(v["same_status"] for v in r["s"]["verdicts"].values()) for r in scored)
        eligible = sum(sum(v["same_eligible"] for v in r["s"]["verdicts"].values()) for r in scored)
        fam = 5 * len(rs)
        # passed the checker, yet the capability statuses differ from the adapter's (metric 8)
        silent = sum(1 for r in rs if r["p"].status == "finished" and r["s"] and
                     sum(v["same_status"] for v in r["s"]["verdicts"].values()) < 5)
        grouped = sum(bool(r["s"]) and r["s"]["episodes"]["pred"] == r["s"]["episodes"]["gold"] for r in rs)
        f1 = _med([_f1(r["s"]["facts_up_to_renaming"]) for r in scored])
        edits = _med([edited_elements(r["p"].plan, r["repaired"]) for r in rs if r["repaired"] is not None and r["p"].plan is not None])
        chars = _med([r["p"].data_chars for r in rs])
        thought = _med([r["p"].usage.reasoning_chars for r in rs])
        usd = _med([r["p"].usage.usd for r in rs])
        wall = _med([r["p"].wall_s for r in rs])
        cells = [llm, tier, cond, variant, len(rs), f"{first} / {rep} / {failed}", f"{statuses}/{fam}", f"{eligible}/{fam}",
                 f"{f1:.2f}" if f1 is not None else "-", f"{silent}", f"{grouped}/{len(rs)}", f"{edits}" if edits is not None else "-",
                 f"{chars:.0f}" if chars is not None else "-", f"{thought:.0f}" if thought is not None else "-",
                 f"{usd:.2f}" if usd is not None else "0", f"{wall:.0f}" if wall else "-"]
        print("| " + " | ".join(str(c) for c in cells) + " |")
    ceiling = out / "ceiling.json"
    if ceiling.exists():
        c = json.loads(ceiling.read_text(encoding="utf-8"))
        st = sum(sum(v["same_status"] for v in s["verdicts"].values()) for s in c.values())
        el = sum(sum(v["same_eligible"] for v in s["verdicts"].values()) for s in c.values())
        f1 = _med([_f1(s["facts_up_to_renaming"]) for s in c.values()])
        print(f"| hand-written plans (ceiling) | - | - | - | {len(c)} | - | {st}/{5 * len(c)} | {el}/{5 * len(c)} | {f1:.2f} | - | - | - | - | - | - | - |")
    if a.detail:
        print()
        hdr = ["condition", "bundle", "llm", "tier", "prompt", "run", "status", "episodes", "steps P/R", "obs P/R", "events P/R (renamed)",
               "rel P/R (renamed)", "statuses", "eligible", "$", "s", "chars", "reasoning chars"]
        print("| " + " | ".join(hdr) + " |")
        print("|" + "---|" * len(hdr))

        def pr(s, kind, loose=False):
            if not s:
                return "-"
            d = (s["facts_up_to_renaming"] if loose else s["facts"]).get(kind)
            return "n/a" if not d or not (d["gold"] or d["pred"]) else f"{d['precision']:.2f}/{d['recall']:.2f}"

        for r in rows:
            p, s = r["p"], r["s"]
            status = p.status + (" (repaired)" if p.repaired else "") + (" draft" if p.plan_source == "best-draft" else "")
            cells = [r["condition"], r["bundle"].replace("simphysqa-", "spq-"), r["llm"], r["tier"], r["variant"], parse_name(r["file"].stem)[3], status,
                     f"{s['episodes']['pred']}/{s['episodes']['gold']}" if s else "-", pr(s, "steps"), pr(s, "observations"),
                     f"{pr(s, 'events_core')} ({pr(s, 'events_core', True)})", f"{pr(s, 'relations')} ({pr(s, 'relations', True)})",
                     sum(v["same_status"] for v in s["verdicts"].values()) if s else "-",
                     sum(v["same_eligible"] for v in s["verdicts"].values()) if s else "-",
                     f"{p.usage.usd:.2f}" if p.usage.usd is not None else "0", f"{p.wall_s:.0f}", p.data_chars, p.usage.reasoning_chars]
            print("| " + " | ".join(str(c) for c in cells) + " |")
    if any(r["p"].options.provider == "openai" for r in rows):
        print(f"\nOpenAI spent: ${spent(out):.2f}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="eval_stage1.py")
    sub = ap.add_subparsers(required=True)

    def common(p, bundles=True):
        p.add_argument("--out", required=True, help="this evaluation's folder (never runs/stage1-eval, which holds the old one)")
        p.add_argument("--bundles-dir", default=str(BUNDLE_DIR), help="where the bundles are (default: traceforge/bundles)")
        if bundles:
            p.add_argument("--bundles", nargs="+", default=BUNDLES)

    r = sub.add_parser("run")
    common(r)
    r.add_argument("--llm", choices=list(LLMS), required=True)
    r.add_argument("--tier", choices=["shapes", "samples", "local"], required=True)
    r.add_argument("--condition", choices=["blind", "context"], default="blind")
    r.add_argument("--variant", default="original", help="prompt wording: original, or a rewording from stage1_prompt_variants.py")
    r.add_argument("--allow-draft-variants", action="store_true", help="run rewordings not yet approved (smoke tests only)")
    r.add_argument("--repeats", type=int, help="default: 3 for openai, 1 for the others")
    r.add_argument("--cost-cap", type=float, default=3.0, help="per run, USD")
    r.add_argument("--budget-usd", type=float, default=100.0, help="OpenAI, for this whole evaluation (approved 2026-11-22)")
    r.set_defaults(fn=cmd_run)
    s = sub.add_parser("rescore", help="score saved runs that have no score file")
    common(s, bundles=False)
    s.set_defaults(fn=cmd_rescore)
    c = sub.add_parser("ceiling")
    common(c)
    c.set_defaults(fn=cmd_ceiling)
    t = sub.add_parser("table")
    common(t, bundles=False)
    t.add_argument("--detail", action="store_true")
    t.set_defaults(fn=cmd_table)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
