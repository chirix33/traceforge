"""Plain-text rendering of a Capability Report (CLI now; the web UI renders the JSON)."""

from __future__ import annotations

from traceforge.capability.report import CapabilityReport, Status

_MARK = {Status.SUPPORTED: "YES ", Status.DEGRADED: "WEAK", Status.UNSUPPORTED: "NO  "}


def render_text(report: CapabilityReport) -> str:
    lines = [
        f"Capability report for {report.dataset_id} ({report.domain}), checker {report.checker_version}",
        f"{report.total_episodes} episodes, {report.reserved_alternatives} alternative runs held as private evidence",
        "",
    ]
    for v in report.families:
        lines.append(f"[{_MARK[v.status]}] {v.family.value:15} {v.summary}")
        for r in v.requirements:
            if r.evaluated:
                lines.append(f"         {r.kind.value:8} {r.id:30} {r.passed}/{r.evaluated}")
        lines += [f"         caveat: {c}" for c in v.caveats]
        lines += [f"         e.g. {r.id}: {r.example_failure}" for r in v.requirements if r.example_failure]
        lines += [f"         to unlock: {u}" for u in v.unlock]
        lines.append("")
    return "\n".join(lines)
