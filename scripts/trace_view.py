import argparse
import json
from pathlib import Path

from app.trace import Span, SpanKind, SpanNode, SpanStatus, build_tree


def load_spans(path: Path) -> list[Span]:
    """Read a trace file, skipping any line that is not a valid span."""
    path = Path(path)
    if not path.is_file():
        return []
    spans: list[Span] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            spans.append(Span.model_validate(json.loads(line)))
        except Exception:
            continue
    return spans


def _duration(span: Span) -> str:
    if span.ts_end is None:
        return "…"
    return f"{(span.ts_end - span.ts_start).total_seconds():.1f}s"


def _annotation(span: Span) -> str:
    parts: list[str] = []
    if span.kind is SpanKind.LLM:
        tokens_in = span.attributes.get("input_tokens")
        tokens_out = span.attributes.get("output_tokens")
        if tokens_in is not None:
            parts.append(f"{tokens_in}→{tokens_out} tok")
        cost = span.attributes.get("cost_usd")
        if cost:
            parts.append(f"${cost:.2f}")
    if span.kind is SpanKind.RETRY:
        parts.append(f"⚠ retry (attempt {span.attributes.get('attempt')})")
    if span.name == "challenge_issued":
        parts.append("← divergence")
    if span.name == "fallback_taken":
        parts.append(f"↯ fallback: {span.attributes.get('reason', '')[:60]}")
    if span.status is SpanStatus.ERROR:
        parts.append(f"ERROR {span.error or ''}")
    return "  ".join(parts)


def _render(node: SpanNode, depth: int, lines: list[str]) -> None:
    prefix = "" if depth == 0 else "│  " * (depth - 1) + "├─ "
    annotation = _annotation(node.span)
    suffix = f"  {annotation}" if annotation else ""
    lines.append(f"{prefix}{node.span.name} {_duration(node.span)}{suffix}")
    for child in node.children:
        _render(child, depth + 1, lines)


def render_tree(spans: list[Span]) -> str:
    if not spans:
        return "No spans in this trace."
    lines: list[str] = []
    for root in build_tree(spans):
        _render(root, 0, lines)
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render a session trace as a tree.")
    parser.add_argument("trace", type=Path, help="Path to runs/<session_id>/trace.jsonl")
    args = parser.parse_args()
    print(render_tree(load_spans(args.trace)))


if __name__ == "__main__":
    main()
