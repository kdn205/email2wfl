import json
from pathlib import Path

import typer

from .schemas import Email, EvidenceField
from .service import AgentService

app = typer.Typer(no_args_is_help=True)


def show(state, revision):
    typer.echo(json.dumps({"revision": revision, "state": state.model_dump()}, ensure_ascii=False, indent=2))


@app.command()
def ingest(path: Path, fast_only: bool = False):
    """Process JSONL. Never creates tickets."""
    svc = AgentService()
    for line_number, line in enumerate(path.read_text().splitlines(), 1):
        if line.strip():
            try:
                state, revision = svc.process(Email.model_validate_json(line), force_fast=fast_only)
                typer.echo(f"{state.email.email_id}\trev={revision}\t{state.proposal.decision}\t{state.proposal.reason}")
            except Exception as exc:
                typer.echo(f"Line {line_number}: {exc}", err=True)
                raise typer.Exit(1) from exc


@app.command("show")
def display(email_id: str):
    state, revision, _ = AgentService().store.get(email_id)
    show(state, revision)


@app.command()
def review(email_id: str, reviewer: str = typer.Option(...), revision: int = typer.Option(...),
           action: str = "approve",
           edits: Path | None = None, confirm_not_duplicate: bool = False):
    """Show full evidence, then explicitly approve/decline. Edits: JSON of EvidenceFields."""
    svc = AgentService()
    state, current, _ = svc.store.get(email_id)
    show(state, current)
    typer.confirm(f"{action.upper()} by {reviewer}, revision {revision}?", abort=True)
    values = {k: EvidenceField.model_validate(v) for k, v in json.loads(edits.read_text()).items()} if edits else {}
    show(*svc.review(email_id, revision=revision, reviewer=reviewer, action=action, edits=values,
                     confirmed_not_duplicate=confirm_not_duplicate))


@app.command("create-ticket")
def create_ticket(email_id: str, revision: int = typer.Option(...)):
    """Create only after stored human approval; retry is idempotent."""
    show(*AgentService().create_ticket(email_id, revision))


@app.command("seed-jira")
def seed_jira(path: Path = typer.Option(..., exists=True, dir_okay=False)):
    AgentService().jira.seed(json.loads(path.read_text()))
    typer.echo("Mock Jira seeded")


@app.command("export-audit")
def export_audit(path: Path):
    events = AgentService().store.export_audit()
    path.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in events))
    typer.echo(f"Exported {len(events)} events")
