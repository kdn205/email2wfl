from contextlib import asynccontextmanager
import secrets

from fastapi import Depends, FastAPI, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import Field

from .schemas import Email, EvidenceField, Strict
from .service import AgentService
from .storage import Conflict


class ReviewRequest(Strict):
    revision: int = Field(ge=1)
    reviewer: str = Field(min_length=1)
    action: str
    edits: dict[str, EvidenceField] = Field(default_factory=dict)
    confirmed_not_duplicate: bool = False


class CreateRequest(Strict):
    revision: int = Field(ge=1)


def create_app(service=None):
    @asynccontextmanager
    async def lifespan(app):
        if app.state.service is None:
            app.state.service = AgentService()
        yield

    app = FastAPI(title="Email-to-Jira Agent", version="0.1.0", lifespan=lifespan)
    app.state.service = service
    security = HTTPBearer(auto_error=False)

    def authorize(credentials: HTTPAuthorizationCredentials | None = Depends(security)):
        token = app.state.service.settings.api_token
        if not token or token == "replace-with-a-long-random-local-token":
            raise HTTPException(503, "Configure API_TOKEN in .env")
        if not credentials or not secrets.compare_digest(credentials.credentials, token):
            raise HTTPException(401, "Invalid bearer token")
        return app.state.service

    def invoke(fn, *args, **kwargs):
        try:
            state, revision = fn(*args, **kwargs)
            return {"revision": revision, "state": state.model_dump()}
        except KeyError as exc:
            raise HTTPException(404, "Unknown email ID") from exc
        except Conflict as exc:
            raise HTTPException(409, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.get("/health")
    def health():
        return {"status": "ok", "mode": app.state.service.settings.runtime_mode}

    @app.post("/emails", dependencies=[])
    def process(email: Email, svc=Depends(authorize)):
        return invoke(svc.process, email)

    @app.get("/runs")
    def runs(svc=Depends(authorize)):
        return {"email_ids": svc.store.ids()}

    @app.get("/runs/{email_id}")
    def get_run(email_id: str, svc=Depends(authorize)):
        def get():
            state, revision, _ = svc.store.get(email_id)
            return state, revision
        return invoke(get)

    @app.post("/runs/{email_id}/review")
    def review(email_id: str, request: ReviewRequest, svc=Depends(authorize)):
        args = request.model_dump(exclude={"edits"})
        args["edits"] = request.edits
        return invoke(svc.review, email_id, **args)

    @app.post("/runs/{email_id}/ticket")
    def ticket(email_id: str, request: CreateRequest, svc=Depends(authorize)):
        return invoke(svc.create_ticket, email_id, request.revision)

    return app


app = create_app()
