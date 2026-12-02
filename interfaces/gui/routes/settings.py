"""GUI settings and model endpoints."""

from fastapi import APIRouter, Body, HTTPException

from agent_runtime.settings import SettingsStore


def create_settings_router(settings: SettingsStore) -> APIRouter:
    router = APIRouter()

    @router.get("/api/models")
    def list_models() -> dict[str, object]:
        default_provider, models = settings.model_options()
        return {
            "default": default_provider,
            "models": [
                {"id": name, "model": model}
                for name, model in models.items()
            ],
        }

    @router.get("/api/settings")
    def get_settings() -> dict[str, object]:
        try:
            return settings.snapshot()
        except (OSError, ValueError) as error:
            raise HTTPException(status_code=400, detail=str(error)) from error

    @router.put("/api/settings/providers/{provider_id}")
    def save_provider_settings(
        provider_id: str,
        payload: dict[str, object] = Body(...),
    ) -> dict[str, object]:
        try:
            revision = payload.pop("expected_revision", None)
            return settings.save_provider(
                provider_id,
                payload,
                revision if isinstance(revision, str) else None,
            )
        except (OSError, ValueError) as error:
            raise HTTPException(status_code=400, detail=str(error)) from error

    @router.put("/api/settings/agent")
    def save_agent_settings(
        payload: dict[str, object] = Body(...),
    ) -> dict[str, object]:
        try:
            revision = payload.pop("expected_revision", None)
            return settings.save_agent(
                payload,
                revision if isinstance(revision, str) else None,
            )
        except (OSError, ValueError) as error:
            raise HTTPException(status_code=400, detail=str(error)) from error

    return router
