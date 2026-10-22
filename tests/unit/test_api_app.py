from fastapi.middleware.cors import CORSMiddleware

from dllm_planners.api.app import create_app


def test_the_health_route_is_registered():
    assert "/api/health" in create_app().openapi()["paths"]


def test_cors_is_limited_to_the_web_origin():
    app = create_app()
    cors = [m for m in app.user_middleware if m.cls is CORSMiddleware]
    assert len(cors) == 1
    assert cors[0].kwargs["allow_origins"] == ["http://localhost:3000"]
    assert cors[0].kwargs["allow_methods"] == ["GET"]
