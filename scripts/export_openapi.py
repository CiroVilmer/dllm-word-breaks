"""Write web/openapi.json from the API app (no server, no GPU).

Run after any change to an API route or a model that appears in a response:
    uv run python scripts/export_openapi.py
"""

from dllm_planners.api.openapi import OPENAPI_PATH, write_openapi


def main() -> None:
    write_openapi()
    print(f"wrote {OPENAPI_PATH}")


if __name__ == "__main__":
    main()
