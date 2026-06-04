"""Command-line interface for the fraud detection package.

Exposed as the ``fraud-detection`` console script (see pyproject.toml).

Examples:
    fraud-detection version
    fraud-detection generate-key
    fraud-detection info               # show served model + metrics
    fraud-detection serve --port 8000  # run the API
"""

import json
from pathlib import Path

import click

from fraud_detection import __version__


@click.group()
@click.version_option(__version__, prog_name="fraud-detection")
def main() -> None:
    """Fraud detection CLI."""


@main.command()
def version() -> None:
    """Print the package version."""
    click.echo(__version__)


@main.command("generate-key")
@click.option("--prefix", default="fd", help="Prefix for the generated key.")
def generate_key(prefix: str) -> None:
    """Generate a new API key for authentication."""
    from fraud_detection.api.auth import generate_api_key

    click.echo(generate_api_key(prefix))


@main.command()
@click.option(
    "--models-dir",
    type=click.Path(exists=False, path_type=Path),
    default=Path("models"),
    help="Directory containing model artifacts.",
)
def info(models_dir: Path) -> None:
    """Show the served model's metadata and held-out metrics."""
    from fraud_detection.api.service import ModelService

    service = ModelService()
    service.model_path = None
    # Reuse the service's discovery (stable model.joblib, else latest).
    try:
        service.load()
    except FileNotFoundError:
        raise click.ClickException(f"No model artifact found in {models_dir}")

    click.echo(
        json.dumps(
            {
                "model_name": service.model_name,
                "n_features": len(service.feature_names),
                "threshold": service.threshold,
                "eval_metrics": service.eval_metrics,
            },
            indent=2,
        )
    )


@main.command()
@click.option("--host", default="0.0.0.0", help="Bind host.")
@click.option("--port", default=8000, type=int, help="Bind port.")
@click.option("--reload", is_flag=True, default=False, help="Auto-reload (dev only).")
def serve(host: str, port: int, reload: bool) -> None:
    """Run the FastAPI service with uvicorn."""
    import uvicorn

    uvicorn.run("fraud_detection.api.main:app", host=host, port=port, reload=reload)


if __name__ == "__main__":
    main()
