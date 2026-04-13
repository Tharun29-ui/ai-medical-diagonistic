from __future__ import annotations

from pathlib import Path

from flask import Flask, send_from_directory

from api.routes import api_bp


def create_app() -> Flask:
    root = Path(__file__).resolve().parent
    app = Flask(__name__, static_folder=str(root / "static"), static_url_path="/static")
    app.register_blueprint(api_bp)

    @app.get("/")
    def index():
        return send_from_directory(app.static_folder, "index.html")

    return app


if __name__ == "__main__":
    application = create_app()
    application.run(host="127.0.0.1", port=5000, debug=True)
