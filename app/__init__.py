import os
from flask import Flask


def create_app():

    app = Flask(__name__)

    app.config["SECRET_KEY"] = os.environ.get(
        "SECRET_KEY",
        "dev-secret-key"
    )

    from app.routes import main
    from app.api import api

    app.register_blueprint(main)
    app.register_blueprint(api)

    return app