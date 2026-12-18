"""Flask API for the AAVAIL monthly revenue forecasting service.

Endpoints
---------
GET  /health                     liveness probe + environment summary
POST /train                      (re)train models; JSON body/query: series, test, clean, model_name
GET  /predict?series=<id>&date=  forecast for ``all`` or one country (slug or name)
GET  /predict/<series>           same, path-variant (e.g. /predict/united_kingdom)
GET  /predict/<series>?date=     forecast that 30-day window starting on ``date``
GET  /logfile?kind=predict       tail of the JSON-lines audit log (train|predict|monitor)

Run with ``python -m aavail.api`` (binds 0.0.0.0:5000 by default; override with
``AAVAIL_HOST`` / ``AAVAIL_PORT``).
"""

from __future__ import annotations

import os
from typing import Any

from flask import Flask, jsonify, request

from aavail import __version__, config, logging_utils, model
from aavail.errors import (
    AAVAILError,
    DataSourceError,
    FeatureRangeError,
    ModelNotFoundError,
    UnknownSeriesError,
)


def _bool_arg(value: Any, default: bool = False) -> bool:
    """Coerce query-string / JSON booleans (``true``, ``1``, ``yes``)."""
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def create_app(test: bool | None = None) -> Flask:
    """Application factory.

    ``test=True`` runs the API in the isolated test environment (separate
    models_test/ and logs_test/ directories, smaller/faster training).  When
    ``test`` is None the ``AAVAIL_ENV`` environment variable decides.
    """
    app = Flask(__name__)
    app.config["JSON_SORT_KEYS"] = False

    if test is not None:
        os.environ["AAVAIL_ENV"] = "test" if test else "prod"

    def _is_test() -> bool:
        return config.is_test_env() if test is None else bool(test)

    # ------------------------------------------------------------------ health
    @app.get("/health")
    def health():
        return jsonify(
            {
                "status": "ok",
                "service": "aavail-revenue-forecast",
                "version": __version__,
                "environment": "test" if _is_test() else "prod",
                "model_dir": str(config.model_dir()),
                "log_dir": str(config.log_dir()),
            }
        )

    # ------------------------------------------------------------------- train
    @app.route("/train", methods=["POST", "GET"])
    def train():
        payload = request.get_json(silent=True) or {}
        series = payload.get("series", request.args.get("series"))
        if isinstance(series, str):
            series = [s.strip() for s in series.split(",") if s.strip()]
        model_name = payload.get("model_name", request.args.get("model_name"))
        clean = _bool_arg(payload.get("clean", request.args.get("clean")), False)
        test = _bool_arg(payload.get("test", request.args.get("test")), _is_test())
        try:
            summary = model.model_train(
                test=test,
                series=series,
                clean=clean,
                model_name=model_name,
                verbose=False,
            )
        except UnknownSeriesError as exc:
            return jsonify({"error": str(exc), "available": exc.available}), 404
        except DataSourceError as exc:
            return jsonify({"error": str(exc)}), 500
        return jsonify(summary)

    # ----------------------------------------------------------------- predict
    def _predict(series: str | None, date: str | None) -> Any:
        test = _bool_arg(request.args.get("test"), _is_test())
        result = model.model_predict(series=series or "all", target_date=date, test=test)
        return jsonify(result)

    @app.get("/predict")
    def predict_query():
        series = request.args.get("series", "all")
        date = request.args.get("date") or request.args.get("target_date")
        try:
            return _predict(series, date)
        except UnknownSeriesError as exc:
            return jsonify({"error": str(exc), "available": exc.available}), 404
        except ModelNotFoundError as exc:
            return jsonify({"error": str(exc)}), 409
        except FeatureRangeError as exc:
            return jsonify({"error": str(exc)}), 400
        except (DataSourceError, AAVAILError) as exc:
            return jsonify({"error": str(exc)}), 500

    @app.get("/predict/<path:series>")
    def predict_series(series: str):
        date = request.args.get("date") or request.args.get("target_date")
        try:
            return _predict(series, date)
        except UnknownSeriesError as exc:
            return jsonify({"error": str(exc), "available": exc.available}), 404
        except ModelNotFoundError as exc:
            return jsonify({"error": str(exc)}), 409
        except FeatureRangeError as exc:
            return jsonify({"error": str(exc)}), 400
        except (DataSourceError, AAVAILError) as exc:
            return jsonify({"error": str(exc)}), 500

    # ----------------------------------------------------------------- logfile
    @app.get("/logfile")
    def logfile():
        kind = request.args.get("kind", "predict")
        raw_limit = request.args.get("limit", "50")
        try:
            limit = None if raw_limit in ("all", "0", "") else int(raw_limit)
        except ValueError:
            return jsonify({"error": "limit must be an integer or 'all'"}), 400
        if limit is not None and limit < 1:
            return jsonify({"error": "limit must be positive"}), 400
        test = _bool_arg(request.args.get("test"), _is_test())
        try:
            entries = logging_utils.read_log(kind=kind, test=test, limit=limit)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        path = logging_utils.log_path(kind, test=test)
        return jsonify(
            {
                "kind": kind,
                "path": str(path),
                "count": len(entries),
                "entries": entries,
            }
        )

    # ------------------------------------------------------------ error routes
    @app.errorhandler(404)
    def not_found(_err):
        return jsonify({"error": "not found"}), 404

    @app.errorhandler(405)
    def method_not_allowed(_err):
        return jsonify({"error": "method not allowed"}), 405

    return app


app = create_app()  # module-level WSGI callable: ``flask run`` / gunicorn / Docker


def main() -> None:
    host = os.environ.get("AAVAIL_HOST", "0.0.0.0")
    port = int(os.environ.get("AAVAIL_PORT", "5000"))
    app.run(host=host, port=port)


if __name__ == "__main__":
    main()
