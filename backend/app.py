import base64
import json
import os
import time
import traceback

import cv2
import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS
from werkzeug.exceptions import RequestEntityTooLarge

from models_db import db, AnalysisResult
from inference import analyze_image_bgr

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "bmp", "webp", "tiff", "tif"}
MAX_CONTENT_LENGTH = 15 * 1024 * 1024
THUMBNAIL_MAX_DIM = 320


def create_app():
    app = Flask(__name__)
    CORS(app)

    db_url = os.environ.get("DATABASE_URL", "sqlite:///" + os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "instance", "image_quality.db"
    ))
    os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), "instance"), exist_ok=True)

    app.config["SQLALCHEMY_DATABASE_URI"] = db_url
    app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
    app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH

    db.init_app(app)
    with app.app_context():
        db.create_all()



    def _allowed_file(filename):
        return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

    def _make_thumbnail_data_url(img_bgr):
        h, w = img_bgr.shape[:2]
        scale = min(1.0, THUMBNAIL_MAX_DIM / max(h, w))
        if scale < 1.0:
            img_bgr = cv2.resize(img_bgr, (int(w * scale), int(h * scale)))
        ok, buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 78])
        if not ok:
            return None
        b64 = base64.b64encode(buf.tobytes()).decode("ascii")
        return f"data:image/jpeg;base64,{b64}"

    def _error(message, status=400, **extra):
        payload = {"error": message}
        payload.update(extra)
        return jsonify(payload), status



    @app.errorhandler(RequestEntityTooLarge)
    def handle_too_large(e):
        return _error(
            f"File too large. Maximum allowed size is {MAX_CONTENT_LENGTH // (1024*1024)} MB.",
            status=413,
        )

    @app.route("/api/health", methods=["GET"])
    def health():
        return jsonify({
            "status": "ok",
            "service": "image-quality-detection-api",
            "model_loaded": True,
            "timestamp": time.time(),
        })

    @app.route("/api/analyze", methods=["POST"])
    def analyze():
        if "image" not in request.files:
            return _error("No file part named 'image' in the request.", 400)

        file = request.files["image"]
        if file.filename == "":
            return _error("No file selected.", 400)

        if not _allowed_file(file.filename):
            return _error(
                f"Unsupported file type. Allowed extensions: {', '.join(sorted(ALLOWED_EXTENSIONS))}.",
                400,
            )

        raw = file.read()
        if len(raw) == 0:
            return _error("Uploaded file is empty.", 400)

        arr = np.frombuffer(raw, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:



            return _error(
                "Could not decode image. The file appears to be corrupted, "
                "truncated, or is not a valid/supported image format.",
                422,
                filename=file.filename,
            )

        try:
            result = analyze_image_bgr(img)
        except Exception as e:
            traceback.print_exc()
            return _error(f"Analysis failed: {str(e)}", 500)

        thumbnail = _make_thumbnail_data_url(img)

        record = AnalysisResult(
            filename=file.filename,
            width=result["image_stats"]["width"],
            height=result["image_stats"]["height"],
            file_size_bytes=len(raw),
            quality_score=result["quality_score"],
            quality_label=result["quality_label"],
            issues_json=json.dumps(result["issues"]),
            features_json=json.dumps(result["_raw_features"]),
            explanation_json=json.dumps(result["explanation"]),
            image_data_url=thumbnail,
        )
        db.session.add(record)
        db.session.commit()

        response = {
            "id": record.id,
            "filename": record.filename,
            "quality_score": result["quality_score"],
            "quality_label": result["quality_label"],
            "issues": result["issues"],
            "image_stats": result["image_stats"],
            "explanation": result["explanation"],
            "created_at": record.created_at.isoformat() + "Z",
        }
        return jsonify(response), 200

    @app.route("/api/history", methods=["GET"])
    def history():
        limit = request.args.get("limit", default=50, type=int)
        limit = max(1, min(limit, 200))
        offset = request.args.get("offset", default=0, type=int)
        label_filter = request.args.get("label")

        query = AnalysisResult.query.order_by(AnalysisResult.created_at.desc())
        if label_filter:
            query = query.filter(AnalysisResult.quality_label == label_filter.upper())

        total = query.count()
        records = query.offset(offset).limit(limit).all()

        return jsonify({
            "total": total,
            "limit": limit,
            "offset": offset,
            "results": [r.to_dict(include_thumbnail=True) for r in records],
        })

    @app.route("/api/analysis/<int:analysis_id>", methods=["GET"])
    def get_analysis(analysis_id):
        record = AnalysisResult.query.get(analysis_id)
        if record is None:
            return _error(f"Analysis {analysis_id} not found.", 404)
        return jsonify(record.to_dict(include_thumbnail=True))

    @app.route("/api/analysis/<int:analysis_id>", methods=["DELETE"])
    def delete_analysis(analysis_id):
        record = AnalysisResult.query.get(analysis_id)
        if record is None:
            return _error(f"Analysis {analysis_id} not found.", 404)
        db.session.delete(record)
        db.session.commit()
        return jsonify({"deleted": analysis_id}), 200

    @app.route("/api/stats", methods=["GET"])
    def stats():
        total = AnalysisResult.query.count()
        by_label = {}
        for label in ["ACCEPTABLE", "DEGRADED", "DEFECTIVE"]:
            by_label[label] = AnalysisResult.query.filter_by(quality_label=label).count()
        return jsonify({"total_analyses": total, "by_label": by_label})

    return app


app = create_app()

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=os.environ.get("FLASK_DEBUG", "0") == "1")
