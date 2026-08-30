import datetime
from flask_sqlalchemy import SQLAlchemy

db = SQLAlchemy()


class AnalysisResult(db.Model):
    __tablename__ = "analysis_results"

    id = db.Column(db.Integer, primary_key=True)
    filename = db.Column(db.String(255), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.datetime.utcnow, index=True)

    width = db.Column(db.Integer)
    height = db.Column(db.Integer)
    file_size_bytes = db.Column(db.Integer)

    quality_score = db.Column(db.Integer, nullable=False)
    quality_label = db.Column(db.String(20), nullable=False, index=True)


    issues_json = db.Column(db.Text, nullable=False)
    features_json = db.Column(db.Text, nullable=False)
    explanation_json = db.Column(db.Text, nullable=False)

    image_data_url = db.Column(db.Text, nullable=True)

    def to_dict(self, include_thumbnail=True):
        import json
        d = {
            "id": self.id,
            "filename": self.filename,
            "created_at": self.created_at.isoformat() + "Z",
            "width": self.width,
            "height": self.height,
            "file_size_bytes": self.file_size_bytes,
            "quality_score": self.quality_score,
            "quality_label": self.quality_label,
            "issues": json.loads(self.issues_json),
            "features": json.loads(self.features_json),
            "explanation": json.loads(self.explanation_json),
        }
        if include_thumbnail:
            d["thumbnail"] = self.image_data_url
        return d
