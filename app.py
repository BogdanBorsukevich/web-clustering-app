import os
import uuid
import io
import numpy as np
import pandas as pd

from flask import (
    Flask, render_template, request, redirect, url_for, flash,
    send_from_directory, send_file
)
from werkzeug.utils import secure_filename

from config import (
    UPLOAD_FOLDER, RESULTS_FOLDER, ALLOWED_EXTENSIONS,
    SECRET_KEY, MAX_CONTENT_LENGTH
)

from services.data_loader import load_table
from services.clustering import run_clustering
from services.evaluation import evaluate_clustering
from services.visualization import plot_2d_clusters, plot_dendrogram
from services.advisor import SmartAdvisor
from services.interpreter import ClusterInterpreter

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["RESULTS_FOLDER"] = RESULTS_FOLDER
app.config["SECRET_KEY"] = SECRET_KEY
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route("/", methods=["GET", "POST"])
def index():
    advisor_report = None
    if request.method == "POST":
        file = request.files.get("datafile")
        existing_filename = request.form.get("filename")
        existing_display_name = request.form.get("display_name")

        if file and file.filename != "":
            if not allowed_file(file.filename):
                flash("Непідтримуваний формат файлу", "error")
                return redirect(request.url)

            original_filename = secure_filename(file.filename)
            file_id = str(uuid.uuid4())
            saved_name = f"{file_id}_{original_filename}"
            file_path = os.path.join(app.config["UPLOAD_FOLDER"], saved_name)
            file.save(file_path)

            try:
                _, df = load_table(file_path)
                advisor = SmartAdvisor()
                advisor_report = advisor.analyze(df)
                return render_template(
                    "index.html", report=advisor_report,
                    filename=saved_name, display_name=original_filename
                )
            except Exception as e:
                flash(f"Помилка при аналізі файлу: {e}", "error")
                return redirect(request.url)

        elif existing_filename:
            algo = request.form.get("algorithm", "kmeans")
            n_clusters = request.form.get("n_clusters", type=int, default=3)
            eps = request.form.get("eps", type=float, default=0.5)
            min_samples = request.form.get("min_samples", type=int, default=5)

            return redirect(
                url_for("results_view", file=existing_filename, algo=algo, n=n_clusters, eps=eps, ms=min_samples))
        else:
            flash("Файл не вибрано", "error")
            return redirect(request.url)

    return render_template("index.html", report=None)


@app.route("/results")
def results_view():
    filename = request.args.get("file")
    algo = request.args.get("algo", "kmeans")
    n_clusters = request.args.get("n", type=int, default=3)
    db_eps = request.args.get("eps", type=float, default=0.5)
    db_min = request.args.get("ms", type=int, default=5)

    if not filename:
        flash("Не вказано файл", "error")
        return redirect(url_for("index"))

    file_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)

    try:
        raw_df, df = load_table(file_path)
    except Exception as exc:
        return render_template("error.html", message=f"Не вдалося зчитати файл: {exc}")

    # 1. КЛАСТЕРИЗАЦІЯ
    labels, model, scaler = run_clustering(
        df, n_clusters=n_clusters, method=algo,
        dbscan_eps=db_eps, dbscan_min_samples=db_min
    )

    # 2. МЕТРИКИ (Тільки числа)
    numeric_df = df.select_dtypes(include=[np.number]).dropna()
    metrics = evaluate_clustering(numeric_df, labels)

    # 3. ІНТЕРПРЕТАЦІЯ
    interpreter = ClusterInterpreter()
    cluster_profiles = interpreter.interpret(numeric_df, labels)

    # 4. ЦЕНТРИ (Виправлення ValueError: scaler тільки на числах)
    X_scaled = numeric_df.values if scaler is None else scaler.transform(numeric_df.values)
    unique_labels = np.unique(labels)
    valid_labels = [l for l in unique_labels if l != -1]

    centers = None
    if valid_labels:
        centers_list = []
        for l in valid_labels:
            mask = labels == l
            if np.any(mask):
                centers_list.append(X_scaled[mask].mean(axis=0))
        if centers_list:
            centers = np.vstack(centers_list)

    # 5. ГРАФІК
    plot_path = plot_2d_clusters(df, labels, RESULTS_FOLDER, centers=centers, scaler=scaler)

    dendro_path = None
    if algo == "hierarchical":
        dendro_path = plot_dendrogram(df, RESULTS_FOLDER)

    clusters_count = len(valid_labels)

    return render_template(
        "results.html",
        columns=list(raw_df.columns),
        table=raw_df.head(30).to_html(classes="data-table", index=False),
        algorithm=algo,
        n_clusters=clusters_count,
        metrics=metrics,
        profiles=cluster_profiles,
        plot_path=url_for("static_file", filename=os.path.basename(plot_path)),
        dendrogram_path=(url_for("static_file", filename=os.path.basename(dendro_path)) if dendro_path else None),
        extra=None,
    )


@app.route('/export/<filename>')
def export_results(filename):
    file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    if not os.path.exists(file_path):
        return "Файл не знайдено", 404

    try:
        raw_df, df = load_table(file_path)
        algo = request.args.get("algo", "kmeans")
        n_clusters = request.args.get("n", type=int, default=3)
        db_eps = request.args.get("eps", type=float, default=0.5)
        db_min = request.args.get("ms", type=int, default=5)

        labels, _, _ = run_clustering(
            df, n_clusters=n_clusters, method=algo,
            dbscan_eps=db_eps, dbscan_min_samples=db_min
        )

        export_df = raw_df.copy()
        if len(labels) != len(export_df):
            export_df = export_df.iloc[:len(labels)]

        export_df['Logistics_Zone'] = labels

        output = io.BytesIO()
        with pd.ExcelWriter(output, engine='xlsxwriter') as writer:
            export_df.to_excel(writer, sheet_name='Optimized_Routes', index=False)
            worksheet = writer.sheets['Optimized_Routes']
            for i, col in enumerate(export_df.columns):
                worksheet.set_column(i, i, 15)
        output.seek(0)

        return send_file(
            output, as_attachment=True,
            download_name=f"optimized_routes_{filename}.xlsx",
            mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )
    except Exception as e:
        return f"Помилка при експорті: {str(e)}", 500


@app.route("/results/<path:filename>")
def static_file(filename):
    return send_from_directory(app.config["RESULTS_FOLDER"], filename)


@app.errorhandler(413)
def too_large(e):
    return render_template("error.html", message="Файл завеликий"), 413


if __name__ == "__main__":
    app.run(debug=True)