from flask import Flask, jsonify, request, render_template, redirect, url_for, flash
import os
import pandas as pd
import traceback

from utils.db_interface import DBConnection
import Kmean_DBSCAN as clustering_module

app = Flask(__name__)

@app.route('/')
def home():
    """Serve index.html homepage"""
    return render_template('index.html')

@app.route('/upload-file', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return 'No file part in request!', 400
    file = request.files['file']
    if file.filename == '':
        return 'No selected file', 400
    if file and (file.filename.endswith('.xlsx') or file.filename.endswith('.csv')):
        filename = file.filename
        save_path = os.path.join('uploads', filename)
        os.makedirs('uploads', exist_ok=True)
        file.save(save_path)
        try:
            if filename.endswith('.xlsx'):
                df = pd.read_excel(save_path)
            else:
                df = pd.read_csv(save_path)
            record_count = len(df)
            clustered_df = clustering_module.run_kmeans_clustering(df)
            html_table = clustered_df.to_html(index=False)
            return f"File '{filename}' uploaded and contains {record_count} records.<br><b>KMeans Clustering Results:</b><br>{html_table}"
        except Exception as e:
            return f"Error processing file: {str(e)}", 500
    else:
        return 'Invalid file type! Only .xlsx or .csv allowed.', 400

@app.route('/upload-dbscan', methods=['POST'])
def upload_dbscan():
    if 'file' not in request.files:
        return 'No file part in request!', 400
    file = request.files['file']
    if file.filename == '':
        return 'No selected file', 400
    if file and (file.filename.endswith('.xlsx') or file.filename.endswith('.csv')):
        filename = file.filename
        save_path = os.path.join('uploads', filename)
        os.makedirs('uploads', exist_ok=True)
        file.save(save_path)
        try:
            if filename.endswith('.xlsx'):
                df = pd.read_excel(save_path)
            else:
                df = pd.read_csv(save_path)
            record_count = len(df)
            clustered_df = clustering_module.run_dbscan_clustering(df)
            html_table = clustered_df.to_html(index=False)
            return f"File '{filename}' uploaded and contains {record_count} records.<br><b>DBSCAN Clustering Results:</b><br>{html_table}"
        except Exception as e:
            return f"Error processing file: {str(e)}", 500
    else:
        return 'Invalid file type! Only .xlsx or .csv allowed.', 400

@app.route('/upload-agglomerative', methods=['POST'])
def upload_agglomerative():
    if 'file' not in request.files:
        return 'No file part in request!', 400
    file = request.files['file']
    if file.filename == '':
        return 'No selected file', 400
    if file and (file.filename.endswith('.xlsx') or file.filename.endswith('.csv')):
        filename = file.filename
        save_path = os.path.join('uploads', filename)
        os.makedirs('uploads', exist_ok=True)
        file.save(save_path)
        try:
            if filename.endswith('.xlsx'):
                df = pd.read_excel(save_path)
            else:
                df = pd.read_csv(save_path)
            record_count = len(df)
            clustered_df = clustering_module.run_agglomerative_clustering(df)
            html_table = clustered_df.to_html(index=False)
            return f"File '{filename}' uploaded and contains {record_count} records.<br><b>Agglomerative Clustering Results:</b><br>{html_table}"
        except Exception as e:
            return f"Error processing file: {str(e)}", 500
    else:
        return 'Invalid file type! Only .xlsx or .csv allowed.', 400

@app.route('/upload', methods=['POST'])
def upload_university_data():
    payload = request.get_json(force=True)
    try:
        db = DBConnection(config_path="config.yaml")
        db.insert_university_record(payload)
        db.close()
        return jsonify({"status": "success", "message": "Record inserted!"}), 200
    except Exception as e:
        return jsonify({"status": "error", "error": str(e)}), 500

@app.route('/run-kmeans', methods=['POST'])
def run_kmeans():
    try:
        result = clustering_module.run_kmeans_clustering()
        return jsonify({"status": "success", "message": "KMeans clustering executed", "result": result})
    except Exception as e:
        return jsonify({"status": "error", "error": str(e), "trace": traceback.format_exc()})

@app.route('/run-dbscan', methods=['POST'])
def run_dbscan():
    try:
        result = clustering_module.run_dbscan_clustering()
        return jsonify({"status": "success", "message": "DBSCAN clustering executed", "result": result})
    except Exception as e:
        return jsonify({"status": "error", "error": str(e), "trace": traceback.format_exc()})

@app.route('/run-agglomerative', methods=['POST'])
def run_agglomerative():
    try:
        result = clustering_module.run_agglomerative_clustering()
        return jsonify({"status": "success", "message": "Agglomerative clustering executed", "result": result})
    except Exception as e:
        return jsonify({"status": "error", "error": str(e), "trace": traceback.format_exc()})

@app.route('/evaluate', methods=['GET'])
def evaluate_models():
    try:
        result = clustering_module.evaluate_all_models()
        return jsonify({"status": "success", "message": "Evaluation successful", "result": result})
    except Exception as e:
        return jsonify({"status": "error", "error": str(e), "trace": traceback.format_exc()})

if __name__ == '__main__':
    app.run(debug=True)
