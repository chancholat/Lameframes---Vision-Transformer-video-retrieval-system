from flask import Flask, request, jsonify
from database import FAISSDataset
import json
from PIL import Image
import logging
import argparse
from utils import load_config, translate_query, translate_fact_queries, handle_es_search
from dotenv import load_dotenv
import os
from elasticsearch import Elasticsearch
import numpy as np
from flask_cors import CORS  # Import CORS

app = Flask(__name__)

CORS(app)

import faulthandler
faulthandler.enable()


def convert_to_serializable(data):
    if isinstance(data, dict):
        return {k: convert_to_serializable(v) for k, v in data.items()}
    elif isinstance(data, list):
        return [convert_to_serializable(i) for i in data]
    elif isinstance(data, np.float32):  # Handle numpy float32
        return float(data)
    elif isinstance(data, np.ndarray):  # Handle numpy arrays
        return data.tolist()
    else:
        return data

load_dotenv()
REAL_DATA_DIR = os.getenv("REAL_DATA_DIR")
REAL_CLIP_FEATURES_DIR = "/home/aic-24/DATA_AIC2024/frames-clip-ft"
MAP_FRAMES_DIR = "/home/aic-24/DATA_AIC2024/map-frames"
es = Elasticsearch("http://localhost:9200")

# Index name for the subtitles (adjust this based on your setup)
ES_INDEX_NAME = "subtitles"
OCR_INDEX_NAME = "ocr"
# Configure logging
logging.basicConfig(level=logging.INFO)

if es.ping():
        print("Connected to Elasticsearch!")
else:
        print("Could not connect to Elasticsearch.")
        exit(0)
        
def parse_args():
    parser = argparse.ArgumentParser(description="Start the Flask backend server.")
    parser.add_argument(
        "--config", type=str, required=True, help="Path to the configuration file."
    )
    args = parser.parse_args()
    return args



def create_dataset(args):
    config = load_config(args.config)

    data_path = REAL_DATA_DIR
    clip_features_path = REAL_CLIP_FEATURES_DIR
    mapping_path = MAP_FRAMES_DIR


    global dataset

    dataset = FAISSDataset(mapping_path, clip_features_path, config)


# def creat_dataset_direct():
data_path = REAL_DATA_DIR
clip_features_path = REAL_CLIP_FEATURES_DIR
mapping_path = MAP_FRAMES_DIR
# global dataset
config = load_config("/home/aic-24/app/mutrixAiChallenge/flask/backend/config_FAISS_1024.json")
# print("test")
dataset = FAISSDataset(mapping_path, clip_features_path, config)



def check_faiss():

    global dataset
    # Check instance of dataset
    if not isinstance(dataset, FAISSDataset):
        return (
            jsonify(
                {
                    "message": "The dataset backend is not supported for the current function."
                }
            ),
            400,
        )
    return None

# Helper function to convert string to boolean
def str_to_bool(s):
    if s is None:
        return False
    return str(s).lower() in ["true", "1", "yes"]


# Create a custom decorator to apply the check before calling the API
def check_faiss_dec(func):
    def wrapper(*args, **kwargs):
        error = check_faiss()
        if error:
            return error
        return func(*args, **kwargs)

    wrapper.__name__ = func.__name__  # Preserve the original function's name
    return wrapper


@app.route("/api/data", methods=["POST"])
def handle_request():
    data = request.json
    print("Received data from client: {}".format(data))
    response = {"message": "Sample response from backend server"}
    serializable_response = convert_to_serializable(response)
    
    return jsonify(serializable_response)

@app.route("/api/single-search", methods=["POST"])
def single_search():
    global dataset
    data = request.get_json()  # Get the JSON payload
    query = data.get("query")  # Extract 'query' from the payload
    translate = str_to_bool(data.get("translate"))
    if translate:
        query = translate_query(query)
    k = int(data.get("k"))  # Extract 'k' from the payload
    black_list = data.get("black_list")
    response = dataset.single_search(query, k, black_list)  # Perform search operation
    serializable_response = convert_to_serializable(response)
    
    return jsonify(serializable_response)

@app.route("/api/fusion-search", methods=["POST"])
@check_faiss_dec
def fusion_search():
    global dataset

    data = request.get_json()  # Get the JSON payload
    queries = data.get("queries")
    translate = str_to_bool(data.get("translate"))
    if translate:
        queries = translate_fact_queries(queries)
    k = int(data.get("k"))
    response = dataset.fusion_search(queries, k)
    serializable_response = convert_to_serializable(response)
    
    return jsonify(serializable_response)


@app.route("/api/local-search", methods=["POST"])
@check_faiss_dec
def local_search():
    global dataset
    data = request.get_json()
    query = data.get("query")
    translate = str_to_bool(data.get("translate"))
    if translate:
        query = translate_query(query)
    video_name = data.get("video_name")
    k = int(data.get("k"))
    use_with_fusion = str_to_bool(data.get("use_with_fusion"))
    fact_queries = None
    if use_with_fusion:
        fact_queries = data.get("fact_queries")
        if translate:
            fact_queries = translate_fact_queries(fact_queries)

    response = dataset.local_search(
        query=query,
        video_name=video_name,
        k=k,
        use_with_fusion=use_with_fusion,
        fact_queries=fact_queries,
    )
    serializable_response = convert_to_serializable(response)
    
    return jsonify(serializable_response)


@app.route("/api/multi-scene-search", methods=["POST"])
@check_faiss_dec
def multi_scene_search():
    global dataset
    data = request.get_json()
    queries_vn = data.get("queries")
    translate = str_to_bool(data.get("translate"))
    queries = []
    for query in queries_vn:
        if translate:
            queries.append(translate_query(query))
        else:
            queries.append(query)
    step = int(data.get("step"))
    k = int(data.get("k"))
    black_list = data.get("black_list")
    sort_by = data.get("sort_by")
    response = dataset.group_video_search(queries=queries, step=step, k=k, black_list=black_list, sort_by=sort_by)
    serializable_response = convert_to_serializable(response)
    
    return jsonify(serializable_response)


@app.route("/api/hierarchical-search", methods=["POST"])
@check_faiss_dec
def hierarchical_search():
    global dataset
    data = request.get_json()
    query = data.get("query")
    translate = str_to_bool(data.get("translate"))
    if translate:
        query = translate_query(query)
    k1 = int(data.get("k1"))
    k2 = int(data.get("k2"))
    use_with_fusion = str_to_bool(data.get("use_with_fusion"))
    fact_queries = None
    if use_with_fusion:
        fact_queries = data.get("fact_queries")
        if translate:
            fact_queries = translate_fact_queries(fact_queries)
    sort_by = data.get("sort_by")
    response = dataset.hierarchy_search(
        query=query,
        k1=k1,
        k2=k2,
        use_with_fusion=use_with_fusion,
        fact_queries=fact_queries,
        sort_by=sort_by,
    )
    serializable_response = convert_to_serializable(response)
    
    return jsonify(serializable_response)


@app.route('/api/related-img-search', methods=['POST'])
@check_faiss_dec
def image_realted_search():
    global dataset
    k = request.form.get('k')
    if k is None:
        return jsonify({'error': 'Missing parameter k'}), 400

    try:
        k = int(k)
    except ValueError:
        return jsonify({'error': 'Parameter k must be an integer'}), 400

    if 'image' not in request.files:
        return jsonify({'error': 'No image part in the request'}), 400

    file = request.files['image']

    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    try:
        image = Image.open(file)
        # You can perform image manipulations here, like resizing, cropping, etc.
        response = dataset.search_with_img(img=image, k=k)
        serializable_response = convert_to_serializable(response)
    
        return jsonify(serializable_response)    

    except Exception as e:
        return jsonify({'error': str(e)}), 400
    
@app.route('/api/related-frame-search', methods=['POST'])
@check_faiss_dec
def frame_realted_search():
    global dataset
    data = request.get_json()
    k = int(data.get('k'))
    frame_id = data.get('frame_id')
    frame_video = data.get('video')
    response = dataset.search_with_frame(frame_id=frame_id, frame_video=frame_video, k=k)
    serializable_response = convert_to_serializable(response)
    
    return jsonify(serializable_response) 


# API to drop an Elasticsearch index
@app.route("/api/drop-index-es", methods=["DELETE"])
def drop_index():
    try:
        # Drop the index in Elasticsearch
        es.indices.delete(index=ES_INDEX_NAME, ignore=[400, 404])

        return (
            jsonify(
                {"message": "Index {} dropped successfully.".format(ES_INDEX_NAME)}
            ),
            200,
        )

    except Exception as e:
        return jsonify({"error": str(e)}), 500
    

@app.route('/api/image-ocr-search', methods=['POST'])
@check_faiss_dec
def image_ocr_search():
    data = request.get_json()  # Get the JSON payload
    query = data.get("query")  # Extract 'query' from the payload
    translate = str_to_bool(data.get("translate"))
    if translate:
        query = translate_query(query)
    k = int(data.get("k"))  # Extract 'k' from the payload


    
    return jsonify(serializable_response) 


@app.route("/api/match-sub-es", methods=["GET"])
def query_match_es_sub():
    try:
        # Retrieve 'query' parameter from the URL
        query_text = request.args.get("query")

        if not query_text:
            return jsonify({"error": "Missing 'query' parameter."}), 400
        frames_whitelist = request.args.get("frames_whitelist")

        # If 'frames_whitelist' is provided, parse it into a list
        if frames_whitelist:
            frames_whitelist_list = frames_whitelist.split(',')
            frames_whitelist_list = [frame.strip() for frame in frames_whitelist_list]
        else:
            frames_whitelist_list = None
        # Define the ES query builder for 'match-sub-es'
        def es_query_builder(query):
            query_body = {
                "query": {
                    "bool": {
                        "should": [
                            {"match_phrase": {"text": query}},
                            {"match": {"text": {"query": query, "fuzziness": "AUTO"}}},
                        ],
                        "minimum_should_match": 1
                    }
                }
            }
            if frames_whitelist_list:
                query_body["query"]["bool"]["filter"] = [
                    {"terms": {"frames": frames_whitelist_list}}
                ]
            return query_body
        
        # Use the helper function to handle the search, passing 'es' as a parameter
        return handle_es_search(es, query_text, ES_INDEX_NAME, es_query_builder, request.args)

    except Exception as e:
        logging.error(f"Error in /api/match-sub-es: {e}")
        return jsonify({"error": str(e)}), 500

@app.route("/api/match-ocr-es", methods=["GET"])
def query_match_ocr_sub():
    try:
        # Retrieve 'query' parameter from the URL
        query_text = request.args.get("query")

        if not query_text:
            return jsonify({"error": "Missing 'query' parameter."}), 400

        # Retrieve 'frames_whitelist' parameter from the URL
        frames_whitelist = request.args.get("frames_whitelist")

        # If 'frames_whitelist' is provided, parse it into a list
        if frames_whitelist:
            frames_whitelist_list = frames_whitelist.split(',')
            frames_whitelist_list = [frame.strip() for frame in frames_whitelist_list]
        else:
            frames_whitelist_list = None

        # Define the ES query builder for 'match-ocr-es'
        def es_query_builder(query):
            query_body = {
                "query": {
                    "bool": {
                        "should": [
                            {"match_phrase": {"text": query}},
                            {"match": {"text": {"query": query, "fuzziness": "AUTO"}}},
                        ],
                        "minimum_should_match": 1
                    }
                }
            }
            if frames_whitelist_list:
                query_body["query"]["bool"]["filter"] = [
                    {"terms": {"frames": frames_whitelist_list}}
                ]
            return query_body

        return handle_es_search(es, query_text, OCR_INDEX_NAME, es_query_builder, request.args)

    except Exception as e:
        logging.error(f"Error in /api/match-ocr-es: {e}")
        return jsonify({"error": str(e)}), 500

# if __name__ == "__main__":
def create_app():
    args = parse_args()
    creat_dataset_direct()
    app.run(host="0.0.0.0", port=5001)
    
