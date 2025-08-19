import os
import json

from googletrans import Translator
from flask import  jsonify
import json
import logging
import os


translator = Translator(service_urls=['translate.googleapis.com'])

# Determine the correct path separator based on the operating system
if os.name == 'nt':  # 'nt' is for Windows
    path_separator = '\\'
else:  # 'posix' is for Unix-like OS, including Linux and macOS
    path_separator = '/'

SLASH = path_separator

def load_config(config_file):
    with open(config_file, 'r') as file:
        return json.load(file)
    

import re

def translate_query(query):
    # Extract all text inside quotes
    quoted_texts = re.findall(r'"(.*?)"', query)
    
    # Translate the entire query
    translated_query = translator.translate(query).text
    
    # Replace each translated quoted text with the original quoted text
    translated_quoted_texts = re.findall(r'"(.*?)"', translated_query)

    for original, translated in zip(quoted_texts, translated_quoted_texts):
        # Replace the translated version with the original quoted text
        translated_query = translated_query.replace(translated, original)
    
    return translated_query


def translate_fact_queries(queries):
    ret = {}
    for query, weight in queries.items():
        query = translate_query(query)
        ret[query] = weight
    
    return ret


def handle_es_search(es, query_text, index_name, es_query_builder, request_args):
    """
    Handles Elasticsearch search with pagination.

    Args:
        es (Elasticsearch): The Elasticsearch client instance.
        query_text (str): The search query text.
        index_name (str): The Elasticsearch index to search.
        es_query_builder (function): A function that builds the ES query based on the query_text.
        request_args (dict): The request arguments containing 'offset' and 'limit'.

    Returns:
        Tuple: A tuple containing the JSON response and HTTP status code.
    """
    # Retrieve 'offset' and 'limit' from request arguments with default values
    offset = request_args.get("offset", default=0, type=int)
    limit = request_args.get("limit", default=10, type=int)

    # Validate 'offset' and 'limit'
    if offset < 0:
        return jsonify({"error": "'offset' must be a non-negative integer."}), 400
    if limit <= 0:
        return jsonify({"error": "'limit' must be a positive integer."}), 400
    if limit > 100:
        return jsonify({"error": "'limit' cannot exceed 100."}), 400  # Set a maximum limit

    # Build the ES query with pagination
    es_query = {
        "from": offset,
        "size": limit,
        **es_query_builder(query_text)
    }

    try:
        # Perform search in Elasticsearch
        response = es.search(index=index_name, body=es_query)

        # Handle different ES versions for total hits
        total_hits = response["hits"]["total"]["value"] if isinstance(response["hits"]["total"], dict) else response["hits"]["total"]


        frames_whitelist_list = None
        filters = es_query.get('query', {}).get('bool', {}).get('filter', [])
        for filter_clause in filters:
            if 'terms' in filter_clause and 'frames' in filter_clause['terms']:
                frames_whitelist_list = filter_clause['terms']['frames']
                break
            
        # Format the search results
        formatted_results = []
        for hit in response["hits"]["hits"]:
            source = hit["_source"]
            frames = source.get("frames", "")
            video_id = source.get("video_id", "")
            text = source.get("text", "")

            # Process the frames field based on the presence of frames_whitelist_list
            if frames_whitelist_list:
                if isinstance(frames, str):
                    # frames is a string
                    frameid = frames
                elif isinstance(frames, list):
                    # frames is a list/array
                    # Return only the frames that are in frames_whitelist_list
                    frameid = [frame for frame in frames if frame in frames_whitelist_list]
                else:
                    # frames is neither string nor list (unexpected type)
                    frameid = frames
            else:
                # No frames whitelist provided, return frames as is
                frameid = frames

            formatted_results.append({
                "video": video_id,
                "frameid": frameid,
                "text": text
            })


        # Construct the response with pagination metadata
        result = {
            "total_hits": total_hits,
            "offset": offset,
            "limit": limit,
            "results": formatted_results
        }

        return jsonify(formatted_results), 200

    except Exception as e:
        logging.error(f"Error during Elasticsearch search: {e}")
        return jsonify({"error": str(e)}), 500
