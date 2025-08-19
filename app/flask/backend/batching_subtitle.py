import json
from elasticsearch import Elasticsearch, helpers

def create_index_if_not_exists(es, index_name):
    """
    Create the index if it does not exist.
    """
    if not es.indices.exists(index=index_name):
        print(f"Index '{index_name}' does not exist. Creating index...")
        # Define the settings and mappings for the index
        index_body = {
            "settings": {
                "number_of_shards": 1,  # Adjust based on your requirements
                "number_of_replicas": 1
            },
            "mappings": {
                "properties": {
                    "text": {
                        "type": "text"
                    },
                    "frames": {
                        "type": "keyword"  # Storing frames as an array of strings (keyword)
                    },
                    "video_id": {
                        "type": "keyword"  # video_id as keyword for exact matching
                    }
                }
            }
        }
        es.indices.create(index=index_name, body=index_body)
        print(f"Index '{index_name}' created successfully.")
    else:
        print(f"Index '{index_name}' already exists.")


def index_subtitles(es, index_name, json_file_path):
    """
    Load data from JSON file and index into Elasticsearch.
    """
    # Check the count of documents before the insert
    initial_count = es.count(index=index_name)['count']
    print(f"Initial document count: {initial_count}")

    # Load data from the JSON file
    with open(json_file_path, 'r', encoding='utf-8') as file:
        data = json.load(file)

    # Loop over the JSON data and format it for Elasticsearch
    for video_id, subtitles in data.items():
        for _, subtitle in subtitles.items():
            frames = list(map(str, subtitle['frames_list']))  # Convert frames to strings
            text = subtitle['sub']

            # Create document for Elasticsearch
            doc = {
                "text": text,
                "frames": frames,  # Frames is an array of strings
                "video_id": video_id
            }

            # Index the document into Elasticsearch
            es.index(index=index_name, body=doc)

    # Check the count of documents after the insert
    final_count = es.count(index=index_name)['count']
    print(f"Final document count: {final_count}")
    print("Data indexed successfully.")

from elasticsearch import Elasticsearch, helpers
import json

def index_ocr(es, index_name, json_file_path, chunk_size=500):
    """
    Index JSON data into Elasticsearch using bulk indexing with error handling.
    """
    # Check the count of documents before the insert
    initial_count = es.count(index=index_name)['count']
    print(f"Initial document count: {initial_count}")

    with open(json_file_path, 'r', encoding='utf-8') as file:
        json_data = json.load(file)

    actions = []
    total_processed = 0
    total_success = 0
    total_failed = 0

    # Loop over the JSON data and format it for Elasticsearch
    for video_id, subtitles in json_data.items():
        for frame, subtitle in subtitles.items():
            text = " ".join(subtitle['text'])

            action = {
                "_index": index_name,
                "_source": {
                    "text": text,
                    "frames": frame,
                    "video_id": video_id
                }
            }
            actions.append(action)
            total_processed += 1

            if len(actions) >= chunk_size:
                success_count, failed_count = bulk_index_actions(es, actions)
                total_success += success_count
                total_failed += failed_count
                actions = []

    if actions:
        success_count, failed_count = bulk_index_actions(es, actions)
        total_success += success_count
        total_failed += failed_count

    final_count = es.count(index=index_name)['count']
    print(f"Final document count: {final_count}")
    print(f"Total documents processed: {total_processed}")
    print(f"Total documents successfully indexed: {total_success}")
    print(f"Total documents failed to index: {total_failed}")
    print("Data indexing completed.")

def bulk_index_actions(es, actions):
    """
    Helper function to perform bulk indexing and handle errors.
    """
    success_count = 0
    failed_count = 0

    try:
        response = helpers.bulk(es, actions, raise_on_error=False, stats_only=False)
        # response is a tuple (number of successes, [errors])
        success_count = response[0]
        errors = response[1]

        if errors:
            failed_count = len(errors)
            print(f"Encountered {failed_count} errors during bulk indexing.")
            # Optionally, log errors to a file for further investigation
            with open('bulk_index_errors.log', 'a') as error_log:
                for error in errors:
                    error_log.write(json.dumps(error) + '\n')
    except Exception as e:
        failed_count = len(actions)
        print(f"Exception during bulk indexing: {e}")
        # Optionally, log the exception and the actions that failed
        with open('bulk_index_exceptions.log', 'a') as exception_log:
            exception_log.write(f"Exception: {e}\n")
            for action in actions:
                exception_log.write(json.dumps(action) + '\n')

    return success_count, failed_count


def main():
    """
    Main function to run the Elasticsearch indexing script.
    """
    # Define the index name and the path to the JSON file
    index_name = "ocr"  # Replace with your actual index name
    json_file_path = "subtitle_frames-batch3.json"  # Replace with your actual JSON file path

    # Initialize Elasticsearch client
    es = Elasticsearch("http://localhost:9200")
    
    if es.ping():
        print("Connected to Elasticsearch!")
    else:
        print("Could not connect to Elasticsearch.")
        exit(0)
    final_count = es.count(index=index_name)['count']
    print("final count: ", final_count)
    # delete_index_if_exists(es, index_name)
    # # Create the index if it doesn't exist
    # create_index_if_not_exists(es, index_name)

    # # Index the data from the JSON file
    # index_ocr(es, index_name, json_file_path)

def delete_index_if_exists(es, index_name):
    """
    Delete the index if it exists.
    """
    if es.indices.exists(index=index_name):
        print(f"Index '{index_name}' exists. Deleting index...")
        es.indices.delete(index=index_name)
        print(f"Index '{index_name}' deleted successfully.")
    else:
        print(f"Index '{index_name}' does not exist.")
        
if __name__ == "__main__":
    main()
