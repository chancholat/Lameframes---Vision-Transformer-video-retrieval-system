import json
from elasticsearch import Elasticsearch

def search_subtitles(es_client, query_text, video_id=None):
    """
    Search subtitles in Elasticsearch by text and optionally filter by video_id.

    Parameters:
    es_client (Elasticsearch): The Elasticsearch client instance.
    query_text (str): The text query to search for in subtitles.
    video_id (str): Optional filter by video_id.

    Returns:
    list: A list of search results from Elasticsearch.
    """
    # Build the query for Elasticsearch
    search_body = {
        "query": {
            "bool": {
                "should": [
        {
          "match_phrase": {
            "text": query_text
          }
        },
        {
          "match": {
            "text": {
              "query": query_text,
              "fuzziness": "AUTO"
            }
          }
        }
      ]
            }
        }
    }

    #search_body = {"query": {"fuzzy": {"text": {"value": query_text}}}}

    # If video_id is provided, add it as a filter
    if video_id:
        search_body["query"]["bool"]["filter"].append({
            "term": {
                "video_id": video_id
            }
        })

    # Execute the search query
    result = es_client.search(index="subtitles", body=search_body)

    # Extract and return the hits (matching documents)
    return result['hits']['hits']


# Example usage of the function:
if __name__ == "__main__":
    es = Elasticsearch("http://localhost:9200")
    
    if es.ping():
        print("Connected to Elasticsearch!")
        query = " Dien Bien Phu"  # Replace with your search text
        print("\n Sample query on ", query)
        results = search_subtitles(es, query)

        # Print out the results
        if results:
            for res in results:
                print(f"\nVideo ID: {res['_source']['video_id']}, Text: {res['_source']['text']}, Frames: {res['_source']['frames']}")
        else:
            print("No results found.")
    else:
        print("Could not connect to Elasticsearch.")
